# frame-lake

![tests](https://github.com/yzzz520/frame-lake/actions/workflows/ci.yml/badge.svg)

**相机多模态训练数据治理平台。**
把原始相机素材变成一份「冻结、可复现、无泄漏」的数据集版本，中间带质量门禁、近重复聚类、
双向血缘和漂移告警。

```
接入 → 质量门禁 → 去重 → 分组切分 → 版本冻结 → 导出 → 漂移监控
```

如果只看一节，请看[为什么切分必须以簇为单位](#为什么切分必须以簇为单位)。这是本项目存在的理由。

[English README](README.en.md)

---

## 一句话讲清它解决什么问题

相机素材里到处是近重复：同一次拍摄的三连拍、同一段全景导出的两个文件、一条素材的 4K 与 1080p
两个渲染版本。如果按「单个文件」随机切分训练集/验证集，这些几乎一样的样本会同时落进两边——
验证集测的就不是泛化能力，而是**背题**。离线指标涨了，线上效果不动。

本仓的做法是：先用 64-bit pHash + 64 维低频 DCT 描述子融合聚类，再把**整簇**分配到一个 split，
最后用 `assert_no_leakage` 反查一遍，有交叉就抛异常。实测泄漏率 **31.46% → 0.00%**。
naive 随机切分作为对照组保留在代码里，测试专门断言它「确实会漏」。

规模：Python 约 6.2k 行 + 153 个离线测试（不需要网络 / Docker / GPU）；PySpark 批量特征抽取与
仓储统计；FastAPI 服务；Streamlit 只读看板；外加一个「脏数据 vs 干净数据」等预算训练对照实验（3 个 seed）。

---

## 长什么样

两张都是本仓代码跑出来的真实截图（`python -m framelake.cli demo --n 400 --seed 7` 之后再起服务，没有做过任何修饰）。

只读看板（Streamlit，4 个页面：版本列表 / 版本 diff / 质量报告 / 漂移）：

![看板](demo/dashboard.png)

HTTP 接口的交互式文档（FastAPI 自动生成的 OpenAPI）：

![Swagger](demo/swagger.png)

---

## 目录

- [它做了什么](#它做了什么)
- [快速开始](#快速开始)
- [架构](#架构)
- [为什么切分必须以簇为单位](#为什么切分必须以簇为单位)
- [数据模型](#数据模型)
- [实测结果](#实测结果)
- [HTTP 接口](#http-接口)
- [命令行](#命令行)
- [配置项](#配置项)
- [Docker Compose](#docker-compose)
- [测试](#测试)
- [目录结构](#目录结构)

---

## 它做了什么

| 阶段 | 模块 | 提供的保证 |
|---|---|---|
| 接入 | `ingest/` | 按 SHA-256 内容寻址：同样的字节不可能变成两个资产。靠 mtime 水位线做增量。 |
| 探测 | `ingest/media.py` | 图片走 Pillow，视频走 `ffprobe`；缺 `ffprobe` 时降级为 `probe_status='unavailable'`，不让接入失败。 |
| 质量 | `quality/scorers.py` | 模糊（拉普拉斯方差）、曝光（直方图截断 + 均值偏离）、死帧、分辨率/宽高比——每项都给数值分 **和** 机器可读的原因码。 |
| 去重 | `dedup/phash.py`、`dedup/descriptor.py`、`dedup/cluster.py` | 手写 64-bit 感知哈希 **加** 64 维低频 DCT 描述子，用「或」关系并进同一个并查集（`hamming <= 8 或 cosine >= 0.995`）。 |
| 切分 | `split/group_split.py` | 整个近重复簇只会落进一个 split；`assert_no_leakage` 负责证明这一点。 |
| 冻结 | `version/manifest.py`、`version/freeze.py` | 每个 split 若干 JSONL 分片、每片一个 SHA-256、顶层一个 `manifest_hash`；之后该版本只追加不修改。 |
| 血缘 | `lineage/graph.py` | 带类型的边图 + 有上限的双向 BFS。 |
| 漂移 | `drift/stats.py`、`drift/monitor.py` | 用 numpy 实现 PSI、双样本 KS 和 JS，转成 `ok / warn / alert` 三档，带最小样本量保护。 |
| 导出 | `export/exporter.py` | 按 manifest 落地（可选拷媒体），并按冻结的摘要校验。 |
| 批量 ETL | `jobs/`、`feature_store.py` | PySpark 作业：逐帧特征抽取写成分区 Parquet，再按 `(split, label, dimension_bucket)` 汇总仓储统计。 |
| 训练 | `training/` | 脏数据 vs 干净数据分类对照实验：`SmallCNN` 从零训练，3 个 seed，共用一个干净测试集，看准确率与 macro-F1。 |
| 服务 | `api/` | FastAPI 接口覆盖每个阶段，底下调用和 CLI 完全同一套函数。 |
| 看板 | `app/dashboard.py` | Streamlit 只读页面：版本列表、版本 diff、质量报告、漂移告警。 |

## 快速开始

环境要求：Python 3.10+（推荐 3.12），不需要 GPU、Docker 或数据库服务。
依赖只有 `pyproject.toml` 里那几个（numpy、pillow、pydantic、fastapi、sqlalchemy、httpx、
pyyaml、psycopg、python-multipart、uvicorn）。

```powershell
# 1. 建环境
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1

# 2. 以可编辑模式安装
uv pip install -e ".[dev]"

# 3. 用 500 个合成素材跑通整条流水线（不需要任何外部数据）
python -m framelake.cli demo --n 500

# 4. 看看冻结出来的版本里有什么
python -m framelake.cli report --version 1

# 5. 起 HTTP 服务
python -m framelake.cli serve --port 8000
# -> http://127.0.0.1:8000/docs

# 6. 可选扩展
uv pip install -e ".[spark]"          # PySpark 批处理层（需要 Java 17/21）
python -m framelake.cli spark --n 200 --master "local[2]"     # 特征 + 统计 -> data/parquet/
uv pip install -e ".[viz]"            # Streamlit 看板
streamlit run app/dashboard.py        # -> http://127.0.0.1:8501
uv pip install -e ".[train]"          # CPU 版 torch，不下载任何预训练权重
python training/experiment.py         # 脏数据 vs 干净数据训练对照（CPU 约 20 分钟）
```

默认数据库是 `sqlite:///./framelake.db`；demo 的数据集写在 `var/demo/`。两者都在 `.gitignore` 里。

没有 `uv` 的话等价写法：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m framelake.cli demo --n 500
```

如果 `uv` 报构建缓存权限错误，把缓存指到可写目录：

```powershell
$env:UV_CACHE_DIR = "$PWD\.uvcache"
uv pip install -e ".[dev]"
```

有用的开关：`--report-out var\run.json` 写出完整 JSON 报告，`--json` 直接打印，
`python scripts/hash_calibration.py` 可以复现 `docs/benchmark.md` 里那张 pHash 阈值表。

## 架构

```
                 ┌──────────────────────── FastAPI (api/) ────────────────────────┐
                 │ /assets /datasets /versions /manifest /lineage /drift /quality │
                 └───────────────┬──────────────────────────────┬────────────────┘
                                 │                              │
  synth.py ──▶ ingest/ ──▶ quality/ ──▶ dedup/ ──▶ split/ ──▶ version/ ──▶ export/
  (确定性生成    sha256     打分器      phash    整簇切分    manifest     导出
   带缺陷的      扫描器     门禁       聚类     assert_     冻结
   合成素材)              打标签               no_leakage  (frozen_at)
                                 │                              │
                                 ▼                              ▼
                        SQLAlchemy 模型 (db/)          lineage/graph.py
                        asset · asset_meta · frame     src → transform → dst
                        quality_report · label
                        dataset · dataset_version
                        version_item · split_spec
                        lineage_edge · run · drift_report
                                 │
                                 ▼
                          drift/stats.py + drift/monitor.py
                          PSI · KS · JS → ok / warn / alert
```

阶段边界是真的边界：每个阶段只从目录读、只写自己的行，可以单独重跑。只有 `pipeline.py` 知道顺序。

## 为什么切分必须以簇为单位

相机素材里全是近重复。按条目随机切分会让同一次拍摄的连拍同时出现在训练集和验证集，
于是验证集衡量的是记忆程度而不是泛化能力——离线指标好看，线上不动。

所以本项目切的是**簇**（去重得到的组），永远不切单帧：

1. `dedup/phash.py` 把每帧压成 64 bit；
2. `dedup/cluster.py` 把 Hamming 距离小于阈值的帧并进同一个集合；
3. `split/group_split.py` 按整簇分配，并在 `(label, 质量分桶)` 上分层，每层的 seed 由
   `sha256(seed + stratum)` 派生，所以新增一个类别不会把其他类别全部打乱；
4. `assert_no_leakage` 复查结果：出现共享簇 id、或任意跨 split 且在阈值内的样本对，直接**抛异常**。

`naive_random_split` 是故意留在代码里的：它是泄漏基准的对照组，测试会断言它「在聚类数据上确实会漏」
（`tests/test_group_split.py::test_naive_split_leaks_on_clusters`）。

## 数据模型

完整 ER 图与字段说明见 [`docs/data-model.md`](docs/data-model.md)。
Schema 刻意保持方言可移植——不用 `JSONB`、不用 `ARRAY`、不用 `UUID`。向量存成 JSON 浮点数组，
64-bit pHash 存成 16 个十六进制字符，所以同一套元数据在 SQLite（测试、demo）和 PostgreSQL（compose）
上都能跑，不需要维护两份建表脚本。

## 实测结果

下面每个数字都是在本仓代码上跑出来的，机器环境见 [`docs/benchmark.md`](docs/benchmark.md)，
每个数字旁边都写了原始命令。没有估算值。

<!-- BENCH_START -->
`python -m framelake.cli demo --n 500 --seed 7`，i7-13650HX / 32 GB 级笔记本，Python 3.12.13，
SQLite。每个数字跑三次；完整表格与命令见 [`docs/benchmark.md`](docs/benchmark.md)。

| 问题 | 实测 |
|---|---|
| 吞吐（哈希 + 探测 + 门禁 + 去重 + 切分） | **均值 50.2 素材/s，中位数 55.3**（三次 37.2 / 55.3 / 58.2；第一次是冷缓存） |
| 500 素材 → 一个冻结版本，端到端 | **35–43 秒**墙钟，含合成素材生成 |
| 出厂阈值（8 bit）下的近重复对召回 | **99.5%**，误合并率 **0.019%**（`scripts/hash_calibration.py`） |
| 融合描述子后的近重复召回 | **100%** 对级召回，误合并率 **0.031%**；**簇级召回 94.6% → 100%**，虚假簇 17 → 15 |
| 泄漏：naive 随机切分 | **31.46%** 的验证样本在训练集里有近重复（21 个共享簇，40 个跨 split 对） |
| 泄漏：整簇切分 | **0.00%** —— `assert_no_leakage` 通过 |
| 质量门禁 | 基线批次 **447 通过 / 45 拒绝**；黑帧、过曝、欠曝、低分辨率注入 100% 拒绝，框式模糊注入 66.7% 拒绝 |
| 漂移：同分布 | **ok**（亮度 KS 0.0923，标签 PSI 0.0539，分辨率 KS 0.0066） |
| 漂移：注入曝光 + 类别比例偏移 | **alert**（亮度 PSI 3.371，标签 PSI 1.347，分辨率 KS 0.000） |
| Spark `extract_features`（PySpark 4.3，Java 21，`local[2]`） | 176 帧 **12.01 秒** → **14.65 行/s**，21 个统计单元，0 解码错误 |
| 训练，等预算（403 干净 vs 403 脏，3 seed） | 测试准确率 **96.25% vs 80.90%** · macro-F1 **96.22% vs 81.09%** → 干净数据 **+15.35 点**准确率，**+20.76 点**在未见场景 |
| 训练，全量语料（1188 干净 vs 1940 脏，3 seed） | 准确率 **96.15% vs 95.90%** —— 脏数据用多 63% 的样本量几乎把差距补回来了 |
| 重复扫描一个没变的目录 | **0 个文件被重读**（mtime 水位线）；换新库重扫 499 个文件 → 插入 492 个，7 个内容重复 |
| 测试套件 | 装齐 `[spark][viz][train]` 的本机：**152 通过，1 跳过**（收集 153）约 37 秒；纯净安装（只有 `[dev]`）：**131 通过，4 跳过**（跳过的分别是 streamlit 看板、torch 训练、pyspark 作业、需显式开启的 Spark 实测）。两者都全程离线 |
<!-- BENCH_END -->

## HTTP 接口

| 方法 | 路径 | 用途 |
|---|---|---|
| `POST` | `/assets/ingest` | 接入指定路径或整个目录 |
| `GET` | `/assets` | 分页列出资产及其探测元数据 |
| `GET` | `/assets/{id}/meta` | 单个资产的完整探测记录 |
| `POST` | `/datasets` | 新建（或取回）一个数据集 |
| `GET` | `/datasets` | 列出数据集及版本数 |
| `POST` | `/datasets/{id}/versions` | 切分 + 冻结一个新的不可变版本 |
| `GET` | `/versions/{id}/manifest` | manifest 分片、摘要、校验结果、样例行 |
| `GET` | `/lineage/{node_type}/{node_id}` | 双向 BFS 血缘 |
| `GET` | `/drift/{version_id}` | 相对上一个冻结版本的漂移结论 |
| `GET` | `/drift/{version_id}/reports` | 落库的逐特征漂移明细 |
| `GET` | `/quality/summary` | 门禁/分桶/原因计数与分数统计 |
| `GET` | `/health` | 存活检查 |

交互式文档在 `/docs`（OpenAPI 由 pydantic 响应模型生成）。

## 命令行

```
python -m framelake.cli demo   --n 500 [--seed 7] [--out DIR] [--json]
python -m framelake.cli report --version 1 [--json]
python -m framelake.cli scan   PATH [--dry-run]
python -m framelake.cli freeze --dataset NAME [--semver X.Y.Z] [--strategy group|naive]
python -m framelake.cli export --version 1 --out DIR [--copy-media]
python -m framelake.cli serve  [--host 127.0.0.1] [--port 8000]
python -m framelake.cli spark  --n 200 [--master "local[2]"] [--fresh] [--output-root data/parquet]
python -m framelake.cli frame-index --version 1 --out var/spark/frames.jsonl
python -m framelake.cli train  --scenario all --seeds 0,1,2   （需要 [train] extra）
```

两条 Spark 命令需要 JDK（`JAVA_HOME`）和 `pyspark>=4.0`；本地模式与集群模式的区别、
实测数字见 [`docs/spark.md`](docs/spark.md)。`.\scripts\run_spark.ps1 -N 200` 会把两个环境变量都包好。

## 配置项

所有配置都是 `FRAMELAKE_*` 环境变量（或 `.env` 文件），见 `.env.example`。常用的几个：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `FRAMELAKE_DATABASE_URL` | `sqlite:///./framelake.db` | 任意 SQLAlchemy URL；`postgresql://` 会自动换成 `psycopg` |
| `FRAMELAKE_WORKSPACE_DIR` | `./var` | manifest、导出物、demo 输出目录 |
| `FRAMELAKE_PHASH_HAMMING_THRESHOLD` | `6` | 近重复阈值（64 bit 里允许几位不同） |
| `FRAMELAKE_SPLIT_SEED` | `20240517` | 切分可复现性 |
| `FRAMELAKE_QUALITY_PASS_SCORE` | `0.55` | 质量门禁阈值 |
| `FRAMELAKE_DRIFT_MIN_SAMPLES` | `30` | 低于这个样本量结论为 `insufficient_data` |
| `FRAMELAKE_FFPROBE_PATH` | `ffprobe` | 视频探测；二进制缺失时优雅降级 |

## Docker Compose

```powershell
docker compose config                  # 校验
docker compose up -d                   # postgres + minio
docker compose --profile full up -d    # + spark + adminer
```

Compose 只管**基础设施**。应用本身、测试和 demo 全部跑在 SQLite 上，不需要任何容器。

## 测试

```powershell
pytest -q
```

整套测试完全离线：内存 SQLite、不需要 Docker、不联网、不下载任何模型权重。合成素材生成器
（`synth.py`）是唯一的 fixture 来源，所以测试和 demo 走的是同一条代码路径。

只装 `[dev]` 时会有 4 个用例跳过（依赖 streamlit / torch / pyspark 的用例，以及需要
`FRAMELAKE_RUN_SPARK=1` 才跑的真实 Spark 作业）；想跑全量就 `uv pip install -e ".[dev,spark,viz,train]"`。
CI（`.github/workflows/ci.yml`）走的是纯净安装这条路径，所以徽章反映的是 131 通过那一档。

## 目录结构

```
src/framelake/
  config.py            pydantic-settings，所有可调参数
  db/                  引擎/会话 + 可移植的 ORM 模型
  ingest/              哈希、媒体探测、增量扫描
  quality/             打分器、门禁、标签审计
  dedup/               pHash、64 维 DCT 描述子、并查集聚类
  split/               整簇切分 + 泄漏断言
  version/             manifest 分片、冻结
  lineage/             带类型图、BFS
  drift/               PSI/KS/JS、监控结论
  export/              把某个版本落地成实际文件
  api/                 FastAPI 应用与路由
  feature_store.py     与 Spark 作业共用的特征定义
  spark_support.py     帧索引导出 + SparkSession 启动
  pipeline.py          CLI 与 API 共用的阶段编排
  synth.py             确定性的合成素材生成器
  cli.py               argparse 入口
jobs/
  extract_features.py  PySpark：逐帧特征 -> 按 split 分区的 Parquet
  warehouse_stats.py   PySpark：分组统计 -> Parquet + 打印表格
app/
  dashboard.py         Streamlit 只读看板（4 个页面）
training/
  dataset.py           样本列表 + torch Dataset（增广、标签映射）
  model.py             SmallCNN（16.2 万参数，从零训练）
  train.py             确定性训练循环，准确率 / macro-F1
  experiment.py        脏 vs 干净 vs 样本量对照，3 seed，一条命令
docs/                  架构、数据模型、设计决策、基准、Spark、训练
tests/                 离线测试套件（153 个用例）
scripts/demo.ps1       PowerShell 一条命令跑 demo
scripts/run_spark.ps1  Spark 作业的 JAVA_HOME + PYSPARK_PYTHON 包装
scripts/hash_calibration.py   去重阈值扫描（召回 vs 误合并）
```

## 许可证

MIT —— 见 [LICENSE](LICENSE)。参考实现与第三方依赖的许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。