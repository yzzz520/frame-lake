# STATUS — 项目一已交付并验收通过

> 最后更新：2026-12-12 21:20
> 验收方：Lead 独立复核（非采信构建方汇报）

---

## 一、验收结论：**通过**

| 检查项 | 命令 | 结果 |
|---|---|---|
| 全量测试 | `pytest -o addopts="" -q` | **136 passed, 1 skipped, 26.58s** |
| skip 的是哪个 | `pytest -rs` | `test_spark_jobs.py:106 需 FRAMELAKE_RUN_SPARK=1` |
| live Spark 测试 | `FRAMELAKE_RUN_SPARK=1 pytest tests/test_spark_jobs.py` | **6 passed, 27.86s**（真 JVM 启动） |
| compose 默认 profile | `docker compose config` | **exit 0** |
| compose full profile | `docker compose --profile full config` | **exit 0** |
| TODO/FIXME/stub | 全仓扫描 | **0 命中** |
| 上游项目名 | 全仓扫描 | **0 命中** |
| benchmark 占位符 `{X}` | 扫描 | **0 命中** |
| 仓库垃圾 | 裸 `*.db` / `*.parquet` / `data/` | **0 个** |

## 二、代码规模（实测）

| 区域 | 文件 | 行数 |
|---|---|---|
| `src/framelake` | 37 | 6,230 |
| `tests` | 19 | 1,860 |
| `jobs`（Spark） | 2 | 274 |
| `app`（看板） | 1 | 305 |
| `scripts` | 3 | 312 |
| `docs` | 5 | 875（+ README 229 / THIRD_PARTY 58） |
| SQL 裸文件 | 0 | 0（schema 由 SQLAlchemy ORM 生成，SQLite/PG 同一份 metadata） |

---

## 三、可以写进简历的三个数字（都能复现）

1. **切分泄漏 31.46% → 0.00%**
   naive 随机切分：21 个跨 split 组、40 对跨 split 近重复、89 条 held-out 中 28 条在训练集有近邻。
   分组切分：0 / 0 / 0，`assert_no_leakage` 通过。同 seed 三次结果完全一致。
   → 复现：`python -m framelake.cli demo --n 500`，看 `split` 段

2. **pHash 阈值是校准出来的，不是拍的**
   `scripts/hash_calibration.py` 扫 4→16 bit；默认 8 bit。表在 `docs/benchmark.md §4`。

3. **PySpark 批处理真实跑通**
   PySpark 4.3 + Java 21 + `local[2]`：extract 12.00 s / 176 行、warehouse_stats 3.10 s / 21 格、CLI 墙钟 32.06 s，三次运行计数一致。
   → 复现：`python -m framelake.cli spark --n 200 --master "local[2]"`

---

## 四、写简历时的措辞风险（重要）

| 汇报里的说法 | 建议写法 | 原因 |
|---|---|---|
| 「去重召回 100%」 | 「注入簇完整复原率 94.6%→100%，**误合并率 0.031%**，附阈值扫描表」 | 单说 100% 会被追问「怎么可能是 100%」；带上代价与扫描表就变成「我量过阈值」 |
| 「Spark 吞吐 14.6 rows/s」 | 「local[2] 本地模式，176 帧端到端 12 s（其中 JVM 启动 7.6 s）」 | 14.6 rows/s 看起来很低，说明白是固定开销占比大即可 |
| 「Embedding 兜底」 | 「64 维低频 DCT 描述子（非学习式嵌入）」 | 别蹭 CLIP/embedding 的词汇，被问到模型细节会露 |

**最该放第一条的是泄漏率**：31.46% → 0.00% 这个数字不需要任何定语就站得住，而且很少有人想到。

---

## 五、必须知道的三个环境事实

1. **中文路径下 PySpark 起不来**：`第一个项目` 是中文目录，JVM 启动器解析不了 jar 路径。所以在本目录跑 live Spark 用例会 skip（这是设计好的 skip，不是失败）。真跑请用 ASCII 路径：
   ```powershell
   $env:FRAMELAKE_RUN_SPARK="1"
   # 在工作区的 ASCII 副本里跑，或把项目复制到 C:\work\frame-lake
   ```
   已写进 `docs/spark.md`。**面试时这不是缺陷，是你能讲清楚的一个真实约束。**

2. **`.venv` 不进仓库**，已 gitignore。推 GitHub 前自查：
   ```powershell
   git status --short | Select-String 'venv|data|\.db'
   ```

3. **Streamlit 看板**：`streamlit run app/dashboard.py`（需先装 `.[viz]`）。截图放 `demo/` 里，是 README 最好的门面。

---

## 六、诚实清单（面试防守用，主动说比被问出来好）

- 去重只覆盖「结构近重复」，同场景不同机位（语义近重复）**没有实现**
- 描述子阈值只在合成语料（±1.2° 旋转、±5% 亮度）上校准，真实语料需重跑 `hash_calibration.py`
- 漂移只有最小样本量门槛 / KS 临界值 / PSI 平滑 / 2-of-3 升级规则；**EMA 与 Bonferroni 只写了设计，没有代码**
- 质量门禁不判标注（`labels.py` 只做结构型冲突检测，实测 16 组冲突）
- MinIO/S3 应用侧未接入（只做 compose 校验），manifest 写本地 JSONL
- dedup 是 O(n²)，只在 492 帧实测；10⁵ 级分桶只是设计
- 无前端框架，只有 Streamlit 只读看板

---

## 七、下一步

- [x] 项目一交付并验收
- [ ] **等你说「开始第二个项目」** → 迁移 paymetric 到 `C:\Users\Y\Desktop\第二个项目\`
- [ ] 第二项目需要你的 DeepSeek key 才能做真实 LLM 对照组（否则 EX 对比数字不可辩护）
