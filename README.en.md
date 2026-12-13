# frame-lake

**Camera multimodal training-data governance platform.**
From raw camera material to a frozen, reproducible, leak-free dataset version — with
quality gates, near-duplicate grouping, bidirectional lineage and drift alerts.

```
ingest → quality gate → dedup → grouped split → freeze → export → drift
```

If you only read one section, read [Why the split is grouped](#why-the-split-is-grouped).
It is the reason this project exists.

---

## 中文速览

面向相机素材（全景视频 / 运动相机片段 / 抽帧图像）的训练数据治理平台，把「接入 → 质量门禁 →
近重复聚类 → 分组切分 → 版本冻结 → 导出 → 漂移监控」做成一条可复现的流水线。

核心不变式是**以簇为单位切分**：三连拍、同一素材的 4K 与 1080p 两个版本，随机切分会让它们同时落进
训练集和验证集，验证集测的就变成了「背题」。本仓用 64-bit pHash + 64 维 DCT 描述子融合聚类后整簇分配，
泄漏率 **31.46% → 0.00%**；naive 随机切分留作对照组，测试里专门断言它「确实会漏」。

规模：Python 约 6.2k 行 + 153 个离线测试（无需网络 / Docker / GPU）；PySpark 批量特征抽取与仓储统计、
FastAPI 服务、Streamlit 只读看板，外加一个「脏数据 vs 干净数据」等预算训练对照实验（3 seed）。

---

## Table of contents

- [What it does](#what-it-does)
- [Quickstart](#quickstart)
- [Architecture](#architecture)
- [Why the split is grouped](#why-the-split-is-grouped)
- [Data model](#data-model)
- [Measured results](#measured-results)
- [API](#api)
- [CLI](#cli)
- [Configuration](#configuration)
- [Docker Compose](#docker-compose)
- [Testing](#testing)
- [Repository layout](#repository-layout)

---

## What it does

| Stage | Module | Guarantee it provides |
|---|---|---|
| Ingest | `ingest/` | Content-addressed by SHA-256: the same bytes can never become two assets. Incremental via an mtime watermark. |
| Probe | `ingest/media.py` | Pillow for images, `ffprobe` for video; a missing `ffprobe` degrades to `probe_status='unavailable'` instead of failing ingest. |
| Quality | `quality/scorers.py` | Blur (Laplacian variance), exposure (histogram clipping + mean deviation), dead frames, resolution/aspect — each with a numeric score **and** machine-readable reasons. |
| Dedup | `dedup/phash.py`, `dedup/descriptor.py`, `dedup/cluster.py` | Hand-written 64-bit perceptual hash **plus** a 64-dim low-frequency DCT descriptor, fused by OR into one union-find (`hamming <= 8 or cosine >= 0.995`). |
| Split | `split/group_split.py` | Whole near-duplicate groups land in exactly one split; `assert_no_leakage` proves it. |
| Freeze | `version/manifest.py`, `version/freeze.py` | JSONL shards per split, per-shard SHA-256, one top-level `manifest_hash`; the version is append-only afterwards. |
| Lineage | `lineage/graph.py` | Typed edge graph with capped bidirectional BFS. |
| Drift | `drift/stats.py`, `drift/monitor.py` | PSI, two-sample KS and JS computed on numpy, turned into `ok/warn/alert` with a minimum-sample guard. |
| Export | `export/exporter.py` | Manifest + optional media copy, verified against the frozen digest. |
| Batch ETL | `jobs/`, `feature_store.py` | PySpark jobs: per-frame feature extraction to partitioned Parquet, then warehouse statistics by `(split, label, dimension_bucket)`. |
| Training | `training/` | Dirty-vs-clean classification experiment: `SmallCNN` from scratch, three seeds, one shared clean test set, accuracy + macro-F1. |
| Service | `api/` | FastAPI endpoints for every stage, thin over the same pipeline functions the CLI uses. |
| Dashboard | `app/dashboard.py` | Read-only Streamlit views: versions, version diff, quality report, drift alerts. |

## Quickstart

Requirements: Python 3.10+ (3.12 recommended), no GPU, no Docker, no database server.
Only the dependencies in `pyproject.toml` (numpy, pillow, pydantic, fastapi,
sqlalchemy, httpx, pyyaml, psycopg, python-multipart, uvicorn).

```powershell
# 1. environment
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1

# 2. install (editable)
uv pip install -e ".[dev]"

# 3. the whole pipeline on 500 synthetic assets (no external data needed)
python -m framelake.cli demo --n 500

# 4. look inside the frozen version
python -m framelake.cli report --version 1

# 5. the HTTP service
python -m framelake.cli serve --port 8000
# -> http://127.0.0.1:8000/docs

# 6. optional extras
uv pip install -e ".[spark]"          # PySpark batch layer (needs Java 17/21)
python -m framelake.cli spark --n 200 --master "local[2]"     # features + stats -> data/parquet/
uv pip install -e ".[viz]"            # Streamlit dashboard
streamlit run app/dashboard.py        # -> http://127.0.0.1:8501
uv pip install -e ".[train]"          # CPU torch, no pretrained weights
python training/experiment.py         # dirty-vs-clean training experiment (~20 min CPU)
```

The default database is `sqlite:///./framelake.db`; the demo writes its dataset to
`var/demo/`. Both are in `.gitignore`.

Without `uv`, the equivalent is:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m framelake.cli demo --n 500
```

If `uv` fails with a permission error on its build cache, point it somewhere
writable first:

```powershell
$env:UV_CACHE_DIR = "$PWD\.uvcache"
uv pip install -e ".[dev]"
```

Useful extras: `--report-out var\run.json` writes the demo's full JSON report,
`--json` prints it, and `python scripts/hash_calibration.py` reproduces the pHash
threshold table in `docs/benchmark.md`.

## Architecture

```
                 ┌──────────────────────── FastAPI (api/) ────────────────────────┐
                 │ /assets /datasets /versions /manifest /lineage /drift /quality │
                 └───────────────┬──────────────────────────────┬────────────────┘
                                 │                              │
  synth.py ──▶ ingest/ ──▶ quality/ ──▶ dedup/ ──▶ split/ ──▶ version/ ──▶ export/
  (deterministic  sha256     scorers    phash    group_split  manifest     exporter
   defect-laden   scanner    gate       cluster  assert_      freeze
   synthetic                 labels              no_leakage   (frozen_at)
   material)
                                 │                              │
                                 ▼                              ▼
                        SQLAlchemy models (db/)         lineage/graph.py
                        asset · asset_meta · frame      src → transform → dst
                        quality_report · label
                        dataset · dataset_version
                        version_item · split_spec
                        lineage_edge · run · drift_report
                                 │
                                 ▼
                          drift/stats.py + drift/monitor.py
                          PSI · KS · JS → ok / warn / alert
```

Stage boundaries are real: each one loads from the catalog, writes its own rows and
can be re-run alone. `pipeline.py` is the only place that knows the order.

## Why the split is grouped

Camera material is full of near-duplicates: a three-shot burst, the same panorama
exported twice, a 4K and a 1080p render of one clip. A random item-level split puts
those on both sides of the train/val boundary, so validation measures memorisation —
offline mAP goes up, production quality does not.

This project therefore splits **groups** (dedup clusters), never raw frames:

1. `dedup/phash.py` hashes every frame to 64 bits;
2. `dedup/cluster.py` unions frames closer than the Hamming threshold;
3. `split/group_split.py` allocates whole groups, stratified on `(label, quality bucket)`,
   with a per-stratum seed derived from `sha256(seed + stratum)` so adding a class does
   not reshuffle the others;
4. `assert_no_leakage` re-checks the result and **raises** on either a shared group id or
   any cross-split pair within the Hamming threshold.

`naive_random_split` is kept in the codebase on purpose: it is the control group for the
leakage benchmark, and the test-suite asserts that it *does* leak on clustered data
(`tests/test_group_split.py::test_naive_split_leaks_on_clusters`).

## Data model

Full ER diagram and column notes: [`docs/data-model.md`](docs/data-model.md).
The schema is dialect-portable on purpose — no `JSONB`, no `ARRAY`, no `UUID`. Vectors are
JSON float arrays and the 64-bit pHash is stored as 16 hex characters, so the same
metadata runs on SQLite (tests, demo) and PostgreSQL (compose) without a migration fork.

## Measured results

Every number below was produced by running the code in this repository on the machine
described in [`docs/benchmark.md`](docs/benchmark.md); the raw command is quoted next to
each figure. Nothing here is estimated.

<!-- BENCH_START -->
`python -m framelake.cli demo --n 500 --seed 7` on an i7-13650HX / 32 GB-class laptop,
Python 3.12.13, SQLite. Three runs per figure; full tables and commands in
[`docs/benchmark.md`](docs/benchmark.md).

| Question | Measured |
|---|---|
| Throughput (hash + probe + gate + dedup + split) | **50.2 assets/s mean, 55.3 median** (37.2 / 55.3 / 58.2 over 3 runs; run 1 is cold-cache) |
| 500 assets → frozen version, end to end | **35–43 s** wall clock including the synthetic generator |
| Near-duplicate pair recall at the shipped threshold (8 bits) | **99.5 %** with a **0.019 %** false-merge rate (`scripts/hash_calibration.py`) |
| Near-duplicate recall with the descriptor fused in | **100 %** pair recall at a **0.031 %** false-merge rate; **cluster recall 94.6 % → 100 %**, spurious groups 17 → 15 |
| Leakage: naive random split | **31.46 %** of held-out samples have a train near-duplicate (21 shared groups, 40 cross-split pairs) |
| Leakage: grouped split | **0.00 %** — `assert_no_leakage` passes |
| Quality gate | **447 pass / 45 reject** on the baseline batch; 100 % of black, overexposed, underexposed and low-resolution injections rejected, 66.7 % of box-blur injections rejected |
| Drift: same distribution | **ok** (brightness KS 0.0923, label PSI 0.0539, resolution KS 0.0066) |
| Drift: injected exposure + class-mix shift | **alert** (brightness PSI 3.371, label PSI 1.347, resolution KS 0.000) |
| Spark `extract_features` (PySpark 4.3, Java 21, `local[2]`) | **12.01 s** for 176 frames → **14.65 rows/s**, 21 statistic cells, 0 decode errors |
| Training, equal budget (403 clean vs 403 dirty samples, 3 seeds) | **96.25 % vs 80.90 %** test accuracy · **96.22 % vs 81.09 %** macro-F1 → clean **+15.35 pts** accuracy, **+20.76 pts** on unseen scenes |
| Training, full corpus (1 188 clean vs 1 940 dirty samples, 3 seeds) | **96.15 % vs 95.90 %** accuracy · clean **+0.89 pts** at equal budget, junk data nearly compensated by 63 % more samples |
| Re-scan of an unchanged directory | **0 files re-read** (mtime watermark); fresh-DB re-ingest of 499 files → 492 inserted, 7 content duplicates |
| Test suite | **152 passed, 1 skipped** (153 collected; the skip is the opt-in live Spark job) in ~37 s, offline |
<!-- BENCH_END -->

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/assets/ingest` | Ingest explicit paths or a directory |
| `GET` | `/assets` | Paginated asset list with probe metadata |
| `GET` | `/assets/{id}/meta` | Full probe record for one asset |
| `POST` | `/datasets` | Create (or fetch) a dataset |
| `GET` | `/datasets` | List datasets with version counts |
| `POST` | `/datasets/{id}/versions` | Split + freeze a new immutable version |
| `GET` | `/versions/{id}/manifest` | Manifest shards, digests, verification, sample rows |
| `GET` | `/lineage/{node_type}/{node_id}` | Bidirectional BFS lineage |
| `GET` | `/drift/{version_id}` | Drift verdict against the previous frozen version |
| `GET` | `/drift/{version_id}/reports` | Persisted per-feature drift rows |
| `GET` | `/quality/summary` | Gate/bucket/reason counts and score stats |
| `GET` | `/health` | Liveness |

Interactive docs at `/docs` (OpenAPI is generated from the pydantic response models).

## CLI

```
python -m framelake.cli demo   --n 500 [--seed 7] [--out DIR] [--json]
python -m framelake.cli report --version 1 [--json]
python -m framelake.cli scan   PATH [--dry-run]
python -m framelake.cli freeze --dataset NAME [--semver X.Y.Z] [--strategy group|naive]
python -m framelake.cli export --version 1 --out DIR [--copy-media]
python -m framelake.cli serve  [--host 127.0.0.1] [--port 8000]
python -m framelake.cli spark  --n 200 [--master "local[2]"] [--fresh] [--output-root data/parquet]
python -m framelake.cli frame-index --version 1 --out var/spark/frames.jsonl
python -m framelake.cli train  --scenario all --seeds 0,1,2   (needs the [train] extra)
```

The two Spark commands need a JDK (`JAVA_HOME`) and `pyspark>=4.0`; see
[`docs/spark.md`](docs/spark.md) for local vs. cluster mode and the measured
numbers. `.\scripts\run_spark.ps1 -N 200` wraps both environment variables for you.

## Configuration

All settings are `FRAMELAKE_*` environment variables (or a `.env` file); see
`.env.example`. Notable ones:

| Variable | Default | Meaning |
|---|---|---|
| `FRAMELAKE_DATABASE_URL` | `sqlite:///./framelake.db` | Any SQLAlchemy URL; `postgresql://` is auto-upgraded to `psycopg` |
| `FRAMELAKE_WORKSPACE_DIR` | `./var` | Manifests, exports, demo output |
| `FRAMELAKE_PHASH_HAMMING_THRESHOLD` | `6` | Near-duplicate threshold (bits of 64) |
| `FRAMELAKE_SPLIT_SEED` | `20240517` | Split reproducibility |
| `FRAMELAKE_QUALITY_PASS_SCORE` | `0.55` | Gate threshold |
| `FRAMELAKE_DRIFT_MIN_SAMPLES` | `30` | Below this the verdict is `insufficient_data` |
| `FRAMELAKE_FFPROBE_PATH` | `ffprobe` | Video probing; missing binary degrades gracefully |

## Docker Compose

```powershell
docker compose config                  # validate
docker compose up -d                   # postgres + minio
docker compose --profile full up -d    # + spark + adminer
```

Compose is for the *infrastructure* only. The application, its tests and the demo all run
against SQLite and need no container.

## Testing

```powershell
pytest -q
```

The suite is fully offline: SQLite in memory, no Docker, no network, no external model
weights. The synthetic generator (`synth.py`) is the only fixture source, so tests exercise
the same code path as the demo.

## Repository layout

```
src/framelake/
  config.py            pydantic-settings, all tunables
  db/                  engine/session + portable ORM models
  ingest/              hashing, media probing, incremental scanner
  quality/             scorers, gate, label audit
  dedup/               pHash, 64-dim DCT descriptor, union-find clustering
  split/               grouped split + leakage assertions
  version/             manifest shards, freeze
  lineage/             typed graph, BFS
  drift/               PSI/KS/JS, monitor verdicts
  export/              materialise a version
  api/                 FastAPI app + routes
  feature_store.py     feature definitions shared with the Spark jobs
  spark_support.py     frame-index export + SparkSession bootstrap
  pipeline.py          stage orchestration shared by CLI and API
  synth.py             deterministic synthetic material generator
  cli.py               argparse entry point
jobs/
  extract_features.py  PySpark: per-frame features -> Parquet partitioned by split
  warehouse_stats.py   PySpark: group-by statistics -> Parquet + printed table
app/
  dashboard.py         read-only Streamlit dashboard (4 pages)
training/
  dataset.py           sample list + torch Dataset (augmentation, label map)
  model.py             SmallCNN (162k params, trained from scratch)
  train.py             deterministic training loop, accuracy / macro-F1
  experiment.py        dirty vs clean vs volume control, 3 seeds, one command
docs/                  architecture, data model, decisions, benchmark, spark, training
tests/                 offline test-suite (153 cases)
scripts/demo.ps1       one-command demo for PowerShell
scripts/run_spark.ps1  JAVA_HOME + PYSPARK_PYTHON wrapper for the Spark jobs
scripts/hash_calibration.py   dedup threshold sweep (recall vs false merges)
```

## License

MIT — see [LICENSE](LICENSE).
