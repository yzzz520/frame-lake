# Spark jobs

Two PySpark jobs turn a frozen dataset version into a feature table and then into
warehouse-style statistics. They exist because the platform's own SQLite catalog is
the right place for *governance* metadata and the wrong place for a 10⁶-row scan:
feature extraction is image decoding, and image decoding belongs on the cluster.

```
version manifest ─┐
                  ├─▶ jobs/extract_features.py ─▶ data/parquet/features/  (partitioned by split)
frame index ──────┘                                    │
                                                       ▼
                            jobs/warehouse_stats.py ─▶ data/parquet/warehouse_stats/
                                                       + printed table
```

## 1. Where the input comes from

The manifest is deliberately *not* the job input. A manifest row carries
`frame_id / split / group_id / label / bucket` — the governance contract, not the
filesystem layout. So `python -m framelake.cli spark` first materialises a **frame
index**:

```json
{"frame_id": 12, "asset_id": 5, "split": "train", "group_id": "g00003",
 "label": "pano", "quality_bucket": "A", "phash": "8fe2...",
 "path": "D:/var/demo/baseline/img_00012.png", "width": 384, "height": 288}
```

Built by `framelake.spark_support.write_frame_index` (a single join over
`version_item` + `frame` + `asset_meta`). Keeping it a separate file means the jobs
can be run by `spark-submit` on a cluster where the catalog database is not
reachable, and it keeps the version manifest free of machine-local paths.

## 2. `jobs/extract_features.py`

| Step | What happens |
|---|---|
| read | `spark.read.schema(input_schema).json(frame_index)` — explicit schema, no inference pass over the file |
| distribute | `repartition(--partitions)`, then `rdd.map(framelake.feature_store.process_index_row)` |
| compute (worker side) | decode with Pillow → mean luminance, 3×3 Laplacian variance, sharpness/exposure scores, aspect ratio, short-side dimension bucket, 16 nibble counts of the pHash |
| write | `partitionBy("split")` → `data/parquet/features/split=train/...` (snappy, `_SUCCESS` marker) |
| report | per-split row counts read back from the written dataset, total rows, elapsed seconds, rows/second |

Two decisions worth naming:

* **the map function lives in the installed package, not in the job.** Spark
  serialises a closure by reference; a function defined in a script loaded by path
  fails on the workers with `ModuleNotFoundError`. This was a real failure during
  development (the first run died with `Python worker exited unexpectedly`), and the
  fix was to move `process_index_row` into `framelake/feature_store.py`.
* **the RDD API, not `mapInPandas`.** `mapInPandas` needs pyarrow; the project keeps
  its dependency set small, and Parquet writing is native to Spark.

A decode failure is recorded in the `error` column instead of failing the task: a
batch job over 10⁶ frames must not die on one corrupt file.

## 3. `jobs/warehouse_stats.py`

```sql
GROUP BY split, label, dimension_bucket
  count(*)                                        AS items
  avg(brightness), stddev_pop(brightness)         AS brightness_mean/std
  percentile_approx(blur_score, 0.50)             AS blur_p50
  percentile_approx(blur_score, 0.95)             AS blur_p95
  avg(sharpness_score), avg(exposure_score)
  sum(error IS NOT NULL)                          AS decode_errors
  items / split_total                             AS label_share_in_split
```

`percentile_approx` is deliberate: exact percentiles over a wide table force a full
shuffle, and the p50/p95 of a blur measure does not need exactness. The result is
written to Parquet and printed as a fixed-width table.

`label_share_in_split` is the one aggregate that answers "did the class mix move?",
which is the same question `GET /drift/{version_id}` answers for a frozen version —
here it is per `(split, label, bucket)` cell instead of a PSI number.

## 4. Running it

```powershell
# one command: prepare a version if needed, then run both jobs in one session
python -m framelake.cli spark --n 200 --master "local[2]"

# or via the wrapper, which sets JAVA_HOME and PYSPARK_PYTHON for you
.\scripts\run_spark.ps1 -N 200

# or the jobs individually (spark-submit compatible)
python -m framelake.cli frame-index --version 1 --out var/spark/frames.jsonl
python jobs/extract_features.py --frames var/spark/frames.jsonl --output data/parquet/features
python jobs/warehouse_stats.py   --features data/parquet/features --output data/parquet/warehouse_stats
```

Environment requirements:

| Variable | Why |
|---|---|
| `JAVA_HOME` | Spark needs a JDK. **Java 21 works with PySpark ≥ 4.0**; PySpark 3.5 does not support Java 21, which is why this project pins `pyspark>=4.0`. |
| `PYSPARK_PYTHON` | workers must import `framelake`; `start_spark()` pins it to `sys.executable` when unset. |
| `FRAMELAKE_DATABASE_URL` | only the CLI path needs it (frame-index export); the jobs themselves read JSONL/Parquet. |

Optional extra: `pip install -e ".[spark]"`.

**The install path must be ASCII on Windows.** PySpark's Java gateway builds its
classpath from the pyspark package location; if the virtualenv sits under a path
with non-ASCII characters, the gateway exits before reporting a port and the driver
raises `PySparkRuntimeError: [JAVA_GATEWAY_EXITED]`, with
`java.lang.ClassNotFoundException: org.apache.spark.deploy.SparkSubmit` in the JVM
log. Measured on this machine: the same test file passes from
`C:\Users\Y\Documents\...` (6 passed) and fails from
`C:\Users\Y\Desktop\第一个项目`. Workaround: keep the checkout (or at least the venv
that holds pyspark) at an ASCII path and point `PYTHONPATH` at the repo's `src`.

## 5. Local mode vs. cluster mode

| | `local[2]` (measured here) | `yarn` / `k8s` / standalone |
|---|---|---|
| Where workers run | threads inside the driver JVM | separate executors |
| Frame decode | 2 concurrent tasks, local disk | N executors, object-store or shared FS |
| `path` in the frame index | local absolute path | must be a URI the executors can resolve (S3/HDFS) |
| Output | `data/parquet/...` on the driver | object store / HDFS prefix |
| Shuffle partitions | 4 (set small on purpose) | default 200, or `spark.sql.shuffle.partitions` sized to the data |
| Startup cost | ~7.6 s of JVM warm-up, amortised only over large batches | ~seconds per executor, same constant |

The **only** code change for cluster mode is that `path` must be a resolvable URI
and `--output` an object-store prefix. Nothing in the jobs assumes a local
filesystem except the frame index itself, which is passed by path.

## 6. Measured (this machine)

| Item | Value |
|---|---|
| Java | 21.0.7 (GraalVM), PySpark 4.3.0, `local[2]` |
| Frames | 176 (train 135 / val 23 / test 18), 384×288 PNG |
| extract_features | 12.05 / 12.00 / 11.99 s over 3 runs → **14.61 / 14.67 / 14.68 rows/s** |
| warehouse_stats | 3.10 / 3.09 / 3.12 s → 21 `(split, label, bucket)` cells |
| CLI wall clock (dataset + both jobs) | 32.15 / 32.06 / 32.02 s |
| Fixed background | SparkSession start 7.62 s, stop 0.48 s |
| Decode errors | 0 |

These are small-batch numbers: at 176 frames the fixed Spark startup is a third of
the wall clock. No extrapolation to larger batches is claimed here — see
`docs/benchmark.md` §9 and §11 (what the numbers do not show).

## 7. Testing

* `tests/test_feature_store.py` — pure feature math (bucket boundaries, nibble
  counts, decode-failure handling, column order), no JVM.
* `tests/test_spark_jobs.py` — schema contract, input validation, table rendering;
  the live end-to-end job is gated behind `FRAMELAKE_RUN_SPARK=1` so the default
  suite stays fast and JVM-free. Set it to run the real job:

```powershell
$env:FRAMELAKE_RUN_SPARK = "1"
$env:JAVA_HOME = "D:\soft\Orcalejdk\jdk-21.0.7"
pytest tests/test_spark_jobs.py -q
```

## 8. Not implemented / known constraints

* **Non-ASCII install path breaks the JVM launch** (see §4). This is a PySpark
  launcher constraint, not something the job code can work around; the jobs are
  path-agnostic once the interpreter can start Spark.
* No partitioning by date/ingest batch (only `split`), no compaction job, no
  Iceberg/Delta table format; the output is plain Parquet on a filesystem.
* No Spark-side dedup or quality gate: those run in the Python pipeline against the
  catalog, before freezing. Spark reads a *frozen* version and never writes back to
  the catalog.
* No scheduler. The jobs are one-shot; a real deployment would trigger them per
  frozen version (Airflow/cron) and record a `run` row.
