# Benchmark

Every number in this file was produced by running the code in this repository.
Nothing is estimated, extrapolated, or copied from a paper. Where a figure could
not be measured, it is listed under
[What the numbers do not show](#8-what-the-numbers-do-not-show).

## 0. Environment and reproduction

| Item | Value |
|---|---|
| CPU | 13th Gen Intel Core i7-13650HX (14 cores / 20 threads) |
| RAM | 15.6 GiB |
| OS | Windows 11 (10.0.26300) |
| Python | 3.12.13 (uv-managed venv) |
| numpy | 2.5.5 |
| Date | 2026-12-12 |
| Storage | local SSD, warm filesystem cache except where noted |

```powershell
# throughput / recall / leakage / drift (each run is a fresh SQLite database)
python -m framelake.cli demo --n 500 --seed 7 --out var\bench\r1 `
    --database-url sqlite:///var/bench/r1.db --report-out var\bench\run1.json

# pHash threshold calibration (hash only vs. fused with the DCT descriptor)
python scripts/hash_calibration.py --seeds 8 --n 60

# Spark batch layer (needs JAVA_HOME; PySpark >= 4.0), three times, fresh DB each
python -m framelake.cli spark --n 200 --master "local[2]" --fresh

# test-suite
pytest -q
# the live Spark job is opt-in so the default run stays JVM-free:
$env:FRAMELAKE_RUN_SPARK = "1"; pytest tests/test_spark_jobs.py -q
```

`demo` is fully deterministic: across three runs every counter in the report
(assets, groups, splits, verdicts, reasons, manifest hashes) was **identical**;
only wall-clock numbers differ. Seeds: corpus `7`, near-duplicate control batch
`108`, injected-drift batch `209`.

---

## 1. Throughput — 3 runs

> Command: `python -m framelake.cli demo --n 500 --seed 7 --out var\bench\rN --database-url sqlite:///var/bench/rN.db --report-out var\bench\runN.json`, three times, wall clock from the shell; stage seconds come from the `stages[].seconds` field of each report.

Measured on the baseline batch of 500 synthetic 384×288 PNGs.

| Metric | Run 1 | Run 2 | Run 3 | Mean | Median |
|---|---|---|---|---|---|
| Assets ingested | 492 | 492 | 492 | 492 | 492 |
| Processing seconds (ingest+quality+dedup+split) | 13.24 | 8.90 | 8.45 | 10.20 | 8.90 |
| **Assets per second** | **37.17** | **55.25** | **58.24** | **50.22** | **55.25** |

Run 1 is the cold-cache run (first import of numpy/Pillow, cold page cache); runs 2
and 3 are steady state. Quote **≈55 assets/s warm, ≈50 assets/s as the 3-run mean**.

Full `demo` wall clock (three batches, three frozen versions, drift, export):
43.21 s / 36.64 s / 35.28 s.

### Stage timing (3-run mean, 500 assets)

| Stage | Seconds | Notes |
|---|---|---|
| synth (baseline batch) | 11.77 | generator, not platform work |
| ingest (hash + probe + insert) | 4.54 | SHA-256 + Pillow probe for 499 files |
| quality gate | 4.36 | 492 frames scored, Laplacian + histogram + geometry |
| dedup (pHash + union-find) | 1.26 | 492 pHashes, 120k pairwise distances |
| label audit | 0.007 | 492 labels, group-conflict scan |
| split (naive + grouped + leakage checks) | 0.039 | 447 gated items |
| freeze (manifest + lineage + row writes) | 0.29 | 447 items, 448 lineage edges |
| drift (3 features × 2 comparisons) | 0.020 | PSI + KS + JS per feature |
| export (copy + verify) | 0.017 | manifest only (no media copy) |

---

## 2. Idempotency and incrementality

> Commands: `python -m framelake.cli scan <dir> --database-url <db> --json` (twice against the same DB, then once against a fresh DB).

| Check | Command | Result |
|---|---|---|
| Re-scan the same directory with the same database | `framelake scan var\bench\r1\baseline --database-url sqlite:///var/bench/r1.db` | `scanned=0, inserted=0, duplicates=0` — the mtime watermark skipped all 499 files |
| Ingest the same directory into a **fresh** database | `framelake scan var\bench\r1\baseline --database-url sqlite:///var/bench/fresh.db` | `scanned=499, inserted=492, duplicates=7, frames=492`, 4.01 s |
| Ingest-time content duplicates | (same run) | 7 of 499 files are byte-identical to an earlier file: 7 fully-clipped overexposed frames collapse into their originals; `asset.sha256 UNIQUE` rejected them without a second row |

The 7 duplicates are a real property of the generator, not a bug: a fully clipped
overexposed frame is byte-identical to another fully clipped overexposed frame of
the same class palette.

---

## 3. Quality gate — injected defects vs. caught defects

> Command: the same `demo` run; figures are `extras.defect_detection`, `extras.quality_summary` and `stages[quality]` from `var\bench\runN.json`. The "rejected" column is the gate verdict for frames whose generator ground truth is that defect.

Baseline batch: 492 distinct frames, 68 defects injected across 6 kinds.
Gate verdict: **447 passed, 45 rejected (9.1 %)**.

| Injected defect | Frames | Rejected | Caught rate | Reason(s) that fired |
|---|---|---|---|---|
| `black` (all-black frame) | 13 | 13 | **100 %** | `all_black` 13, `blurry` 13, `exposure_bias` 13, `underexposed` 13 |
| `overexposed` (all channels clipped) | 5 | 5 | **100 %** | `all_white` 5, `overexposed` 5, `blurry` 5, `exposure_bias` 5 |
| `underexposed` (×0.12) | 8 | 8 | **100 %** | `exposure_bias` 8, `blurry` 8 |
| `low_resolution` (96×72) | 13 | 13 | **100 %** | `low_resolution` 13 |
| `blur` (separable box blur, radius 3) | 9 | 6 | **66.7 %** | `blurry` 6 |
| `wrong_label` | 13 | 0 | **0 %** | — (by design: the gate scores pixels, not annotations) |
| clean frames | 431 | 0 | 0 % false rejects | — |

Notes, stated plainly:

* 12 overexposed frames were injected but only 5 exist as frames — the other 7 were
  byte-identical duplicates collapsed at ingest (see §2).
* **Blur recall is 66.7 %**, not 100 %. The three misses are radius-3 box blurs over
  very high-frequency synthetic texture that still leave Laplacian variance above
  the 18.0 floor. Real camera motion blur is far stronger; this synthetic fixture is
  an intentionally hard case.
* A frame can trip several reasons at once (a black frame is also "blurry" and
  "underexposed"), which is why the reason counts sum to more than the rejects.

Reason counts over the whole three-batch run (814 frames scored, one frame may have
several reasons):

| Reason | Count |
|---|---|
| `exposure_bias` | 120 |
| `blurry` | 66 |
| `all_black` | 24 |
| `underexposed` | 24 |
| `low_resolution` | 17 |
| `all_white` | 5 |
| `overexposed` | 5 |
| `aspect_abnormal` | 0 |

Quality buckets of the 743 passing frames: **A 457 / B 195 / C 91**.
Score distribution: mean **0.7713**, min **0.2000**, max **0.9697**.

---

## 4. Near-duplicate detection — pHash threshold calibration

`python scripts/hash_calibration.py --seeds 8 --n 60` → 480 frames, 216 frames
inside 72 injected bursts, 216 duplicate pairs and 114,744 unrelated pairs.

| Threshold (bits of 64) | Duplicate pairs merged | Pair recall | Unrelated pairs falsely merged | False-merge rate |
|---|---|---|---|---|
| 4 | 184 / 216 | 85.2 % | 0 | 0.000 % |
| 6 | 203 / 216 | 94.0 % | 7 | 0.006 % |
| **8 (shipped default)** | **215 / 216** | **99.5 %** | **22** | **0.019 %** |
| 10 | 216 / 216 | 100.0 % | 54 | 0.047 % |
| 12 | 216 / 216 | 100.0 % | 140 | 0.122 % |
| 14 | 216 / 216 | 100.0 % | 298 | 0.260 % |
| 16 | 216 / 216 | 100.0 % | 575 | 0.501 % |

The shipped threshold (8) is the knee: 99.5 % duplicate-pair recall for a 0.019 %
false-merge rate. Every extra bit of recall beyond 8 costs an order of magnitude
more false merges.

### Group-level recall on the demo corpus (3 identical runs, pHash only; section 10 has the fused numbers)

| Metric | Value |
|---|---|
| Injected clusters | 37 |
| Clusters recovered intact (all members in one group) | 35 |
| **Cluster recall** | **0.9459** |
| Duplicate pairs (ground truth) | 111 |
| Pairs landing in the same group | 107 |
| **Pair recall** | **0.9640** |
| Multi-member groups not corresponding to an injected cluster | 17 |

The 17 extra multi-member groups are mostly all-black frames (identical pixels) and
a few unrelated low-texture frames that hash close — the documented cost of a
perceptual hash measured **without** the descriptor. Section 10 adds the second
signal and reports the fused numbers (cluster recall 1.0000, pair recall 1.0000);
this section stays as the hash-only baseline that justifies the fusion.

The 447 gated items resolve to **360 dedup groups** (294 train / 33 val / 33 test).
That asymmetry is expected: the 47 multi-member groups carry 87 extra frames, so
train holds more items per group than val/test do.

---

## 5. Split leakage — naive vs. grouped

> Command: the same `demo` run; figures are `stages[split].stats.{naive,grouped}` from `var\bench\runN.json`.

Same 447 gated items, same seed, same ratios (0.8 / 0.1 / 0.1). The naive splitter
assigns **frames** at random; the grouped splitter assigns **dedup groups**.

| Metric | Naive random split | Grouped split |
|---|---|---|
| Sizes (train / val / test) | 358 / 44 / 45 | 353 / 48 / 46 |
| Group ids appearing in more than one split | **21** | **0** |
| Cross-split near-duplicate pairs (≤8 bits) | **40** | **0** |
| Held-out samples (val + test) | 89 | 94 |
| Held-out samples with a train near-neighbour | **28 / 89** | **0 / 94** |
| **Leak rate** | **31.46 %** | **0.00 %** |
| `assert_no_leakage` | raises `LeakageError` | passes |

Identical in all three runs (the split is seed-deterministic). This is the single
number the project exists to change, and it is verified twice: by the demo and by
`tests/test_group_split.py::test_naive_split_leaks_and_grouped_does_not`.

---

## 6. Drift detection — no-drift control vs. injected drift

> Commands: the same `demo` run (`stages[drift].stats.{no_drift,injected_drift}`), and `python -m framelake.cli report --version 2|3` for the persisted per-feature rows. The injected batch is generated with `exposure_gain=1.35` and `label_weights=[0.55,0.10,0.10,0.02,0.10,0.08,0.05]`.

Comparison: frozen version `0.1.0` (baseline batch) against two later batches.
"no drift" is an independently drawn batch from the same generator configuration;
"injected drift" is the same generator with `exposure_gain=1.35` and a skewed class
mix (`pano` 55 %, `night` 2 %).

| Case | Feature | Verdict | Dominant statistic | Value | Threshold | n (base/current) |
|---|---|---|---|---|---|---|
| no drift | brightness | **ok** | KS | 0.0923 | 0.10 | 447 / 151 |
| no drift | label mix | **ok** | PSI | 0.0539 | 0.25 | 447 / 151 |
| no drift | resolution | **ok** | KS | 0.0066 | 0.10 | 447 / 151 |
| injected drift | brightness | **alert** | PSI | 3.3710 | 0.25 | 447 / 145 |
| injected drift | label mix | **alert** | PSI | 1.3468 | 0.25 | 447 / 145 |
| injected drift | resolution | ok | KS | 0.0000 | 0.10 | 447 / 145 |
| **Overall** | | **ok → alert** | | | | |

The controlled case is not a free win: in the no-drift run brightness PSI sits in
`warn` while KS and JS stay `ok`, and the roll-up rule (one statistic crossing is
`warn`, two or more escalate) is what keeps the overall verdict at `ok`. That is
exactly the false-positive suppression the monitor is designed for, and it is
visible in the payload (`features[].detail.levels`).

---

## 7. Test suite

> Command: `pytest -q` (and `pytest -q --basetemp <writable dir>` when the default temp directory is not writable). The counts below are from `pytest --junitxml`, which is the authoritative record: `tests=153 failures=0 errors=0 skipped=1`.

```
$ pytest -q
152 passed, 1 skipped, 1 warning in 37.30s
```

(153 collected: the skipped case is the live Spark job, opt-in via
`FRAMELAKE_RUN_SPARK=1`; with that flag set, all 6 cases in
`tests/test_spark_jobs.py` pass.)

| File | Cases | Focus |
|---|---|---|
| `tests/test_drift.py` | 14 | PSI / KS / JS values, verdict rules, insufficient-data guard |
| `tests/test_quality.py` | 12 | convolution, blur, exposure, dead frames, geometry, gate persistence |
| `tests/test_group_split.py` | 11 | leak-free grouping, reproducibility, deliberate leak detection |
| `tests/test_synth.py` | 11 | determinism, defect injection, cluster proximity |
| `tests/test_training.py` | 16 | dataset sampling, model shapes, macro-F1, subset accuracy, determinism, label-noise and legacy-copy helpers |
| `tests/test_api.py` | 10 | HTTP endpoints through `TestClient` |
| `tests/test_manifest.py` | 10 | manifest digest, tamper detection, freeze idempotency, export round-trip |
| `tests/test_phash.py` | 9 | DCT orthonormality, energy compaction, stability, distance matrix |
| `tests/test_feature_store.py` | 8 | feature math, bucket boundaries, nibble counts, schema contract (no JVM) |
| `tests/test_lineage.py` | 7 | BFS both directions, depth limits, cycles, duplicate edges |
| `tests/test_descriptor.py` | 7 | 64-dim descriptor, DC removal, cosine, fused vs. hash-only recall |
| `tests/test_dedup_cluster.py` | 6 | union-find semantics, thresholds, DB persistence |
| `tests/test_media.py` | 6 | EXIF, ffprobe degradation, real video probe + frame extraction |
| `tests/test_spark_jobs.py` | 6 | job schema/validation/table; live Spark job gated by `FRAMELAKE_RUN_SPARK=1` |
| `tests/test_dashboard.py` | 4 | dashboard queries plus all four pages in bare mode |
| `tests/test_spark_support.py` | 4 | frame-index export, dataset preparation |
| `tests/test_hashing.py` | 4 | streaming hash, hamming, ingest idempotency |
| `tests/test_scanner.py` | 4 | watermark, incremental ingest, in-scan duplicates |
| `tests/test_cli_demo.py` | 4 | end-to-end `demo`, `report`, `scan --dry-run` |

The single skip is the live Spark job (`FRAMELAKE_RUN_SPARK=1` turns it on; all 6
cases in that file pass when enabled — measured both from this workspace and, with
the ASCII-path interpreter, against the delivered sources). Everything else is
offline: in-memory SQLite, no Docker, no network, no model weights. Two video tests
skip automatically when `ffmpeg`/`ffprobe` are absent; the degradation path is
asserted unconditionally.

---

## 8. What the numbers do not show

* **No real camera corpus.** All figures come from the synthetic generator in
  `synth.py`. It is deliberately adversarial (blur, clipping, bursts) but it is not
  Insta360 material; a real corpus would have different blur/exposure statistics.
* **No model-quality claim.** There is no training code in this repository, so the
  common "validation mAP was inflated by X points" claim is not made here; the
  measurable substitute is the 31.46 % to 0 % leak rate in section 5.
* **Scale.** Dedup is `O(n^2)` in pairwise comparisons; it was measured at 492 frames
  (1.26 s). At 10^5 frames the pairwise matrix would need prefix blocking, which is
  designed but not implemented and therefore not benchmarked.
* **Video.** Ingest supports video (probe + keyframe extraction), and the test-suite
  exercises it on a generated 1-second clip, but no throughput number for video is
  reported: the demo corpus is images only.
* **PostgreSQL.** All measurements use SQLite. The compose stack is validated
  (`docker compose config`) but no query was benchmarked against PostgreSQL.
* **EMA smoothing and Bonferroni correction.** The design note lists them as
  false-positive controls; what is implemented and measured is the minimum-sample
  floor, the sample-size-aware KS critical value, PSI additive smoothing and the
  2-of-3 escalation rule. Multi-window EMA and multiple-comparison correction are
  not implemented, so no number is claimed for them.

Two items that used to be listed here are now implemented and measured, so they
moved into their own sections: the Spark/Parquet batch layer (section 9) and the
second dedup signal (section 10). The dashboard is a UI over the same queries and
carries no benchmark of its own.

---

## 9. Spark jobs: feature extraction and warehouse statistics

> Commands: `python -m framelake.cli spark --n 200 --master "local[2]" --fresh` three
> times against fresh SQLite databases, and `.\scripts\run_spark.ps1 -N 200` for the
> wrapper. Figures are the `extract_features` / `warehouse_stats` summary lines of
> each run.

Environment for this section only: **Java 21.0.7 (GraalVM)**, **PySpark 4.3.0**,
`local[2]`, same i7-13650HX laptop. PySpark 3.5 is not used anywhere because it does
not support Java 21; the project pins `pyspark>=4.0`.

### 9.1 Per-run table (3 runs, identical inputs)

| Metric | Run 1 | Run 2 | Run 3 | Mean |
|---|---|---|---|---|
| Frames processed | 176 | 176 | 176 | 176 |
| Splits produced | train 135 / val 23 / test 18 | same | same | same |
| `extract_features` seconds | 12.05 | 12.00 | 11.99 | **12.01** |
| `extract_features` throughput (rows/s) | 14.61 | 14.67 | 14.68 | **14.65** |
| `warehouse_stats` seconds | 3.10 | 3.09 | 3.12 | **3.10** |
| Statistic cells `(split, label, bucket)` | 21 | 21 | 21 | 21 |
| CLI wall clock (dataset build + both jobs) | 32.15 s | 32.06 s | 32.02 s | **32.08 s** |
| Decode errors | 0 | 0 | 0 | 0 |

The output is reproducible: same row counts, same split counts, same 21 statistic
cells in every run.

### 9.2 Where the wall clock goes

| Component | Seconds | Note |
|---|---|---|
| SparkSession start | 7.62 | measured separately with `start_spark()` + `stop()` |
| `extract_features` | 12.01 | JSONL read, worker-side decode of 176 images, Parquet write |
| `warehouse_stats` | 3.10 | one shuffle over 176 rows |
| SparkSession stop | 0.48 | |
| Dataset preparation (synth, ingest, quality, dedup, freeze) | remainder (~8 s) | Python pipeline, not Spark |

At 176 frames the fixed JVM startup is a third of the wall clock, so
**14.65 rows/s is a floor, not a throughput claim**: no extrapolation to 10^5 frames
is made anywhere in this repository.

### 9.3 Sample of the statistics table (run 3, verbatim)

```
split  label      dim_bucket  items  bri_mean  bri_std  blur_p50  blur_p95  share  err
test   action     256-511     3      106.1     0.9      174.8     184.3     0.167  0
test   pano       256-511     3      96.5      1.6      104.7     153.5     0.167  0
test   portrait   256-511     3      142.3     0.2      308.7     358.6     0.167  0
test   sport      256-511     3      125.2     0.9      234.6     273.1     0.167  0
test   macro      256-511     3      140.2     2.8      184.8     304.2     0.167  0
test   landscape  256-511     2      115.0     0.6      179.3     211.2     0.111  0
test   night      256-511     1      81.3      0.0      122.1     122.1     0.056  0
train  portrait   256-511     27     141.1     9.4      295.3     346.7     0.200  0
```

Output layout (observed): `features/split=train|val|test/`, each with 8 Parquet
files plus `_SUCCESS`; `warehouse_stats/part-00000-*.snappy.parquet` at 4,917 bytes.

---

## 10. Dedup fusion: pHash alone vs. pHash + 64-dim DCT descriptor

> Commands: `python scripts/hash_calibration.py --seeds 8 --n 60` (480 frames, 216
> frames inside 72 injected bursts) and the demo A/B (fused is what `run_dedup`
> writes; the hash-only control is clustered in memory over the same frames in the
> same run, reported under `stages[dedup]` and `extras.dedup_recall`).

### 10.1 Threshold sweep

Fusion rule: two frames join a group when `hamming(phash) <= 8` **or**
`cosine(descriptor) >= c`, then union-find closes the relation transitively.

| Configuration | Duplicate pairs merged | Pair recall | Unrelated pairs falsely merged | False-merge rate |
|---|---|---|---|---|
| pHash only, 8 bits | 215 / 216 | 99.5 % | 22 / 114,744 | 0.019 % |
| fused, c = 0.975 | 216 / 216 | 100.0 % | 2,119 | 1.847 % |
| fused, c = 0.980 | 216 / 216 | 100.0 % | 1,087 | 0.947 % |
| fused, c = 0.985 | 216 / 216 | 100.0 % | 440 | 0.383 % |
| fused, c = 0.990 | 216 / 216 | 100.0 % | 119 | 0.104 % |
| **fused, c = 0.995 (shipped)** | **216 / 216** | **100.0 %** | **35** | **0.031 %** |

Pair distributions behind those numbers:

| | min | p1 / p95 | max | median |
|---|---|---|---|---|
| Hamming, duplicate pairs | 0 | 8 (p95) | 10 | n/a |
| Hamming, unrelated pairs | 6 | 20 (p1) | n/a | 30 |
| Cosine, duplicate pairs | 0.9937 | n/a | n/a | 0.9992 |
| Cosine, unrelated pairs | n/a | 0.9795 (p99) | 0.9979 | 0.7307 |

The two distributions **overlap** in `[0.9937, 0.9979]`, which is why no threshold is
perfect: the descriptor is a tie-breaker for pairs the hash decided wrongly, not a
replacement for the hash. `c = 0.995` was chosen because it dominates `c = 0.99`
(same recall, 3.4x fewer false merges).

### 10.2 Group-level effect on the demo corpus (447 gated frames, identical runs)

| Metric | pHash only (control) | Fused (shipped) |
|---|---|---|
| Truth clusters | 37 | 37 |
| Clusters recovered intact | 35 | **37** |
| **Cluster recall** | 0.9459 | **1.0000** |
| Duplicate pairs | 111 | 111 |
| Pairs in the same group | 107 | **111** |
| **Pair recall** | 0.9640 | **1.0000** |
| Multi-member groups not corresponding to an injected cluster | 17 | **15** |

The fusion buys the missing 5.4 % of cluster recall **and** reduces spurious merges
(17 to 15): the pairs it adds were mostly bursts the hash had split, and because
those frames now sit with their real siblings they are no longer absorbed into
unrelated groups.

Split-level guarantees are unchanged: grouped split leak rate stays **0.00 %**
(section 5) and `assert_no_leakage` still passes, because fusion can only *reduce*
the chance of a cross-split near-duplicate.

---

## 11. What sections 9 and 10 do not show

* **Spark throughput at scale.** 176 frames on `local[2]`; the 14.65 rows/s figure is
  dominated by a 7.6 s JVM start. No cluster run, no 10^6-frame run, and no
  comparison against a single-process implementation.
* **A descriptor threshold that generalises.** The overlap window in 10.1 is measured
  on synthetic bursts with +-1.2 degree rotation and +-5 % brightness. A corpus with
  heavier rotation, different sensors or very low-texture scenes would move both
  distributions and require re-running `scripts/hash_calibration.py`.
* **Semantic near-duplicates.** The descriptor is structural: the same scene shot
  twice from different angles is not merged. That is a different feature and is not
  claimed.

---

## 12. Training experiment: dirty vs. clean training data

> Commands: `python training/experiment.py --seeds 0,1,2` (n = 2000) and
> `python training/experiment.py --seeds 0,1,2 --n 700` (data-scarce budget), plus
> `python training/experiment.py --check-determinism` for the replay check. CPU
> only, no GPU, no pretrained weights. Full analysis in
> `docs/training-experiment.md`.

### 12.1 Setup

| Item | Value |
|---|---|
| Model | `SmallCNN` 24→48→96, global average pooling, linear head — **162,509 parameters**, trained from scratch |
| Input | grayscale→3ch, 64x64, ImageNet normalisation, flip + crop augmentation |
| Optimiser / epochs | AdamW lr 1e-3 wd 1e-4, cosine schedule, 8 epochs, batch 32 |
| Seeds | 0, 1, 2 (mean +- population std reported) |
| Arms | `dirty` (all labelled frames, ungrouped split, 15 % label noise, degraded legacy copies), `clean` (gated + dedup + grouped split), `dirty_matched` (dirty composition subsampled to the clean size — the volume control) |
| Shared test set | clean-only, group-disjoint; identical files for every arm |

### 12.2 n = 2000 (9 training runs, 20 min 1 s wall clock)

| Arm | train | test accuracy | test macro-F1 | unpolluted test | polluted test | val | seconds/run |
|---|---|---|---|---|---|---|---|
| `dirty` | 1 940 | 0.9590 +- 0.0018 | 0.9583 +- 0.0018 | 0.9414 | 0.9895 | 0.9069 | 133.9 |
| `clean` | 1 188 | **0.9615 +- 0.0000** | **0.9609 +- 0.0000** | **0.9455** | 0.9895 | 0.9389 | 91.8 |
| `dirty_matched` | 1 188 | 0.9526 +- 0.0036 | 0.9519 +- 0.0038 | 0.9374 | 0.9789 | 0.8465 | 97.0 |

clean - dirty: **+0.25 pts** accuracy, +0.26 pts macro-F1, +0.41 pts unpolluted.
clean - dirty_matched: **+0.89 pts** accuracy, +0.90 pts macro-F1, +0.81 pts unpolluted.
Test items with a polluted scene in dirty train: 95 / 260 (36.5 %).

### 12.3 n = 700 (data-scarce; 9 training runs, 7 min 9 s wall clock)

| Arm | train | test accuracy | test macro-F1 | unpolluted test | polluted test | val | seconds/run |
|---|---|---|---|---|---|---|---|
| `dirty` | 678 | 0.9139 +- 0.0106 | 0.9140 +- 0.0129 | 0.8805 | 0.9630 | 0.8877 | 47.8 |
| `clean` | 403 | **0.9625 +- 0.0053** | **0.9622 +- 0.0047** | **0.9434** | **0.9907** | 0.9341 | 38.0 |
| `dirty_matched` | 403 | 0.8090 +- 0.0420 | 0.8109 +- 0.0489 | 0.7358 | 0.9167 | 0.7681 | 28.5 |

clean - dirty: **+4.86 pts** accuracy, +4.82 pts macro-F1, +6.29 pts unpolluted,
+2.77 pts polluted.
clean - dirty_matched (equal budget): **+15.35 pts** accuracy, +15.13 pts macro-F1,
**+20.76 pts** unpolluted, +7.40 pts polluted.
Test items with a polluted scene in dirty train: 36 / 89 (40.4 %).

### 12.4 Validation and leakage

Measured on the n = 700 run (`val - test` and `val - unpolluted test`):

| Arm | val | test | val - test | unpolluted test | val - unpolluted |
|---|---|---|---|---|---|
| `dirty` | 0.8877 | 0.9139 | **-2.62 pts** | 0.8805 | **+0.72 pts** |
| `dirty_matched` | 0.7681 | 0.8090 | -4.09 pts | 0.7358 | **+3.23 pts** |
| `clean` | 0.9341 | 0.9625 | -2.84 pts | 0.9434 | **-0.93 pts** |

The dirty validation split carries both the junk and the leaked near-duplicates; the
junk dominates, so `val - test` is negative. Against the *unpolluted* test subset the
sign flips for both dirty arms (leakage direction) and stays negative for clean.

### 12.5 Determinism and cost

* Re-running the n = 2000 configuration reproduced every arm's metrics exactly
  (dirty 0.9577 / 0.9577 / 0.9615, clean 0.9615 x3 in both runs; only wall-clock
  seconds differ).
* Slowest single run: 133.9 s (dirty arm, 1 940 samples, 8 epochs, CPU). Well under
  the 20-minute-per-group budget.
* Model weights are never written to disk by the harness, and `*.pth` / `*.pt` /
  `checkpoints/` are in `.gitignore`.
