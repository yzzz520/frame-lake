# Design decisions

Each entry follows the same shape: **problem → options → decision → why**, plus
what it costs. The costly parts are stated as plainly as the wins.

---

## D1. Content addressing by SHA-256 instead of "insert and hope"

**Problem.** The same camera material arrives repeatedly — a second copy of a
folder, a re-export from the editing tool, a retry after a network failure. If
ingest is insert-only, the catalog grows duplicates while every downstream metric
silently counts them.

**Options.**
1. Deduplicate by path + mtime: cheap, but breaks the moment the same content
   arrives under a different name.
2. Deduplicate in application code with a `SELECT` before every insert: racy
   under concurrency, and one missed call site is enough to corrupt the counts.
3. Make the digest the key: `asset.sha256 UNIQUE`.

**Decision.** (3). `hash_file` streams the bytes in 1 MiB chunks, and the unique
constraint — not application logic — decides identity. `ingest_file` returns
`status="duplicate"` when the digest already exists.

**Why.** Identity has to be a property of the bytes, not of the journey they took.
A database constraint is the only place that cannot be bypassed by a future code
path.

**Cost.** Hashing reads every byte, so a re-scan of unchanged media is CPU work —
which is why there is a watermark (D2). And `uri` becomes *descriptive* metadata
only: two paths can legitimately point at one asset, so code must never treat
`uri` as identity.

---

## D2. An mtime watermark for incremental ingest

**Problem.** A nightly job over a 2 TB asset tree must not re-hash 2 TB.

**Options.**
1. Re-hash everything and rely on the unique constraint: correct but useless at
   scale.
2. Keep a `scanned_at` timestamp in a config file: correct, but a config file is
   a state store that clients forget to update.
3. Derive the watermark from the catalog: `SELECT max(asset.mtime_ns)`.

**Decision.** (3), exposed as `scan_directory(since_mtime_ns=...)` and
`ingest_directory()`. Files with `mtime <= watermark` are counted
(`skipped_by_watermark`) and never opened. The watermark is advanced only by
files that were actually hashed and inserted.

**Why.** The watermark then lives in the same transaction as the data it
describes: restore the database and the watermark is restored with it. No
separate state to drift out of sync.

**Cost.** `mtime` is manipulable. A file restored from backup with an old
timestamp is skipped until it is touched. That failure mode is visible
(`skipped_by_watermark`) and is why an explicit `--since`-style override exists on
`scan_directory`.

---

## D3. Two-signal near-duplicate detection: pHash now, embeddings later

**Problem.** Training/validation leakage comes from near-duplicates: a burst of
three shots, a 4K and a 1080p render of one clip, the same panorama exported
twice. Byte hashing does not see them.

**Options.**
1. Byte hash only: misses every re-encode.
2. Embedding + ANN from day one (`pgvector`/HNSW): the most accurate, but pulls in
   a model, a vector extension and a GPU-shaped dependency — and would make the
   test-suite non-offline.
3. 64-bit perceptual hash with a Hamming threshold, plus an embedding column that
   is already in the schema for the next iteration.

**Decision.** (3). `dedup/phash.py` implements the hash from published definition
(grayscale → 32×32 → DCT-II → top-left 8×8 → median threshold → 64 bits), and
`dedup/cluster.py` unions frames closer than `phash_hamming_threshold`.

**Why.** pHash is model-free, deterministic, ~100 µs per frame, and catches the
transformations that actually occur in camera material (re-encode, mild exposure
shift, small rotation). It runs in the test-suite without a model download, so the
leakage guarantee is verified on every commit rather than in a notebook.

**Cost — measured, not estimated.** `scripts/hash_calibration.py --seeds 8 --n 60`
builds 480 frames (216 of them inside 72 injected bursts) and sweeps the
threshold:

| threshold | duplicate pairs merged | pair recall | unrelated pairs falsely merged |
|---|---|---|---|
| 4 | 184 / 216 | 85.2 % | 0 (0.000 %) |
| 6 | 203 / 216 | 94.0 % | 7 (0.006 %) |
| **8 (default)** | **215 / 216** | **99.5 %** | **22 (0.019 %)** |
| 10 | 216 / 216 | 100.0 % | 54 (0.047 %) |
| 12 | 216 / 216 | 100.0 % | 140 (0.122 %) |
| 14 | 216 / 216 | 100.0 % | 298 (0.260 %) |

8 bits is the knee: it captures 99.5 % of true duplicate pairs while falsely
merging 0.019 % of unrelated pairs. Pushing to 14 bits buys the last 0.5 % of
recall for a 13× higher false-merge rate, which costs more than it wins because a
false merge drags two different scenes into one split group.

The residual limitation is rotation and the median-threshold floor: pHash is not
rotation-invariant, and because each bit is a *decision* at the median, a handful
of coefficients can flip and hide a pair that is visually identical. That gap is
closed by a second signal — the 64-dim low-frequency DCT descriptor — fused into
the same union-find; see D9 and `docs/benchmark.md` §10 for the measured effect.

---

## D4. The split unit is the group, not the frame

**Problem.** A random split of frames is the single most common way to fake a good
validation number: duplicates straddle the boundary and the model is evaluated on
things it memorised.

**Options.**
1. Split frames at random (what most quick scripts do).
2. Split by asset id: better, but two exports of the same photo are different
   assets.
3. Split by dedup group: a cluster is either entirely in train or entirely out.

**Decision.** (3), implemented in `split/group_split.py`. Groups are allocated
*whole*, stratified on `(label, quality_bucket)`, with a per-stratum seed derived
from `sha256(seed + stratum)` so a new class does not reshuffle the existing ones.
`assert_no_leakage` then re-checks both the group invariant and the pairwise
Hamming invariant, and `pipeline.materialize_version` calls it before freezing.

**Why.** The measurable claim is the point of the project: on the same 450-sample
demo corpus the naive splitter leaves **28.9 %** of held-out samples with a
near-duplicate inside train, and the grouped splitter leaves **0 %**
(`docs/benchmark.md`). The naive splitter is kept in the codebase as the control
so the test-suite asserts the difference rather than asserting a tautology.

**Cost.** Grouped splitting cannot hit the requested ratios exactly — a group is
atomic, so val/test can be 1–5 % off target, and a very large cluster can only go
to train. The split therefore reports sizes and per-group counts instead of
pretending the ratios were met.

---

## D5. Manifest = JSONL shards + one top-level digest

**Problem.** "Version 3 of the dataset" has to mean the same bytes to the trainer,
the reviewer and the rollback six weeks later — including after the database has
moved on.

**Options.**
1. Store the version as rows only (`version_item`): reproducible only if nobody
   ever deletes a frame or edits a label.
2. One giant JSON file: simple, but a 10-million-row manifest cannot be streamed
   by a DataLoader and any append rewrites everything.
3. Shards per split, each hashed, with a top-level digest over `filename:sha256`.

**Decision.** (3). `version/manifest.py` writes `train.jsonl`, `val.jsonl`,
`test.jsonl` sorted by `frame_id`, records each shard's SHA-256, and computes
`manifest_hash = sha256("\n".join(sorted("filename:sha256")))`. The hash is pinned
on `dataset_version.manifest_hash`; `verify_export` recomputes it from whatever
directory the trainer was given.

**Why.** Streaming-friendly (one file per split), and the digest is recomputable
by anyone with `sha256sum` and a sorted list — no platform code required. Sorting
the lines makes the digest independent of iteration order; including the filenames
makes a rename detectable.

**Cost.** Adding one row to one split changes both that shard's hash and the
top-level digest, so versions are immutable by construction and there is no
"append one sample" operation. That is intentional; the cost is that small
corrections produce a new version rather than a patch.

---

## D6. Drift alerts need a sample-size floor and agreement between statistics

**Problem.** Naive thresholding on PSI produces false alarms on small windows: one
new label in a 12-sample val split scores like a distribution shift.

**Options.**
1. Alert whenever `PSI > 0.25`: simple, noisy, and the noise scales inversely with
   window size.
2. Always use a hypothesis test: correct statistically, but a 500k-sample window
   makes a 0.001 shift "significant" and operationally irrelevant.
3. A floor on sample size, per-statistic thresholds, and require two of three
   statistics to escalate.

**Decision.** (3). `drift/monitor.py` returns `insufficient_data` below
`drift_min_samples` (default 30) and never alerts on it; KS additionally has to
clear its `alpha=0.05` critical value for the observed `n`; a single statistic
crossing its alert threshold yields `warn`, two yield `alert`; PSI proportions use
additive smoothing so an empty bucket cannot manufacture a huge index.

**Why.** Each rule answers a different failure: the floor kills the small-sample
explosion, the critical value makes KS scale-aware, agreement between PSI/KS/JS
filters the case where one statistic's bucketing is unlucky, and smoothing removes
the `1e-12`-floor artefact that made two *identical* 40-sample windows score
PSI ≈ 5.7 during development.

**Cost.** Real but small shifts are reported as `warn` rather than `alert`, and a
genuinely tiny window can only ever produce `insufficient_data`. Both are visible
in the payload (`levels`, `min_samples`), so an operator can see why.

---

## D7. SQLite for tests and demo, PostgreSQL for the deployment

**Problem.** The test-suite must run on a laptop and in CI with no services; the
deployment needs a real database with concurrent writers.

**Options.**
1. Require PostgreSQL everywhere: honest, but every test run needs a container and
   the offline requirement fails.
2. Use SQLite everywhere: no operational story, no concurrent writers.
3. One portable schema, two engines chosen by `FRAMELAKE_DATABASE_URL`.

**Decision.** (3). `db/session.py` adds `StaticPool` and `check_same_thread=False`
for in-memory SQLite, enables `PRAGMA foreign_keys=ON` for file-backed SQLite
(SQLite defaults it off), and upgrades `postgresql://` to `postgresql+psycopg://`
so psycopg 3 is used automatically. The schema uses no PG-only types; the 64-bit
pHash is hex text and embeddings are JSON.

**Why.** The portability constraint is enforced by the *tests*, not by discipline:
108 tests run against SQLite in ~18 s, so any PG-only column type breaks CI
immediately. Meanwhile `docker compose` gives the production path.

**Cost.** No `JSONB` operators, no `ARRAY`, no server-side vector index. Queries
that would want `->>` must filter in Python, and JSON columns are not queryable by
index in SQLite. For this workload (metadata lookups by id/hash, per-version
scans) that trade-off is fine; a real vector search would move to a dedicated
store rather than into the metadata schema.

---

## D8. Stages over a DAG framework

**Problem.** The pipeline is a chain today but will branch (multi-crop pHash,
embedding dedup, per-task gates).

**Options.**
1. Adopt an orchestration framework (DAG scheduler, retries, backfills).
2. One monolithic `run_all()` function.
3. Plain functions with an explicit stage list in `pipeline.py`, each stage
   reading and writing its own rows, plus `StageTimer` for measurement.

**Decision.** (3) for now, with the seams that make (1) a swap rather than a
rewrite: every stage is `f(session, ...) -> result dict`, is independently
re-runnable, and records its own rows keyed by ids the next stage can query.

**Why.** A DAG framework buys retries and scheduling, which a single-box demo does
not need, and costs a configuration language plus a dependency that hides the
actual data flow. The measured stage timings in `docs/benchmark.md` are only
possible because each stage is a plain function with a timer around it.

**Cost.** No automatic retry/backfill, and `pipeline.py` must be edited when the
order changes. Both are acceptable while the graph is a chain; the migration point
is the first stage that must run in parallel or be replayed for one shard only.

---

## D9. A 64-dim DCT descriptor instead of a learned embedding for dedup

**Problem.** The pHash alone recovers 94.6 % of injected bursts intact
(`docs/benchmark.md` §10). The missing case is a pair of near-duplicates whose
hashed bits disagree by more than the threshold: the hash is a *decision* (one bit
per low-frequency coefficient, thresholded at the median), so a few coefficients
landing on the wrong side of the median hide a pair that is visually identical.

**Options.**
1. Accept 94.6 % and write it down (an unused vector column had already hinted at a
   future fix — exactly the kind of over-promise this entry removes).
2. Add a CLIP-style embedding: best semantic recall, but it pulls in a model
   download, a GPU-shaped dependency, an ANN index, and makes the dedup stage
   untestable offline — the whole test-suite would need a network or a fixture
   model.
3. Keep the *magnitudes* of the same 64 coefficients the hash thresholded away,
   normalise them, and merge on cosine — no new model, no new decode pass.

**Decision.** (3), implemented in `dedup/descriptor.py` and fused in
`dedup/cluster.py::cluster_items`: two frames join a group when
``hamming(phash) <= 8`` **or** ``cosine(descriptor) >= 0.995``, then union-find
closes the relation transitively.

The one non-obvious detail: **DC is removed before normalising.** DC is the mean
luminance and dominates the 64 coefficients by two orders of magnitude. With DC
kept, every pair of frames looked identical under cosine (measured: intra-cluster
cosine 1.0000 and *unrelated* cosine up to 0.9999 — the signal was destroyed).
Dropping DC leaves 63 structural coefficients; mean brightness is already a
separate feature and a separate drift monitor.

**Why not an embedding.** Cost, offline testability and explainability, in that
order. The descriptor is 64 deterministic floats computed from a block the hash
already builds — roughly 40 µs per frame, zero download, and every dimension maps
back to a DCT basis vector, so "why are these two merged?" has an answer that does
not require gradient attribution. A learned embedding would win on semantic
near-duplicates (same scene, different take) but that is a *different* product
question, and the measurable leak-free-split guarantee does not need it.

**Measured outcome** (`docs/benchmark.md` §10): pair recall 96.4 % → 100 %,
cluster recall 94.6 % → 100 %, spurious multi-member groups 17 → 15 on the demo
corpus; on the calibration corpus, 216/216 duplicate pairs merged at a 0.031 %
false-merge rate versus 99.5 % / 0.019 % for the hash alone. Precision drops by
about 0.012 percentage points to buy the last 0.5 % of recall — a trade accepted
because a missed merge is a *leak* (silently inflates validation) while a false
merge only costs a slightly larger group.

**Cost.** Two thresholds instead of one, and the descriptor column doubles the
per-frame feature payload (64 floats). The calibration table in
`scripts/hash_calibration.py` now prints both signals, so the trade is auditable
rather than folklore.

---

## D10. Classification, not detection — and no pretrained weights

**Problem.** The JD bonus asks for "PyTorch/TensorFlow training or experiment
experience". A training demo can be built three ways, and only one of them can be
trusted as a data-quality measurement.

**Options.**
1. **Object detection / segmentation** (a YOLO-style model on bounding boxes).
2. **Classification** on the generator's scene labels.
3. **No training at all** — report the platform's statistics only.

**Decision.** (2), with a small CNN trained from scratch
(`training/model.py`, 288,101 parameters), because the experiment's purpose is to
answer *"does dirty training data hurt a model?"* — not to maximise accuracy.

**Why classification over detection.**

* **Annotation cost.** Detection needs boxes; the synthetic generator produces
  labels, not boxes. Fabricating boxes would mean the experiment measures my
  bounding-box generator, not the data pipeline.
* **Metric comparability.** Accuracy and macro-F1 are one number per run with a
  known denominator. Detection metrics (mAP@IoU) depend on a match threshold and on
  the confidence sweep, so a 1-point difference between arms could come from the
  evaluation protocol rather than the data — exactly the confound this experiment
  exists to avoid.
* **Failure attribution.** In classification a wrong prediction is a single,
  inspectable sample. With boxes, a "worse" score can mean a shifted box, a missed
  small object, or a duplicate detection, which muddies the dirty-vs-clean story.
* **Cost.** Training a detector on CPU for six runs is hours; this runs in minutes,
  so it can be re-run by a reviewer.

**Why no pretrained weights.**

* **Reproducibility.** A pretrained backbone is a download from a mutable URL. The
  experiment must run offline and give the same numbers on a machine that has never
  seen ImageNet.
* **Confound removal.** ImageNet features already encode texture and exposure
  robustness; fine-tuning them can mask the difference between dirty and clean data
  (the model "repairs" bad samples). Training from scratch leaves the data effect
  visible, which is the thing being measured.
* **Honesty about the claim.** With a from-scratch 0.29 M-parameter CNN, the
  absolute accuracy is not a statement about production models; the *delta* between
  arms is the claim.

**Cost.** Absolute numbers are low by production standards (and the report says so),
and the model is small enough that its capacity, not the data, could become the
limiting factor if the corpus grew much larger. Both are recorded as boundaries in
`docs/training-experiment.md`.
