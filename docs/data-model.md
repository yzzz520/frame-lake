# Data model

Twelve tables, all defined in `src/framelake/db/models.py`. The schema is
deliberately dialect-portable: only `Integer`, `BigInteger`, `Float`, `Boolean`,
`String`, `Text`, `DateTime` and `JSON` are used, so the same metadata runs on
SQLite (tests, demo) and PostgreSQL (compose) with no migration fork.

Two portability decisions worth calling out:

* a 64-bit perceptual hash is stored as a **16-character hex string**, because a
  signed `BIGINT` cannot hold the upper half of the range on every backend;
* embeddings are **JSON float arrays**, not `pgvector` columns, so the test-suite
  needs no vector extension.

## 1. ER diagram (text)

```
                       ┌───────────────────┐
                       │      asset        │
                       │ id (PK)           │
                       │ sha256  UNIQUE    │◀────────── content identity
                       │ uri, media_type   │
                       │ bytes, mtime_ns   │
                       └─────┬───────┬─────┘
                       1:1   │       │  1:N
                             ▼       ▼
                 ┌────────────────┐  ┌─────────────────────────────┐
                 │  asset_meta    │  │           frame             │
                 │ asset_id (PK)  │  │ id (PK)                     │
                 │ width, height  │  │ asset_id (FK)               │
                 │ duration_ms    │  │ ts_ms                       │
                 │ fps, bitrate   │  │ sha256, path                │
                 │ color_space    │  │ phash (16 hex)              │
                 │ device_model   │  │ descriptor (JSON, 64)             │
                 │ shot_at        │  │ blur_score                  │
                 │ probe_status   │  │ exposure_score              │
                 │ probe_detail   │  │ group_id  ◀── dedup cluster │
                 │ exif (JSON)    │  │ is_group_rep                │
                 └────────────────┘  └────┬──────────────┬─────────┘
                                          │ 1:1          │ 1:N
                                          ▼              ▼
                            ┌───────────────────┐  ┌──────────────────┐
                            │  quality_report   │  │      label       │
                            │ id (PK)           │  │ id (PK)          │
                            │ frame_id (FK,UQ)  │  │ frame_id (FK)    │
                            │ score 0..1        │  │ task             │
                            │ gate pass/reject  │  │ label            │
                            │ bucket A/B/C/D    │  │ source           │
                            │ reasons (JSON[])  │  │ confidence       │
                            │ metrics (JSON)    │  └──────────────────┘
                            └───────────────────┘

   ┌───────────────┐        ┌──────────────────────────┐      ┌──────────────┐
   │   dataset     │ 1:N    │     dataset_version      │ 1:N  │ version_item │
   │ id (PK)       │───────▶│ id (PK)                  │─────▶│ id (PK)      │
   │ name  UNIQUE  │        │ dataset_id (FK)          │      │ version_id   │
   │ task_type     │        │ semver   ┐ UNIQUE pair   │      │ frame_id (FK)│
   │ owner         │        │ manifest_uri            │      │ split        │
   │ description   │        │ manifest_hash           │      │ group_id     │
   └───────┬───────┘        │ item_count              │      │ label_ref    │
           │ 1:N            │ total_bytes             │      │ quality_     │
           ▼                │ split_spec_id (FK)      │      │   bucket     │
   ┌───────────────┐        │ created_by, created_at  │      └──────────────┘
   │  split_spec   │        │ frozen_at  ◀── read-only│
   │ id (PK)       │        └───────────┬─────────────┘
   │ dataset_id    │                    │ 1:N
   │ strategy      │                    ▼
   │ seed          │        ┌──────────────────┐
   │ ratios JSON   │        │   drift_report   │
   │ stratify_keys │        │ id (PK)          │
   │ group_key     │        │ version_id (FK)  │
   └───────────────┘        │ feature          │
                            │ statistic, value │
   ┌──────────────────┐     │ threshold,verdict│
   │ lineage_edge     │     │ window           │
   │ id (PK)          │     │ n_baseline/cur   │
   │ src_type,src_id  │     │ detail (JSON)    │
   │ dst_type,dst_id  │     └──────────────────┘
   │ transform        │
   │ run_id           │     ┌──────────────────┐
   │ created_at       │     │      run         │
   └──────────────────┘     │ run_uid UNIQUE   │
                            │ pipeline, status │
                            │ params, stats    │
                            └──────────────────┘
```

## 2. Table reference

### `asset` — one physical piece of media

| Column | Type | Notes |
|---|---|---|
| `id` | Integer PK | |
| `uri` | String(1024) | local path or object-store key |
| `sha256` | String(64) **UNIQUE** | content identity; the constraint *is* the ingest idempotency guarantee |
| `media_type` | String(32) | `image` / `video` |
| `bytes` | BigInteger | file size |
| `mtime_ns` | BigInteger | incremental-scan watermark source (`max(asset.mtime_ns)`) |
| `created_at` | DateTime | insert time |

### `asset_meta` — probe output (1:1 with `asset`)

`width`, `height`, `duration_ms`, `fps`, `bitrate`, `color_space`,
`device_model`, `shot_at`, `frames`, `probe_status`, `probe_detail`, `exif`.
`probe_status` is `ok | unavailable | error`; `unavailable` means the prober is
missing, not that the file is bad.

### `frame` — one training sample

| Column | Type | Notes |
|---|---|---|
| `id` | Integer PK | |
| `asset_id` | FK → asset | cascade delete |
| `ts_ms` | Integer | 0 for images, keyframe timestamp for video |
| `sha256` | String(64) | bytes of *this* sample (asset hash for images) |
| `path` | String(1024) | decodable file (asset itself or extracted keyframe) |
| `phash` | String(16) | 64-bit pHash as hex |
| `descriptor` | JSON | 64-float low-frequency DCT descriptor (dedup signal 2; not a learned embedding) |
| `blur_score` | Float | Laplacian variance from the gate |
| `exposure_score` | Float | normalised exposure score from the gate |
| `group_id` | String(32) | dedup cluster id, filled by `run_dedup` |
| `is_group_rep` | Boolean | one representative per cluster |

Constraints: `UNIQUE(asset_id, ts_ms)`, index on `group_id` and `phash`.

### `quality_report` — gate verdict (1:1 with `frame`)

`score` (0..1), `gate` (`pass`/`reject`), `bucket` (`A/B/C/D` or `reject`),
`reasons` (JSON array of `name:detail` strings), `metrics` (JSON of raw
measurements: `laplacian_var`, `clip_hi_ratio`, `clip_lo_ratio`, `mean`,
`mean_dev`, `black_ratio`, `white_ratio`, `min_side`, `aspect_ratio`, …).

### `label` — annotation

`task`, `label`, `source`, `confidence`; `UNIQUE(frame_id, task)` so one frame has
at most one label per task.

### `dataset` / `dataset_version` / `version_item`

`dataset` is the stable name; `dataset_version` is one immutable snapshot
(`semver`, `manifest_uri`, `manifest_hash`, `item_count`, `total_bytes`,
`split_spec_id`, `created_by`, `created_at`, `frozen_at`). `UNIQUE(dataset_id,
semver)` makes freezing idempotent. `version_item` is the (version, frame) pair
with its `split`, `group_id`, `label_ref` and `quality_bucket` — the join table a
trainer reads.

### `split_spec` — how the split was produced

`strategy` (`group`/`naive`), `seed`, `ratios` (JSON), `stratify_keys` (JSON),
`group_key`. Without this row the version is not reproducible, which is why it is
stored rather than passed around.

### `lineage_edge` — provenance graph

`(src_type, src_id) --transform--> (dst_type, dst_id)`, plus `run_id`. Node ids are
strings so frames, versions and runs share one namespace. `UNIQUE` on the whole
tuple prevents duplicate edges from re-runs; indexes on both endpoints keep BFS
cheap.

### `run` — pipeline execution record

`run_uid` (unique), `pipeline`, `status`, `started_at`, `finished_at`, `params`
(JSON), `stats` (JSON), `error`. Used to group edges produced by one execution.

### `drift_report` — one row per (version, feature)

`feature`, `statistic` (`psi`/`ks`/`js`), `value`, `threshold`, `verdict`
(`ok`/`warn`/`alert`/`insufficient_data`), `window`, `n_baseline`, `n_current`,
`detail` (JSON with every statistic's value and the level table).

## 3. Invariants

1. `asset.sha256` is unique → the same bytes can never become two assets.
2. `frame.group_id` is a function of content only, so it survives re-ingest.
3. A `group_id` appears in at most one `split` of a frozen version
   (enforced by `split/group_split.py` and re-checked by `assert_no_leakage`).
4. `dataset_version.manifest_hash` is recomputable from the files on disk; any
   mismatch is detectable by `verify_export`.
5. `frozen_at` is set exactly once per version; the second freeze returns the
   existing row (`created: false`).
