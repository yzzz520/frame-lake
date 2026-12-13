# Architecture

## 1. Layer map

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Interfaces                                                                  │
│   cli.py                     api/app.py + api/routes.py                      │
│   demo | report | scan | freeze | export | serve        POST/GET endpoints   │
└───────────────┬──────────────────────────────────┬───────────────────────────┘
                │                                  │
                └──────────────┬───────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Orchestration — pipeline.py                                                 │
│   stage order, stage timers, batch scoping (frame_ids_since / max_frame_id)  │
│   materialize_version() = split_items_for_frames → group_split → freeze      │
└───────────────┬──────────────────────────────────────────────────────────────┘
                │
   ┌────────────┼─────────────┬──────────────┬───────────────┬──────────────┐
   ▼            ▼             ▼              ▼               ▼              ▼
┌────────┐ ┌──────────┐ ┌───────────┐ ┌───────────┐ ┌────────────┐ ┌──────────┐
│ ingest │ │ quality  │ │  dedup    │ │  split    │ │  version   │ │  drift   │
│ hash   │ │ scorers  │ │ pHash     │ │ grouped   │ │ manifest   │ │ PSI/KS   │
│ probe  │ │ gate     │ │ union-find│ │ leakage   │ │ freeze     │ │ JS       │
│ scan   │ │ labels   │ │           │ │ assertions│ │            │ │ monitor  │
└───┬────┘ └────┬─────┘ └─────┬─────┘ └─────┬─────┘ └─────┬──────┘ └────┬─────┘
    │           │             │             │             │             │
    └───────────┴─────────────┴──────┬──────┴─────────────┴─────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Persistence — db/                                                           │
│   session.py  engine factory (SQLite in tests/demo, PostgreSQL in compose)   │
│   models.py   12 tables, dialect-portable column types                       │
└───────────────┬──────────────────────────────────────────────────────────────┘
                │
                ├──────────────────────────────┐
                ▼                              ▼
        ┌──────────────┐               ┌──────────────┐
        │ lineage/     │               │ export/      │
        │ typed edges  │               │ frozen shards│
        │ BFS up/down  │               │ + media copy │
        └──────────────┘               └──────────────┘
```

## 2. Layer responsibilities

| Layer | Owns | Must not |
|---|---|---|
| Interfaces (`cli.py`, `api/`) | argument/JSON validation, formatting, HTTP status codes | contain any pipeline logic |
| Orchestration (`pipeline.py`) | stage order, batch scoping, timers, error propagation | know about HTTP or argparse |
| Stages (`ingest/`, `quality/`, `dedup/`, `split/`, `version/`, `drift/`, `export/`, `lineage/`) | one transformation each, reading and writing its own rows | call other stages (the stage *order* lives in `pipeline.py`) |
| Persistence (`db/`) | engine/session lifecycle, schema | hold business rules |
| Fixtures (`synth.py`) | deterministic, defect-laden input | be imported by stage code |

The single rule that keeps this honest: **a stage function takes a `Session` and
returns a plain dict/dataclass.** No stage imports another stage's internals, so
`pipeline.py` is the only file that needs to change when the order changes, and
every stage is separately testable.

## 3. Data flow for the demo (`framelake demo`)

1. **synth** — `synth.generate(n, seed)` writes PNGs plus `synth_manifest.json`
   (ground truth: label, injected defect, cluster id).
2. **ingest** — `scan_directory` hashes every file and drops anything at or below
   the watermark; `ingest_file` inserts `asset` + `asset_meta` + one `frame` per
   sample, keyed by `asset.sha256 UNIQUE`. Re-running inserts nothing.
3. **labels** — `pipeline.attach_labels` maps the manifest's labels onto frames
   (the stand-in for an annotation pipeline).
4. **quality** — `run_quality_gate` decodes each frame, computes Laplacian
   variance / histogram exposure / dead-frame ratio / geometry, and persists a
   `quality_report` row with `score`, `gate`, `bucket` and `reasons[]`.
5. **dedup** — `run_dedup` fills `frame.phash`, clusters by Hamming distance and
   writes `frame.group_id` + `is_group_rep`.
6. **split** — `split_items_for_frames` selects *gated* frames only (quality gate
   is upstream of splitting: never split a sample you would not train on), then
   `group_split` allocates whole groups; `assert_no_leakage` raises on violation.
7. **freeze** — `freeze_version` writes `train/val/test.jsonl` + `manifest.json`,
   pins `manifest_hash`, sets `frozen_at`, and records `lineage_edge` rows for
   every frame and for the dataset.
8. **drift** — `compare_versions` recomputes PSI/KS/JS per feature between two
   frozen versions, produces `ok / warn / alert / insufficient_data`, and persists
   `drift_report` rows.
9. **export** — copies the frozen shards byte-for-byte into an export directory
   and verifies them against the pinned digest.

## 4. Where the media bytes live

The catalog stores *paths* plus content hashes, not blobs:

```
asset.uri  ──▶  local path (demo)  ──▶  MinIO object key (compose deployment)
asset.sha256   = identity of the bytes; the only key ingest trusts
frame.path     = decodable sample (the asset itself, or an extracted keyframe)
```

That split is deliberate: metadata stays queryable in one place, bytes stay in
whatever object store the deployment uses, and the content hash is the join key
between them.

## 5. Failure behaviour

| Failure | Behaviour |
|---|---|
| `ffprobe` missing | `asset_meta.probe_status='unavailable'`, ingest succeeds, no frames for that video |
| file unreadable / not an image | `IngestResult(status='error', detail=...)`, other files continue |
| duplicate content | `IngestResult(status='duplicate')`, zero rows written |
| frame file vanished before scoring | counted as `missing_path` in the gate summary, no crash |
| split would leak | `LeakageError` — the demo/CI fails loudly rather than shipping the leak |
| export tampered | `verify_export` returns `ok=False` with the exact offending shard |
| drift comparison with too few samples | verdict `insufficient_data`, never `alert` |

## 6. Concurrency and scale notes

* Ingest is safe to re-run: the `asset.sha256` unique constraint makes concurrent
  duplicates collapse to one row (the loser gets an `IntegrityError` that the
  ingest wrapper reports as a duplicate on retry).
* Freeze is idempotent per `(dataset_id, semver)`; a second freeze returns the
  existing row instead of writing a second manifest.
* Dedup is `O(n²)` in pairwise Hamming comparisons. At the batch sizes the demo
  uses (500 frames ≈ 125k comparisons, ~1.2 s) that is fine; the documented
  extension is prefix blocking on the first 16 bits, which turns it into
  near-linear candidate generation (see `docs/design-decisions.md`, D3).
* Drift is computed from persisted quality metrics, so it costs one query per
  version, not a re-decode of the media.
