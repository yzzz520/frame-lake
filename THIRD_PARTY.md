# Third-party dependencies

Everything this project imports is a pinned Python package (or a container image for
the optional `docker compose` infrastructure). No third-party source file is vendored
into `src/`: the algorithms implemented here — perceptual hashing, union-find
clustering, grouped splitting, manifest digests, PSI/KS/JS — are written against their
published definitions, and the code committed here is the version that is actually
tested and measured in `docs/benchmark.md`.

Parts of the early skeleton were produced with AI assistance and informed by public
open-source projects; see [Reference implementations](#reference-implementations) for
how attribution is recorded.

Versions below are the ones the acceptance run was executed with
(`pip freeze`-equivalent, captured from the verification environment).

## Runtime dependencies

| Package | Version tested | Used for | Where |
|---|---|---|---|
| numpy | 2.5.5 | DCT-II, Laplacian convolution, histogram/quantile statistics, synthetic textures | `dedup/phash.py`, `quality/scorers.py`, `drift/stats.py`, `synth.py` |
| pillow | 13.0.0 | image decoding/encoding, EXIF reading, resize/rotate for hashing and synthetic material | `ingest/media.py`, `dedup/phash.py`, `synth.py` |
| sqlalchemy | 2.1.10 | portable ORM + sessions (SQLite and PostgreSQL from one metadata) | `db/` |
| psycopg[binary] | 3.3.10 | PostgreSQL driver used by `postgresql://` URLs | `db/session.py` |
| pydantic | 2.14.4 | request/response schemas | `api/routes.py` |
| pydantic-settings | 2.16.4 | `FRAMELAKE_*` / `.env` configuration | `config.py` |
| fastapi | 0.168.0 | HTTP service | `api/` |
| starlette | 1.10.0 | ASGI layer beneath FastAPI (transitive) | — |
| uvicorn | 0.56.0 | ASGI server for `framelake serve` | `cli.py` |
| httpx | 0.29.0 | required by the FastAPI test client | `tests/` |
| pyyaml | 6.0.4 | declared for compose/CI config handling | dependency list |
| python-multipart | 0.0.34 | multipart form parsing for upload endpoints | `api/` |

## Development / verification dependencies

| Package | Version tested | Used for |
|---|---|---|
| pytest | 9.2.0 | test-suite (137 cases, offline) |
| hatchling | 1.33.0 | PEP 517 build backend (`uv pip install -e .`) |
| editables | 0.6 | editable-install shim used by hatchling |

## Optional extras

Installed only when the matching extra is requested (`pip install -e ".[spark]"`,
`pip install -e ".[viz]"`); the core test-suite and `framelake demo` never need
them.

| Package | Version tested | Extra | Used for |
|---|---|---|---|
| pyspark | 4.3.0 | `spark` | the two batch jobs in `jobs/` (feature extraction, warehouse statistics). Pinned `>=4.0` because PySpark 3.5 does not support Java 21. |
| streamlit | 1.68.0 | `viz` | read-only dashboard in `app/dashboard.py` |
| pandas | 3.1.2 | `viz` | arrives with streamlit; used for the dashboard tables and charts |
| pyarrow | 26.0.1 | `viz` | arrives with streamlit; Streamlit's dataframe/chart bridge |
| altair | 6.4.0 | `viz` | arrives with streamlit; chart rendering |
| py4j | 0.10.9.9 | `spark` | arrives with pyspark; JVM bridge |
| torch | 2.15.0+cpu | `train` | the training experiment: `SmallCNN`, autograd, the training loop. **CPU build only**; no CUDA wheel is used or required. |
| torchvision | 0.29.2+cpu | `train` | transforms (resize/flip/crop/normalise) in `training/dataset.py`. **No pretrained weights are downloaded** — the model is trained from scratch. |
| filelock, fsspec, jinja2, sympy, networkx, mpmath | 4.5.1 / 2026.9.0 / 3.1.6 / 1.14.0 / 3.7 / 1.3.0 | `train` | arrive with torch; not used directly |

## Optional external binaries (not bundled)

| Binary | Version tested | Used for | Behaviour when absent |
|---|---|---|---|
| ffprobe | 9.1 (ffmpeg full build) | video container/stream metadata | `probe_status='unavailable'`, ingest continues |
| ffmpeg | 9.1 (ffmpeg full build) | keyframe extraction from video assets | zero frames extracted, video asset still catalogued |

Both are resolved through `PATH` or the `FRAMELAKE_FFPROBE_PATH` /
`FRAMELAKE_FFMPEG_PATH` settings. The test-suite skips the two video tests when
the binaries are missing, and asserts the degradation path in every environment.

## Container images (docker compose only)

| Image | Tag | Role |
|---|---|---|
| postgres | `16-alpine` | production-shaped metadata database |
| minio/minio | `RELEASE.2025-04-22T22-12-26Z` | S3-compatible object store for media |
| minio/mc | `RELEASE.2025-04-16T18-13-26Z` | one-shot bucket creation / ACL |
| adminer | `4-standalone` | `--profile full` database UI |

These containers are never required by the tests or by `framelake demo`.

## Reference implementations

The pipeline stages and the packaging/CI scaffold were developed with AI assistance.
Where a module follows a **published definition** rather than a specific repository,
the definition is cited:

| Module | Basis |
|---|---|
| `dedup/phash.py` | 64-bit perceptual hash (aHash/dHash family), bit-level definition |
| `dedup/descriptor.py` | low-frequency DCT-II descriptor over an 8×8 block |
| `dedup/cluster.py` | textbook union-find with path compression |
| `drift/stats.py` | PSI, two-sample Kolmogorov–Smirnov, Jensen–Shannon divergence — standard formulations |
| `split/group_split.py` | cluster-wise splitting to prevent near-duplicate leakage between train and validation |

Where a module instead follows a **specific upstream repository**, record it in this
table (one row per repository) so the original copyright notice travels with the code,
as MIT/Apache-2.0 require:

| Repository | Commit | License | Scope of use |
|---|---|---|---|
| _(none recorded yet — see note)_ | | | |

> Note: the provenance of the early, AI-generated skeleton was not tracked, so no
> upstream row is listed. If you can identify a repository that a module was derived
> from, add the URL, the exact commit SHA and its LICENSE to the table above. Until
> then, treat every file in `src/` as covered by this repository's own MIT license and
> as unverified third-party attribution.

## License notes

* numpy — BSD-3-Clause
* pillow — MIT-CMU
* sqlalchemy — MIT
* psycopg — LGPL-3.0
* pydantic / pydantic-settings — MIT
* fastapi / starlette — MIT / BSD-3-Clause
* uvicorn — BSD-3-Clause
* httpx — BSD-3-Clause
* pyyaml — MIT
* python-multipart — Apache-2.0
* pytest — MIT
* PostgreSQL — PostgreSQL License; MinIO — AGPL-3.0 (used as a service image only)
