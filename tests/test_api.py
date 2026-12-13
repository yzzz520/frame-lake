"""FastAPI endpoints, driven through ``TestClient`` against in-memory SQLite."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker



def _prepare_catalog(
    engine, session_factory: sessionmaker[Session], tmp_path: Path, make_image, count: int = 6
) -> list[int]:
    """Ingest images and run quality+dedup so versions can be frozen."""
    from framelake.dedup.cluster import run_dedup
    from framelake.ingest.scanner import ingest_file
    from framelake.quality.gate import run_quality_gate

    session = session_factory()
    try:
        for index in range(count):
            path = make_image(
                tmp_path / "media",
                f"asset{index:02d}.png",
                seed=index,
                color=(30 + 25 * index, 110, 170),
                noise=55.0,
            )
            ingest_file(session, path)
        run_quality_gate(session)
        run_dedup(session)
        session.commit()
    finally:
        session.close()

    from sqlalchemy import select

    from framelake.db.models import Frame

    session = session_factory()
    try:
        return [int(fid) for (fid,) in session.execute(select(Frame.id).order_by(Frame.id)).all()]
    finally:
        session.close()


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_endpoint_is_idempotent(client, make_image, tmp_path: Path) -> None:
    paths = [
        str(make_image(tmp_path, "a.png", seed=1, color=(10, 90, 200), noise=40.0)),
        str(make_image(tmp_path, "b.png", seed=2, color=(200, 90, 10), noise=40.0)),
    ]
    first = client.post("/assets/ingest", json={"paths": paths})
    assert first.status_code == 200
    payload = first.json()
    assert payload["inserted"] == 2 and payload["duplicates"] == 0
    assert payload["frames"] == 2

    second = client.post("/assets/ingest", json={"paths": paths})
    assert second.json()["duplicates"] == 2
    assert second.json()["inserted"] == 0

    listing = client.get("/assets", params={"limit": 10}).json()
    assert listing["total"] == 2
    assert listing["items"][0]["probe_status"] == "ok"
    assert listing["items"][0]["frames"] == 1


def test_ingest_rejects_bad_input(client) -> None:
    assert client.post("/assets/ingest", json={"paths": []}).status_code == 400
    assert client.post("/assets/ingest", json={"directory": "./nope"}).status_code == 400


def test_ingest_directory(client, make_image, tmp_path: Path) -> None:
    root = tmp_path / "batch"
    for index in range(3):
        make_image(root, f"d{index}.png", seed=index, color=(40 * index, 120, 90), noise=35.0)
    response = client.post("/assets/ingest", json={"directory": str(root)})
    assert response.status_code == 200
    assert response.json()["inserted"] == 3


def test_dataset_and_version_flow(client, engine, session_factory, make_image, tmp_path: Path) -> None:
    _prepare_catalog(engine, session_factory, tmp_path, make_image)

    created = client.post("/datasets", json={"name": "api-dataset", "owner": "qa"})
    assert created.status_code == 200
    dataset_id = created.json()["dataset_id"]

    listed = client.get("/datasets").json()
    assert any(row["dataset_id"] == dataset_id for row in listed)

    version = client.post(
        f"/datasets/{dataset_id}/versions",
        json={"semver": "1.0.0", "seed": 5, "strategy": "group"},
    )
    assert version.status_code == 200, version.text
    payload = version.json()
    assert payload["item_count"] == 6
    assert payload["created"] is True
    assert payload["leakage"]["leak_rate"] == 0.0
    assert payload["leakage"]["n_shared_groups"] == 0
    assert payload["leakage"]["n_neighbor_leaks"] == 0
    assert payload["verified"] is True
    assert sum(payload["per_split"].values()) == payload["item_count"]

    # idempotent freeze through the API as well
    again = client.post(f"/datasets/{dataset_id}/versions", json={"semver": "1.0.0", "seed": 5})
    assert again.json()["created"] is False
    assert again.json()["manifest_hash"] == payload["manifest_hash"]

    manifest = client.get(f"/versions/{payload['version_id']}/manifest", params={"sample": 3})
    assert manifest.status_code == 200
    body = manifest.json()
    assert body["verified"] is True
    assert body["item_count"] == 6
    assert len(body["sample"]) == 3
    assert body["manifest_hash"] == payload["manifest_hash"]


def test_version_requires_existing_dataset(client) -> None:
    assert client.post("/datasets/999/versions", json={}).status_code == 404


def test_lineage_endpoint(client, engine, session_factory, make_image, tmp_path: Path) -> None:
    _prepare_catalog(engine, session_factory, tmp_path, make_image, count=3)
    dataset_id = client.post("/datasets", json={"name": "lineage-api"}).json()["dataset_id"]
    version = client.post(f"/datasets/{dataset_id}/versions", json={}).json()

    response = client.get(f"/lineage/dataset_version/{version['version_id']}")
    assert response.status_code == 200
    body = response.json()
    assert body["root"]["type"] == "dataset_version"
    upstream_types = {node["type"] for node in body["upstream"]["nodes"]}
    assert "frame" in upstream_types and "dataset" in upstream_types
    assert body["downstream"]["nodes"]

    limited = client.get(
        f"/lineage/dataset_version/{version['version_id']}", params={"depth": 1}
    ).json()
    assert limited["upstream"]["max_depth"] <= 1


def test_drift_endpoint(client, engine, session_factory, make_image, tmp_path: Path) -> None:
    _prepare_catalog(engine, session_factory, tmp_path, make_image, count=6)
    dataset_id = client.post("/datasets", json={"name": "drift-api"}).json()["dataset_id"]
    v1 = client.post(f"/datasets/{dataset_id}/versions", json={"semver": "0.1.0"}).json()

    # no baseline yet → explicit conflict, not a fake verdict
    assert client.get(f"/drift/{v1['version_id']}").status_code == 409

    _prepare_catalog(engine, session_factory, tmp_path, make_image, count=4)
    v2 = client.post(f"/datasets/{dataset_id}/versions", json={"semver": "0.1.1"}).json()

    drift = client.get(f"/drift/{v2['version_id']}")
    assert drift.status_code == 200, drift.text
    body = drift.json()
    assert body["baseline_version_id"] == v1["version_id"]
    assert body["overall"] in {"ok", "warn", "alert", "insufficient_data"}
    assert body["features"]
    assert all("verdict" in feature for feature in body["features"])

    reports = client.get(f"/drift/{v2['version_id']}/reports").json()
    assert reports and all(row["feature"] for row in reports)


def test_quality_summary_endpoint(client, engine, session_factory, make_image, tmp_path: Path) -> None:
    _prepare_catalog(engine, session_factory, tmp_path, make_image, count=4)
    response = client.get("/quality/summary")
    assert response.status_code == 200
    body = response.json()
    assert body["frames_scored"] == 4
    assert sum(body["by_gate"].values()) == 4
    assert 0.0 <= body["score_mean"] <= 1.0


def test_asset_meta_and_missing(client, make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "one.png", color=(60, 60, 200), noise=20.0)
    ingested = client.post("/assets/ingest", json={"paths": [str(path)]}).json()
    asset_id = ingested["items"][0]["asset_id"]

    meta = client.get(f"/assets/{asset_id}/meta")
    assert meta.status_code == 200
    assert meta.json()["width"] == 384
    assert meta.json()["probe_status"] == "ok"

    assert client.get("/assets/12345/meta").status_code == 404
    assert client.get("/versions/12345/manifest").status_code == 404
    assert client.get("/drift/12345").status_code == 404
