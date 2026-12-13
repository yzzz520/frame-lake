"""Read-only Streamlit dashboard over the frame-lake catalog.

Run it with::

    streamlit run app/dashboard.py

Four pages, all read-only — the dashboard never writes to the database:

1. **Datasets & versions** — version id, semver, item count, first 8 hex of the
   manifest hash, freeze time.
2. **Version diff** — pick two versions and see how many frames were added,
   removed, moved between splits, or relabelled.
3. **Quality report** — gate verdicts, the per-reason defect counts, and the
   score distribution.
4. **Drift** — the persisted per-feature drift rows, alert rows highlighted.

It reads the same SQLAlchemy models as the service, so whatever
``framelake demo`` produced is immediately visible here: no caching layer and no
second source of truth.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from sqlalchemy import select

# Allow `streamlit run app/dashboard.py` from the repo root without installing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from framelake.config import get_settings  # noqa: E402
from framelake.db.models import (  # noqa: E402
    Dataset,
    DatasetVersion,
    DriftReport,
    QualityReport,
    VersionItem,
)
from framelake.db.session import get_engine, make_session_factory  # noqa: E402

st.set_page_config(page_title="frame-lake", page_icon="📸", layout="wide")

# Embedding/test hook: point the dashboard at an explicit engine.
_engine_override: list[Any] = []


def configure(engine: Any) -> None:
    """Point the dashboard at a specific SQLAlchemy engine (tests, embedding)."""
    _engine_override.clear()
    _engine_override.append(engine)
    _session_factory.clear()


@st.cache_resource(show_spinner=False)
def _session_factory():
    engine = _engine_override[0] if _engine_override else get_engine()
    return make_session_factory(engine)


def _query(fn):
    session = _session_factory()()
    try:
        return fn(session)
    finally:
        session.close()


def _versions_frame(session) -> pd.DataFrame:
    rows = session.execute(
        select(
            DatasetVersion.id,
            Dataset.name,
            DatasetVersion.semver,
            DatasetVersion.item_count,
            DatasetVersion.total_bytes,
            DatasetVersion.manifest_hash,
            DatasetVersion.created_by,
            DatasetVersion.frozen_at,
        )
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .order_by(DatasetVersion.id)
    ).all()
    return pd.DataFrame(
        [
            {
                "version_id": int(row[0]),
                "dataset": row[1],
                "semver": row[2],
                "items": int(row[3] or 0),
                "bytes": int(row[4] or 0),
                "manifest": (row[5] or "")[:8],
                "created_by": row[6],
                "frozen_at": row[7].isoformat(timespec="seconds") if row[7] else None,
            }
            for row in rows
        ]
    )


def _version_items(session, version_id: int) -> dict[int, tuple[str, str, str]]:
    rows = session.execute(
        select(
            VersionItem.frame_id,
            VersionItem.split,
            VersionItem.group_id,
            VersionItem.label_ref,
        ).where(VersionItem.version_id == version_id)
    ).all()
    return {
        int(frame_id): (str(split), str(group or ""), str(label or ""))
        for frame_id, split, group, label in rows
    }


def _quality(session) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = session.execute(
        select(
            QualityReport.gate,
            QualityReport.bucket,
            QualityReport.score,
            QualityReport.reasons,
        )
    ).all()
    records = []
    reasons: dict[str, int] = {}
    for gate, bucket, score, payload in rows:
        records.append({"gate": gate, "bucket": bucket, "score": float(score)})
        for reason in payload or []:
            key = str(reason).split(":", 1)[0]
            reasons[key] = reasons.get(key, 0) + 1
    return pd.DataFrame(records), pd.DataFrame(
        sorted(reasons.items(), key=lambda item: -item[1]), columns=["reason", "frames"]
    )


def _drift(session) -> pd.DataFrame:
    rows = session.execute(
        select(
            DriftReport.version_id,
            DriftReport.feature,
            DriftReport.statistic,
            DriftReport.value,
            DriftReport.threshold,
            DriftReport.verdict,
            DriftReport.n_baseline,
            DriftReport.n_current,
        ).order_by(DriftReport.version_id, DriftReport.feature)
    ).all()
    return pd.DataFrame(
        [
            {
                "version": int(row[0]),
                "feature": row[1],
                "statistic": row[2],
                "value": round(float(row[3]), 4),
                "threshold": float(row[4]),
                "verdict": row[5],
                "n_base": int(row[6]),
                "n_cur": int(row[7]),
            }
            for row in rows
        ]
    )


def _empty_hint() -> None:
    settings = get_settings()
    st.warning(
        "No dataset version in this catalog yet. Run "
        "`python -m framelake.cli demo --n 500` first. "
        f"Current database: `{settings.database_url}`"
    )


def page_versions() -> None:
    st.header("Datasets & versions")
    versions = _query(_versions_frame)
    if versions.empty:
        _empty_hint()
        return
    st.caption(f"{len(versions)} frozen versions")
    st.dataframe(
        versions,
        width="stretch",
        hide_index=True,
        column_config={
            "manifest": st.column_config.TextColumn(
                "manifest_hash", help="first 8 hex of the digest"
            ),
            "bytes": st.column_config.NumberColumn("bytes", format="%d"),
        },
    )


def page_diff() -> None:
    st.header("Version diff")
    versions = _query(_versions_frame)
    if len(versions) < 2:
        _empty_hint()
        st.info("At least two versions are needed for a diff.")
        return

    labels = {
        int(row.version_id): f"v{row.version_id} - {row.dataset} {row.semver}"
        for row in versions.itertuples()
    }
    left_col, right_col = st.columns(2)
    left_id = left_col.selectbox("baseline", list(labels), format_func=labels.get, index=0)
    right_id = right_col.selectbox(
        "current", list(labels), format_func=labels.get, index=len(labels) - 1
    )
    if left_id == right_id:
        st.info("Both selects point at the same version.")
        return

    left = _query(lambda session: _version_items(session, left_id))
    right = _query(lambda session: _version_items(session, right_id))
    added = sorted(set(right) - set(left))
    removed = sorted(set(left) - set(right))
    common = set(left) & set(right)
    moved = [fid for fid in common if left[fid][0] != right[fid][0]]
    relabelled = [fid for fid in common if left[fid][2] != right[fid][2]]

    cols = st.columns(4)
    cols[0].metric("added", len(added))
    cols[1].metric("removed", len(removed))
    cols[2].metric("split moved", len(moved))
    cols[3].metric("relabelled", len(relabelled))

    if moved:
        st.subheader("split moves")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "frame_id": fid,
                        "from": left[fid][0],
                        "to": right[fid][0],
                        "group": right[fid][1],
                        "label": right[fid][2],
                    }
                    for fid in sorted(moved)
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if relabelled:
        st.subheader("label changes")
        st.dataframe(
            pd.DataFrame(
                [
                    {"frame_id": fid, "from": left[fid][2], "to": right[fid][2]}
                    for fid in sorted(relabelled)
                ]
            ),
            width="stretch",
            hide_index=True,
        )


def page_quality() -> None:
    st.header("Quality report")
    scores, reasons = _query(_quality)
    if scores.empty:
        _empty_hint()
        return

    left, right = st.columns([1, 2])
    with left:
        st.subheader("gate verdicts")
        gate_counts = scores.groupby("gate").size().rename("frames").reset_index()
        st.dataframe(gate_counts, hide_index=True, width="stretch")
        st.subheader("buckets")
        bucket_counts = scores.groupby("bucket").size().rename("frames").reset_index()
        st.dataframe(bucket_counts, hide_index=True, width="stretch")
    with right:
        st.subheader("defect reasons")
        if reasons.empty:
            st.info("No defect reasons recorded.")
        else:
            st.bar_chart(reasons.set_index("reason"), height=320)
        st.subheader("score distribution")
        hist = pd.cut(
            scores["score"], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True
        )
        # Altair rejects Interval/Categorical labels, so the bin labels become text.
        distribution = (
            hist.value_counts().sort_index().rename_axis("bucket").reset_index(name="frames")
        )
        distribution["bucket"] = distribution["bucket"].astype(str)
        st.bar_chart(distribution.set_index("bucket"), height=260)


def page_drift() -> None:
    st.header("Drift")
    drift = _query(_drift)
    if drift.empty:
        st.info(
            "No drift report yet. `python -m framelake.cli report --version <id>` "
            "computes and persists one."
        )
        return

    alerts = drift[drift["verdict"] == "alert"]
    if not alerts.empty:
        st.error(
            f"{len(alerts)} feature(s) in alert: " + ", ".join(sorted(alerts["feature"].unique()))
        )
    else:
        st.success("No alert.")

    def _highlight(row: pd.Series) -> list[str]:
        colour = {
            "alert": "background-color: #ffd9d9",
            "warn": "background-color: #fff3cd",
            "insufficient_data": "background-color: #eeeeee",
        }.get(row["verdict"], "")
        return [colour] * len(row)

    st.dataframe(
        drift.style.apply(_highlight, axis=1),
        width="stretch",
        hide_index=True,
    )


PAGES = {
    "Datasets & versions": page_versions,
    "Version diff": page_diff,
    "Quality report": page_quality,
    "Drift": page_drift,
}


def main() -> None:
    st.sidebar.title("frame-lake")
    settings = get_settings()
    st.sidebar.caption("training-data governance")
    st.sidebar.code(os.path.basename(settings.database_url), language=None)
    choice = st.sidebar.radio("page", list(PAGES), label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption("read-only: this page never writes to the catalog")
    PAGES[choice]()


# `streamlit run app/dashboard.py` executes this file as __main__; importing it
# (tests, notebooks) must not touch the database, so the call is guarded.
if __name__ == "__main__":
    main()
