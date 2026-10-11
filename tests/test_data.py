from __future__ import annotations

import pandas as pd

from subsea_ml.config import INPUT_FEATURES, TARGETS
from subsea_ml.data import load_modeling_data


def _row(case_id: str, **overrides):
    row = {
        "case_id": case_id,
        "status": "ok",
        "complete": True,
        "mesh_suspect": False,
        "over_table": False,
        "R": 100.0,
        "spacing": 8.0,
        "OD": 0.4,
        "t_wall": 0.02,
        "tension_mt": 100.0,
        "peak_strain_pct": 0.4,
        "peak_moment": 1_000_000.0,
    }
    row.update(overrides)
    return row


def test_default_quality_filters(tmp_path):
    frame = pd.DataFrame(
        [
            _row("good"),
            _row("failed", status="failed", complete=False),
            _row("suspect", mesh_suspect=True),
            _row("outside", over_table=True),
        ]
    )
    source = tmp_path / "sample.csv"
    frame.to_csv(source, index=False)

    X, y, metadata, counts = load_modeling_data(source)

    assert list(X.columns) == list(INPUT_FEATURES)
    assert list(y.columns) == list(TARGETS)
    assert metadata["case_id"].tolist() == ["good"]
    assert counts["modeling_rows"] == 1


def test_suspect_rows_can_be_included(tmp_path):
    frame = pd.DataFrame([_row("good"), _row("suspect", mesh_suspect=True)])
    source = tmp_path / "sample.csv"
    frame.to_csv(source, index=False)

    X, _, _, counts = load_modeling_data(source, exclude_mesh_suspect=False)

    assert len(X) == 2
    assert counts["mesh_suspect_rows_excluded"] == 0
