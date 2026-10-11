"""Data loading and quality filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import INPUT_FEATURES, RAW_DATA_PATH, TARGETS


def load_raw_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the source CSV without altering its values."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    return pd.read_csv(source)


def _require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def _boolean_flag(series: pd.Series, *, missing_value: bool) -> pd.Series:
    """Normalize CSV boolean values without relying on object downcasting."""

    normalized = series.astype("string").str.strip().str.lower()
    return normalized.eq("true").fillna(missing_value).astype(bool)


def load_modeling_data(
    path: str | Path = RAW_DATA_PATH,
    *,
    exclude_mesh_suspect: bool = True,
    exclude_over_table: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Return model inputs, targets, row metadata, and filter counts.

    The source table stays unchanged. Filtering is explicit and happens only
    in memory. Rows must be complete successful simulations with finite input
    features and target values.
    """

    frame = load_raw_data(path)
    required = [
        *INPUT_FEATURES,
        *TARGETS,
        "case_id",
        "status",
        "complete",
        "mesh_suspect",
        "over_table",
    ]
    _require_columns(frame, required)

    mask = frame["status"].eq("ok") & frame["complete"].eq(True)
    counts = {
        "source_rows": int(len(frame)),
        "failed_or_incomplete_rows": int((~mask).sum()),
    }

    if exclude_mesh_suspect:
        suspect = _boolean_flag(frame["mesh_suspect"], missing_value=True)
        counts["mesh_suspect_rows_excluded"] = int((mask & suspect).sum())
        mask &= ~suspect
    else:
        counts["mesh_suspect_rows_excluded"] = 0

    if exclude_over_table:
        over_table = _boolean_flag(frame["over_table"], missing_value=True)
        counts["over_table_rows_excluded"] = int((mask & over_table).sum())
        mask &= ~over_table
    else:
        counts["over_table_rows_excluded"] = 0

    numeric_columns = [*INPUT_FEATURES, *TARGETS]
    finite = np.isfinite(frame[numeric_columns].to_numpy(dtype=float)).all(axis=1)
    counts["non_finite_rows_excluded"] = int((mask & ~finite).sum())
    mask &= finite

    clean = frame.loc[mask].copy()
    counts["modeling_rows"] = int(len(clean))
    if clean.empty:
        raise ValueError("No rows remain after the quality filters.")

    X = clean.loc[:, list(INPUT_FEATURES)].astype(float)
    y = clean.loc[:, list(TARGETS)].astype(float)
    metadata_columns = [
        column
        for column in ("case_id", "block", "design", "schedule")
        if column in clean.columns
    ]
    metadata = clean.loc[:, metadata_columns].copy()
    return X, y, metadata, counts
