"""Create compact, machine-readable data-quality reports."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from subsea_ml.config import RAW_DATA_PATH, REPORT_DIR  # noqa: E402
from subsea_ml.data import load_modeling_data, load_raw_data  # noqa: E402


def main() -> None:
    frame = load_raw_data(RAW_DATA_PATH)
    _, _, _, filter_counts = load_modeling_data(RAW_DATA_PATH)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    profile = {
        "source": str(RAW_DATA_PATH.relative_to(PROJECT_ROOT)),
        "sha256": hashlib.sha256(RAW_DATA_PATH.read_bytes()).hexdigest(),
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "duplicate_rows": int(frame.duplicated().sum()),
        "status_counts": {
            str(key): int(value)
            for key, value in frame["status"].value_counts(dropna=False).items()
        },
        "complete_counts": {
            str(key): int(value)
            for key, value in frame["complete"].value_counts(dropna=False).items()
        },
        "mesh_suspect_counts": {
            str(key): int(value)
            for key, value in frame["mesh_suspect"].value_counts(dropna=False).items()
        },
        "filter_counts": filter_counts,
    }
    (REPORT_DIR / "data_profile.json").write_text(
        json.dumps(profile, indent=2), encoding="utf-8"
    )

    missing = pd.DataFrame(
        {
            "column": frame.columns,
            "missing_rows": frame.isna().sum().to_numpy(),
            "missing_fraction": frame.isna().mean().to_numpy(),
            "dtype": frame.dtypes.astype(str).to_numpy(),
            "unique_values": frame.nunique(dropna=False).to_numpy(),
        }
    ).sort_values(["missing_rows", "column"], ascending=[False, True])
    missing.to_csv(REPORT_DIR / "missing_values.csv", index=False)

    print(json.dumps(profile, indent=2))
    print("\nWrote reports/data_profile.json and reports/missing_values.csv")


if __name__ == "__main__":
    main()
