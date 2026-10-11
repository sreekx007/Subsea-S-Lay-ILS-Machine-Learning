"""Train all starter regression models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from subsea_ml.config import RAW_DATA_PATH  # noqa: E402
from subsea_ml.training import train_baselines  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--include-mesh-suspect",
        action="store_true",
        help="Include rows flagged mesh_suspect. Not recommended for the first study.",
    )
    parser.add_argument(
        "--include-over-table",
        action="store_true",
        help="Include rows flagged over_table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics, counts = train_baselines(
        args.data,
        test_size=args.test_size,
        random_state=args.random_state,
        exclude_mesh_suspect=not args.include_mesh_suspect,
        exclude_over_table=not args.include_over_table,
    )
    print("Data filters:")
    print(json.dumps(counts, indent=2))
    print("\nTest-set metrics (best RMSE first within each target):")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
