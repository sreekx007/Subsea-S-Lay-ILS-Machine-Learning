"""Tune a KNN surrogate with particle-swarm optimization."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from subsea_ml.config import RAW_DATA_PATH, REPORT_DIR, TARGETS  # noqa: E402
from subsea_ml.data import load_modeling_data  # noqa: E402
from subsea_ml.pso import optimize_knn_with_pso  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--target", choices=TARGETS, default="peak_strain_pct")
    parser.add_argument("--particles", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X, y, _, counts = load_modeling_data(args.data)
    settings, cv_rmse, history = optimize_knn_with_pso(
        X,
        y[args.target],
        particles=args.particles,
        iterations=args.iterations,
        random_state=args.random_state,
    )
    result = {
        "target": args.target,
        "best_settings": asdict(settings),
        "five_fold_cv_rmse": cv_rmse,
        "best_rmse_by_iteration": history,
        "filter_counts": counts,
        "random_state": args.random_state,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    destination = REPORT_DIR / f"pso_knn__{args.target}.json"
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nWrote {destination.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
