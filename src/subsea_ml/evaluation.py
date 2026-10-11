"""Regression metrics and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Calculate common metrics in the target's original units."""

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    target_range = float(np.ptp(actual))
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": rmse,
        "nrmse_range": rmse / target_range if target_range > 0 else float("nan"),
    }


def save_prediction_plot(
    y_true,
    predictions: dict[str, np.ndarray],
    target: str,
    output_path: str | Path,
) -> None:
    """Save predicted-versus-actual panels with a perfect-prediction line."""

    actual = np.asarray(y_true, dtype=float)
    model_names = list(predictions)
    n_columns = 2
    n_rows = int(np.ceil(len(model_names) / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(11, 4.5 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    low = min(float(actual.min()), *(float(np.min(p)) for p in predictions.values()))
    high = max(float(actual.max()), *(float(np.max(p)) for p in predictions.values()))

    for axis, name in zip(axes, model_names):
        predicted = np.asarray(predictions[name], dtype=float)
        axis.scatter(actual, predicted, alpha=0.65, s=24)
        axis.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1)
        axis.set_title(name.replace("_", " ").title())
        axis.set_xlabel(f"Actual {target}")
        axis.set_ylabel(f"Predicted {target}")
        axis.grid(alpha=0.2)

    for axis in axes[len(model_names) :]:
        axis.remove()

    figure.suptitle(f"Test predictions: {target}", fontsize=14)
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
