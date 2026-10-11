"""End-to-end baseline training."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    FIGURE_DIR,
    MODEL_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REPORT_DIR,
    TARGETS,
    TEST_SIZE,
)
from .data import load_modeling_data
from .evaluation import regression_metrics, save_prediction_plot
from .models import baseline_models


def train_baselines(
    data_path: str | Path = RAW_DATA_PATH,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    exclude_mesh_suspect: bool = True,
    exclude_over_table: bool = True,
    model_dir: str | Path = MODEL_DIR,
    report_dir: str | Path = REPORT_DIR,
    figure_dir: str | Path = FIGURE_DIR,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fit every baseline model and save reproducible test artifacts."""

    X, y, metadata, counts = load_modeling_data(
        data_path,
        exclude_mesh_suspect=exclude_mesh_suspect,
        exclude_over_table=exclude_over_table,
    )

    train_indices, test_indices = train_test_split(
        range(len(X)),
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    model_path = Path(model_dir)
    report_path = Path(report_dir)
    figure_path = Path(figure_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    report_path.mkdir(parents=True, exist_ok=True)
    figure_path.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []

    for target in TARGETS:
        y_train = y[target].iloc[train_indices]
        y_test = y[target].iloc[test_indices]
        target_predictions = {}

        for model_name, estimator in baseline_models(random_state).items():
            estimator.fit(X_train, y_train)
            predicted = estimator.predict(X_test)
            target_predictions[model_name] = predicted

            scores = regression_metrics(y_test, predicted)
            metric_rows.append(
                {
                    "target": target,
                    "model": model_name,
                    "train_rows": len(train_indices),
                    "test_rows": len(test_indices),
                    **scores,
                }
            )

            output_model = model_path / f"{target}__{model_name}.joblib"
            joblib.dump(estimator, output_model)

            model_predictions = metadata.iloc[test_indices].reset_index(drop=True)
            model_predictions["target"] = target
            model_predictions["model"] = model_name
            model_predictions["actual"] = y_test.to_numpy()
            model_predictions["predicted"] = predicted
            prediction_rows.append(model_predictions)

        save_prediction_plot(
            y_test,
            target_predictions,
            target,
            figure_path / f"{target}__predicted_vs_actual.png",
        )

    metrics = pd.DataFrame(metric_rows).sort_values(["target", "rmse"])
    metrics.to_csv(report_path / "baseline_metrics.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        report_path / "test_predictions.csv", index=False
    )
    return metrics, counts
