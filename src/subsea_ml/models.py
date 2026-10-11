"""Baseline scikit-learn regressors."""

from __future__ import annotations

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _scaled(regressor):
    return Pipeline([("scale_features", StandardScaler()), ("regressor", regressor)])


def _scale_target(regressor):
    """Train in standardized target space and predict in original units."""

    return TransformedTargetRegressor(
        regressor=regressor,
        transformer=StandardScaler(),
    )


def baseline_models(random_state: int = 42) -> dict[str, object]:
    """Create fresh estimators for a single regression target."""

    return {
        "linear_regression": _scale_target(_scaled(LinearRegression())),
        "ridge_regression": _scale_target(_scaled(Ridge(alpha=1.0))),
        "knn": _scale_target(
            _scaled(KNeighborsRegressor(n_neighbors=7, weights="distance", p=2))
        ),
        "random_forest": _scale_target(
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                max_features=1.0,
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "ann_mlp": _scale_target(
            _scaled(
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    learning_rate_init=1e-3,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=40,
                    max_iter=2_000,
                    random_state=random_state,
                )
            )
        ),
    }
