"""A small educational particle-swarm optimizer for KNN settings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class KNNSettings:
    n_neighbors: int
    weights: str
    p: int


def decode_knn_position(position: np.ndarray) -> KNNSettings:
    """Convert a continuous particle position into valid KNN settings."""

    return KNNSettings(
        n_neighbors=int(np.clip(np.rint(position[0]), 2, 40)),
        weights="distance" if position[1] >= 0.5 else "uniform",
        p=int(np.clip(np.rint(position[2]), 1, 2)),
    )


def _cv_rmse(X, y, settings: KNNSettings, random_state: int) -> float:
    estimator = Pipeline(
        [
            ("scale_features", StandardScaler()),
            (
                "regressor",
                KNeighborsRegressor(
                    n_neighbors=settings.n_neighbors,
                    weights=settings.weights,
                    p=settings.p,
                ),
            ),
        ]
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = cross_val_score(
        estimator,
        X,
        y,
        scoring="neg_root_mean_squared_error",
        cv=folds,
        # Serial folds keep this teaching script reliable in notebooks and
        # restricted Windows environments. KNN is fast for this dataset.
        n_jobs=1,
    )
    return float(-scores.mean())


def optimize_knn_with_pso(
    X,
    y,
    *,
    particles: int = 12,
    iterations: int = 15,
    random_state: int = 42,
) -> tuple[KNNSettings, float, list[float]]:
    """Minimize five-fold CV RMSE over KNN hyperparameters.

    Search dimensions are number of neighbours [2, 40], weight mode [0, 1],
    and Minkowski distance power [1, 2]. The implementation is compact for
    teaching purposes and is not intended as a general PSO library.
    """

    if particles < 2 or iterations < 1:
        raise ValueError("PSO needs at least 2 particles and 1 iteration.")

    rng = np.random.default_rng(random_state)
    lower = np.array([2.0, 0.0, 1.0])
    upper = np.array([40.0, 1.0, 2.0])
    positions = rng.uniform(lower, upper, size=(particles, 3))
    velocities = rng.uniform(-0.1, 0.1, size=(particles, 3)) * (upper - lower)

    personal_positions = positions.copy()
    personal_scores = np.full(particles, np.inf)
    global_position = positions[0].copy()
    global_score = float("inf")
    history: list[float] = []
    cache: dict[KNNSettings, float] = {}

    for _ in range(iterations):
        for index, position in enumerate(positions):
            settings = decode_knn_position(position)
            if settings not in cache:
                cache[settings] = _cv_rmse(X, y, settings, random_state)
            score = cache[settings]
            if score < personal_scores[index]:
                personal_scores[index] = score
                personal_positions[index] = position.copy()
            if score < global_score:
                global_score = score
                global_position = position.copy()

        history.append(global_score)
        inertia = 0.72
        cognitive = 1.49 * rng.random((particles, 3))
        social = 1.49 * rng.random((particles, 3))
        velocities = (
            inertia * velocities
            + cognitive * (personal_positions - positions)
            + social * (global_position - positions)
        )
        positions = np.clip(positions + velocities, lower, upper)

    return decode_knn_position(global_position), global_score, history
