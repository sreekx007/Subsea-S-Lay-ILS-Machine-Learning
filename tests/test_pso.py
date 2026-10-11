import numpy as np

from subsea_ml.pso import decode_knn_position


def test_decode_knn_position_rounds_and_maps_settings():
    settings = decode_knn_position(np.array([3.6, 0.7, 1.8]))

    assert settings.n_neighbors == 4
    assert settings.weights == "distance"
    assert settings.p == 2
