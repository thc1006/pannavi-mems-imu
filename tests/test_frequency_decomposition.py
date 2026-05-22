import numpy as np

from mems_ai_calibration.preprocessing.frequency_decomposition import (
    laplacian_pyramid_features,
)


def test_laplacian_pyramid_shape():
    x = np.linspace(0, 1, 100, dtype=np.float64)
    x = np.stack([x, x * 2, x * 3], axis=1)
    features = laplacian_pyramid_features(x, levels=2, sigma=1.0)
    assert features.shape == (100, 9)


def test_laplacian_reconstruction_close():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 3))
    features = laplacian_pyramid_features(x, levels=2, sigma=1.0)
    bands = np.split(features, 3, axis=1)
    recon = bands[0] + bands[1] + bands[2]
    np.testing.assert_allclose(recon, x, atol=1e-6)


def test_laplacian_invalid_levels():
    x = np.zeros((10, 3))
    with np.testing.assert_raises(ValueError):
        laplacian_pyramid_features(x, levels=0, sigma=1.0)
