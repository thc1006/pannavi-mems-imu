import numpy as np

from mems_ai_calibration.dataset import NpzDataset, build_features_and_labels


def test_feature_builder_smoke():
    n = 200
    ds = NpzDataset(
        t=np.arange(n) * 0.01,
        omega_true=np.zeros((n, 3), dtype=np.float32),
        omega_meas=np.ones((n, 3), dtype=np.float32) * 0.1,
        acc_true=np.zeros((n, 3), dtype=np.float32),
        temp=np.ones((n,), dtype=np.float32) * 30.0,
        quat_true=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
        bias_true=np.ones((n, 3), dtype=np.float32) * 0.01,
    )

    x, y = build_features_and_labels(ds, window=10, smooth=0.2)
    assert x.shape[0] == y.shape[0]
    assert x.shape[1] == 18
    assert y.shape[1] == 3