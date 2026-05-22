"""MEMS gyro AI calibration demo.

This package provides:

* Synthetic IMU generation with configurable error sources
* A small PyTorch MLP to predict gyro bias from windowed features
* Drift evaluation via attitude propagation (quat integration)
* Dataset registry for tracking .npz datasets with metadata
"""

__all__ = [
    "dataset",
    "imu_error_models",
    "kinematics",
    "training",
    "evaluation",
    "registry",
]