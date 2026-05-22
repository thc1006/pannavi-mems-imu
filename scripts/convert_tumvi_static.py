#!/usr/bin/env python3
"""Convert TUM-VI static IMU ROS bag to NPZ format.

The TUM-VI static calibration sequences contain only IMU data (no MoCap).
This converter extracts gyroscope and accelerometer measurements for Allan variance analysis.

Usage:
    python scripts/convert_tumvi_static.py \
        --bag data/tumvi_static/dataset-calib-imu1_512_16.bag \
        --output data/tumvi_static_imu.npz

BMI160 IMU:
- Sample rate: 200 Hz
- Gyroscope range: ±2000 deg/s
- Accelerometer range: ±16 g
- Topic: /imu0
"""
import argparse
import struct
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader


def convert_tumvi_static_bag(bag_path: Path, output_path: Path):
    """Convert TUM-VI static ROS bag to NPZ format.

    Args:
        bag_path: Path to .bag file
        output_path: Path to output .npz file
    """
    print(f"Reading ROS bag: {bag_path}")

    # Lists to accumulate data
    timestamps = []
    omega_meas = []
    acc_meas = []

    with Reader(bag_path) as reader:
        # Find IMU topic
        imu_topic = None
        for conn in reader.connections:
            if 'imu0' in conn.topic:
                imu_topic = conn.topic
                print(f"Found IMU topic: {imu_topic}")
                break

        if imu_topic is None:
            raise RuntimeError("Could not find /imu0 topic in bag file")

        # Read messages
        n_msgs = 0
        for connection, _timestamp, rawdata in reader.messages():
            if connection.topic == imu_topic:
                # Manual deserialization of ROS1 sensor_msgs/Imu
                offset = 0

                # Header (std_msgs/Header)
                seq, = struct.unpack_from('<I', rawdata, offset)
                offset += 4

                stamp_sec, stamp_nsec = struct.unpack_from('<II', rawdata, offset)
                offset += 8

                frame_id_len, = struct.unpack_from('<I', rawdata, offset)
                offset += 4 + frame_id_len  # Skip frame_id string

                # Skip orientation quaternion (4 doubles)
                offset += 32

                # Skip orientation covariance (9 doubles)
                offset += 72

                # Angular velocity (3 doubles)
                wx, wy, wz = struct.unpack_from('<ddd', rawdata, offset)
                offset += 24

                # Skip angular velocity covariance (9 doubles)
                offset += 72

                # Linear acceleration (3 doubles)
                ax, ay, az = struct.unpack_from('<ddd', rawdata, offset)

                # Extract timestamp
                t_sec = stamp_sec + stamp_nsec * 1e-9
                timestamps.append(t_sec)

                # Extract gyroscope (rad/s)
                omega_meas.append([wx, wy, wz])

                # Extract accelerometer (m/s^2)
                # TUM-VI uses specific force convention [0,0,+g], we need [0,0,-g]
                # So negate all accel components
                acc_meas.append([-ax, -ay, -az])

                n_msgs += 1
                if n_msgs % 10000 == 0:
                    print(f"  Processed {n_msgs} IMU messages...")

    print(f"Total IMU messages: {n_msgs}")

    # Convert to numpy arrays
    t = np.array(timestamps)
    omega_meas = np.array(omega_meas)
    acc_meas = np.array(acc_meas)

    # Normalize timestamps to start at 0
    t = t - t[0]

    # Compute statistics
    duration_hrs = t[-1] / 3600
    sample_rate = len(t) / t[-1]

    print("\nDataset summary:")
    print(f"  Duration: {duration_hrs:.2f} hours ({t[-1]:.1f} seconds)")
    print(f"  Samples: {len(t)}")
    print(f"  Sample rate: {sample_rate:.1f} Hz")
    print(f"  Gyro mean: {omega_meas.mean(axis=0)} rad/s")
    print(f"  Gyro std: {omega_meas.std(axis=0)} rad/s")
    print(f"  Accel mean: {acc_meas.mean(axis=0)} m/s^2")

    # Save NPZ
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        t=t,
        omega_meas=omega_meas,
        acc_meas=acc_meas,
        metadata=np.array({
            'sensor': 'BMI160',
            'sample_rate': sample_rate,
            'duration_hours': duration_hrs,
            'n_samples': len(t),
            'bag_file': str(bag_path.name),
        })
    )
    print(f"\nSaved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bag', required=True, help='Path to TUM-VI static .bag file')
    ap.add_argument('--output', required=True, help='Path to output .npz file')
    args = ap.parse_args()

    convert_tumvi_static_bag(Path(args.bag), Path(args.output))
