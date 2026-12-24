"""Metric depth sensor model shared by simulated camera backends."""
from __future__ import annotations
import numpy as np


class DepthSensor:
    """Normalize simulated depth to metres with zero for invalid pixels."""
    def __init__(self, seed=0):
        self.seed = int(seed)
        self.frame = 0

    def isaac_batch(self, images, pool):
        # Count each image once, independent of the order workers finish.
        futures = {}
        for camera, depth in images.items():
            sensor = DepthSensor(self.seed)
            sensor.frame = self.frame
            self.frame += 1
            futures[camera] = pool.submit(sensor.apply, depth, camera, "isaac")
        return {key: task.result() for key, task in futures.items()}

    def apply(self, depth, camera, model="stereo"):
        """Return clean metric depth without synthetic stochastic degradation."""
        a = np.asarray(depth, dtype=np.float32)
        if a.ndim == 3:
            a = a[..., 0]
        if a.ndim != 2:
            raise ValueError(f"Unexpected depth shape for {camera}: {a.shape}")
        out = np.ascontiguousarray(a, dtype=np.float32).copy()
        valid = np.isfinite(out) & (out > 0.02) & (out < 8.0)
        if model != "isaac":
            out[valid] = np.round(out[valid] * 1000.0) / 1000.0
        out[~valid] = 0.0
        self.frame += 1
        return out
