from __future__ import annotations

import numpy as np


def project_ds(points_cam: np.ndarray, intrinsics: list[float] | tuple[float, ...]):
    """Project 3D camera-frame points with the Double-Sphere (ds) fisheye model."""
    xi, alpha, fx, fy, cx, cy = intrinsics
    p = np.asarray(points_cam, dtype=np.float64)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    d = np.linalg.norm(p, axis=1)
    zz = xi * d + z
    denom = alpha * np.sqrt(x * x + y * y + zz * zz) + (1.0 - alpha) * zz
    valid = (z > 0.02) & (denom > 1e-6)
    safe_denom = np.maximum(denom, 1e-9)
    u = np.where(valid, fx * x / safe_denom + cx, np.nan)
    v = np.where(valid, fy * y / safe_denom + cy, np.nan)
    return np.column_stack((u, v)), valid


def rays_ds(uv: np.ndarray, intrinsics: list[float] | tuple[float, ...]) -> np.ndarray:
    """Unproject pixel coordinates to unit bearing rays under the Double-Sphere model."""
    xi, alpha, fx, fy, cx, cy = intrinsics
    uv = np.asarray(uv, dtype=np.float64)
    mx = (uv[:, 0] - cx) / fx
    my = (uv[:, 1] - cy) / fy
    r2 = mx * mx + my * my
    mz = (1.0 - alpha * alpha * r2) / (
        alpha * np.sqrt(1.0 - (2.0 * alpha - 1.0) * r2) + 1.0 - alpha
    )
    scale = (mz * xi + np.sqrt(mz * mz + (1.0 - xi * xi) * r2)) / (mz * mz + r2)
    return np.column_stack((scale * mx, scale * my, scale * mz - xi))
