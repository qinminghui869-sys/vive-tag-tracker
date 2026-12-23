"""Normalize a single camera's physical tag frames without changing wrist corrections."""

import numpy as np
from scipy.spatial.transform import Rotation

from .delta import HANDS, fit_delta

FLIP = np.diag([-1.0, 1.0, -1.0, 1.0])


def direction(rotation):
    """Installation convention B ≈ I. Reject ambiguous orientations instead of flipping IDs."""
    distances = [
        float(np.rad2deg(Rotation.from_matrix(rotation @ c[:3, :3]).magnitude()))
        for c in (np.eye(4), FLIP)
    ]
    return (0 if distances[0] <= 35 else 180 if distances[1] <= 35 else None), distances


def solve_hands(ts, streams, obs, *, force_flip_y=False):
    sol = {}
    fit, status, metrics = fit_delta(ts, *streams, obs, solution=sol)
    for side, tid in HANDS:
        if side not in sol:
            raise ValueError(f"{side}: UNANCHORED")
        t, a, b = sol[side]
        detected, _ = direction(b[:3, :3])
        deg = 180 if force_flip_y else detected
        if deg == 180:
            sol[side] = (t, a, b @ FLIP)
            fit[tid] = fit[tid] @ FLIP
        metrics["sides"][side].update(
            B_physical=b.tolist(),
            B_wrist_tag=sol[side][2].tolist(),
            detected_mount_y_deg=detected,
            mount_y_deg=deg,
        )
    metrics["camera_stream"] = "rectified"
    return sol, fit, status, metrics
