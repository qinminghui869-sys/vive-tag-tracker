"""Normalize a single camera's physical tag frames without changing wrist corrections."""

import numpy as np

from ..core.config import rectified_camera
from .delta import HANDS, fit_delta

TAG_Y_M = 0.0315
FLIP = np.diag([-1.0, 1.0, -1.0, 1.0])


def solve_hands(ts, streams, obs, *, force_flip_y=False, camera=None):
    if camera is None:
        camera = rectified_camera()
    physical = FLIP.copy() if force_flip_y else np.eye(4)
    physical[1, 3] = TAG_Y_M
    sol, fit, status, metrics = fit_delta(ts, *streams, obs, camera=camera, wrist_tag=physical)
    for side, tid in HANDS:
        t, a, b = sol[side]
        if force_flip_y:
            sol[side] = (t, a, b @ FLIP)
            fit[tid] = fit[tid] @ FLIP
        metrics["sides"][side].update(
            B_physical=b.tolist(),
            B_wrist_tag=sol[side][2].tolist(),
            mount_y_deg=180 if force_flip_y else 0,
        )
    metrics["camera_stream"] = "rectified"
    return sol, fit, status, metrics
