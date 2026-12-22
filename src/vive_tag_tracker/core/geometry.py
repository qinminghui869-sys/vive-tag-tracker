"""SE(3) rigid pose helpers: Euler conversion, geodesic rotation angle, and interpolation."""

import numpy as np
from scipy.spatial.transform import Rotation


def poses(values, sequence="xyz", degrees=True):
    """Convert [x, y, z, roll, pitch, yaw] rows into 4x4 homogeneous transforms."""
    values = np.asarray(values, float)
    out = np.full((len(values), 4, 4), np.nan)
    ok = np.isfinite(values).all(axis=1)
    if ok.any():
        out[ok] = np.eye(4)
        out[ok, :3, 3] = values[ok, :3]
        out[ok, :3, :3] = Rotation.from_euler(sequence, values[ok, 3:], degrees=degrees).as_matrix()
    return out


def angle(a, b):
    """Return geodesic rotation angle(s) in degrees between rotation matrices a and b."""
    delta = np.swapaxes(a, -1, -2) @ b
    return np.degrees(np.arccos(np.clip((np.trace(delta, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def blend(a, b, fraction):
    """Interpolate rigid transforms with linear translation and geodesic rotation."""
    f = np.asarray(fraction, float)
    single = a.ndim == 2
    if single:
        a, b, f = a[None], b[None], f[None]
    out = np.repeat(np.eye(4)[None], len(a), axis=0)
    out[:, :3, 3] = (1 - f[:, None]) * a[:, :3, 3] + f[:, None] * b[:, :3, 3]
    delta = Rotation.from_matrix(np.swapaxes(a[:, :3, :3], 1, 2) @ b[:, :3, :3]).as_rotvec()
    out[:, :3, :3] = a[:, :3, :3] @ Rotation.from_rotvec(delta * f[:, None]).as_matrix()
    return out[0] if single else out
