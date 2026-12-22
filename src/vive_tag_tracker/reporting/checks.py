"""Read-back checks independent of the MANUS quaternion implementation."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..data.parquet import verify_table
from ..data.repair import POSE, SIDES, apply, match, read, values
from ..hands.world_points import NAMES, NODES
from ..tracking.cache import camera
from ..visualization.review import FILES


def _load_solution(out):
    with np.load(out / "diagnostics/trajectories.npz") as z:
        sol = {"dt": float(z["dt"])}
        for side in SIDES:
            sol[side] = tuple(z[side + "_" + k] for k in ("time", "A", "B"))
        return sol


def check(root, out, solution=None, check_videos=True):
    skel = read(root, "observation.hand_skeleton")
    skel_times = skel["timestamp"].to_numpy()
    errors = {}
    sol = _load_solution(out) if solution is None else solution
    q = skel_times + sol["dt"]
    for hand, side in enumerate(SIDES):
        key = f"observation.{side}_wrist_pose"
        original = read(root, key)
        wrist = read(out, key)
        verify_table(original, wrist, wrist, POSE)
        t = wrist["timestamp"].to_numpy()
        v = values(wrist, POSE)
        model = sol[side]
        np.testing.assert_allclose(v, apply(model, t, values(original, POSE)), rtol=1e-6, atol=1e-6)
        for name in ("action", "observation.state"):
            before, after = read(root, name), read(out, name)
            cols = [f"{side}_wrist_{c}" for c in POSE]
            verify_table(before, after, after, [f"{s}_wrist_{c}" for s in SIDES for c in POSE])
            raw = values(before, cols)
            times = before["timestamp"].to_numpy()
            idx = match(t, values(original, POSE), times, raw)
            expected = v[idx].copy()
            bad = idx < 0
            if bad.any():
                expected[bad] = apply(model, times[bad], raw[bad])
            np.testing.assert_allclose(values(after, cols), expected, rtol=1e-6, atol=1e-6)
        table = read(out, f"observation.hand_{side}_points")
        for c in ("timestamp", "episode_index"):
            if not table[c].equals(skel[c]):
                raise ValueError(f"{side} points changed {c}")
        pts = values(table, NAMES).reshape(len(q), 21, 3)
        nodes = values(
            skel, [f"node{25 * hand + n:02d}_{a}" for n in range(25) for a in "xyz"]
        ).reshape(len(q), 25, 3)
        forward = nodes[:, 11] - nodes[:, 0]
        forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-12)
        up = np.cross(forward, (nodes[:, 20] - nodes[:, 5]) * (1 - 2 * hand))
        up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
        basis = np.stack([np.cross(up, forward), up, forward], axis=2)
        tag = (nodes[:, NODES] - nodes[:, 11:12]) @ basis + [0, -0.09, 0.035]
        local = tag @ model[2][:3, :3].T + model[2][:3, 3]
        order = np.argsort(t, kind="stable")
        order = order[np.isfinite(t[order])]
        order = order[np.r_[np.diff(t[order]) > 0, True]]
        t, v = t[order], v[order]
        hi = np.clip(np.searchsorted(t, q), 1, len(t) - 1)
        ok = (
            (q >= t[0])
            & (q <= t[-1])
            & ((t[hi] - t[hi - 1] <= 0.03) | (q == t[hi]) | (q == t[hi - 1]))
        )
        finite = np.isfinite(v).all(1)
        ok &= (
            (finite[hi] | (q == t[hi - 1]))
            & (finite[hi - 1] | (q == t[hi]))
            & np.isfinite(local).all((1, 2))
        )
        rot = Slerp(t[finite], Rotation.from_euler("xyz", v[finite, 3:], degrees=True))(q[ok])
        pos = np.stack([np.interp(q[ok], t, v[:, j]) for j in range(3)], axis=1)
        ref = local[ok] @ rot.as_matrix().transpose(0, 2, 1) + pos[:, None]
        np.testing.assert_allclose(pts[ok], ref, atol=2e-6, rtol=0)
        if not np.isnan(pts[~ok]).all():
            raise ValueError("Invalid bracket yielded points")
        errors[side] = float(np.max(np.abs(pts[ok] - ref)))
    if not check_videos:
        return dict(max_coordinate_error_m=errors)
    cap = cv2.VideoCapture(str(camera(root)[0]))
    fps, n = cap.get(5), int(cap.get(7))
    cap.release()
    for name in FILES:
        cap = cv2.VideoCapture(str(out / "videos" / (name + ".mp4")))
        try:
            if abs(cap.get(5) - fps) > 1e-5:
                raise ValueError(f"{name}: fps mismatch")
            count = 0
            while cap.grab():
                count += 1
            if count != n:
                raise ValueError(f"{name}: decoded {count}, expected {n}")
        finally:
            cap.release()
    return dict(decoded_frames_per_video=n, max_coordinate_error_m=errors)
