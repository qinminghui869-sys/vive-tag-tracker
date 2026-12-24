"""Rectified-camera wrist repair with independent position and attitude corrections."""

import numpy as np
from scipy.ndimage import median_filter

from ..core.geometry import blend

ALGORITHM = "fixed_mount_v2"
HANDS = (("left", 0), ("right", 5))
REVIEW_BELOW = 10
MAX_OFFSET_DEVIATION_M = 0.12
FREEZE_S = 0.100
RECOVERY_S = 0.045


def _alignment(observed, tracked):
    """Project the component-wise median relative rotation onto SO(3)."""
    relative = observed @ tracked.transpose(0, 2, 1)
    u, _, vt = np.linalg.svd(np.median(relative, axis=0))
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def _bridge_freezes(times, poses):
    """Interpolate exact repeated poses only when tracking resumes."""
    fixed = poses.copy()
    still = (np.diff(poses, axis=0) == 0).all(axis=(1, 2))
    runs = np.flatnonzero(np.diff(np.r_[False, still, False])).reshape(-1, 2)
    intervals = []
    for start, stop in runs:
        if times[stop] - times[start] < FREEZE_S or stop == len(times) - 1:
            continue
        end = min(len(times) - 1, np.searchsorted(times, times[stop] + RECOVERY_S))
        weights = (times[start:end] - times[start]) / (times[end] - times[start])
        shape = (len(weights), 4, 4)
        fixed[start:end] = blend(
            np.broadcast_to(poses[start], shape), np.broadcast_to(poses[end], shape), weights
        )
        intervals.append([float(times[start]), float(times[end])])
    return fixed, intervals


def _offsets(times, points, query):
    return np.column_stack([np.interp(query, times, col) for col in points.T])


def _repair(native, fixed, times, visual, alignment):
    xyz = fixed[:, :3, 3]
    delta = visual - _offsets(native, xyz, times)
    keep = np.linalg.norm(delta - np.median(delta, axis=0), axis=1) <= MAX_OFFSET_DEVIATION_M
    if not keep.any():
        raise ValueError("UNANCHORED: no consistent wrist observations")
    # Interpolating offsets preserves all motion between the two visual anchors.
    offsets = median_filter(delta[keep], size=(3, 1), mode="nearest")
    xyz += _offsets(times[keep], offsets, native)
    fixed[:, :3, :3] = alignment @ fixed[:, :3, :3]
    return keep


def fit_delta(ts, head, left, right, observations, *, camera, wrist_tag):
    world_camera = head.sample(ts) @ camera
    camera_world = np.linalg.inv(world_camera)
    solution = dict(dt=0.0, time=ts, world_camera=world_camera)
    metrics = dict(
        algorithm=ALGORITHM,
        dt_offset_ms=0.0,
        T_head_rectified_camera=camera.tolist(),
        sides={},
    )
    fit, status = {}, {}
    for (side, tid), stream in zip(HANDS, (left, right), strict=True):
        obs = observations.get(tid, {})
        ids = np.array(sorted(obs), dtype=int)
        if not len(ids):
            raise ValueError(f"{side}: UNANCHORED (no observations)")
        times = ts[ids]
        observed = world_camera[ids] @ np.stack([obs[i] for i in ids]) @ np.linalg.inv(wrist_tag)
        fixed, intervals = _bridge_freezes(stream.t, stream.m)
        tracked = stream.sample(times, poses=fixed)
        alignment = _alignment(observed[:, :3, :3], tracked[:, :3, :3])
        keep = _repair(stream.t, fixed, times, observed[:, :3, 3], alignment)
        # Encode the independent corrections in the native-rate exporter format.
        solution[side] = (stream.t, fixed @ np.linalg.inv(stream.m), wrist_tag)
        fit[tid] = camera_world @ stream.sample(ts, poses=fixed) @ wrist_tag
        status[tid] = np.full(len(ts), "VIVE_PROPAGATED", dtype="<U20")
        status[tid][ids[keep]] = "TAG_OBSERVED"
        count = int(keep.sum())
        metrics["sides"][side] = dict(
            tag_id=tid,
            raw_tag_frames=len(ids),
            inlier_tag_frames=count,
            sparse_anchors=count < REVIEW_BELOW,
            rejected_outliers=len(ids) - count,
            vive_propagated_frames=len(ts) - count,
            total_fitted_frames=len(ts),
            freeze_intervals_s=intervals,
            attitude_alignment=alignment.tolist(),
        )
    return solution, fit, status, metrics
