"""Rectified-camera wrist repair with independent position and attitude corrections."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..core.geometry import blend

ALGORITHM = "delta_v1"
HANDS = (("left", 0), ("right", 5))
MIN_OBSERVATIONS = 10
MAX_OFFSET_DEVIATION_M = 0.12
FREEZE_S = 0.100
RECOVERY_S = 0.045


def _rotation(vector):
    return Rotation.from_rotvec(vector).as_matrix()


def _wrist_positions(head, camera, tag, lever):
    local = tag[:, :3, 3] + tag[:, :3, :3] @ lever
    in_head = local @ camera[:3, :3].T + camera[:3, 3]
    return head[:, :3, 3] + np.einsum("nij,nj->ni", head[:, :3, :3], in_head)


def _calibrate(samples):
    """Fit one camera and two mounts. Separate origin biases absorb tracker offsets."""
    initial = np.zeros(30)
    # Each hand has four 3-vectors: lever, attitude alignment, origin bias, mount.
    origins = initial[6:].reshape(2, 4, 3)[:, 2]
    groups = []
    for hand, (head, tag, wrist) in enumerate(samples):
        step = max(1, len(tag) // 180)
        head, tag, wrist = (m[::step] for m in (head, tag, wrist))
        groups.append((head, tag, wrist))
        origins[hand] = np.median(
            _wrist_positions(head, np.eye(4), tag, np.zeros(3)) - wrist[:, :3, 3], axis=0
        )

    def unpack(params):
        camera = np.eye(4)
        camera[:3, :3] = _rotation(params[:3])
        camera[:3, 3] = params[3:6]
        return camera, params[6:].reshape(2, 4, 3)

    def residuals(params):
        camera, mounts = unpack(params)
        errors = []
        for (head, tag, wrist), (lever, axes, origin, mount) in zip(groups, mounts, strict=True):
            observed = head[:, :3, :3] @ camera[:3, :3] @ tag[:, :3, :3]
            align = _rotation(axes)
            position = _wrist_positions(head, camera, tag, lever)
            predicted = wrist[:, :3, 3] @ align.T
            attitude = align @ wrist[:, :3, :3] @ _rotation(mount)
            errors.extend(
                [
                    (position - predicted - origin).ravel(),
                    0.035 * (observed - attitude).ravel(),
                    0.25 * lever,
                ]
            )
        return np.concatenate([*errors, 0.15 * camera[:3, 3]])

    # Per-axis physical bounds on the head-camera and tag-wrist translations.
    limits = np.r_[[np.inf] * 3, [0.2] * 3, np.tile([0.06] * 3 + [np.inf] * 9, 2)]
    result = least_squares(
        residuals, initial, bounds=(-limits, limits), loss="soft_l1", f_scale=0.012, max_nfev=100
    )
    if not result.success:
        raise ValueError(f"Camera calibration failed: {result.message}")
    return unpack(result.x)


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


def _repair(stream, times, visual, alignment):
    native = stream.t
    fixed, intervals = _bridge_freezes(native, stream.m)
    xyz = fixed[:, :3, 3]
    delta = visual - _offsets(native, xyz, times)
    keep = np.linalg.norm(delta - np.median(delta, axis=0), axis=1) <= MAX_OFFSET_DEVIATION_M
    if not keep.any():
        raise ValueError("UNANCHORED: no consistent wrist observations")
    # Interpolating offsets preserves all motion between the two visual anchors.
    offsets = median_filter(delta[keep], size=(3, 1), mode="nearest")
    xyz += _offsets(times[keep], offsets, native)
    fixed[:, :3, :3] = alignment @ fixed[:, :3, :3]
    return fixed, keep, intervals


def fit_delta(ts, head, left, right, observations, *, solution):
    frames, samples = [], []
    for (side, tid), stream in zip(HANDS, (left, right), strict=True):
        obs = observations.get(tid, {})
        ids = np.array(sorted(obs), dtype=int)
        if len(ids) < MIN_OBSERVATIONS:
            raise ValueError(
                f"{side}: UNANCHORED ({len(ids)} observations, need {MIN_OBSERVATIONS})"
            )
        frames.append(ids)
        samples.append(
            (head.sample(ts[ids]), np.stack([obs[i] for i in ids]), stream.sample(ts[ids]))
        )
    camera, mounts = _calibrate(samples)
    world_camera = head.sample(ts) @ camera
    camera_world = np.linalg.inv(world_camera)
    solution.update(dt=0.0, time=ts, world_camera=world_camera)
    metrics = dict(algorithm=ALGORITHM, dt_offset_ms=0.0, T_head_cam=camera.tolist(), sides={})
    fit, status = {}, {}
    for i, ((side, tid), stream) in enumerate(zip(HANDS, (left, right), strict=True)):
        ids = frames[i]
        lever, axes, _, mount = mounts[i]
        wrist_tag = np.eye(4)
        wrist_tag[:3, :3] = _rotation(mount)
        wrist_tag[:3, 3] = -wrist_tag[:3, :3] @ lever
        visual = _wrist_positions(samples[i][0], camera, samples[i][1], lever)
        alignment = _rotation(axes)
        fixed, keep, intervals = _repair(stream, ts[ids], visual, alignment)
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
            rejected_outliers=len(ids) - count,
            vive_propagated_frames=len(ts) - count,
            total_fitted_frames=len(ts),
            freeze_intervals_s=intervals,
            attitude_alignment=alignment.tolist(),
        )
    return fit, status, metrics
