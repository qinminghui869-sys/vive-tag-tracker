from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..core.geometry import angle, blend
from .fisheye import DEFAULT_LEFT_TAG_ID, DEFAULT_RIGHT_TAG_ID


def _se3_from_vec(vec: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_rotvec(vec[:3]).as_matrix()
    mat[:3, 3] = vec[3:6]
    return mat


class ContinuousPoseStream:
    """Finite SE(3) pose stream supporting SLERP interpolation within its valid time range."""

    def __init__(self, timestamps: np.ndarray, xyz_rpy: np.ndarray):
        good = np.isfinite(timestamps) & np.isfinite(xyz_rpy).all(axis=1)
        t = np.asarray(timestamps[good], dtype=np.float64)
        v = np.asarray(xyz_rpy[good], dtype=np.float64)
        order = np.argsort(t, kind="mergesort")
        t, v = t[order], v[order]
        keep = np.r_[np.diff(t) > 1e-9, True]
        self.t = t[keep]
        v = v[keep]
        if len(self.t) < 2:
            raise ValueError("Pose stream requires at least 2 finite monotonic samples")
        self.m = np.broadcast_to(np.eye(4), (len(self.t), 4, 4)).copy()
        self.m[:, :3, :3] = Rotation.from_euler("xyz", v[:, 3:], degrees=True).as_matrix()
        self.m[:, :3, 3] = v[:, :3]

    def sample(self, query_ts: np.ndarray, *, poses=None) -> np.ndarray:
        q = np.clip(np.asarray(query_ts, dtype=np.float64), self.t[0], self.t[-1])
        hi = np.clip(np.searchsorted(self.t, q), 1, len(self.t) - 1)
        lo = hi - 1
        frac = (q - self.t[lo]) / np.maximum(self.t[hi] - self.t[lo], 1e-9)
        poses = self.m if poses is None else poses
        return blend(poses[lo], poses[hi], frac)


def fit_episode_trajectories(
    img_ts: np.ndarray,
    head_stream: ContinuousPoseStream,
    left_stream: ContinuousPoseStream,
    right_stream: ContinuousPoseStream,
    obs_by_tag: dict[int, dict[int, np.ndarray]],
    *,
    solution=None,
):
    """Calibrate (T_head_cam, B_left, B_right, dt) and propagate tag poses over all frames."""
    sub = []
    for tid, side_idx in ((DEFAULT_LEFT_TAG_ID, 0), (DEFAULT_RIGHT_TAG_ID, 1)):
        items = sorted(obs_by_tag[tid].items())
        step = 1 if len(items) <= 200 else max(1, len(items) // 250)
        for fidx, pose in items[::step]:
            sub.append((fidx, side_idx, pose))
    if len(sub) < 6:
        raise ValueError(f"Insufficient tag observations ({len(sub)}) to calibrate episode")

    fidx_sub = np.array([r[0] for r in sub], dtype=int)
    side_sub = np.array([r[1] for r in sub], dtype=int)
    t_sub = np.array([r[2] for r in sub], dtype=np.float64)

    def residuals(params: np.ndarray) -> np.ndarray:
        t_cam_head = _se3_from_vec(params[0:6])
        b_left = _se3_from_vec(params[6:12])
        b_right = _se3_from_vec(params[12:18])
        dt = float(np.clip(params[18], -0.12, 0.12))
        q_ts = img_ts[fidx_sub] + dt
        head = head_stream.sample(q_ts)
        s_left = left_stream.sample(q_ts)
        s_right = right_stream.sample(q_ts)
        wrist = np.where((side_sub == 0)[:, None, None], s_left, s_right)
        b_side = np.where((side_sub == 0)[:, None, None], b_left, b_right)
        pred = t_cam_head @ np.linalg.inv(head) @ wrist @ b_side
        pos_err = pred[:, :3, 3] - t_sub[:, :3, 3]
        rot_err = (
            Rotation.from_matrix(
                np.swapaxes(t_sub[:, :3, :3], -1, -2) @ pred[:, :3, :3]
            ).as_rotvec()
            * 0.1
        )
        return np.hstack((pos_err, rot_err)).ravel()

    limits = np.r_[np.full(18, np.inf), 0.12]
    res = least_squares(
        residuals,
        np.zeros(19),
        bounds=(-limits, limits),
        loss="soft_l1",
        f_scale=0.015,
        max_nfev=300,
    )
    t_cam_head = _se3_from_vec(res.x[0:6])
    t_head_cam = np.linalg.inv(t_cam_head)
    b_map = {
        DEFAULT_LEFT_TAG_ID: _se3_from_vec(res.x[6:12]),
        DEFAULT_RIGHT_TAG_ID: _se3_from_vec(res.x[12:18]),
    }
    dt_opt = float(np.clip(res.x[18], -0.12, 0.12))

    n_frames = len(img_ts)
    q_all = img_ts + dt_opt
    w_cam_all = head_stream.sample(q_all) @ t_head_cam
    w_cam_inv_all = np.linalg.inv(w_cam_all)
    s_map = {
        DEFAULT_LEFT_TAG_ID: left_stream.sample(q_all),
        DEFAULT_RIGHT_TAG_ID: right_stream.sample(q_all),
    }

    fitted_t: dict[int, np.ndarray] = {}
    fitted_status: dict[int, np.ndarray] = {}
    metrics = {
        "dt_offset_ms": round(dt_opt * 1000.0, 2),
        "T_head_cam": t_head_cam.tolist(),
        "sides": {},
    }

    if solution is not None:
        solution.update(time=q_all, world_camera=w_cam_all, dt=dt_opt)
    for tid, side_name in ((DEFAULT_LEFT_TAG_ID, "left"), (DEFAULT_RIGHT_TAG_ID, "right")):
        p_world_all = s_map[tid] @ b_map[tid]
        obs_dict = obs_by_tag[tid]
        obs_frames = np.array(sorted(obs_dict.keys()), dtype=int)
        if len(obs_frames) == 0:
            fitted_t[tid] = w_cam_inv_all @ p_world_all
            fitted_status[tid] = np.full(n_frames, "UNANCHORED", dtype="<U20")
            continue

        t_obs_arr = np.array([obs_dict[i] for i in obs_frames], dtype=np.float64)
        t_glob = w_cam_inv_all[obs_frames] @ p_world_all[obs_frames]
        pos_err_mm = np.linalg.norm(t_glob[:, :3, 3] - t_obs_arr[:, :3, 3], axis=1) * 1000.0
        rot_err_deg = angle(t_obs_arr[:, :3, :3], t_glob[:, :3, :3])
        pos_gate = max(90.0, float(np.percentile(pos_err_mm, 90)) * 2.3)
        inlier = (pos_err_mm <= pos_gate) & (rot_err_deg <= 25.0)
        if not np.any(inlier):
            inlier = np.ones(len(obs_frames), dtype=bool)
        inlier_frames = obs_frames[inlier]

        a_in = (w_cam_all[inlier_frames] @ t_obs_arr[inlier]) @ np.linalg.inv(
            p_world_all[inlier_frames]
        )
        a_smooth = a_in.copy()
        for k in range(1, len(inlier_frames) - 1):
            if (
                inlier_frames[k] - inlier_frames[k - 1] == 1
                and inlier_frames[k + 1] - inlier_frames[k] == 1
            ):
                mid = blend(a_in[k - 1 : k], a_in[k + 1 : k + 2], np.array([0.5]))[0]
                a_smooth[k] = blend(a_in[k : k + 1], mid[None, ...], np.array([0.35]))[0]

        if len(inlier_frames) == 1:
            a_all = np.broadcast_to(a_smooth[0], (n_frames, 4, 4)).copy()
        else:
            t_in = q_all[inlier_frames]
            q_clamped = np.clip(q_all, t_in[0], t_in[-1])
            hi = np.clip(np.searchsorted(t_in, q_clamped), 1, len(t_in) - 1)
            lo = hi - 1
            frac = np.clip((q_clamped - t_in[lo]) / np.maximum(t_in[hi] - t_in[lo], 1e-9), 0.0, 1.0)
            a_all = blend(a_smooth[lo], a_smooth[hi], frac)

        if solution is not None:
            solution[side_name] = (
                t_in if len(inlier_frames) > 1 else q_all[inlier_frames],
                a_smooth,
                b_map[tid],
            )
        fitted_t[tid] = w_cam_inv_all @ a_all @ p_world_all
        status = np.full(n_frames, "VIVE_PROPAGATED", dtype="<U20")
        status[inlier_frames] = "TAG_OBSERVED"
        fitted_status[tid] = status
        metrics["sides"][side_name] = {
            "tag_id": tid,
            "B_wrist_tag": b_map[tid].tolist(),
            "raw_tag_frames": int(len(obs_frames)),
            "inlier_tag_frames": int(len(inlier_frames)),
            "rejected_outliers": int((~inlier).sum()),
            "vive_propagated_frames": int(n_frames - len(inlier_frames)),
            "total_fitted_frames": int(n_frames),
            "coverage_ratio": 1.0,
            "global_rigid_pos_median_mm": round(float(np.median(pos_err_mm[inlier])), 2),
            "global_rigid_pos_p90_mm": round(float(np.percentile(pos_err_mm[inlier], 90)), 2),
            "global_rigid_rot_median_deg": round(float(np.median(rot_err_deg[inlier])), 2),
        }

    return fitted_t, fitted_status, metrics
