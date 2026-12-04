"""Fisheye AprilTag + VIVE closed-loop 3D MANUS hand fitting and RGB overlay."""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .config import save_json, template
from .detection import detector, solve_device
from .geometry import angle, blend

BONES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),                   # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8), (8, 9),           # Index
    (0, 10), (10, 11), (11, 12), (12, 13), (13, 14),  # Middle
    (0, 15), (15, 16), (16, 17), (17, 18), (18, 19),  # Ring
    (0, 20), (20, 21), (21, 22), (22, 23), (23, 24),  # Pinky
)

DEFAULT_TAG_BLACK_EDGE_M = 0.028
DEFAULT_LEFT_TAG_ID = 0
DEFAULT_RIGHT_TAG_ID = 5


@dataclass(frozen=True)
class HandExtrinsic:
    """Person-independent universal hand-to-tag extrinsic parameters (millimeters)."""

    dy_mm: float = 90.0
    d_mcp_mm: float = 35.0
    norm_mid_mm: float = 80.0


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
    mz = (1.0 - alpha * alpha * r2) / (alpha * np.sqrt(1.0 - (2.0 * alpha - 1.0) * r2) + 1.0 - alpha)
    scale = (mz * xi + np.sqrt(mz * mz + (1.0 - xi * xi) * r2)) / (mz * mz + r2)
    return np.column_stack((scale * mx, scale * my, scale * mz - xi))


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

    def sample(self, query_ts: np.ndarray) -> np.ndarray:
        q = np.clip(np.asarray(query_ts, dtype=np.float64), self.t[0], self.t[-1])
        hi = np.clip(np.searchsorted(self.t, q), 1, len(self.t) - 1)
        lo = hi - 1
        frac = (q - self.t[lo]) / np.maximum(self.t[hi] - self.t[lo], 1e-9)
        return blend(self.m[lo], self.m[hi], frac)


def detect_fisheye_tags(
    video_path: Path,
    intrinsics: list[float],
    black_edge_m: float = DEFAULT_TAG_BLACK_EDGE_M,
    start_frame: int = 0,
    end_frame: int | None = None,
    thresholds: dict | None = None,
):
    """Detect left (ID 0) and right (ID 5) top AprilTags in a Double-Sphere fisheye video."""
    th = thresholds or template()["thresholds"]
    half = black_edge_m / 2.0
    obj = np.array([[half, 0, half], [-half, 0, half], [-half, 0, -half], [half, 0, -half]], float)
    tags = {
        DEFAULT_LEFT_TAG_ID: {"corners_device_m": obj.tolist()},
        DEFAULT_RIGHT_TAG_ID: {"corners_device_m": obj.tolist()},
    }
    virt_k = np.array([[600.0, 0.0, 0.0], [0.0, 600.0, 0.0], [0.0, 0.0, 1.0]])
    dec = detector()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last = total - 1 if end_frame is None else min(end_frame, total - 1)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    obs: dict[int, dict[int, np.ndarray]] = {DEFAULT_LEFT_TAG_ID: {}, DEFAULT_RIGHT_TAG_ID: {}}
    quads: dict[int, list[tuple[int, np.ndarray]]] = {}
    prev: dict[int, tuple[int, np.ndarray]] = {}

    try:
        for fidx in range(start_frame, last + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video decode failed at frame {fidx}/{total}")
            corners, ids, _ = dec.detectMarkers(frame)
            id_list = [] if ids is None else ids.ravel().tolist()
            rel_idx = fidx - start_frame
            quads[rel_idx] = []
            for tid, quad in zip(id_list, corners):
                if tid not in tags:
                    continue
                uv = quad.reshape(4, 2).astype(np.float64)
                quads[rel_idx].append((int(tid), uv))
                edge = float(np.min(np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1)))
                if edge < th["min_tag_edge_px"] or id_list.count(tid) != 1:
                    continue
                rays = rays_ds(uv, intrinsics)
                z_axis = rays.mean(axis=0)
                z_axis /= np.linalg.norm(z_axis)
                x_axis = np.cross([0.0, 1.0, 0.0], z_axis)
                x_axis /= np.linalg.norm(x_axis)
                y_axis = np.cross(z_axis, x_axis)
                rot = np.column_stack((x_axis, y_axis, z_axis))
                vr = rays @ rot
                image = vr[:, :2] / vr[:, 2:3] * 600.0
                prior = None
                if tid in prev and (fidx - prev[tid][0]) / fps <= th["temporal_max_dt_s"]:
                    prior = prev[tid][1].copy()
                    prior[:3, :3] = rot.T @ prior[:3, :3]
                    prior[:3, 3] = rot.T @ prior[:3, 3]
                pose, _ = solve_device([(tid, image)], tags, virt_k, th, prior)
                if pose is None:
                    continue
                pose[:3, :3] = rot @ pose[:3, :3]
                pose[:3, 3] = rot @ pose[:3, 3]
                reproj, valid = project_ds(obj @ pose[:3, :3].T + pose[:3, 3], intrinsics)
                if not np.all(valid):
                    continue
                err = float(np.sqrt(np.mean(np.sum((reproj - uv) ** 2, axis=1))))
                if err <= th["max_reprojection_px"]:
                    prev[tid] = (fidx, pose.copy())
                    obs[tid][rel_idx] = pose
    finally:
        cap.release()
    return obs, quads


def load_tag_detections(detections_json: Path, start_frame: int = 0, end_frame: int | None = None):
    """Load precomputed AprilTag detections from JSON and slice to [start_frame, end_frame]."""
    records = json.loads(detections_json.read_text())
    obs: dict[int, dict[int, np.ndarray]] = {DEFAULT_LEFT_TAG_ID: {}, DEFAULT_RIGHT_TAG_ID: {}}
    quads: dict[int, list[tuple[int, np.ndarray]]] = {}
    for row in records:
        fidx = int(row["frame_index"])
        if fidx < start_frame or (end_frame is not None and fidx > end_frame):
            continue
        rel_idx = fidx - start_frame
        quads[rel_idx] = []
        for det in row.get("detections", []):
            tid = int(det["id"])
            if "corners_px" in det:
                quads[rel_idx].append((tid, np.asarray(det["corners_px"], dtype=np.float64)))
            if "T_camera_tag" in det and tid in obs:
                obs[tid][rel_idx] = np.asarray(det["T_camera_tag"], dtype=np.float64)
    return obs, quads


def fit_episode_trajectories(
    img_ts: np.ndarray,
    head_stream: ContinuousPoseStream,
    left_stream: ContinuousPoseStream,
    right_stream: ContinuousPoseStream,
    obs_by_tag: dict[int, dict[int, np.ndarray]],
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
            Rotation.from_matrix(np.swapaxes(t_sub[:, :3, :3], -1, -2) @ pred[:, :3, :3]).as_rotvec()
            * 0.1
        )
        return np.hstack((pos_err, rot_err)).ravel()

    res = least_squares(residuals, np.zeros(19), loss="soft_l1", f_scale=0.015, max_nfev=300)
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
    metrics = {"dt_offset_ms": round(dt_opt * 1000.0, 2), "T_head_cam": t_head_cam.tolist(), "sides": {}}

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
            if inlier_frames[k] - inlier_frames[k - 1] == 1 and inlier_frames[k + 1] - inlier_frames[k] == 1:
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


def transform_hand_to_tag(
    skel_25_raw: np.ndarray,
    is_left: bool,
    extrinsic: HandExtrinsic = HandExtrinsic(),
):
    """Map MANUS (N, 25, 3) hand skeleton into Tag frame via universal extrinsic parameters."""
    l_mid = (
        np.linalg.norm(skel_25_raw[:, 12, :] - skel_25_raw[:, 11, :], axis=1)
        + np.linalg.norm(skel_25_raw[:, 13, :] - skel_25_raw[:, 12, :], axis=1)
        + np.linalg.norm(skel_25_raw[:, 14, :] - skel_25_raw[:, 13, :], axis=1)
    )
    raw_mid_m = float(np.median(l_mid))
    if extrinsic.norm_mid_mm > 0:
        scale = (extrinsic.norm_mid_mm / 1000.0) / max(raw_mid_m, 1e-6)
        skel_25 = skel_25_raw * scale
    else:
        scale = 1.0
        skel_25 = skel_25_raw.copy()

    e_fwd = skel_25[:, 11, :] - skel_25[:, 0, :]
    e_fwd /= np.maximum(np.linalg.norm(e_fwd, axis=1, keepdims=True), 1e-12)
    v_lat = (skel_25[:, 20, :] - skel_25[:, 5, :]) if is_left else (skel_25[:, 5, :] - skel_25[:, 20, :])
    e_up = np.cross(e_fwd, v_lat)
    e_up /= np.maximum(np.linalg.norm(e_up, axis=1, keepdims=True), 1e-12)
    e_left = np.cross(e_up, e_fwd)

    d_mcp_m = extrinsic.d_mcp_mm / 1000.0
    dy_m = extrinsic.dy_mm / 1000.0
    p_ref = skel_25[:, 11, :] - d_mcp_m * e_fwd
    r_palm = np.stack((e_left, e_up, e_fwd), axis=1)
    pts_tag = np.einsum("nij,nkj->nki", r_palm, skel_25 - p_ref[:, None, :])
    pts_tag[:, :, 1] -= dy_m

    ref_tag = np.zeros((len(skel_25), 3), dtype=np.float64)
    ref_tag[:, 1] = -dy_m
    return pts_tag, ref_tag, round(raw_mid_m * 1000.0, 2), round(float(scale), 4)


def _put_text(im: np.ndarray, text: str, pos: tuple[int, int], color=(255, 255, 255), scale=0.6):
    cv2.putText(im, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def _draw_hand(frame, t_cam_tag, pts_cam, ref_cam, status, is_left, intrinsics):
    h_img, w_img = frame.shape[:2]
    is_obs = status == "TAG_OBSERVED"
    axis_len = 0.038 if is_obs else 0.028
    tag_pts = np.array([[0, 0, 0], [axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len]], float)
    uv_tag, val_tag = project_ds(tag_pts @ t_cam_tag[:3, :3].T + t_cam_tag[:3, 3], intrinsics)
    uv_ref, val_ref = project_ds(ref_cam[None, :], intrinsics)
    uv_h, val_h = project_ds(pts_cam, intrinsics)
    if np.sum(val_h) < 5:
        return

    palm_idx = [0, 1, 6, 11, 16, 21]
    if np.all(val_h[palm_idx]):
        poly = np.rint(uv_h[palm_idx]).astype(np.int32)
        if np.all((poly[:, 0] >= -200) & (poly[:, 0] < w_img + 200) & (poly[:, 1] >= -200) & (poly[:, 1] < h_img + 200)):
            overlay = frame.copy()
            cv2.fillPoly(overlay, [poly], (210, 190, 0) if is_left else (170, 60, 220), cv2.LINE_AA)
            alpha = 0.16 if is_obs else 0.11
            cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    line_col = ((255, 235, 0) if is_obs else (220, 185, 40)) if is_left else ((210, 65, 255) if is_obs else (180, 95, 225))
    gold_col = (0, 215, 255)
    bone_depths = sorted(
        [(0.5 * (pts_cam[u, 2] + pts_cam[v, 2]), u, v) for u, v in BONES if val_h[u] and val_h[v]],
        reverse=True,
    )
    for _, u, v in bone_depths:
        p1, p2 = tuple(np.rint(uv_h[u]).astype(int)), tuple(np.rint(uv_h[v]).astype(int))
        if max(abs(p1[0]), abs(p1[1]), abs(p2[0]), abs(p2[1])) > 8000:
            continue
        is_ref_bone = (u, v) in ((0, 10), (10, 11))
        lw = 4 if is_ref_bone else 3
        cv2.line(frame, p1, p2, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.line(frame, p1, p2, gold_col if is_ref_bone else line_col, lw, cv2.LINE_AA)

    for idx_n in np.argsort(pts_cam[:, 2])[::-1]:
        if not val_h[idx_n]:
            continue
        pt = tuple(np.rint(uv_h[idx_n]).astype(int))
        if abs(pt[0]) > 8000 or abs(pt[1]) > 8000:
            continue
        if idx_n == 0:
            nc, r_px = (60, 60, 255), 5
        elif idx_n in (4, 9, 14, 19, 24):
            nc, r_px = (120, 255, 120), 5
        elif idx_n in (10, 11):
            nc, r_px = gold_col, 5
        else:
            nc, r_px = (255, 255, 255), 4
        cv2.circle(frame, pt, r_px + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, r_px, nc, -1, cv2.LINE_AA)

    if val_tag[0] and val_ref[0]:
        o_pt, r_pt = tuple(np.rint(uv_tag[0]).astype(int)), tuple(np.rint(uv_ref[0]).astype(int))
        if max(abs(o_pt[0]), abs(o_pt[1]), abs(r_pt[0]), abs(r_pt[1])) < 8000:
            for step_i in range(0, 10, 2):
                a_p = tuple(np.rint(uv_tag[0] + (step_i / 10.0) * (uv_ref[0] - uv_tag[0])).astype(int))
                b_p = tuple(np.rint(uv_tag[0] + ((step_i + 1) / 10.0) * (uv_ref[0] - uv_tag[0])).astype(int))
                cv2.line(frame, a_p, b_p, (0, 255, 100), 2, cv2.LINE_AA)
            cv2.circle(frame, r_pt, 7, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, r_pt, 5, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.drawMarker(frame, r_pt, (0, 0, 0), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)

    if np.all(val_tag):
        o_pt = tuple(np.rint(uv_tag[0]).astype(int))
        if max(abs(o_pt[0]), abs(o_pt[1])) < 8000:
            for j, ac in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0)), 1):
                end_pt = tuple(np.rint(uv_tag[j]).astype(int))
                cv2.arrowedLine(frame, o_pt, end_pt, ac, 3 if is_obs else 2, cv2.LINE_AA, tipLength=0.28)
                if is_obs:
                    _put_text(frame, "XYZ"[j - 1], (end_pt[0] + 4, end_pt[1] - 4), ac, scale=0.5)
            cv2.circle(
                frame,
                o_pt,
                6 if is_obs else 5,
                (255, 255, 255) if is_obs else gold_col,
                -1 if is_obs else 2,
                cv2.LINE_AA,
            )
            if is_obs:
                cv2.circle(frame, o_pt, 8, (0, 0, 0), 2, cv2.LINE_AA)


def fit_and_overlay(
    dataset_root: str | Path,
    output_dir: str | Path,
    detections_json: str | Path | None = None,
    extrinsic: HandExtrinsic = HandExtrinsic(),
    ffmpeg_threads: int = 4,
) -> dict:
    """Fit full-video 3D hands trimmed to valid VIVE duration and export RGB overlay video."""
    t0 = time.time()
    cv2.setNumThreads(2)
    root = Path(dataset_root).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    ep_dir = root / "data/chunk-000/episode_000000"
    video_path = root / "videos/chunk-000/observation.images.headband_left_rgb/episode_000000.mp4"
    cal = json.loads((root / "meta/calibrations.jsonl").read_text().splitlines()[0])[
        "calibrations"
    ]["ego_headband"]["camera-camchain"]["cam0"]
    if cal["camera_model"] != "ds":
        raise ValueError(f"Unsupported camera model: {cal['camera_model']}; expected 'ds'")
    intrinsics = cal["intrinsics"]

    img_ts_raw = pq.read_table(
        ep_dir / "observation.images.headband_left_rgb.parquet", columns=["timestamp"]
    )["timestamp"].to_numpy().astype(np.float64)

    def _load_pose(name: str) -> ContinuousPoseStream:
        tbl = pq.read_table(ep_dir / f"observation.{name}.parquet")
        ts = tbl["timestamp"].to_numpy().astype(np.float64)
        vals = np.column_stack([tbl[c].to_numpy() for c in ("x", "y", "z", "roll", "pitch", "yaw")])
        return ContinuousPoseStream(ts, vals)

    head_s = _load_pose("head_pose")
    left_s = _load_pose("left_wrist_pose")
    right_s = _load_pose("right_wrist_pose")

    vive_t_start = max(float(head_s.t[0]), float(left_s.t[0]), float(right_s.t[0]))
    vive_t_end = min(float(head_s.t[-1]), float(left_s.t[-1]), float(right_s.t[-1]))
    valid_indices = np.flatnonzero((img_ts_raw >= vive_t_start) & (img_ts_raw <= vive_t_end))
    if len(valid_indices) == 0:
        raise ValueError("No overlapping timestamps between RGB video and finite VIVE pose streams")
    start_fidx, end_fidx = int(valid_indices[0]), int(valid_indices[-1])
    img_ts = img_ts_raw[start_fidx : end_fidx + 1]

    hs_tbl = pq.read_table(ep_dir / "observation.hand_skeleton.parquet")
    hs_ts = hs_tbl["timestamp"].to_numpy().astype(np.float64)
    idx_hi = np.clip(np.searchsorted(hs_ts, np.clip(img_ts, hs_ts[0], hs_ts[-1])), 1, len(hs_ts) - 1)
    idx_lo = idx_hi - 1
    w_f = np.clip((img_ts - hs_ts[idx_lo]) / np.maximum(hs_ts[idx_hi] - hs_ts[idx_lo], 1e-9), 0.0, 1.0)
    skel_all = np.zeros((len(img_ts), 50, 3), dtype=np.float64)
    for node_i in range(50):
        for axis_i, axis_name in enumerate(("x", "y", "z")):
            arr = hs_tbl[f"node{node_i:02d}_{axis_name}"].to_numpy().astype(np.float64)
            skel_all[:, node_i, axis_i] = (1.0 - w_f) * arr[idx_lo] + w_f * arr[idx_hi]

    if detections_json is not None:
        obs_by_tag, raw_quads = load_tag_detections(Path(detections_json), start_fidx, end_fidx)
    else:
        obs_by_tag, raw_quads = detect_fisheye_tags(video_path, intrinsics, start_frame=start_fidx, end_frame=end_fidx)

    fitted_t, fitted_status, fit_metrics = fit_episode_trajectories(
        img_ts, head_s, left_s, right_s, obs_by_tag
    )
    pts_tag_l, ref_tag_l, raw_mid_l, scale_l = transform_hand_to_tag(skel_all[:, :25, :], True, extrinsic)
    pts_tag_r, ref_tag_r, raw_mid_r, scale_r = transform_hand_to_tag(skel_all[:, 25:, :], False, extrinsic)

    pts_cam_l = np.einsum("nij,nkj->nki", fitted_t[0][:, :3, :3], pts_tag_l) + fitted_t[0][:, None, :3, 3]
    pts_cam_r = np.einsum("nij,nkj->nki", fitted_t[5][:, :3, :3], pts_tag_r) + fitted_t[5][:, None, :3, 3]
    ref_cam_l = np.einsum("nij,nj->ni", fitted_t[0][:, :3, :3], ref_tag_l) + fitted_t[0][:, :3, 3]
    ref_cam_r = np.einsum("nij,nj->ni", fitted_t[5][:, :3, :3], ref_tag_r) + fitted_t[5][:, :3, 3]

    np.savez_compressed(
        out / "fitted_hand_trajectories.npz",
        timestamp=img_ts,
        d_mcp_mm=extrinsic.d_mcp_mm,
        dy_mm=extrinsic.dy_mm,
        norm_mid_mm=extrinsic.norm_mid_mm,
        scale_left=scale_l,
        scale_right=scale_r,
        T_cam_tag_left=fitted_t[0].astype(np.float32),
        T_cam_tag_right=fitted_t[5].astype(np.float32),
        status_left=fitted_status[0],
        status_right=fitted_status[5],
        hand_cam_left=pts_cam_l.astype(np.float32),
        hand_cam_right=pts_cam_r.astype(np.float32),
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if raw_frames != len(img_ts_raw):
        cap.release()
        raise ValueError(f"Video frame count {raw_frames} != timestamp rows {len(img_ts_raw)}")
    if start_fidx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_fidx)

    tmp_mp4 = out / "overlay_tmp.mp4"
    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError(f"Cannot open output video writer: {tmp_mp4}")

    n_frames = len(img_ts)
    try:
        for idx in range(n_frames):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video read failed at frame {start_fidx + idx}")
            for tid, quad in raw_quads.get(idx, []):
                if tid in (DEFAULT_LEFT_TAG_ID, DEFAULT_RIGHT_TAG_ID):
                    cv2.polylines(frame, [np.rint(quad).astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
            hands_draw = sorted(
                [
                    (float(np.mean(pts_cam_l[idx, :, 2])), fitted_t[0][idx], pts_cam_l[idx], ref_cam_l[idx], fitted_status[0][idx], True),
                    (float(np.mean(pts_cam_r[idx, :, 2])), fitted_t[5][idx], pts_cam_r[idx], ref_cam_r[idx], fitted_status[5][idx], False),
                ],
                key=lambda item: item[0],
                reverse=True,
            )
            for _, t_ct, p_c, r_c, st_s, is_l in hands_draw:
                _draw_hand(frame, t_ct, p_c, r_c, st_s, is_l, intrinsics)

            st_l, st_r = str(fitted_status[0][idx]), str(fitted_status[5][idx])
            _put_text(frame, f"Frame {idx + 1}/{n_frames}  t={idx / fps:.2f}s", (25, 36), (255, 255, 255), 0.66)
            _put_text(frame, f"Left (ID0): {st_l}", (400, 36), (100, 255, 100) if st_l == "TAG_OBSERVED" else (255, 220, 100), 0.62)
            _put_text(frame, f"Right (ID5): {st_r}", (760, 36), (100, 255, 100) if st_r == "TAG_OBSERVED" else (255, 220, 100), 0.62)
            _put_text(
                frame,
                f"Universal Extrinsic: dy=-{extrinsic.dy_mm:.1f}mm | d_mcp={extrinsic.d_mcp_mm:.1f}mm | mid={extrinsic.norm_mid_mm:.1f}mm (L={scale_l:.2f}x R={scale_r:.2f}x)",
                (25, 68),
                (220, 245, 255),
                0.55,
            )
            writer.write(frame)
    finally:
        cap.release()
        writer.release()

    final_mp4 = out / "hand_overlay_rgb.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(tmp_mp4),
            "-c:v", "libx264", "-threads", str(ffmpeg_threads), "-preset", "fast",
            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(final_mp4),
        ],
        check=True,
    )
    tmp_mp4.unlink()

    summary = {
        "episode": root.name,
        "input_video": str(video_path),
        "output_video": str(final_mp4),
        "source_video_frames": raw_frames,
        "frames": n_frames,
        "source_frame_range_inclusive": [start_fidx, end_fidx],
        "trimmed_head_frames": start_fidx,
        "trimmed_tail_frames": raw_frames - 1 - end_fidx,
        "vive_valid_time_range_s": [round(vive_t_start, 4), round(vive_t_end, 4)],
        "output_video_time_range_s": [round(float(img_ts[0]), 4), round(float(img_ts[-1]), 4)],
        "fps": fps,
        "universal_extrinsic": {
            **asdict(extrinsic),
            "raw_manus_middle_phalanx_mm": {"left": raw_mid_l, "right": raw_mid_r},
            "applied_scale_factor": {"left": scale_l, "right": scale_r},
        },
        "calibration_and_propagation": fit_metrics,
        "elapsed_s": round(time.time() - t0, 2),
    }
    save_json(out / "summary.json", summary)
    return summary


def fit_batch(
    dataset_roots: list[str | Path],
    output_root: str | Path,
    detections_root: str | Path | None = None,
    extrinsic: HandExtrinsic = HandExtrinsic(),
    workers: int = 4,
    ffmpeg_threads: int = 4,
) -> dict:
    """Process multiple L3 episodes in parallel and write a consolidated batch_manifest.json."""
    t0 = time.time()
    out_root = Path(output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    roots = [Path(p).resolve() for p in dataset_roots]

    def _det_path(ep_root: Path) -> Path | None:
        if detections_root is None:
            return None
        cand = Path(detections_root) / f"apriltag_test_{ep_root.name}" / "detections.json"
        return cand if cand.exists() else None

    results_by_name: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(roots)))) as pool:
        futs = {
            pool.submit(
                fit_and_overlay,
                ep_root,
                out_root / f"hand_fit_{ep_root.name}",
                _det_path(ep_root),
                extrinsic,
                ffmpeg_threads,
            ): ep_root.name
            for ep_root in roots
        }
        for fut in as_completed(futs):
            results_by_name[futs[fut]] = fut.result()

    ordered = [results_by_name[r.name] for r in roots]
    manifest = {
        "universal_extrinsic": asdict(extrinsic),
        "total_episodes": len(ordered),
        "total_frames": sum(r["frames"] for r in ordered),
        "wall_elapsed_s": round(time.time() - t0, 2),
        "episodes": ordered,
    }
    save_json(out_root / "batch_manifest.json", manifest)
    return manifest
