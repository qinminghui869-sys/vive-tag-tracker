from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..core.config import template
from ..core.fisheye import project_ds, rays_ds
from ..tracking.detection import detector, solve_device

DEFAULT_TAG_BLACK_EDGE_M = 0.028
DEFAULT_LEFT_TAG_ID = 0
DEFAULT_RIGHT_TAG_ID = 5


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
