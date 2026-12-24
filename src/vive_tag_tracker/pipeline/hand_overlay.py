"""Left RGB AprilTag + VIVE closed-loop 3D MANUS hand fitting and RGB overlay."""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from ..core.config import DEFAULT_HAND_CAMERA, rectified_camera, save_json
from ..core.fisheye import project_ds
from ..core.fisheye import rays_ds as rays_ds
from ..hands.rigid import BONES as BONES
from ..hands.rigid import HandExtrinsic, transform_hand_to_tag
from ..tracking.fisheye import (
    DEFAULT_LEFT_TAG_ID,
    DEFAULT_RIGHT_TAG_ID,
    detect_fisheye_tags,
    load_tag_detections,
)
from ..tracking.fisheye import DEFAULT_TAG_BLACK_EDGE_M as DEFAULT_TAG_BLACK_EDGE_M
from ..tracking.trajectory import ContinuousPoseStream, fit_episode_trajectories
from ..visualization.overlay import _draw_hand, _put_text


def fit_and_overlay(
    dataset_root: str | Path,
    output_dir: str | Path,
    detections_json: str | Path | None = None,
    extrinsic: HandExtrinsic = HandExtrinsic(),
    ffmpeg_threads: int = 4,
    camera_stream: str = DEFAULT_HAND_CAMERA,
    *,
    force_flip_y: bool = False,
) -> dict:
    """Fit full-video 3D hands trimmed to valid VIVE duration and export RGB overlay video."""
    t0 = time.time()
    if force_flip_y and camera_stream != "rectified":
        raise ValueError("--flip-y requires the rectified camera")
    mount_camera = rectified_camera() if camera_stream == "rectified" else None
    cv2.setNumThreads(2)
    root = Path(dataset_root).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    ep_dir = root / "data/chunk-000/episode_000000"
    if camera_stream == "rectified":
        from ..data.dataset import camera, frame_times
        from ..data.dataset import video_path as rectified_video_path

        video_path = rectified_video_path(ep_dir)
        k, resolution, _ = camera(ep_dir)
        # Double-Sphere with xi=alpha=0 is exactly the pinhole model. All poses,
        # detections and projected points here stay in the rectified camera frame.
        intrinsics = [0.0, 0.0, k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            actual = (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            if actual != resolution:
                raise ValueError(f"Video resolution {actual} != intrinsics {resolution}")
        finally:
            cap.release()
        img_ts_raw, timestamp_origin = frame_times(ep_dir, count)
    elif camera_stream == "fisheye":
        video_path = (
            root / "videos/chunk-000/observation.images.headband_left_rgb/episode_000000.mp4"
        )
        cal = json.loads((root / "meta/calibrations.jsonl").read_text().splitlines()[0])[
            "calibrations"
        ]["ego_headband"]["camera-camchain"]["cam0"]
        if cal["camera_model"] != "ds":
            raise ValueError(f"Unsupported camera model: {cal['camera_model']}; expected 'ds'")
        intrinsics = cal["intrinsics"]
        img_ts_raw = (
            pq.read_table(
                ep_dir / "observation.images.headband_left_rgb.parquet", columns=["timestamp"]
            )["timestamp"]
            .to_numpy()
            .astype(np.float64)
        )
        timestamp_origin = "fisheye_feature_rows"
    else:
        raise ValueError(f"Unsupported camera stream: {camera_stream}")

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
    idx_hi = np.clip(
        np.searchsorted(hs_ts, np.clip(img_ts, hs_ts[0], hs_ts[-1])), 1, len(hs_ts) - 1
    )
    idx_lo = idx_hi - 1
    w_f = np.clip(
        (img_ts - hs_ts[idx_lo]) / np.maximum(hs_ts[idx_hi] - hs_ts[idx_lo], 1e-9), 0.0, 1.0
    )
    skel_all = np.zeros((len(img_ts), 50, 3), dtype=np.float64)
    for node_i in range(50):
        for axis_i, axis_name in enumerate(("x", "y", "z")):
            arr = hs_tbl[f"node{node_i:02d}_{axis_name}"].to_numpy().astype(np.float64)
            skel_all[:, node_i, axis_i] = (1.0 - w_f) * arr[idx_lo] + w_f * arr[idx_hi]

    if detections_json is not None:
        obs_by_tag, raw_quads = load_tag_detections(Path(detections_json), start_fidx, end_fidx)
    else:
        obs_by_tag, raw_quads = detect_fisheye_tags(
            video_path, intrinsics, start_frame=start_fidx, end_frame=end_fidx
        )

    if camera_stream == "rectified":
        from ..tracking.mount import solve_hands

        _, fitted_t, fitted_status, fit_metrics = solve_hands(
            img_ts,
            [head_s, left_s, right_s],
            obs_by_tag,
            force_flip_y=force_flip_y,
            camera=mount_camera,
        )
    else:
        fitted_t, fitted_status, fit_metrics = fit_episode_trajectories(
            img_ts, head_s, left_s, right_s, obs_by_tag
        )
    pts_tag_l, ref_tag_l = transform_hand_to_tag(skel_all[:, :25, :], True, extrinsic)
    pts_tag_r, ref_tag_r = transform_hand_to_tag(skel_all[:, 25:, :], False, extrinsic)

    pts_cam_l = (
        np.einsum("nij,nkj->nki", fitted_t[0][:, :3, :3], pts_tag_l) + fitted_t[0][:, None, :3, 3]
    )
    pts_cam_r = (
        np.einsum("nij,nkj->nki", fitted_t[5][:, :3, :3], pts_tag_r) + fitted_t[5][:, None, :3, 3]
    )
    ref_cam_l = np.einsum("nij,nj->ni", fitted_t[0][:, :3, :3], ref_tag_l) + fitted_t[0][:, :3, 3]
    ref_cam_r = np.einsum("nij,nj->ni", fitted_t[5][:, :3, :3], ref_tag_r) + fitted_t[5][:, :3, 3]

    np.savez_compressed(
        out / "fitted_hand_trajectories.npz",
        timestamp=img_ts,
        source_frame_index=np.arange(start_fidx, end_fidx + 1),
        camera_stream=camera_stream,
        projection_intrinsics=np.asarray(intrinsics),
        hand_pixel_left=np.stack([project_ds(p, intrinsics)[0] for p in pts_cam_l]),
        hand_pixel_right=np.stack([project_ds(p, intrinsics)[0] for p in pts_cam_r]),
        d_mcp_mm=extrinsic.d_mcp_mm,
        dy_mm=extrinsic.dy_mm,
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
                    cv2.polylines(
                        frame, [np.rint(quad).astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA
                    )
            hands_draw = sorted(
                [
                    (
                        float(np.mean(pts_cam_l[idx, :, 2])),
                        fitted_t[0][idx],
                        pts_cam_l[idx],
                        ref_cam_l[idx],
                        fitted_status[0][idx],
                        True,
                    ),
                    (
                        float(np.mean(pts_cam_r[idx, :, 2])),
                        fitted_t[5][idx],
                        pts_cam_r[idx],
                        ref_cam_r[idx],
                        fitted_status[5][idx],
                        False,
                    ),
                ],
                key=lambda item: item[0],
                reverse=True,
            )
            for _, t_ct, p_c, r_c, st_s, is_l in hands_draw:
                if st_s == "GAP":
                    continue
                _draw_hand(frame, t_ct, p_c, r_c, st_s, is_l, intrinsics)

            st_l, st_r = str(fitted_status[0][idx]), str(fitted_status[5][idx])
            _put_text(
                frame,
                f"Frame {idx + 1}/{n_frames}  t={idx / fps:.2f}s",
                (25, 36),
                (255, 255, 255),
                0.66,
            )
            _put_text(
                frame,
                f"Left (ID0): {st_l}",
                (400, 36),
                (100, 255, 100) if st_l == "TAG_OBSERVED" else (255, 220, 100),
                0.62,
            )
            _put_text(
                frame,
                f"Right (ID5): {st_r}",
                (760, 36),
                (100, 255, 100) if st_r == "TAG_OBSERVED" else (255, 220, 100),
                0.62,
            )
            _put_text(
                frame,
                f"Universal Extrinsic (1:1 Raw MANUS): dy=-{extrinsic.dy_mm:.1f}mm | d_mcp={extrinsic.d_mcp_mm:.1f}mm",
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
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_mp4),
            "-c:v",
            "libx264",
            "-threads",
            str(ffmpeg_threads),
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ],
        check=True,
    )
    tmp_mp4.unlink()

    summary = {
        "episode": root.name,
        "camera_stream": camera_stream,
        "camera_model": "pinhole" if camera_stream == "rectified" else "ds",
        "projection_intrinsics": list(map(float, intrinsics)),
        "timestamp_mapping": timestamp_origin,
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
        "universal_extrinsic": asdict(extrinsic),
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
    camera_stream: str = DEFAULT_HAND_CAMERA,
    *,
    force_flip_y: bool = False,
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
                camera_stream,
                force_flip_y=force_flip_y,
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
