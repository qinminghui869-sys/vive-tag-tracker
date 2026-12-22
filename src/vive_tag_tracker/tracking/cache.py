"""Load rectified left RGB camera stream and cache AprilTag observations."""

import json
from pathlib import Path

import cv2

from ..data.dataset import VIDEO_KEY, frame_times
from ..data.dataset import camera as rectified_camera
from ..data.dataset import video_path as rectified_video_path
from .fisheye import detect_fisheye_tags, load_tag_detections

EP = Path("data/chunk-000/episode_000000")
RGB = VIDEO_KEY


def camera(root):
    """Return rectified left RGB video path and pinhole-equivalent DS intrinsics."""
    episode = Path(root) / EP
    video = rectified_video_path(episode)
    k, resolution, _ = rectified_camera(episode)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        actual = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        if actual != resolution:
            raise ValueError(f"Video resolution {actual} != intrinsics {resolution}")
    finally:
        cap.release()
    # Double-Sphere with xi=alpha=0 is mathematically identical to pinhole projection.
    intrinsics = [0.0, 0.0, float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])]
    return video, intrinsics


def timestamps(root):
    """Return rectified frame timestamps aligned with the rectified left RGB video."""
    episode = Path(root) / EP
    video = rectified_video_path(episode)
    if video.is_file():
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video}")
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        ts, _ = frame_times(episode, count)
        return ts
    import pyarrow.parquet as pq

    return pq.read_table(episode / (RGB + ".parquet"), columns=["timestamp"])[
        "timestamp"
    ].to_numpy()


def observations(root, path=None):
    if path is not None and path.exists():
        return load_tag_detections(path)
    cv2.setNumThreads(2)
    obs, quads = detect_fisheye_tags(*camera(root))
    if path is None:
        return obs, quads
    rows = []
    for i, items in quads.items():
        detections = []
        for tid, uv in items:
            d = dict(id=tid, corners_px=uv.tolist())
            if i in obs.get(tid, {}):
                d["T_camera_tag"] = obs[tid][i].tolist()
            detections.append(d)
        rows.append(dict(frame_index=i, detections=detections))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    return obs, quads
