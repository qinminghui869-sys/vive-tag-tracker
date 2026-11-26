"""Read L3 streams, rectified intrinsics and timestamp mappings."""

from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml

from .config import digest
from .geometry import SourceTrajectory, poses

VIDEO_KEY = "observation.images.headband_left_rgb_rectified"
TARGETS = [
    "observation.left_wrist_pose",
    "observation.right_wrist_pose",
    "action",
    "observation.state",
    "observation.hand_left_points",
    "observation.hand_right_points",
]


def episodes(root):
    root = Path(root).resolve()
    if root.name.startswith("episode_") and (root / "observation.left_wrist_pose.parquet").exists():
        return [root]
    return sorted(root.glob("**/data/chunk-*/episode_*"))


def dataset_root(episode):
    return Path(episode).resolve().parents[2]


def video_path(episode):
    p = Path(episode)
    return dataset_root(p) / "videos" / p.parent.name / VIDEO_KEY / (p.name + ".mp4")


def camera(episode):
    r = dataset_root(episode)
    doc = yaml.safe_load((r / "calibrations/rectify_params.yaml").read_text())
    c = doc.get("cameras", {}).get("headband_left_rgb_rectified")
    if c:
        fx, fy, cx, cy = c["intrinsics"]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
        resolution = c["resolution"]
    else:
        k = np.array(doc["P1"], float)[:, :3]
        resolution = doc["resolution"]
    if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid rectified intrinsics")
    return k, tuple(resolution), doc


def frame_times(episode, frame_count):
    """Rectified feature timestamps are authoritative; map source rows only if necessary."""
    e = Path(episode)
    p = e / (VIDEO_KEY + ".parquet")
    t = pq.read_table(p, columns=["timestamp"])["timestamp"].to_numpy().astype(float)
    if len(t) == frame_count:
        origin = "rectified_feature_rows"
    else:
        mapping = dataset_root(e) / "calibrations/frame_mapping.parquet"
        if not mapping.exists():
            raise ValueError(
                f"Video has {frame_count} frames, timestamp table {len(t)}; no frame mapping"
            )
        m = pq.read_table(mapping).to_pydict()
        ix = np.array(m["frame_index"])
        src = np.array(m["left_source_index"])
        if len(ix) != frame_count or not np.array_equal(ix, np.arange(frame_count)):
            raise ValueError("Frame mapping does not describe this video")
        source = pq.read_table(
            e / "observation.images.headband_left_rgb.parquet", columns=["timestamp"]
        )["timestamp"].to_numpy()
        if np.any(src < 0) or np.any(src >= len(source)):
            raise ValueError("Frame mapping index outside source timestamps")
        t = source[src].astype(float)
        origin = "explicit_left_source_index"
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Nonmonotonic/invalid image timestamps")
    return t, origin


def stream(episode, side, config):
    name = "observation.head_pose" if side == "head" else f"observation.{side}_wrist_pose"
    table = pq.read_table(Path(episode) / (name + ".parquet"))
    ts = table["timestamp"].to_numpy().astype(float)
    values = np.column_stack([table[c].to_numpy() for c in ["x", "y", "z", "roll", "pitch", "yaw"]])
    matrices = poses(values, config["pose"]["sequence"], config["pose"]["degrees"])
    resets = [] if side == "head" else config["devices"][side]["reset_timestamps_s"]
    return SourceTrajectory(ts, matrices, config["thresholds"], resets)


def binding(episode):
    e = Path(episode).resolve()
    paths = [e / (n + ".parquet") for n in TARGETS + ["observation.head_pose", VIDEO_KEY]]
    paths += [dataset_root(e) / "calibrations/rectify_params.yaml"]
    mapping = dataset_root(e) / "calibrations/frame_mapping.parquet"
    if mapping.exists():
        paths.append(mapping)
        source_timestamps = e / "observation.images.headband_left_rgb.parquet"
        if source_timestamps.exists():
            paths.append(source_timestamps)
    v = video_path(e)
    return {
        "episode": str(e),
        "files": {str(p.relative_to(dataset_root(e))): digest(p) for p in paths if p.exists()},
        "video": {"path": str(v), "bytes": v.stat().st_size, "sha256": digest(v)},
    }


def inspect(root, config):
    rows = []
    found = episodes(root)
    if not found:
        raise ValueError("No supported L3 episodes found")
    for e in found:
        row = {"episode": str(e), "errors": [], "streams": {}}
        try:
            k, resolution, _ = camera(e)
            cap = cv2.VideoCapture(str(video_path(e)))
            if not cap.isOpened():
                raise ValueError("Cannot open rectified video")
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            actual = (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            cap.release()
            if actual != resolution:
                raise ValueError(f"Video resolution {actual} != intrinsics {resolution}")
            t, origin = frame_times(e, count)
            row.update(
                video_frames=count,
                resolution=list(resolution),
                timestamp_mapping=origin,
                video_time_range_s=[float(t[0]), float(t[-1])],
            )
            for side in ["left", "right", "head"]:
                s = stream(e, side, config)
                row["streams"][side] = {
                    "rows": len(s.original_times),
                    "finite_pose_rows": int(
                        np.isfinite(s.original_matrices).all(axis=(1, 2)).sum()
                    ),
                    "duplicate_timestamps": s.duplicate_count,
                    "reset_boundaries_s": s.boundaries.tolist(),
                    "max_valid_gap_s": float(np.diff(s.t).max()) if len(s.t) > 1 else None,
                }
            for name in TARGETS:
                p = e / (name + ".parquet")
                if not p.exists():
                    row["errors"].append(f"Missing {name}")
        except (ValueError, KeyError, OSError) as error:
            row["errors"].append(str(error))
        rows.append(row)
    return {
        "schema_version": 1,
        "root": str(Path(root).resolve()),
        "episodes": rows,
        "episode_count": len(rows),
        "error_count": sum(bool(r["errors"]) for r in rows),
    }
