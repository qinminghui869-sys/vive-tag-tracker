"""Read L3 rectified camera video paths, pinhole intrinsics, and frame timestamps."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

VIDEO_KEY = "observation.images.headband_left_rgb_rectified"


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
