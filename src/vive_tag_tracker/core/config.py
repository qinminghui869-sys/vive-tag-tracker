"""Installation configuration and rigid-transform validation."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 2
DEFAULT_HAND_CAMERA = "rectified"
SIDES = ("left", "right")


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def signature(config):
    encoded = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def transform(value, name="transform"):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name}: expected a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    if not (
        np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        and np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
    ):
        raise ValueError(f"{name}: not a proper rigid transform")
    return matrix


def rectified_camera():
    """Load the rectified left optical frame in head tracker coordinates (metres)."""
    path = Path(os.environ.get("VIVE_CAMERA_CONFIG", "configs/local.camera.json")).expanduser()
    if not path.is_file():
        raise ValueError(f"Camera calibration missing: {path}. Set VIVE_CAMERA_CONFIG.")
    key = "T_head_rectified_camera"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get(key) is None:
        raise ValueError(f"{path}: missing {key}")
    return transform(data[key], key)


def template():
    """Return an uncalibrated installation with one top tag per device."""
    return {
        "schema_version": SCHEMA_VERSION,
        "installation_id": "unmeasured",
        "device": {
            "model": "VIVE Ultimate Tracker",
            "dimensions_lwt_mm": [77, 58.6, 27.3],
            "origin": "housing_bounding_box_center_excluding_removable_base",
            "axes": {"x": "left_right_handed", "y": "away_from_hand", "z": "toward_fingers"},
            "top_patch_mm": [50, 40],
            "edge_clearance_mm": 2.0,
        },
        "pose": {"sequence": "xyz", "degrees": True, "verified": False},
        "camera": {
            "feature": "observation.images.headband_left_rgb_rectified",
            "T_head_camera": None,
            "verified": False,
            "time_offset_s": 0.0,
        },
        "devices": {
            side: {
                "B_source_device": None,
                "calibration_verified": False,
                "tag_time_offset_s": 0.0,
                "reset_timestamps_s": [],
            }
            for side in SIDES
        },
        "tags": [
            {
                "id": tag_id,
                "side": side,
                "enabled": False,
                "black_size_m": 0.028,
                "corners_device_m": None,
                "measured": False,
                "fit_verified": False,
            }
            for side, tag_id in [("left", 0), ("right", 5)]
        ],
        "thresholds": {
            "max_reprojection_px": 2.0,
            "ambiguity_margin_px": 0.5,
            "min_tag_edge_px": 16.0,
            "temporal_rotation_deg": 35.0,
            "temporal_translation_m": 0.15,
            "temporal_max_dt_s": 0.15,
            "anchor_min_frames": 3,
            "anchor_window_s": 0.15,
            "anchor_max_scatter_m": 0.025,
            "anchor_max_scatter_deg": 8.0,
            "normal_gap_s": 0.05,
            "max_extrapolation_s": 0.5,
            "reset_translation_m": 0.3,
            "reset_rotation_deg": 90.0,
            "reset_check_dt_s": 0.1,
        },
    }


def validate(config, measured=False, calibrated=False):
    """Validate geometry; measured/calibrated checks gate production stages."""
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported configuration schema; run init-config for the top-tag layout")
    if config["camera"]["feature"] != "observation.images.headband_left_rgb_rectified":
        raise ValueError("Only rectified headband left RGB is supported")
    if config["pose"]["sequence"] not in ("xyz", "XYZ", "zyx", "ZYX"):
        raise ValueError("Explicit supported Euler sequence required")
    if len(config["tags"]) != 2 or sorted(t["side"] for t in config["tags"]) != list(SIDES):
        raise ValueError("Exactly one top tag per side is required")
    patch = np.asarray(config["device"]["top_patch_mm"], dtype=float)
    margin = float(config["device"]["edge_clearance_mm"])
    if patch.shape != (2,) or not np.isfinite(patch).all() or np.any(patch <= 0):
        raise ValueError("Expected positive, finite top-patch dimensions")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Invalid edge clearance")
    seen = set()
    for tag in config["tags"]:
        tag_id = tag["id"]
        if type(tag_id) is not int or tag_id in seen or not 0 <= tag_id < 587:
            raise ValueError("Duplicate or invalid AprilTag ID")
        seen.add(tag_id)
        size = tag["black_size_m"]
        if not isinstance(size, (int, float)) or not np.isfinite(size) or size <= 0:
            raise ValueError(f"Tag {tag_id}: positive black-square size required")
        if np.any(size * 1250 + 2 * margin > patch + 1e-6):
            raise ValueError(f"Tag {tag_id}: white-bordered square and clearance exceed top patch")
        if not tag["enabled"]:
            if measured:
                raise ValueError(f"Tag {tag_id}: enable both measured top tags before detection")
            continue
        points = np.asarray(tag["corners_device_m"], dtype=float)
        if points.shape != (4, 3) or not np.isfinite(points).all():
            raise ValueError(f"Tag {tag_id}: four measured corners required")
        edges = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        diagonals = np.linalg.norm(points[[2, 3]] - points[[0, 1]], axis=1)
        if not np.allclose(edges, size, rtol=0.02, atol=0.0001):
            raise ValueError(f"Tag {tag_id}: corners disagree with black-square size")
        if not np.allclose(diagonals, size * np.sqrt(2), rtol=0.02):
            raise ValueError(f"Tag {tag_id}: corners must form an ordered square")
        if np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[-1] > 0.0002:
            raise ValueError(f"Tag {tag_id}: nonplanar corners")
        if measured and not (tag["measured"] and tag["fit_verified"]):
            raise ValueError(f"Tag {tag_id}: measurement and fit checks required")
    for side in SIDES:
        device = config["devices"][side]
        if device["B_source_device"] is not None:
            transform(device["B_source_device"], f"{side} installation")
        if calibrated and (device["B_source_device"] is None or not device["calibration_verified"]):
            raise ValueError(f"{side}: validated installation calibration required")
        if not np.isfinite(device["tag_time_offset_s"]):
            raise ValueError(f"{side}: invalid time offset")
        if not np.isfinite(device["reset_timestamps_s"]).all():
            raise ValueError(f"{side}: invalid reset timestamps")
    if config["camera"]["T_head_camera"] is not None:
        transform(config["camera"]["T_head_camera"], "camera mount")
    if not np.isfinite(config["camera"]["time_offset_s"]):
        raise ValueError("Invalid camera time offset")
    if measured and (
        not config["pose"]["verified"]
        or not config["camera"]["verified"]
        or config["camera"]["T_head_camera"] is None
    ):
        raise ValueError("Verified pose convention and camera mount required")
    for name, value in config["thresholds"].items():
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Threshold {name} must be positive and finite")
    if type(config["thresholds"]["anchor_min_frames"]) is not int:
        raise ValueError("anchor_min_frames must be an integer")
    return config


def load(path, **kwargs):
    return validate(json.loads(Path(path).read_text()), **kwargs)


def measured_corners(black_size_m, center_device_m, printed_right_device, printed_down_device):
    """Build canonical TL/TR/BR/BL corners from a measured centre and print axes."""
    center = np.asarray(center_device_m, float)
    right = np.asarray(printed_right_device, float)
    down = np.asarray(printed_down_device, float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in [center, right, down]):
        raise ValueError("Expected finite three-dimensional measured vectors")
    if not (
        np.isclose(np.linalg.norm(right), 1, atol=1e-5)
        and np.isclose(np.linalg.norm(down), 1, atol=1e-5)
        and abs(right @ down) < 1e-5
    ):
        raise ValueError("Printed right/down must be orthonormal unit vectors")
    if not np.isfinite(black_size_m) or black_size_m <= 0:
        raise ValueError("Expected positive measured black-square size")
    offsets = np.array([-right - down, right - down, right + down, -right + down])
    return (center + black_size_m / 2 * offsets).tolist()
