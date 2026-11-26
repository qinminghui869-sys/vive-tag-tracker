"""Windowed robust tag anchors and per-timestamp correction evidence."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import save_json, signature, validate
from .dataset import binding, stream
from .geometry import CorrectedTrajectory, angle, pose_values, robust_mean


def build_anchors(source, B, rows, thresholds):
    if B is None or not rows:
        return [], {"accepted": 0, "rejected": len(rows)}
    rows = sorted(rows, key=lambda r: r["timestamp"])
    ts = np.array([r["timestamp"] for r in rows])
    S, status, _, seg = source.sample(ts)
    valid = np.isin(status, ["source", "interpolated"])
    A = np.array([r["V_world"] for r in rows]) @ np.linalg.inv(S @ B)
    anchors = []
    used = 0
    for sid in np.unique(seg[valid]):
        ids = np.flatnonzero(valid & (seg == sid))
        # Fixed, short windows prevent large intervals from becoming false dense evidence.
        buckets = np.floor((ts[ids] - ts[ids[0]]) / thresholds["anchor_window_s"]).astype(int)
        for bucket in np.unique(buckets):
            ix = ids[buckets == bucket]
            if len(ix) < thresholds["anchor_min_frames"]:
                continue
            center = robust_mean(A[ix])
            good = (
                np.linalg.norm(A[ix, :3, 3] - center[:3, 3], axis=1)
                <= thresholds["anchor_max_scatter_m"]
            ) & (angle(center[:3, :3], A[ix, :3, :3]) <= thresholds["anchor_max_scatter_deg"])
            ix = ix[good]
            if len(ix) < thresholds["anchor_min_frames"]:
                continue
            center = robust_mean(A[ix])
            used += len(ix)
            mid = ix[len(ix) // 2]
            anchors.append(
                {
                    "timestamp": float(ts[mid]),
                    "segment": int(sid),
                    "A_world": center.tolist(),
                    "observation_count": len(ix),
                    "frame_indices": [int(rows[j]["frame_index"]) for j in ix],
                    "position_scatter_m": float(
                        np.max(np.linalg.norm(A[ix, :3, 3] - center[:3, 3], axis=1))
                    ),
                    "rotation_scatter_deg": float(np.max(angle(center[:3, :3], A[ix, :3, :3]))),
                }
            )
    return anchors, {"accepted": used, "rejected": len(rows) - used}


def trajectories(episode, config, document):
    return {
        side: CorrectedTrajectory(
            stream(episode, side, config),
            None
            if config["devices"][side]["B_source_device"] is None
            else np.array(config["devices"][side]["B_source_device"]),
            document["devices"][side]["anchors"],
        )
        for side in ["left", "right"]
    }


def quality_table(times, quality):
    # Infinity means no finite supporting observation; encode as null in evidence tables.
    values = {"timestamp": np.asarray(times)}
    for k, v in quality.items():
        if k in ("source_gap_s", "anchor_distance_s"):
            values[k] = pa.array(np.where(np.isfinite(v), v, 0), mask=~np.isfinite(v))
        else:
            values[k] = v
    return pa.table(values)


def correct(episode, config, observations, output, diagnostic=False):
    validate(config, measured=not diagnostic, calibrated=not diagnostic)
    if observations["config_sha256"] != signature(config) or observations["input"] != binding(
        episode
    ):
        raise ValueError(
            "Stale or unrelated observations; run detect with current input and config"
        )
    if observations["diagnostic"] and not diagnostic:
        raise ValueError("Diagnostic detections cannot produce calibrated output")
    out = Path(output)
    if out.exists():
        raise ValueError("Correction output exists; choose a fresh directory")
    out.mkdir(parents=True)
    doc = {
        "schema_version": 1,
        "config": config,
        "config_sha256": signature(config),
        "input": observations["input"],
        "diagnostic": diagnostic,
        "devices": {},
    }
    for side in ["left", "right"]:
        s = stream(episode, side, config)
        B = config["devices"][side]["B_source_device"]
        B = None if B is None else np.array(B)
        rows = [] if diagnostic else [r for r in observations["observations"] if r["side"] == side]
        anchors, stats = build_anchors(s, B, rows, config["thresholds"])
        model = CorrectedTrajectory(s, B, anchors)
        corrected, _, q = model.sample(s.original_times)
        values = pose_values(corrected, config["pose"]["sequence"], config["pose"]["degrees"])
        table = quality_table(s.original_times, q)
        for j, col in enumerate(["x", "y", "z", "roll", "pitch", "yaw"]):
            table = table.append_column(col, pa.array(values[:, j]))
        pq.write_table(table, out / f"{side}_trajectory.parquet")
        finite = np.isfinite(values).all(axis=1)
        doc["devices"][side] = {
            "anchors": anchors,
            "anchor_statistics": stats,
            "reset_boundaries_s": s.boundaries.tolist(),
            "output_frame": "device_geometry" if B is not None else "source_passthrough_unmeasured",
            "source_row_count": len(values),
            "finite_coverage": float(finite.mean()) if len(values) else 0,
            "anchored_coverage": float(q["anchored"].mean()) if len(values) else 0,
            "motion_estimated_fraction": float(np.mean(q["source_state"] == "motion_estimated"))
            if len(values)
            else 0,
            "complete": bool(
                len(values) and finite.all() and q["anchored"].all() and not diagnostic
            ),
        }
    doc["complete"] = all(v["complete"] for v in doc["devices"].values())
    save_json(out / "correction.json", doc)
    return {
        "output": str(out.resolve()),
        "complete": doc["complete"],
        "devices": {
            k: {
                x: v[x]
                for x in [
                    "finite_coverage",
                    "anchored_coverage",
                    "motion_estimated_fraction",
                    "complete",
                ]
            }
            for k, v in doc["devices"].items()
        },
    }
