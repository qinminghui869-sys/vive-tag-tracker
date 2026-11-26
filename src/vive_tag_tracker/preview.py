"""Video and Rerun evidence, always labelled with calibration/coverage status."""

import csv
from pathlib import Path

import cv2
import numpy as np

from .config import save_json, signature
from .correction import trajectories
from .dataset import binding, camera, frame_times, stream, video_path
from .detection import project


def preview(document, output, observations=None, max_frames=None, export_rrd=True):
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    config = document["config"]
    episode = document["input"]["episode"]
    if signature(config) != document["config_sha256"] or binding(episode) != document["input"]:
        raise ValueError("Preview evidence is stale")
    out = Path(output)
    if out.exists():
        raise ValueError("Preview output exists")
    out.mkdir(parents=True)
    models = trajectories(episode, config, document)
    K, resolution, _ = camera(episode)
    cap = cv2.VideoCapture(str(video_path(episode)))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise ValueError("Cannot open video")
    times, _ = frame_times(episode, n)
    if max_frames is not None:
        times = times[:max_frames]
    writer = cv2.VideoWriter(
        str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, resolution
    )
    if not writer.isOpened():
        raise ValueError("Cannot create overlay video")
    sampled = {
        s: models[s].sample(times + config["devices"][s]["tag_time_offset_s"]) for s in models
    }
    H, hstatus, _, _ = stream(episode, "head", config).sample(
        times + config["camera"]["time_offset_s"]
    )
    mount = config["camera"]["T_head_camera"]
    draw_axes = mount is not None and config["camera"]["verified"] and config["pose"]["verified"]
    detections = {}
    if observations:
        if (
            observations["input"] != document["input"]
            or observations["config_sha256"] != document["config_sha256"]
        ):
            raise ValueError("Preview observations do not match correction")
        detections = {v["frame_index"]: v for v in observations["frames"]}
    axis = np.array([[0, 0, 0], [0.04, 0, 0], [0, 0.04, 0], [0, 0, 0.04]])
    try:
        for i, t in enumerate(times):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video failed at frame {i}")
            for d in detections.get(i, {}).get("detections", []):
                q = np.rint(d["corners_px"]).astype(np.int32)
                cv2.polylines(frame, [q], True, (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"ID {d['id']}",
                    tuple(q[0]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
            for side_index, side in enumerate(["left", "right"]):
                T, _, quality = sampled[side]
                state = quality["state"][i]
                cv2.putText(
                    frame,
                    f"{side}: {state}",
                    (25, 45 + side_index * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                if (
                    draw_axes
                    and quality["anchored"][i]
                    and hstatus[i] in ("source", "interpolated")
                ):
                    camT = np.linalg.inv(H[i] @ np.array(mount)) @ T[i]
                    xyz = axis @ camT[:3, :3].T + camT[:3, 3]
                    if (xyz[:, 2] > 0).all():
                        points = project(axis, camT, K)
                        if np.isfinite(points).all() and np.max(np.abs(points)) < 100000:
                            p = np.rint(points).astype(int)
                            for j, color in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)], 1):
                                cv2.line(frame, tuple(p[0]), tuple(p[j]), color, 3)
                                cv2.putText(
                                    frame,
                                    "XYZ"[j - 1],
                                    tuple(p[j]),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    color,
                                    2,
                                )
            if not draw_axes:
                cv2.putText(
                    frame,
                    "UNMEASURED MOUNT: axes unavailable",
                    (25, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 180, 255),
                    2,
                )
            cv2.putText(
                frame,
                f"t={t:.6f}s frame={i}",
                (25, resolution[1] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    # CSV provides a portable comparison alongside the native RRD.
    with (out / "trajectory_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "timestamp",
                "side",
                "status",
                "raw_x",
                "raw_y",
                "raw_z",
                "corrected_x",
                "corrected_y",
                "corrected_z",
            ]
        )
        for side in models:
            raw, _, _, _ = models[side].source.sample(times)
            corrected, _, q = models[side].sample(times)
            for i, t in enumerate(times):
                w.writerow([t, side, q["state"][i], *raw[i, :3, 3], *corrected[i, :3, 3]])
    if export_rrd:
        import rerun as rr

        rr.init("vive-tag-tracker", spawn=False)
        rr.save(str(out / "comparison.rrd"))
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
        for side, model in models.items():
            t = model.source.original_times
            raw, _, _, _ = model.source.sample(t)
            corrected, _, quality = model.sample(t)
            for label, series, color in [
                ("source", raw, [150, 150, 150]),
                ("corrected", corrected, [60, 200, 255]),
            ]:
                # Separate segment paths; never draw a line across a tracking reset.
                for seg in np.unique(quality["segment"]):
                    mask = (quality["segment"] == seg) & np.isfinite(series).all(axis=(1, 2))
                    if mask.any():
                        rr.log(
                            f"world/{side}/{label}/path_{seg}",
                            rr.LineStrips3D([series[mask, :3, 3]], colors=color),
                            static=True,
                        )
            for i, stamp in enumerate(t):
                if hasattr(rr, "set_time"):
                    rr.set_time("seconds", duration=float(stamp))
                else:
                    rr.set_time_seconds("seconds", float(stamp))
                for label, series in [("source", raw), ("corrected", corrected)]:
                    if np.isfinite(series[i]).all():
                        rr.log(
                            f"world/{side}/{label}/pose",
                            rr.Transform3D(
                                translation=series[i, :3, 3],
                                mat3x3=series[i, :3, :3],
                                axis_length=0.04,
                            ),
                        )
                rr.log(f"world/{side}/quality", rr.TextLog(str(quality["state"][i])))
        rr.disconnect()
    save_json(
        out / "preview_manifest.json",
        {
            "schema_version": 1,
            "frames": len(times),
            "video_fps": fps,
            "timing": "Constant-rate video playback; frame timestamps in source/evidence are authoritative",
            "rrd": export_rrd,
            "axes_available": draw_axes,
            "complete": document["complete"],
            "input": document["input"],
        },
    )
    return {"output": str(out.resolve()), "frames": len(times), "rrd": export_rrd}
