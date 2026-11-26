"""Top AprilTag decoding and planar PnP in the rectified camera."""

from pathlib import Path

import cv2
import numpy as np

from .config import save_json, signature, validate
from .dataset import binding, camera, frame_times, stream, video_path
from .geometry import angle


def detector():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.errorCorrectionRate = 0.0  # do not silently accept corrected bit patterns
    return cv2.aruco.ArucoDetector(dictionary, params)


def project(points, T, K):
    rv = cv2.Rodrigues(T[:3, :3])[0]
    return cv2.projectPoints(np.asarray(points, float), rv, T[:3, 3], K, None)[0].reshape(-1, 2)


def solve_device(observed, tags, K, thresholds, previous=None):
    """Each observed entry is (ID, canonical TL/TR/BR/BL image corners)."""
    if not observed:
        return None, {"reason": "no_usable_tags"}
    if len(observed) != 1:
        return None, {"reason": "expected_one_top_tag"}
    tag_id, corners = observed[0]
    obj = np.asarray(tags[tag_id]["corners_device_m"], dtype=float)
    img = np.asarray(corners, dtype=float)
    candidates = []
    result = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    for rv, tv in zip(result[1], result[2]):
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(rv)[0]
        pose[:3, 3] = tv.ravel()
        candidates.append(pose)
    fits = []
    for initial in candidates:
        rv = cv2.Rodrigues(initial[:3, :3])[0]
        tv = initial[:3, 3].reshape(3, 1).copy()
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, rv, tv)
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(rv)[0]
        pose[:3, 3] = tv.ravel()
        if np.any((obj @ pose[:3, :3].T + pose[:3, 3])[:, 2] <= 0):
            continue
        rms = float(np.sqrt(np.mean(np.sum((project(obj, pose, K) - img) ** 2, axis=1))))
        if rms > thresholds["max_reprojection_px"]:
            continue
        if any(
            np.linalg.norm(pose[:3, 3] - fit["T"][:3, 3]) < 1e-5
            and angle(pose[:3, :3], fit["T"][:3, :3]) < 0.01
            for fit in fits
        ):
            continue
        fits.append({"T": pose, "rms": rms})
    if not fits:
        return None, {"reason": "pnp_or_reprojection_failed"}
    fits.sort(key=lambda v: v["rms"])
    best = fits[0]
    rivals = [
        v
        for v in fits[1:]
        if v["rms"] - best["rms"] < thresholds["ambiguity_margin_px"]
        and angle(v["T"][:3, :3], best["T"][:3, :3]) > 5
    ]
    if rivals:
        if previous is None:
            return None, {"reason": "planar_ambiguity", "rms_px": best["rms"]}
        options = [best] + rivals
        consistent = [
            v
            for v in options
            if angle(previous[:3, :3], v["T"][:3, :3]) <= thresholds["temporal_rotation_deg"]
            and np.linalg.norm(previous[:3, 3] - v["T"][:3, 3])
            <= thresholds["temporal_translation_m"]
        ]
        if len(consistent) != 1:
            return None, {"reason": "unresolved_temporal_ambiguity"}
        best = consistent[0]
    if previous is not None and (
        angle(previous[:3, :3], best["T"][:3, :3]) > thresholds["temporal_rotation_deg"]
        or np.linalg.norm(previous[:3, 3] - best["T"][:3, 3]) > thresholds["temporal_translation_m"]
    ):
        return None, {"reason": "temporal_outlier"}
    return best["T"], {"reason": "accepted", "rms_px": best["rms"], "tag_ids": [tag_id]}


def detect(episode, config, output, diagnostic=False, stride=1, max_frames=None):
    validate(config, measured=not diagnostic)
    if stride < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("stride and max_frames must be positive")
    K, resolution, _ = camera(episode)
    cap = cv2.VideoCapture(str(video_path(episode)))
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if actual != resolution:
        cap.release()
        raise ValueError("Video and camera intrinsics resolution mismatch")
    times, mapping = frame_times(episode, count)
    tags = {t["id"]: t for t in config["tags"] if t["enabled"]}
    decoder = detector()
    head = None if diagnostic else stream(episode, "head", config)
    previous = {}
    observations = []
    frames = []
    decoded = 0
    try:
        for frame_index in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video decode failed at frame {frame_index}/{count}")
            if frame_index % stride:
                continue
            corners, ids, _ = decoder.detectMarkers(frame)
            decoded += 1
            detections = []
            if ids is not None:
                ids = ids.ravel().tolist()
                duplicates = {i for i in ids if ids.count(i) > 1}
                for i, quad in zip(ids, corners):
                    quad = quad.reshape(4, 2)
                    edge = float(np.min(np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)))
                    detections.append(
                        {
                            "id": int(i),
                            "corners_px": quad.tolist(),
                            "edge_px": edge,
                            "usable": i in tags
                            and i not in duplicates
                            and edge >= config["thresholds"]["min_tag_edge_px"],
                        }
                    )
            record = {
                "frame_index": frame_index,
                "timestamp": float(times[frame_index]),
                "detections": detections,
                "sides": {},
            }
            if not diagnostic:
                head_time = times[frame_index] + config["camera"]["time_offset_s"]
                H, status, gaps, _ = head.sample([head_time])
                if status[0] in ("source", "interpolated"):
                    Wcam = H[0] @ np.array(config["camera"]["T_head_camera"])
                    for side in ["left", "right"]:
                        obs = [
                            (d["id"], d["corners_px"])
                            for d in detections
                            if d["usable"] and tags[d["id"]]["side"] == side
                        ]
                        prev = previous.get(side)
                        prior = None
                        if (
                            prev
                            and times[frame_index] - prev[0]
                            <= config["thresholds"]["temporal_max_dt_s"]
                        ):
                            prior = np.linalg.inv(Wcam) @ prev[1]
                        T, info = solve_device(obs, tags, K, config["thresholds"], prior)
                        record["sides"][side] = info
                        if T is not None:
                            V = Wcam @ T
                            previous[side] = (times[frame_index], V)
                            observations.append(
                                {
                                    "side": side,
                                    "frame_index": frame_index,
                                    "timestamp": float(
                                        times[frame_index]
                                        + config["devices"][side]["tag_time_offset_s"]
                                    ),
                                    "T_camera_device": T.tolist(),
                                    "V_world": V.tolist(),
                                    **info,
                                }
                            )
                else:
                    record["reason"] = "head_pose_not_reliably_synchronized"
            frames.append(record)
            if max_frames is not None and decoded >= max_frames:
                break
    finally:
        cap.release()
    result = {
        "schema_version": 1,
        "diagnostic": diagnostic,
        "config_sha256": signature(config),
        "input": binding(episode),
        "timestamp_mapping": mapping,
        "video_frame_count": count,
        "processed_frame_count": decoded,
        "stride": stride,
        "observations": observations,
        "frames": frames,
    }
    save_json(output, result)
    return {
        "output": str(Path(output).resolve()),
        "frames": decoded,
        "accepted_observations": len(observations),
        "decoded_tags": sum(len(r["detections"]) for r in frames),
        "diagnostic": diagnostic,
    }
