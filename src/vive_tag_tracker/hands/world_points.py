"""Convert MANUS nodes to OpenVR world points using fitted tag extrinsics."""

import json
from pathlib import Path

import numpy as np

NODES = [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]
LANDMARKS = [
    "wrist",
    "thumbCMC",
    "thumbMCP",
    "thumbIP",
    "thumbTip",
    "indexMCP",
    "indexPIP",
    "indexDIP",
    "indexTip",
    "middleMCP",
    "middlePIP",
    "middleDIP",
    "middleTip",
    "ringMCP",
    "ringPIP",
    "ringDIP",
    "ringTip",
    "pinkyMCP",
    "pinkyPIP",
    "pinkyDIP",
    "pinkyTip",
]
NAMES = [f"{name}_{axis}" for name in LANDMARKS for axis in "xyz"]
DEFAULT_MAX_GAP_S = 0.03


def normalize_tracker_times(pose_times, positions, rpy_deg):
    """Stable sort finite timestamps; last original row wins at duplicate times."""
    finite = np.isfinite(pose_times)
    order = np.flatnonzero(finite)
    order = order[np.argsort(pose_times[order], kind="stable")]
    sorted_times = pose_times[order]
    keep = np.r_[np.diff(sorted_times) != 0, True] if len(order) else np.array([], dtype=bool)
    selected = order[keep]
    report = dict(
        nonfinite_timestamp_rows=int((~finite).sum()),
        duplicate_timestamp_rows=int(len(order) - len(selected)),
        backward_steps=int((np.diff(pose_times[finite]) < 0).sum()),
        usable_timestamp_rows=len(selected),
        policy="stable timestamp sort; last original row per timestamp; discard nonfinite timestamps",
    )
    return pose_times[selected], positions[selected], rpy_deg[selected], report


def rpy_quaternion(degrees):
    r, p, y = np.moveaxis(np.deg2rad(degrees) / 2, -1, 0)
    cr, cp, cy = np.cos(r), np.cos(p), np.cos(y)
    sr, sp, sy = np.sin(r), np.sin(p), np.sin(y)
    return np.stack(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        axis=-1,
    )


def rotate_vectors(q, vectors):
    xyz = q[:, None, :3]
    cross = 2 * np.cross(xyz, vectors)
    return vectors + q[:, None, 3:4] * cross + np.cross(xyz, cross)


def world_points(
    times,
    points,
    pose_times,
    positions,
    rpy_deg,
    max_gap_s=DEFAULT_MAX_GAP_S,
):
    """Interpolate Tracker poses and transform tracker-local points to OpenVR world frame."""
    times, pose_times = np.asarray(times), np.asarray(pose_times)
    points, positions, rpy_deg = (
        np.asarray(x, dtype=np.float64) for x in (points, positions, rpy_deg)
    )
    if (
        times.ndim != 1
        or pose_times.ndim != 1
        or not len(times)
        or points.ndim != 3
        or points.shape[0] != len(times)
        or points.shape[2] != 3
        or positions.shape != (len(pose_times), 3)
        or rpy_deg.shape != positions.shape
    ):
        raise ValueError("Inconsistent skeleton or Tracker array shapes")
    pose_times, positions, rpy_deg, _ = normalize_tracker_times(pose_times, positions, rpy_deg)
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be positive")
    if not len(pose_times):
        return np.full(points.shape, np.nan), np.zeros(len(times), dtype=bool)
    upper = np.searchsorted(pose_times, times, side="left")
    safe = np.clip(upper, 0, len(pose_times) - 1)
    exact = times == pose_times[safe]
    hi = np.clip(upper, 1, len(pose_times) - 1)
    lo = hi - 1
    lo = np.where(exact, safe, lo)
    hi = np.where(exact, safe, hi)
    valid = (
        np.isfinite(times)
        & (times >= pose_times[0])
        & (times <= pose_times[-1])
        & (pose_times[hi] - pose_times[lo] <= max_gap_s)
        & np.isfinite(points).all(axis=(1, 2))
        & np.isfinite(positions[lo]).all(axis=1)
        & np.isfinite(positions[hi]).all(axis=1)
        & np.isfinite(rpy_deg[lo]).all(axis=1)
        & np.isfinite(rpy_deg[hi]).all(axis=1)
    )
    result = np.full(points.shape, np.nan)
    lower, h = lo[valid], hi[valid]
    duration = pose_times[h] - pose_times[lower]
    alpha = np.divide(
        times[valid] - pose_times[lower], duration, out=np.zeros(len(lower)), where=duration > 0
    )[:, None]
    q0, q1 = rpy_quaternion(rpy_deg[lower]), rpy_quaternion(rpy_deg[h])
    dot = np.sum(q0 * q1, axis=1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.clip(abs(dot), 0, 1)
    theta = np.arccos(dot)
    sine = np.sin(theta)
    safe_sine = np.where(sine > 1e-8, sine, 1.0)
    spherical = (np.sin((1 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / safe_sine
    q = np.where(dot > 0.999999999, (1 - alpha) * q0 + alpha * q1, spherical)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    position = positions[lower] + alpha * (positions[h] - positions[lower])
    result[valid] = rotate_vectors(q, points[valid]) + position[:, None, :]
    return result, valid


def tag_local(skeleton, side, wrist_tag):
    """Map all MANUS nodes to the fitted tag frame before selecting 21 landmarks."""
    from .rigid import transform_hand_to_tag

    points, _ = transform_hand_to_tag(skeleton, side == "left")
    selected = points[:, NODES]
    return selected @ wrist_tag[:3, :3].T + wrist_tag[:3, 3]


def _convert_side(session, max_gap_s, side, overwrite, staging, *, wrist_tag, dt=0.0):
    import pyarrow as pa
    import pyarrow.parquet as pq

    session = Path(session).resolve()
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    feature_name = f"observation.hand_{side}_points"
    nodes = [n + (25 if side == "right" else 0) for n in range(25)]
    info_path = staging / "meta/info.json"
    if not info_path.exists():
        info_path = session / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8-sig"))
    episodes = sorted(p for p in (session / "data").glob("chunk-*/episode_*") if p.is_dir())
    if not episodes:
        raise ValueError("No episodes found")
    for episode in episodes:
        if (episode / f"{feature_name}.parquet").exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite: {episode / (feature_name + '.parquet')}")
    summaries = []
    for episode in episodes:
        skeleton = episode / "observation.hand_skeleton.parquet"
        tracker = episode / f"observation.{side}_wrist_pose.parquet"
        repaired = staging / tracker.relative_to(session)
        s, p = pq.read_table(skeleton), pq.read_table(repaired if repaired.exists() else tracker)
        times = s["timestamp"].to_numpy()
        points = np.stack(
            [
                np.stack([s[f"node{node:02d}_{axis}"].to_numpy() for axis in "xyz"], axis=1)
                for node in nodes
            ],
            axis=1,
        )
        points = tag_local(points, side, wrist_tag)
        xyz = np.stack([p[a].to_numpy() for a in "xyz"], axis=1)
        rpy = np.stack([p[a].to_numpy() for a in ("roll", "pitch", "yaw")], axis=1)
        world, valid = world_points(
            times + dt,
            points,
            p["timestamp"].to_numpy(),
            xyz,
            rpy,
            max_gap_s,
        )
        _, _, _, tracker_time_report = normalize_tracker_times(p["timestamp"].to_numpy(), xyz, rpy)
        finite_times = times[np.isfinite(times)]
        timestamp_processing = dict(
            tracker=tracker_time_report,
            skeleton=dict(
                nonfinite_timestamp_rows=int((~np.isfinite(times)).sum()),
                duplicate_timestamp_rows=int(len(finite_times) - len(np.unique(finite_times))),
                backward_steps=int((np.diff(finite_times) < 0).sum()),
                policy="preserve original rows and timestamps; nonfinite queries produce NaN points",
            ),
        )
        if not valid.any():
            raise ValueError(f"No synchronized valid poses: {episode}")
        dest = staging / episode.relative_to(session)
        if not np.all(s["episode_index"].to_numpy() == s["episode_index"][0].as_py()):
            raise ValueError(f"Mixed episode indices in skeleton: {episode}")
        if not np.all(p["episode_index"].to_numpy() == s["episode_index"][0].as_py()):
            raise ValueError(f"Tracker/skeleton episode mismatch: {episode}")
        dest.mkdir(parents=True, exist_ok=True)
        feature = pa.table(
            dict(
                timestamp=s["timestamp"],
                episode_index=s["episode_index"],
                **{
                    name: pa.array(world.reshape(len(times), 63)[:, i], type=pa.float32())
                    for i, name in enumerate(NAMES)
                },
            )
        )
        feature = feature.replace_schema_metadata(
            {
                b"coordinate_frame": b"OpenVR TrackingUniverseStanding world",
                b"unit": b"meter",
                b"extrinsic_status": b"MANUS 25 to fitted tag, 90/35 mm",
                b"invalid_value": b"NaN: no finite pose bracket within max_gap_s",
            }
        )
        pq.write_table(feature, dest / f"{feature_name}.parquet")
        summaries.append(
            dict(
                side=side,
                chunk=episode.parent.name,
                episode=episode.name,
                timestamp_processing=timestamp_processing,
                samples=len(times),
                valid=int(valid.sum()),
                invalid=int((~valid).sum()),
            )
        )
        # Add only valid world coordinates to derived-feature statistics.
        stats_path = staging / "meta/episodes_stats.jsonl"
        if not stats_path.exists():
            stats_path = session / "meta/episodes_stats.jsonl"
        records = (
            [
                json.loads(line)
                for line in stats_path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            if stats_path.exists()
            else []
        )
        episode_index = s["episode_index"][0].as_py()
        record = next((r for r in records if r["episode_index"] == episode_index), None)
        if record is None:
            record = dict(episode_index=episode_index, stats={})
            records.append(record)
        values = world[valid].reshape(-1, 63)
        record.setdefault("stats", {})[feature_name] = dict(
            min=values.min(axis=0).tolist(),
            max=values.max(axis=0).tolist(),
            mean=values.mean(axis=0).tolist(),
            std=values.std(axis=0).tolist(),
            count=[len(values)],
        )
        (staging / "meta").mkdir(exist_ok=True)
        (staging / "meta/episodes_stats.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records),
            encoding="utf-8",
        )
    spec = dict(
        dtype="float32",
        shape=[63],
        names=NAMES,
        landmark_order=LANDMARKS,
        coordinate_frame="OpenVR TrackingUniverseStanding world",
        translation_unit="m",
        source="MANUS 25 -> tag -> repaired Tracker -> OpenVR; select 21 landmarks",
        invalid_value="NaN",
        extrinsic_status="episode fitted wrist-tag + rigid palm 90/35 mm",
        B_wrist_tag=wrist_tag.tolist(),
        tracker_offset_s=float(dt),
    )
    for key in ("fps", "tolerance_s", "window"):
        if key in info["features"]["observation.hand_skeleton"]:
            spec[key] = info["features"]["observation.hand_skeleton"][key]
    info["features"][feature_name] = spec
    (staging / "meta").mkdir(exist_ok=True)
    (staging / "meta/info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summaries
