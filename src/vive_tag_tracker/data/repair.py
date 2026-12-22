"""Apply synchronized world corrections at native L3 sampling rates."""

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from ..core.geometry import blend
from ..data.parquet import replace, update_stats
from ..hands.world_points import _convert_side
from ..tracking.cache import EP
from ..tracking.trajectory import ContinuousPoseStream

POSE = "x y z roll pitch yaw".split()
SIDES = ("left", "right")


def values(table, cols):
    return np.column_stack([table[c].to_numpy() for c in cols]).astype(float)


def read(root, key):
    return pq.read_table(root / EP / (key + ".parquet"))


def stream(root, key):
    table = read(root, "observation." + key + "_pose")
    return ContinuousPoseStream(table["timestamp"].to_numpy(), values(table, POSE))


def correction(model, t):
    anchors, mats, _ = model
    if len(anchors) == 1:
        return np.broadcast_to(mats[0], (len(t), 4, 4))
    hi = np.clip(np.searchsorted(anchors, t), 1, len(anchors) - 1)
    weight = np.clip((t - anchors[hi - 1]) / (anchors[hi] - anchors[hi - 1]), 0, 1)
    return blend(mats[hi - 1], mats[hi], weight)


def apply(model, t, v):
    out = v.copy()
    ok = np.isfinite(v).all(1) & np.isfinite(t)
    a = correction(model, t[ok])
    out[ok, :3] = np.einsum("nij,nj->ni", a[:, :3, :3], v[ok, :3]) + a[:, :3, 3]
    out[ok, 3:] = (
        Rotation.from_matrix(a[:, :3, :3]) * Rotation.from_euler("xyz", v[ok, 3:], degrees=True)
    ).as_euler("xyz", degrees=True)
    return out


def match(t, v, q, raw):
    index = {}
    for i, row in enumerate(v):
        index.setdefault(tuple(row), []).append(i)
    return np.array(
        [
            min(index.get(tuple(row), ()), key=lambda i: abs(t[i] - ts), default=-1)
            for ts, row in zip(q, raw, strict=True)
        ]
    )


def write(out, key, table, cols, arr):
    for c, col in zip(cols, arr.T, strict=True):
        table = replace(table, c, col, True)
    pq.write_table(table, out / EP / (key + ".parquet"))


def rebuild(root, out, solution):
    (out / EP).mkdir(parents=True, exist_ok=True)
    changes = {}
    sources = {}
    counts = {}
    for side in SIDES:
        key = f"observation.{side}_wrist_pose"
        table = read(root, key)
        t = table["timestamp"].to_numpy()
        raw = values(table, POSE)
        fixed = apply(solution[side], t, raw)
        write(out, key, table, POSE, fixed)
        sources[side] = (t, raw, fixed)
        changes[key] = POSE
    for key in ("action", "observation.state"):
        table = read(root, key)
        q = table["timestamp"].to_numpy()
        names = []
        parts = []
        for side in SIDES:
            cols = [f"{side}_wrist_{c}" for c in POSE]
            raw = values(table, cols)
            t, v, fixed = sources[side]
            i = match(t, v, q, raw)
            arr = fixed[i].copy()
            missing = i < 0
            if missing.any():
                arr[missing] = apply(solution[side], q[missing], raw[missing])
            counts[key + "_" + side] = int(missing.sum())
            names.extend(cols)
            parts.append(arr)
        changes[key] = names
        write(out, key, table, names, np.hstack(parts))
    for side in SIDES:
        counts[side] = _convert_side(
            root, 0.03, side, True, out, wrist_tag=solution[side][2], dt=solution["dt"]
        )[0]
    update_stats(out, out / EP, changes)
    return counts
