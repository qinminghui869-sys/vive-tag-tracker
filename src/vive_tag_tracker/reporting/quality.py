"""Frame-level tracking quality and measured AprilTag residuals."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..core.fisheye import project_ds
from ..core.geometry import angle
from ..data.repair import SIDES
from ..tracking.cache import camera
from ..tracking.mount import FLIP


def flags(s, q):
    h = np.clip(np.searchsorted(s.t, q), 1, len(s.t) - 1)
    edges = np.r_[0, np.flatnonzero(np.any(np.diff(s.m, axis=0) != 0, axis=(1, 2))) + 1, len(s.t)]
    freeze = np.repeat(s.t[edges[1:] - 1] - s.t[edges[:-1]] >= 0.1, np.diff(edges))
    return (q < s.t[0]) | (q > s.t[-1]), (s.t[h] - s.t[h - 1] > 0.03) & (s.t[h] != q), freeze[h - 1]


def intervals(q, mask):
    idx = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [[round(float(q[a] - q[0]), 3), round(float(q[b - 1] - q[0]), 3)] for a, b in idx]


def assess(root, out, ts, streams, sol, fit, status, metrics, obs, quads):
    q = sol["time"]
    _, k = camera(root)
    quality = dict(timestamp=ts, tracker_time=q)
    corners = np.array([[1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1]]) * 0.014
    for i, side in enumerate(SIDES):
        tid = i * 5
        s = streams[i + 1]
        outside, gap, frozen = flags(s, q)
        ho, hg, hf = flags(streams[0], q)
        labels = status[tid].copy()
        labels[frozen | hf] = "FROZEN"
        labels[gap | hg] = "GAP"
        labels[outside | ho] = "OUT_OF_RANGE"
        quality[side] = labels
        quality[side + "_anchor"] = status[tid] == "TAG_OBSERVED"
        m = metrics["sides"][side]
        m["intervals_s"] = {
            label: intervals(ts, labels == label) for label in ("OUT_OF_RANGE", "GAP", "FROZEN")
        }
        m["coverage_ratio"] = float(np.mean(~(outside | ho | gap | hg | frozen | hf)))
        ids = np.flatnonzero(quality[side + "_anchor"] & ~(outside | ho | gap | hg))
        if not len(ids):
            raise ValueError(f"{side}: no usable anchors")
        actual = np.stack([obs[tid][j] for j in ids])
        uv = np.stack([dict(quads[j])[tid] for j in ids])
        raw = (
            np.linalg.inv(sol["world_camera"][ids]) @ s.sample(q[ids]) @ np.asarray(m["B_physical"])
        )
        physical = fit[tid][ids] @ FLIP if m["mount_y_deg"] == 180 else fit[tid][ids]
        for key, x in [("before", raw), ("after", physical)]:
            pts = corners @ x[:, :3, :3].transpose(0, 2, 1) + x[:, None, :3, 3]
            px = project_ds(pts.reshape(-1, 3), k)[0].reshape(uv.shape)
            errors = np.linalg.norm(px - uv, axis=2)
            visible = errors[np.isfinite(errors)]
            m[key] = dict(
                mm=float(np.median(np.linalg.norm(x[:, :3, 3] - actual[:, :3, 3], axis=1)) * 1000),
                deg=float(np.median(angle(x[:, :3, :3], actual[:, :3, :3]))),
                px=float(np.median(visible)) if visible.size else None,
            )
    pq.write_table(pa.table(quality), out / "diagnostics/quality.parquet")
    return quality
