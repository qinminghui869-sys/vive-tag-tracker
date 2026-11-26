"""SE(3) interpolation, source gaps and independent reset segments."""

import numpy as np
from scipy.spatial.transform import Rotation


def poses(values, sequence="xyz", degrees=True):
    a = np.asarray(values, dtype=float)
    out = np.full((len(a), 4, 4), np.nan)
    good = np.isfinite(a).all(axis=1)
    out[good] = np.eye(4)
    if good.any():
        out[good, :3, :3] = Rotation.from_euler(sequence, a[good, 3:], degrees=degrees).as_matrix()
    out[good, :3, 3] = a[good, :3]
    return out


def pose_values(ts, sequence="xyz", degrees=True):
    out = np.full((len(ts), 6), np.nan)
    valid = np.isfinite(ts).all(axis=(1, 2))
    out[valid, :3] = ts[valid, :3, 3]
    if valid.any():
        out[valid, 3:] = Rotation.from_matrix(ts[valid, :3, :3]).as_euler(sequence, degrees=degrees)
    return out


def angle(a, b):
    return np.rad2deg(Rotation.from_matrix(np.swapaxes(a, -1, -2) @ b).magnitude())


def blend(a, b, fraction):
    """Interpolate/extrapolate rigid transforms, shortest rotation path."""
    f = np.asarray(fraction)
    a, b = np.broadcast_arrays(a, b)
    result = np.broadcast_to(np.eye(4), a.shape).copy()
    result[..., :3, 3] = a[..., :3, 3] + f[..., None] * (b[..., :3, 3] - a[..., :3, 3])
    rel = np.swapaxes(a[..., :3, :3], -1, -2) @ b[..., :3, :3]
    rv = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(rel.shape[:-2] + (3,))
    result[..., :3, :3] = a[..., :3, :3] @ Rotation.from_rotvec(
        (rv * f[..., None]).reshape(-1, 3)
    ).as_matrix().reshape(rel.shape)
    return result


def robust_mean(ts):
    t = np.eye(4)
    t[:3, 3] = np.median(ts[:, :3, 3], axis=0)
    t[:3, :3] = Rotation.from_matrix(ts[:, :3, :3]).mean().as_matrix()
    return t


class SourceTrajectory:
    def __init__(self, times, matrices, thresholds, resets=()):
        times, matrices = np.asarray(times, float), np.asarray(matrices, float)
        if (
            len(times) != len(matrices)
            or not np.isfinite(times).all()
            or np.any(np.diff(times) < 0)
        ):
            raise ValueError("Source timestamps must be finite and nondecreasing")
        self.original_times = times
        self.original_matrices = matrices
        good = np.isfinite(matrices).all(axis=(1, 2))
        self.t, self.m = times[good], matrices[good]
        self.duplicate_count = int(np.sum(np.diff(self.t) == 0))
        if self.duplicate_count:
            keep = np.r_[np.diff(self.t) != 0, True]
            for stamp in np.unique(self.t[:-1][np.diff(self.t) == 0]):
                group = self.m[self.t == stamp]
                if (
                    np.max(np.linalg.norm(group[:, :3, 3] - group[-1, :3, 3], axis=1)) > 0.002
                    or np.max(angle(group[-1, :3, :3], group[:, :3, :3])) > 1.0
                ):
                    raise ValueError("Conflicting poses at a duplicate timestamp")
            # Interpolation uses the last valid sample; original output rows remain intact.
            self.t, self.m = self.t[keep], self.m[keep]
        self.thresholds = thresholds
        self.boundaries = list(resets)
        if len(self.t) > 1:
            dt = np.diff(self.t)
            jump = (
                np.linalg.norm(np.diff(self.m[:, :3, 3], axis=0), axis=1)
                > thresholds["reset_translation_m"]
            ) | (angle(self.m[:-1, :3, :3], self.m[1:, :3, :3]) > thresholds["reset_rotation_deg"])
            self.boundaries += list(self.t[1:][jump & (dt <= thresholds["reset_check_dt_s"])])
        self.boundaries = np.unique(self.boundaries)
        self.segments = np.searchsorted(self.boundaries, self.t, side="right")

    def sample(self, query):
        q = np.asarray(query, float)
        if not np.isfinite(q).all():
            raise ValueError("Query timestamps must be finite")
        out = np.full((len(q), 4, 4), np.nan)
        status = np.full(len(q), "unavailable", dtype="<U24")
        gap = np.full(len(q), np.inf)
        seg = np.searchsorted(self.boundaries, q, side="right")
        for sid in np.unique(seg):
            qi = np.flatnonzero(seg == sid)
            t, m = self.t[self.segments == sid], self.m[self.segments == sid]
            if not len(t):
                continue
            x = q[qi]
            hi = np.searchsorted(t, x)
            exact = (hi < len(t)) & np.isclose(t[np.minimum(hi, len(t) - 1)], x, rtol=0, atol=1e-9)
            ids = qi[exact]
            out[ids] = m[hi[exact]]
            status[ids], gap[ids] = "source", 0
            mid = (~exact) & (hi > 0) & (hi < len(t))
            ids, j = qi[mid], hi[mid]
            dt = t[j] - t[j - 1]
            out[ids] = blend(m[j - 1], m[j], (x[mid] - t[j - 1]) / dt)
            gap[ids] = dt
            status[ids] = np.where(
                dt <= self.thresholds["normal_gap_s"], "interpolated", "motion_estimated"
            )
            for mask, endpoint, neighbor in [
                ((~exact) & (hi == 0), 0, 1),
                ((~exact) & (hi == len(t)), -1, -2),
            ]:
                ids = qi[mask]
                if not len(ids):
                    continue
                out[ids] = m[endpoint]
                gap[ids] = np.abs(x[mask] - t[endpoint])
                status[ids] = "motion_estimated"
                if len(t) > 1:
                    # Constant twist for at most the configured horizon, then hold that prediction.
                    delta = np.clip(
                        x[mask] - t[endpoint],
                        -self.thresholds["max_extrapolation_s"],
                        self.thresholds["max_extrapolation_s"],
                    )
                    f = delta / (t[neighbor] - t[endpoint])
                    out[ids] = blend(
                        np.broadcast_to(m[endpoint], (len(ids), 4, 4)),
                        np.broadcast_to(m[neighbor], (len(ids), 4, 4)),
                        f,
                    )
        return out, status, gap, seg


class CorrectedTrajectory:
    def __init__(self, source, B, anchors):
        self.source, self.B = source, B
        self.anchors = anchors

    def sample(self, query):
        q = np.asarray(query, float)
        raw, source_status, gap, seg = self.source.sample(q)
        a = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        state = np.full(len(q), "unanchored", dtype="<U24")
        distance = np.full(len(q), np.inf)
        for sid in np.unique(seg):
            rows = sorted(
                [v for v in self.anchors if v["segment"] == int(sid)], key=lambda v: v["timestamp"]
            )
            if not rows or self.B is None:
                continue
            t = np.array([v["timestamp"] for v in rows])
            mats = np.array([v["A_world"] for v in rows])
            if np.any(np.diff(t) <= 0):
                raise ValueError("Anchor timestamps must be unique")
            ids = np.flatnonzero(seg == sid)
            x = q[ids]
            h = np.searchsorted(t, x)
            lo, hi = np.clip(h - 1, 0, len(t) - 1), np.clip(h, 0, len(t) - 1)
            den = t[hi] - t[lo]
            f = np.divide(x - t[lo], den, out=np.zeros(len(x)), where=den > 0)
            a[ids] = blend(mats[lo], mats[hi], f)
            distance[ids] = np.minimum(abs(x - t[lo]), abs(x - t[hi]))
            state[ids] = "vive_propagated"
            # Window anchors are estimates, not per-frame optical observations.
            state[ids[np.isclose(distance[ids], 0, atol=1e-9)]] = "tag_observed"
        valid = np.isfinite(raw).all(axis=(1, 2))
        anchored = (state != "unanchored") & valid
        state[anchored & (source_status == "motion_estimated")] = "motion_estimated"
        state[~valid] = "unanchored"
        if self.B is None:
            corrected = raw.copy()  # diagnostic passthrough, never a geometric-frame claim
        else:
            corrected = a @ raw @ self.B
        return (
            corrected,
            a,
            {
                "state": state,
                "source_state": source_status,
                "source_gap_s": gap,
                "anchor_distance_s": distance,
                "segment": seg,
                "anchored": anchored,
            },
        )
