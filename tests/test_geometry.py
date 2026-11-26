import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.helpers import T
from vive_tag_tracker.config import template, validate
from vive_tag_tracker.correction import build_anchors
from vive_tag_tracker.geometry import CorrectedTrajectory, SourceTrajectory, blend


def source(times, mats, **thresholds):
    th = template()["thresholds"]
    th.update(thresholds)
    return SourceTrajectory(times, mats, th)


def test_noncommuting_transform_and_edges():
    s = source([0, 1, 2], [T(0, 0), T(0.1, 30), T(0.2, 60)])
    B = T(0.03, 15)
    A = T(0.5, 40)
    anchors = [{"timestamp": 1.0, "segment": 0, "A_world": A}]
    m = CorrectedTrajectory(s, B, anchors)
    out, _, q = m.sample([0, 1, 2])
    np.testing.assert_allclose(out, np.array([A @ p @ B for p in s.m]), atol=1e-12)
    assert q["anchored"].all()


def test_correction_interpolates_not_positions():
    s = source([0, 0.5, 1], [T(0), T(0.2), T(0)])
    m = CorrectedTrajectory(
        s,
        np.eye(4),
        [
            {"timestamp": 0, "segment": 0, "A_world": T(1)},
            {"timestamp": 1, "segment": 0, "A_world": T(3)},
        ],
    )
    out, _, _ = m.sample([0.5])
    assert out[0, 0, 3] == pytest.approx(2.2)


def test_slerp_crosses_180_short_way():
    t = blend(T(angle=179)[None], T(angle=-179)[None], [0.5])[0]
    assert abs(Rotation.from_matrix(t[:3, :3]).as_euler("xyz", degrees=True)[2]) == pytest.approx(
        180
    )


def test_gap_and_extrapolation_cap():
    s = source([0, 0.02, 1], [T(0), T(0.02), T(1)])
    m, status, gap, _ = s.sample([0.01, 0.5, 1.25, 2, 3])
    assert status.tolist() == [
        "interpolated",
        "motion_estimated",
        "motion_estimated",
        "motion_estimated",
        "motion_estimated",
    ]
    np.testing.assert_allclose(m[:, 0, 3], [0.01, 0.5, 1.25, 1.5, 1.5])


def test_reset_not_bridged_or_anchored_from_previous_segment():
    s = source([0, 0.01, 0.02, 0.03], [T(0), T(0.001), T(2), T(2.001)])
    model = CorrectedTrajectory(
        s, np.eye(4), [{"timestamp": 0.01, "segment": 0, "A_world": T(0.1)}]
    )
    _, _, q = model.sample([0.015, 0.02, 0.03])
    assert q["anchored"].tolist() == [True, False, False]
    assert q["segment"].tolist() == [0, 1, 1]


def test_no_anchor_no_success():
    s = source([0, 1], [T(0), T(0.1)])
    raw, _, q = CorrectedTrajectory(s, None, []).sample([0, 1])
    assert not q["anchored"].any()
    np.testing.assert_allclose(raw, s.m)


def test_all_invalid_source_is_unavailable():
    s = source([0, 1], np.full((2, 4, 4), np.nan))
    out, status, _, _ = s.sample([0.2])
    assert not np.isfinite(out).any()
    assert status[0] == "unavailable"


def test_duplicates_preserve_rows_and_reject_conflict():
    s = source([0, 0, 1], [T(0), T(0.0001), T(0.01)])
    assert s.duplicate_count == 1 and len(s.original_times) == 3 and len(s.t) == 2
    assert s.sample([0])[0][0, 0, 3] == 0.0001
    with pytest.raises(ValueError, match="Conflicting"):
        source([0, 0], [T(0), T(1)])


def test_robust_windows_reject_outliers():
    cfg = template()
    ts = np.arange(12) * 0.01
    s = source(ts, [T(t) for t in ts])
    B = T(0.02, 20)
    A = T(0.3, 10)
    rows = [
        {"timestamp": float(t), "frame_index": i, "V_world": (A @ T(t) @ B).tolist()}
        for i, t in enumerate(ts)
    ]
    rows[-1]["V_world"] = T(5).tolist()
    anchors, stats = build_anchors(s, B, rows, cfg["thresholds"])
    assert len(anchors) == 1 and stats["rejected"] == 1
    np.testing.assert_allclose(anchors[0]["A_world"], A, atol=1e-12)


def test_unmeasured_config_rejected_for_production():
    with pytest.raises(ValueError, match="enable both"):
        validate(template(), measured=True)


def test_invalid_pose_rows_preserve_missing_state():
    from vive_tag_tracker.geometry import poses

    assert np.isnan(poses(np.full((2, 6), np.nan))).all()
