import numpy as np
from scipy.spatial.transform import Rotation

from vive_tag_tracker.config import measured_corners, template
from vive_tag_tracker.detection import detector, project, solve_device
from vive_tag_tracker.labels import cells

K = np.array([[800.0, 0, 960], [0, 800, 600], [0, 0, 1]])


def test_png_codes_canonical_orientation():
    for tag_id in [0, 5]:
        image = np.repeat(
            np.repeat(np.pad(cells(tag_id), 2, constant_values=255), 30, axis=0), 30, axis=1
        )
        corners, ids, _ = detector().detectMarkers(image)
        assert ids.ravel().tolist() == [tag_id]
        assert corners[0][0, 0, 0] < corners[0][0, 1, 0]
        assert corners[0][0, 0, 1] < corners[0][0, 3, 1]


def fixture():
    rotation = Rotation.from_euler("xyz", [12, 5, 8], degrees=True).as_matrix()
    tags = {
        0: {
            "corners_device_m": measured_corners(
                0.028, [0.01, 0.01365, -0.005], rotation[:, 0], rotation[:, 1]
            )
        }
    }
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [40, -30, 30], degrees=True).as_matrix()
    pose[:3, 3] = [0.01, 0.02, 0.25]
    return tags, pose, [(0, project(tags[0]["corners_device_m"], pose, K))]


def test_single_tag_recovers_geometric_origin():
    tags, pose, observed = fixture()
    got, info = solve_device(observed, tags, K, template()["thresholds"])
    assert info["reason"] == "accepted"
    np.testing.assert_allclose(got, pose, atol=1e-5)


def test_temporal_outlier_rejected():
    tags, pose, observed = fixture()
    previous = pose.copy()
    previous[0, 3] += 1
    got, info = solve_device(observed, tags, K, template()["thresholds"], previous)
    assert got is None and info["reason"] == "temporal_outlier"


def test_ambiguous_small_tag_is_not_an_anchor():
    tags, pose, _ = fixture()
    pose[2, 3] = 2
    got, info = solve_device(
        [(0, project(tags[0]["corners_device_m"], pose, K))], tags, K, template()["thresholds"]
    )
    assert got is None and info["reason"] == "planar_ambiguity"


def test_empty_or_multiple_tags_rejected():
    tags, _, observed = fixture()
    assert solve_device([], tags, K, template()["thresholds"])[0] is None
    assert (
        solve_device(observed * 2, tags, K, template()["thresholds"])[1]["reason"]
        == "expected_one_top_tag"
    )
