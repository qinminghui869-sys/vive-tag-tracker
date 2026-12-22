import numpy as np
from scipy.spatial.transform import Rotation

from vive_tag_tracker.core.geometry import angle, blend, poses


def test_poses_converts_valid_rows_and_preserves_nan():
    rows = np.array([[0.1, 0.2, 0.3, 0.0, 0.0, 90.0], [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]])
    mats = poses(rows)
    np.testing.assert_allclose(mats[0, :3, 3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        mats[0, :3, :3], Rotation.from_euler("xyz", [0.0, 0.0, 90.0], degrees=True).as_matrix()
    )
    assert np.isnan(mats[1]).all()


def test_blend_interpolates_translation_and_geodesic_rotation():
    a = np.eye(4)
    b = np.eye(4)
    b[:3, :3] = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    b[:3, 3] = [1.0, 2.0, 3.0]
    mid = blend(a, b, 0.5)
    np.testing.assert_allclose(mid[:3, 3], [0.5, 1.0, 1.5])
    assert np.isclose(angle(a[:3, :3], mid[:3, :3]), 45.0)
    assert np.isclose(angle(mid[:3, :3], b[:3, :3]), 45.0)
