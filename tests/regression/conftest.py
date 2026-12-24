import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def camera_mount(tmp_path, monkeypatch):
    """Synthetic mount independent of the host's installation."""
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_euler("x", 30, degrees=True).as_matrix()
    camera[:3, 3] = [0.04, -0.01, 0.02]
    path = tmp_path / "camera.json"
    path.write_text(json.dumps({"T_head_rectified_camera": camera.tolist()}))
    monkeypatch.setenv("VIVE_CAMERA_CONFIG", str(path))
    return camera
