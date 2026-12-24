import json

import numpy as np
import pytest

from vive_tag_tracker.core.config import rectified_camera


def test_camera_requires_explicit_calibration(tmp_path, monkeypatch):
    path = tmp_path / "camera.json"
    monkeypatch.setenv("VIVE_CAMERA_CONFIG", str(path))
    with pytest.raises(ValueError, match="VIVE_CAMERA_CONFIG"):
        rectified_camera()
    path.write_text('{"T_head_rectified_camera":null}')
    with pytest.raises(ValueError, match="missing T_head_rectified_camera"):
        rectified_camera()
    path.write_text(json.dumps({"T_head_rectified_camera": np.diag([-1, 1, 1, 1]).tolist()}))
    with pytest.raises(ValueError, match="rigid transform"):
        rectified_camera()
