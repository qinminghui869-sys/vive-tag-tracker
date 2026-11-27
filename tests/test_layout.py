import json

import pytest

from vive_tag_tracker.config import template, validate
from vive_tag_tracker.labels import generate


def test_two_top_labels_only(tmp_path):
    config = template()
    result = generate(config, tmp_path / "labels")
    assert result["pages"] == 2
    manifest = json.loads((tmp_path / "labels/manifest.json").read_text())
    assert [(tag["side"], tag["id"]) for tag in manifest["tags"]] == [("left", 0), ("right", 5)]
    assert all(
        tag["black_size_mm"] == 28 and tag["tag_outer_size_mm"] == 35 for tag in manifest["tags"]
    )
    assert {p.name for p in (tmp_path / "labels").glob("*.png")} == {
        "left_id0.png",
        "right_id5.png",
    }


def test_white_border_and_clearance_fit_top():
    config = template()
    validate(config)
    config["tags"][0]["black_size_m"] = 0.030
    with pytest.raises(ValueError, match="white-bordered"):
        validate(config)


def test_duplicate_and_extra_tags_rejected():
    config = template()
    config["tags"][1]["id"] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        validate(config)
    config = template()
    config["tags"].append(config["tags"][0].copy())
    with pytest.raises(ValueError, match="Exactly one"):
        validate(config)


def test_labels_reproducible_and_existing_output_protected(tmp_path):
    for name in ["first", "second"]:
        generate(template(), tmp_path / name)
    for file in (tmp_path / "first").iterdir():
        assert file.read_bytes() == (tmp_path / "second" / file.name).read_bytes()
    with pytest.raises(ValueError):
        generate(template(), tmp_path / "first")


def test_old_configuration_rejected():
    config = template()
    config["schema_version"] = 1
    with pytest.raises(ValueError, match="schema"):
        validate(config)


def test_installation_example_matches_current_defaults():
    from pathlib import Path

    from vive_tag_tracker.config import signature

    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/installation.example.json").read_text())
    assert config == template()
    manifest = json.loads((root / "assets/labels/manifest.json").read_text())
    assert manifest["config_sha256"] == signature(config)
    assert manifest["top_patch_mm"] == [50, 40]
    assert manifest["minimum_content_margin_mm"] == 2
    for tag, printed in zip(config["tags"], manifest["tags"]):
        assert printed["id"] == tag["id"]
        assert printed["side"] == tag["side"]
        assert printed["black_size_mm"] == pytest.approx(tag["black_size_m"] * 1000)
        assert printed["tag_outer_size_mm"] == pytest.approx(tag["black_size_m"] * 1250)


def test_each_tag_uses_its_measured_print_size(tmp_path):
    config = template()
    config["tags"][0]["black_size_m"] = 0.0278
    config["tags"][1]["black_size_m"] = 0.0282
    generate(config, tmp_path / "labels")
    manifest = json.loads((tmp_path / "labels/manifest.json").read_text())
    assert [tag["black_size_mm"] for tag in manifest["tags"]] == pytest.approx([27.8, 28.2])
    assert [tag["tag_outer_size_mm"] for tag in manifest["tags"]] == pytest.approx([34.75, 35.25])


def test_text_stickers_decode_and_preserve_white_border(tmp_path):
    import cv2
    import numpy as np
    from PIL import Image

    from vive_tag_tracker.detection import detector
    from vive_tag_tracker.labels import PNG_PIXELS_PER_MM, cells

    generate(template(), tmp_path / "labels")
    for side, tag_id in [("left", 0), ("right", 5)]:
        image = Image.open(tmp_path / "labels" / f"{side}_id{tag_id}.png")
        assert image.size == (600, 480)
        assert image.info["dpi"][0] == pytest.approx(PNG_PIXELS_PER_MM * 25.4, abs=0.02)
        pixels = np.array(image)
        expected = np.repeat(
            np.repeat(np.pad(cells(tag_id), 1, constant_values=255), 42, axis=0), 42, axis=1
        )
        np.testing.assert_array_equal(pixels[30:450, 30:450], expected)
        assert np.any(pixels[:, 450:] < 128)
        assert np.all(pixels[:30] == 255) and np.all(pixels[-30:] == 255)
        assert np.all(pixels[:, :30] == 255) and np.all(pixels[:, -30:] == 255)
        for factor in [1, 0.5, 0.25]:
            resized = cv2.resize(pixels, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            for rotation in range(4):
                _, ids, _ = detector().detectMarkers(
                    np.ascontiguousarray(np.rot90(resized, rotation))
                )
                assert ids is not None and ids.ravel().tolist() == [tag_id]


def test_text_strip_must_fit_before_output_is_created(tmp_path):
    config = template()
    config["device"]["top_patch_mm"] = [40, 40]
    validate(config)  # The tag alone fits, but the whole sticker does not.
    with pytest.raises(ValueError, match="side text"):
        generate(config, tmp_path / "labels")
    assert not (tmp_path / "labels").exists()
