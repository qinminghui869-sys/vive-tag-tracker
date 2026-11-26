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
        tag["black_size_mm"] == 22 and tag["cut_size_mm"] == 27.5 for tag in manifest["tags"]
    )
    assert {p.name for p in (tmp_path / "labels").glob("*.png")} == {
        "left_id0.png",
        "right_id5.png",
    }


def test_white_border_and_clearance_fit_top():
    config = template()
    validate(config)
    config["tags"][0]["black_size_m"] = 0.024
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
