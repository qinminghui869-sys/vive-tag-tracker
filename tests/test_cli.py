import json

from vive_tag_tracker.cli import main


def test_config_and_print_commands(tmp_path, capsys):
    config = tmp_path / "installation.json"
    assert main(["init-config", "--out", str(config)]) == 0
    assert json.loads(config.read_text())["schema_version"] == 2
    assert main(["init-config", "--out", str(config)]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert main(["labels", "--config", str(config), "--out", str(tmp_path / "labels")]) == 0
    assert (tmp_path / "labels/labels.pdf").is_file()


def test_inspect_empty_root_reports_error(tmp_path, capsys):
    config = tmp_path / "installation.json"
    main(["init-config", "--out", str(config)])
    assert (
        main(
            [
                "inspect",
                str(tmp_path),
                "--config",
                str(config),
                "--out",
                str(tmp_path / "inspection.json"),
            ]
        )
        == 2
    )
    assert "No supported L3 episodes" in capsys.readouterr().err
