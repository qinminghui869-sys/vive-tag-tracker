from vive_tag_tracker.cli import main


def test_labels_command_uses_builtin_template_by_default(tmp_path):
    assert main(["labels", "--out", str(tmp_path / "labels")]) == 0
    assert (tmp_path / "labels/labels.pdf").is_file()
    assert (tmp_path / "labels/labels-print.pdf").is_file()


def test_repair_rejects_same_source_and_output(tmp_path, capsys):
    assert main(["repair", str(tmp_path), "--out", str(tmp_path)]) == 2
    assert "separate" in capsys.readouterr().err


def test_hand_commands_share_mount_options(tmp_path, monkeypatch):
    from vive_tag_tracker.pipeline import hand_overlay

    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(hand_overlay, "fit_and_overlay", capture)
    monkeypatch.setattr(hand_overlay, "fit_batch", capture)
    for command in ("fit-hands", "fit-hands-batch"):
        assert main([command, "episode", "--out", str(tmp_path), "--flip-y", "--dy-mm", "85"]) == 0
    assert calls[1].pop("workers") == 4
    assert calls[0] == calls[1]
    assert calls[0]["force_flip_y"]
    assert calls[0]["camera_stream"] == "rectified"
