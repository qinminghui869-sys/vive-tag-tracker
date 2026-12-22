from vive_tag_tracker.cli import main


def test_labels_command_uses_builtin_template_by_default(tmp_path):
    assert main(["labels", "--out", str(tmp_path / "labels")]) == 0
    assert (tmp_path / "labels/labels.pdf").is_file()
    assert (tmp_path / "labels/labels-print.pdf").is_file()


def test_repair_rejects_same_source_and_output(tmp_path, capsys):
    assert main(["repair", str(tmp_path), "--out", str(tmp_path)]) == 2
    assert "separate" in capsys.readouterr().err
