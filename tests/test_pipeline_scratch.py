"""The pipeline deletes only a scratch folder of its own, never anything else in --scratch."""

import pytest

from pipeline.__main__ import folders, main


def test_the_scratch_folder_is_the_run_s_own(tmp_path):
    _, scratch = folders("S-1", tmp_path / "out", tmp_path)
    assert scratch == tmp_path.resolve() / "S-1"
    _, default = folders("S-1", tmp_path / "out")
    assert default == tmp_path.resolve() / "scratch-S-1"


def test_out_and_scratch_may_not_hold_one_another(tmp_path):
    with pytest.raises(SystemExit):
        folders("S-1", tmp_path / "S-1" / "out", tmp_path)
    with pytest.raises(SystemExit):
        folders("S-1", tmp_path, tmp_path / "x")
    folders("S-1", tmp_path / "out", tmp_path)


def test_a_run_keeps_what_was_already_in_scratch(tmp_path):
    kept = tmp_path / "kept.txt"
    kept.write_text("not the pipeline's")
    out = tmp_path / "out"
    argv = ["PHerc0846B", "--scan", "20250804142305", "--no-control", "--surfaces", str(tmp_path / "none")]
    assert main([*argv, "--out", str(out), "--scratch", str(tmp_path)]) == 1
    assert kept.read_text() == "not the pipeline's"
    assert "PIPELINE_END fail" in (out / "pipeline.log").read_text()
