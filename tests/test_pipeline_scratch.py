"""The pipeline and its stages delete only a scratch folder of their own, never anything else in --scratch."""

import contextlib

import pytest

from pipeline import control, screen, spot
from pipeline.__main__ import folders, main
from spots import context


def test_the_scratch_folder_is_the_run_s_own(tmp_path):
    _, scratch = folders("S-1", tmp_path / "out", tmp_path)
    assert scratch == tmp_path.resolve() / "scratch-S-1"
    _, default = folders("S-1", tmp_path / "out")
    assert default == tmp_path.resolve() / "scratch-S-1"


def test_out_and_scratch_may_not_hold_one_another(tmp_path):
    with pytest.raises(SystemExit):
        folders("S-1", tmp_path / "scratch-S-1" / "out", tmp_path)
    with pytest.raises(SystemExit):
        folders("S-1", tmp_path, tmp_path / "x")
    folders("S-1", tmp_path / "out", tmp_path)


def test_a_run_keeps_what_was_already_in_scratch(tmp_path):
    # an earlier run's OUT, named SCROLL-SCAN as the default is, and a folder a stage could mistake for its own
    kept = [tmp_path / "kept.txt", tmp_path / "PHerc0846B-20250804142305" / "ranked.json", tmp_path / "spot" / "a.txt"]
    for f in kept:
        f.parent.mkdir(exist_ok=True)
        f.write_text("not the pipeline's")
    out = tmp_path / "out"
    argv = ["PHerc0846B", "--scan", "20250804142305", "--no-control", "--surfaces", str(tmp_path / "none")]
    assert main([*argv, "--out", str(out), "--scratch", str(tmp_path)]) == 1
    assert [f.read_text() for f in kept] == ["not the pipeline's"] * 3
    assert not (tmp_path / "scratch-PHerc0846B-20250804142305").exists()
    assert "PIPELINE_END fail" in (out / "pipeline.log").read_text()


@pytest.mark.parametrize(
    ("module", "called", "argv", "name"),
    [
        (screen, "run", ["RUN"], "scratch-screen-RUN"),
        (screen, "extra_arms", ["RUN", "--extra-arms", "studio"], "scratch-arms-RUN"),
        (spot, "run", ["RUN"], "scratch-spot-RUN"),
        (control, "run", ["RUN"], "scratch-control-RUN"),
        (context, "write", ["RUN", "SPOT", "--side", "inward"], "scratch-context-SPOT"),
    ],
)
def test_a_stage_run_alone_gets_a_folder_of_its_own(tmp_path, monkeypatch, module, called, argv, name):
    seen = []
    monkeypatch.setattr(module, called, lambda *a, **k: seen.extend([*a, *k.values()]) or True)
    with contextlib.suppress(SystemExit):
        module.main([*argv, "--scratch", str(tmp_path)])
    assert tmp_path.resolve() / name in seen
    assert str(tmp_path) not in seen
