"""A piece whose surface shell touches no CT (a 0-byte brick store) is skipped and reported, not a crash
(PHerc1667 12-01: ValueError: cannot mmap an empty file after 29.95 of 30 cm2)."""

import json
from types import SimpleNamespace

import numpy as np

from pipeline import screen
from storage.brick_store import BrickStore


def test_screen_skips_and_reports_a_piece_with_no_ct(tmp_path, monkeypatch):
    run = tmp_path / "run"
    surfaces = run / "surfaces"
    for name in ("piece-0000", "piece-0001"):
        (surfaces / "b" / name).mkdir(parents=True)
    (surfaces / "scroll.json").write_text(json.dumps({"scroll": "PHercX", "scan": "1"}))
    (surfaces / "DONE").write_text("")
    pieces = [("b", surfaces / "b" / "piece-0000", 2.0), ("b", surfaces / "b" / "piece-0001", 0.05)]
    monkeypatch.setattr(screen, "plan", lambda *a: (pieces, 2.05))
    monkeypatch.setattr(screen, "spacing_check", lambda p: {"off": {}, "stop": None})
    monkeypatch.setattr(screen, "axis_of_pieces", lambda p: np.zeros(3))
    monkeypatch.setattr(screen, "readable", lambda kind, piece, axis: (piece.name, None, {"stride": 16}))

    def store_for(scroll, scan, folder, surface, cache=None):
        store = BrickStore(folder, shape=(128, 128, 128))
        if surface[0] == "piece-0000":  # one brick of CT; piece-0001's shell touches none
            store.put((0, 0, 0), bytes(128**3))
            store.save()
            return BrickStore(folder), 1
        return store, 0

    def flatten(margined, stride, outward, store, layers):
        np.memmap(store.path, dtype=np.uint8, mode="r")  # what column_sampling.flatten does first
        return SimpleNamespace(cube=np.ones((layers, 8, 8), np.uint8))

    reader = SimpleNamespace(name="fake", read=lambda planes: np.zeros((8, 8), np.float32))
    monkeypatch.setattr(screen, "store_for", store_for)
    monkeypatch.setattr(screen.sampler, "flatten", flatten)
    monkeypatch.setattr(screen.readers, "get", lambda name: reader)
    monkeypatch.setattr(screen.readers, "planes", lambda r, stack, d, side: stack)

    out = screen.run(run, "fake", scratch=tmp_path / "scratch", cache_gb=0)
    assert (out / "DONE").exists()
    assert (out / "b__piece-0000.json").exists() and not (out / "b__piece-0001.json").exists()
    assert json.loads((out / "skipped.json").read_text()) == [
        {"piece": "b__piece-0001", "cm2": 0.05, "why": "no CT in the surface's shell"}
    ]
    assert json.loads((out / "timing.json").read_text())["skipped"] == 1
