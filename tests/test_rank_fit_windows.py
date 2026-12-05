"""pipeline.rank: a piece smaller than the window gets a clipped window by default (output unchanged); --fit-windows
ranks only windows whose full square fits inside the piece."""

import json

import numpy as np

from pipeline import rank

UM = 1000.0  # 1 px = 1 mm, so the default 10 mm window is K = 64 px (the floor)


def make_run(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "surfaces").mkdir(parents=True)
    (run / "surfaces" / "scroll.json").write_text(json.dumps({"um": UM}))
    screen = run / "screen"
    screen.mkdir()
    rng = np.random.default_rng(0)
    for name, shape in (("b__piece-big", (160, 160)), ("b__piece-small", (40, 50))):
        (screen / f"{name}.json").write_text(json.dumps({"block": "b", "piece": name.split("__")[1]}))
        np.save(screen / f"{name}_ct.npy", np.full(shape, 100, np.uint8))
        for side in ("inward", "outward"):
            np.save(screen / f"{name}_{side}.npy", rng.random(shape).astype(np.float16))
    (screen / "DONE").write_text("")
    monkeypatch.setattr(rank.sampler, "load_surface", lambda folder: (np.zeros((3, 4, 4)), {"stride": 16}))
    return run


def ranked(run, **kw):
    rank.run(run, top=50, **kw)
    out = json.loads((run / "ranked.json").read_text())
    (run / "rank" / "DONE").unlink()
    return out


def test_default_keeps_clipped_windows_and_fit_windows_drops_them(tmp_path, monkeypatch):
    run = make_run(tmp_path, monkeypatch)
    default = ranked(run)
    pieces = {w[0] for w in default["scored"]}
    assert pieces == {"b__piece-big", "b__piece-small"}  # the small piece still gets a (clipped) window
    assert "fit_windows" not in default and default["rule"] == rank.RULE
    small = [w for w in default["scored"] if w[0] == "b__piece-small"]
    assert small and all(w[2:5] == [0, 0, 64] for w in small)

    fit = ranked(run, fit_windows=True)
    assert {w[0] for w in fit["scored"]} == {"b__piece-big"}
    assert fit["fit_windows"] is True and fit["rule"].startswith(rank.RULE) and "fit inside the piece" in fit["rule"]
    assert fit["scored"] == [w for w in default["scored"] if w[0] == "b__piece-big"]


def test_cli_flag(tmp_path, monkeypatch):
    run = make_run(tmp_path, monkeypatch)
    rank.main([str(run), "--fit-windows"])
    assert json.loads((run / "ranked.json").read_text())["fit_windows"] is True
