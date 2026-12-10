"""The ranking reads one face, chosen by geometry (pipeline.rank.READ_FACE = "inward"), never the brighter one: a run whose
outward maps are brighter everywhere still ranks only inward windows."""

import json

import numpy as np
import tifffile

from pipeline import rank


def _run(tmp_path):
    run = tmp_path / "run"
    piece = run / "surfaces" / "rows-0000-0012" / "piece-0001"
    piece.mkdir(parents=True)
    (run / "surfaces" / "scroll.json").write_text(json.dumps({"um": 50.0}))
    g = 40
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    for a, v in zip("xyz", (xx * 4 + 100, yy * 4 + 100, np.full((g, g), 500.0, np.float32))):
        tifffile.imwrite(piece / f"{a}.tif", v.astype(np.float32))
    (piece / "meta.json").write_text(
        json.dumps({"format": "tifxyz", "type": "seg", "scale": [0.25, 0.25], "stride": 4})
    )
    screen = run / "screen"
    screen.mkdir()
    name = "rows-0000-0012__piece-0001"
    rng = np.random.default_rng(0)
    np.save(screen / f"{name}_ct.npy", np.full((400, 400), 120, np.uint8))
    np.save(screen / f"{name}_inward.npy", (rng.random((400, 400)) * 0.3).astype(np.float16))
    np.save(screen / f"{name}_outward.npy", (0.6 + rng.random((400, 400)) * 0.3).astype(np.float16))
    (screen / f"{name}.json").write_text(json.dumps({"block": "rows-0000-0012", "piece": "piece-0001"}))
    (screen / "DONE").write_text("")
    return run


def test_rank_reads_the_geometric_face_only(tmp_path):
    run = _run(tmp_path)
    rank.run(run, top=5, window_mm=10.0)
    out = json.loads((run / "ranked.json").read_text())
    sides = {w["side"] for w in out["ranked_all"] + out["crack_like_all"] + out["low"]} | {
        row[1] for row in out["scored"]
    }
    assert rank.READ_FACE == "inward"
    assert out["scored"], "nothing was scored"
    assert sides == {"inward"}, sides
