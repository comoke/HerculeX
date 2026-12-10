"""Rediscovery's truth labels count only the read face (pipeline.rank.READ_FACE): a window on the far face of a truth piece,
at the same place on the published mesh, is not a truth window (it used to be)."""

import json

import numpy as np
import tifffile

from pipeline import rediscover


def test_truth_windows_are_on_the_read_face_only(tmp_path):
    mesh = tmp_path / "mesh"
    mesh.mkdir()
    g = 20
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    for a, v in zip("xyz", (xx * 10 + 100, yy * 10 + 100, np.full((g, g), 500.0, np.float32))):
        tifffile.imwrite(mesh / f"{a}.tif", v)
    (mesh / "meta.json").write_text(json.dumps({"format": "tifxyz", "type": "seg", "scale": [0.1, 0.1]}))
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps({"mesh": str(mesh), "mm": 0.3, "um": 9.362, "truth_pieces": ["rows-0000-0012/piece-0001"]})
    )
    run = tmp_path / "run"
    run.mkdir()
    on, off = [150.0, 150.0, 500.0], [5000.0, 5000.0, 5000.0]

    def w(side, xyz, s):
        return {
            "piece": "rows-0000-0012__piece-0001",
            "side": side,
            "centre_xyz": xyz,
            "score": s,
            "window_px": [0, 0, 64],
        }

    ranked = {
        "ranked_all": [w("outward", on, 0.9), w("inward", on, 0.8), w("inward", off, 0.5), w("outward", off, 0.4)],
        "crack_like_all": [],
    }
    (run / "ranked.json").write_text(json.dumps(ranked))
    out = rediscover.score(run, truth, shuffles=10)
    assert out["K_truth_windows"] == 1, out["K_truth_windows"]
    assert out["r1"] == 2
