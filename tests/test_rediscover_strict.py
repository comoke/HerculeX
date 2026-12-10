"""The strict rediscovery rule (December): a truth window lies within NORMAL_VX of the published mesh along its normal,
on the read face; the oracle row (windows ranked by the winners' own read) must reach AUC 0.95 and the shuffle row sits
near 0.5. Known answers on a flat synthetic mesh."""

import json

import numpy as np
import tifffile

from pipeline import rediscover


def test_strict_rows_known_answers(tmp_path):
    mesh = tmp_path / "mesh"
    mesh.mkdir()
    g = 40
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    for a, v in zip("xyz", (xx * 10 + 100, yy * 10 + 100, np.full((g, g), 500.0, np.float32))):
        tifffile.imwrite(mesh / f"{a}.tif", v)
    (mesh / "meta.json").write_text(json.dumps({"format": "tifxyz", "type": "seg", "scale": [0.1, 0.1]}))
    oracle = tmp_path / "oracle.npy"
    np.save(oracle, np.full((g, g), 0.9, np.float32))
    truth = {
        "mesh": str(mesh),
        "mm": 0.3,
        "um": 9.362,
        "truth_pieces": ["rows-0000-0012/piece-0001"],
        "oracle_read": str(oracle),
    }
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        on_sheet = i % 3 == 0
        dz = (
            rng.uniform(-3, 3) if on_sheet else rng.choice([-1, 1]) * rng.uniform(12, 30)
        )  # 12-30 vx off: not the same sheet
        xyz = [150.0 + 5 * (i % 20), 150.0 + 5 * (i // 20), 500.0 + dz]
        rows.append(
            {
                "piece": "rows-0000-0012__piece-0001",
                "side": "inward",
                "centre_xyz": xyz,
                "score": float(rng.random()),
                "window_px": [0, 0, 64],
            }
        )
    rows.append(dict(rows[0], side="outward"))  # the far face of a truth place: never truth
    out = rediscover.strict_rows(rows, truth, shuffles=200)
    assert out["K_truth_windows"] == 20, out["K_truth_windows"]
    assert out["oracle"]["pass"] and out["oracle"]["auc"] >= 0.95, out["oracle"]
    assert abs(out["shuffle"]["median_auc"] - 0.5) < 0.1, out["shuffle"]
