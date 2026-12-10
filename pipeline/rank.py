"""Stage 2 of the pipeline, the ranking: label-free windows over the screen's maps, each with Yupeng Tang's crack test.

    ./run.sh pipeline.rank RUN [--top 5] [--window-mm 10] [--fit-windows]

Per piece, on the read face only (READ_FACE, by geometry): the map smoothed (sigma 8 px) on the mesh; windows of --window-mm (default 1 cm) every half window
with >= 50% mesh; score = the mean of the top 2% of the smoothed map inside the window (no labels, no eye). Every window
also gets the crack ratio (Yupeng Tang, vesuvius-fl-followup checks/crack_test.py, MIT): the share of ink (the map's
z >= 0.885 inside the window) within 5 px of a dark CT pixel (the darkest 10% of the surface layer, smoothed 1.5 px) over
the share more than 20 px away. Crack-like windows (>= 2) are listed but never ranked into the top N; overlapping windows
on one piece keep only the best. The window's centre is carried to scan coordinates through the piece's own xyz grid.

Known limitation (December): on a piece smaller than the window in either direction, the window is clipped to the piece
and scores over that smaller area (a fully meshed 3 x 4 mm piece passes the 50% mesh test). On HerculeX's level pieces this
is about half the ranked windows. --fit-windows (off by default, so existing output is unchanged) ranks only windows whose
full square fits inside the piece.

    ranked.json     {"top": [...], "crack_like": [...], "low": [...], "rule": ...}; "low" holds each piece and side's
                    best window of its bottom third that scores above 0 and is not crack-like, lowest first: the blank controls of stage 3; "scored" lists every window scored
                    ([piece, side, y, x, K, score]), from which stage 3 draws its random blanks, each with piece, side, window px, score, crack ratio,
                    centre_xyz (voxels), centre_px
    timing.json, DONE
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from sampling import column_sampling as sampler
from spots.images import MARGIN_CELLS

# The read face is chosen by geometry, never by a score: "inward" is the face looking towards the scroll axis (the
# umbilicus), the side spots.surfaces.readable's normals are turned away from. Until December the ranking scored both faces
# together, so windows on the face away from the axis competed with the text face.
READ_FACE = "inward"

RULE = (
    "read face = inward (towards the scroll axis, by geometry); "
    "score = mean of the top 2% of the map smoothed 8 px inside a window (>= 50% mesh); crack ratio = ink (z >= 0.885) "
    "share within 5 px of the darkest 10% of the surface CT over the share > 20 px away; crack-like (>= 2) never ranked"
)


def crack_ratio(m, ct, v):
    if v.sum() < 2000:
        return None
    sm = ndimage.gaussian_filter(np.where(v, ct, 0).astype(np.float32), 1.5)
    dark = (sm <= np.percentile(sm[v], 10)) & v
    dist = ndimage.distance_transform_edt(~dark)
    st = m[v]
    lo, hi = np.percentile(st, [1, 99.5])
    s = np.clip((st - lo) / max(hi - lo, 1e-6), 0, 1)
    z = (np.clip((m - lo) / max(hi - lo, 1e-6), 0, 1) - s.mean()) / max(s.std(), 1e-6)
    ink = (z >= 0.885) & v
    near, far = v & (dist <= 5), v & (dist > 20)
    if not near.any() or far.sum() < 2000:
        return None
    return round(float(ink[near].mean() / max(ink[far].mean(), 1e-6)), 3)


def window_row(piece, side, stride, xyz, maps, K, score, y, x):
    """One ranked window: its piece, side, pixel box, score, crack ratio and the scan xyz of its centre node."""
    m, ct, mesh = maps
    cy, cx = y + K // 2, x + K // 2
    gr = min(xyz.shape[1] - 1, max(0, cy // stride - MARGIN_CELLS))
    gc = min(xyz.shape[2] - 1, max(0, cx // stride - MARGIN_CELLS))
    return {
        "piece": piece,
        "side": side,
        "window_px": [y, x, K],
        "score": round(score, 4),
        "crack": crack_ratio(m[y : y + K, x : x + K], ct[y : y + K, x : x + K], mesh[y : y + K, x : x + K]),
        "centre_px": [cy, cx],
        "centre_xyz": [round(float(xyz[i, gr, gc]), 1) for i in range(3)],
    }


def run(run_folder, top=5, window_mm=10.0, fit_windows=False):
    run_folder = Path(run_folder)
    screen = run_folder / "screen"
    if (run_folder / "rank" / "DONE").exists():
        print("rank: done already", flush=True)
        return
    if not (screen / "DONE").exists():
        raise SystemExit("rank: the screen is not done")
    began, windows, lows, scored = time.time(), [], [], []
    um = json.loads((run_folder / "surfaces" / "scroll.json").read_text())["um"]
    K = max(64, round(window_mm * 1000 / um))
    for row_file in sorted(screen.glob("*__piece-*.json")):
        row = json.loads(row_file.read_text())
        name = row_file.stem
        ct = np.load(screen / f"{name}_ct.npy")
        mesh = ct > 0
        xyz, meta = sampler.load_surface(run_folder / "surfaces" / row["block"] / row["piece"])
        for side in (READ_FACE,):
            m = np.nan_to_num(np.load(screen / f"{name}_{side}.npy").astype(np.float32))
            sm = ndimage.gaussian_filter(np.where(mesh, m, 0), 8)
            if not mesh.any():
                continue
            hi = sm >= np.percentile(sm[mesh], 98)
            H, W = mesh.shape
            best = []
            if fit_windows and (H < K or W < K):
                continue  # no full window fits this piece
            for y in range(0, max(1, H - K + 1), K // 2):
                for x in range(0, max(1, W - K + 1), K // 2):
                    v = mesh[y : y + K, x : x + K]
                    if v.mean() < 0.5:
                        continue
                    h = hi[y : y + K, x : x + K] & v
                    score = float(sm[y : y + K, x : x + K][h].mean()) if h.any() else 0.0
                    best.append((score, y, x))
            best.sort(reverse=True)
            scored += [[name, side, y, x, K, round(score, 4)] for score, y, x in best]
            kept = []
            for score, y, x in best:
                if any(abs(y - y2) < K and abs(x - x2) < K for _, y2, x2 in kept):
                    continue
                kept.append((score, y, x))
                if len(kept) >= 3:
                    break

            maps = m, ct, mesh
            windows += [window_row(name, side, meta["stride"], xyz, maps, K, *k) for k in kept]
            for score, y, x in best[(2 * len(best)) // 3 :]:
                if score <= 0:
                    continue
                w = window_row(name, side, meta["stride"], xyz, maps, K, score, y, x)
                if w["crack"] is not None and w["crack"] < 2:
                    lows.append(w)
                    break
    windows.sort(key=lambda w: -w["score"])
    ok = [w for w in windows if w["crack"] is not None and w["crack"] < 2]
    crack_like = [w for w in windows if w["crack"] is not None and w["crack"] >= 2]
    lows.sort(key=lambda w: w["score"])
    out = {
        "rule": RULE + ("; only windows that fit inside the piece (--fit-windows)" if fit_windows else ""),
        "window_mm": window_mm,
        "top": ok[:top],
        "crack_like": crack_like[:top],
        "windows": len(windows),
        "low": lows[:top],
        "scored": scored,
        "ranked_all": ok,
        "crack_like_all": crack_like,
    }
    if fit_windows:
        out["fit_windows"] = True
    (run_folder / "ranked.json").write_text(json.dumps(out, indent=1))
    (run_folder / "rank").mkdir(exist_ok=True)
    (run_folder / "rank" / "timing.json").write_text(
        json.dumps({"seconds": round(time.time() - began, 1), "windows": len(windows)})
    )
    (run_folder / "rank" / "DONE").write_text("")
    print("rank:", len(windows), "windows,", len(ok[:top]), "ranked,", len(crack_like), "crack-like", flush=True)


def main(argv):
    a = argparse.ArgumentParser(prog="pipeline.rank")
    a.add_argument("run")
    a.add_argument("--top", type=int, default=5)
    a.add_argument("--window-mm", type=float, default=10.0)
    a.add_argument(
        "--fit-windows",
        action="store_true",
        help="rank only windows whose full square fits inside the piece (off by default: pieces under the window are clipped)",
    )
    x = a.parse_args(argv)
    run(x.run, x.top, x.window_mm, x.fit_windows)


if __name__ == "__main__":
    main(sys.argv[1:])
