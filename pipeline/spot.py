"""Stage 3 of the pipeline: each ranked window becomes a spot folder that spots.claim reads unchanged.

    ./run.sh pipeline.spot RUN [--blanks 3] [--pad-mm 4] [--scratch DIR]

For each window of ranked.json "top" (the candidates) and the first --blanks of "low" (each piece and side's
best window of its bottom third that scores above 0 and is not crack-like, kept only when it scores below every candidate and lies on none: the blank
controls: "low-screen blanks"), plus as many "random blanks" drawn from every scored window of the run's sheet with no
score filter (seeded, the seed in spots.json, so that "the claim reads higher than its blanks" is not true by construction), the stage-0 piece's grid is cut round the window
(the window plus --pad-mm, so the claim's frame, the circle plus 3 mm, is all rendered), rendered to 67 layers with the
screen's own renderer and the screen's own scroll axis (the same side is the same side), CT fetched into --scratch and
deleted after, and written as a spot folder:

    RUN/spots/<spot_id>/manifest.json   {spot: {spot_id, scroll, scan, x_mm, y_mm, area_cm2, place}, surfaces: {m7:
                                         {best_depth: 0}}, pipeline: {role, window}}; the circle is the window's inscribed
                                         circle, centred on the window; depth 0 is the screen's depth, fixed before any claim
    RUN/spots/<spot_id>/pieces.json     {axis, pieces: [one record: the cut grid, placed on the stage-0 piece's own sheet]}
    RUN/spots/<spot_id>/stacks/m7/<piece>.npy   the 67-layer uint8 render (deleted by the claim stage once read)
    RUN/spots/spots.json, DONE

The manifest's "herculex" block is the spot as a row of HerculeX's own spots table (spots.catalogue): sheet mm on the
stage-0 piece, scan voxels of the mesh nodes inside the circle (centre_xyz, box_low_xyz, box_high_xyz), the piece. A spot
a person circles in HerculeX's viewer goes through the same claim step (pipeline.claim --spots ID or FOLDER).
Each spot also records its handedness (handedness()): whether its unmirrored image shows the surface as seen from the
scroll's centre (+1) or from outside (-1); about a fifth of HerculeX pieces of another scroll and of 0846A are opposite-handed, and
the claim stage shows both orientations, labelled, never one picked.

Spot ids: <scroll>-c<NN> for candidates (rank order), <scroll>-b<NN> for blanks (lowest first).
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

from pipeline.screen import store_for
from sampling import column_sampling as sampler
from sampling.piece_images import axis_of_pieces
from spots.images import MARGIN_CELLS
from spots.surfaces import LAYERS, readable
from storage.data_roots import own_scratch


def cut(run_folder, w, pad_px, folder):
    """The stage-0 piece of window W cut to the window plus PAD_PX, written as a tifxyz in FOLDER; its node box."""
    block, piece = w["piece"].split("__")
    src = run_folder / "surfaces" / block / piece
    xyz, meta = sampler.load_surface(src)
    st = meta["stride"]
    y, x, K = w["window_px"]
    y, x = y - MARGIN_CELLS * st, x - MARGIN_CELLS * st
    r0, c0 = max(0, (y - pad_px) // st), max(0, (x - pad_px) // st)
    r1 = min(xyz.shape[1], math.ceil((y + K + pad_px) / st) + 1)
    c1 = min(xyz.shape[2], math.ceil((x + K + pad_px) / st) + 1)
    folder.mkdir(parents=True, exist_ok=True)
    for k, a in zip("xyz", xyz):
        tifffile.imwrite(folder / f"{k}.tif", np.ascontiguousarray(a[r0:r1, c0:c1]))
    (folder / "meta.json").write_text(json.dumps(meta))
    return (r0, r1, c0, c1), meta


def handedness(margined, outward):
    """+1 when the grid's column x row cross product points along the outward normal (median), -1 when against it."""
    P = np.asarray(margined, dtype=np.float64)
    o = np.asarray(outward, dtype=np.float64)
    if o.shape[-1] == 3 and o.shape[0] != 3:
        o = np.moveaxis(o, -1, 0)
    pu, pv = P[:, :-1, 1:] - P[:, :-1, :-1], P[:, 1:, :-1] - P[:, :-1, :-1]
    good = (P[0, :-1, :-1] > 0) & (P[0, :-1, 1:] > 0) & (P[0, 1:, :-1] > 0)
    dot = (np.cross(pu, pv, axis=0) * o[:, :-1, :-1]).sum(axis=0)
    return int(np.sign(np.median(dot[good]))) if good.any() else 0


def herculex_row(spot, xyz, nodes, st, um_mm, centre_px, radius_px, unit, piece, source):
    """The spot as a row of HerculeX's spots table (spots.catalogue.row_of's fields that a ranked window has), so a spot
    the screen found and a spot a person circled share one coordinate system: sheet mm on the stage-0 piece's own sheet,
    and the scan's voxels of the mesh nodes inside the circle (centre and box)."""
    r0, _, c0, _ = nodes
    rr, cc = np.mgrid[0 : xyz.shape[1], 0 : xyz.shape[2]]
    py, px = (r0 + rr) * st, (c0 + cc) * st
    inside = ((py - centre_px[0]) ** 2 + (px - centre_px[1]) ** 2 <= radius_px**2) & (xyz[0] > 0)
    points = xyz[:, inside].T
    turn = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    outline = np.stack([centre_px[1] + radius_px * np.cos(turn), centre_px[0] + radius_px * np.sin(turn)], 1) * um_mm
    has = len(points) > 0
    return {
        "spot_id": spot["spot_id"],
        "scroll": spot["scroll"],
        "scan": spot["scan"],
        "route": "pipeline",
        "source": source,
        "sheet_key": f"pipeline:{unit}",
        "page": None,
        "labeller": "pipeline (label-free screen)",
        "target": False,
        "location_available": has,
        "outline_mm": outline.round(3).tolist(),
        "x_mm": spot["x_mm"],
        "y_mm": spot["y_mm"],
        "width_mm": round(2 * radius_px * um_mm, 2),
        "height_mm": round(2 * radius_px * um_mm, 2),
        "area_cm2": spot["area_cm2"],
        "cells_inside": int(inside.sum()),
        "pieces": [{"unit": unit, "piece": piece, "cells": int(inside.sum()), "share": 1.0}],
        "n_pieces": 1,
        "main_piece": f"{unit}/{piece}",
        "main_share": 1.0,
        "centre_xyz": [round(float(v), 1) for v in points.mean(0)] if has else None,
        "box_low_xyz": [round(float(v), 1) for v in points.min(0)] if has else None,
        "box_high_xyz": [round(float(v), 1) for v in points.max(0)] if has else None,
        "node_mm": round(st * um_mm, 5),
        "voxel_um": round(um_mm * 1000, 3),
    }


def build(run_folder, w, spot_id, role, axis, scroll_row, pad_mm, window_mm, scratch):
    out = run_folder / "spots" / spot_id
    name = "piece"
    stack_path = out / "stacks" / "m7" / f"{name}.npy"
    if (out / "manifest.json").exists() and stack_path.exists():
        return 0, json.loads((out / "manifest.json").read_text())["pipeline"].get("handedness", 0)
    um_mm = scroll_row["um"] / 1000
    (r0, r1, c0, c1), meta = cut(run_folder, w, round(pad_mm / um_mm), scratch / "surface" / spot_id)
    st = meta["stride"]
    surface = readable("original", scratch / "surface" / spot_id, axis)
    store, bricks = store_for(scroll_row["scroll"], scroll_row["scan"], scratch / "ct" / spot_id, surface)
    margined, outward, m = surface
    hand = handedness(margined, outward)
    stack = sampler.flatten(margined, m["stride"], outward, store, layers=LAYERS).cube
    shutil.rmtree(scratch / "ct" / spot_id, ignore_errors=True)
    stack_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(stack_path, np.ascontiguousarray(np.asarray(stack), dtype=np.uint8))
    cy, cx = w["centre_px"]
    cy, cx = cy - MARGIN_CELLS * st, cx - MARGIN_CELLS * st
    record = {
        "name": name,
        "unit": w["piece"],
        "piece": w["piece"],
        "crop": [0, r1 - r0, 0, c1 - c0],
        "layout": {
            "x_mm": c0 * st * um_mm,
            "y_mm": r0 * st * um_mm,
            "flip_rows": False,
            "flip_cols": False,
            "um": um_mm,
            "stride": st,
            "shape": [r1 - r0, c1 - c0],
            "area": float((r1 - r0) * (c1 - c0) * (st * um_mm) ** 2),
        },
    }
    (out / "pieces.json").write_text(json.dumps({"axis": axis.tolist(), "pieces": [record]}, indent=1))
    spot = {
        "spot_id": spot_id,
        "scroll": scroll_row["scroll"],
        "scan": scroll_row["scan"],
        "x_mm": round(cx * um_mm, 4),
        "y_mm": round(cy * um_mm, 4),
        "area_cm2": round(math.pi * (window_mm / 2) ** 2 / 100, 4),
        "place": f"{w['piece']} {w['side']} window {w['window_px']}",
    }
    block, piece = w["piece"].split("__")
    xyz, _ = sampler.load_surface(scratch / "surface" / spot_id)
    hx_row = herculex_row(
        spot,
        xyz,
        (r0, r1, c0, c1),
        st,
        um_mm,
        (cy, cx),
        window_mm / 2 / um_mm,
        block,
        piece,
        scroll_row.get("source", "hx"),
    )
    manifest = {
        "spot": spot,
        "surfaces": {"m7": {"best_depth": 0}},
        "herculex": hx_row,
        "pipeline": {
            "role": role,
            "blank_set": w.get("blank_set"),
            "window": w,
            "nodes": [r0, r1, c0, c1],
            "bricks": bricks,
            "handedness": hand,
            "unmirrored_face": "from the scroll centre" if hand > 0 else "from outside" if hand < 0 else "unknown",
        },
        "note": "pipeline stage 3: a ranked window as a spot folder; circle = the window's inscribed circle",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return bricks, hand


KNOWN_ID = "PHerc0841-w00-known"


def known(run_folder, scratch):
    """The positive control as a spot folder: pipeline.control's PHerc0841 w00 known-text crop, a 1 cm circle in its middle."""
    from pipeline import control

    out = run_folder / "spots" / KNOWN_ID
    stack_path = out / "stacks" / "m7" / "piece.npy"
    if (out / "manifest.json").exists() and stack_path.exists():
        return json.loads((out / "manifest.json").read_text())["pipeline"]["handedness"]
    work = scratch / "known"
    full = work / "mesh"
    full.mkdir(parents=True, exist_ok=True)
    for k in ("x.tif", "y.tif", "z.tif", "meta.json"):
        (full / k).write_bytes(control.fetch(f"{control.MESH}/{k}"))
    xyz_full = np.stack([tifffile.imread(full / f"{k}.tif") for k in "xyz"])
    meta = json.loads((full / "meta.json").read_text())
    st = round(1 / meta["scale"][0])
    axis = control.scan_axis()
    (R0, R1), (C0, C1) = control.ROWS, control.COLS
    piece = work / "piece"
    piece.mkdir(exist_ok=True)
    xyz = xyz_full[:, R0:R1, C0:C1]
    for k, a in zip("xyz", xyz):
        tifffile.imwrite(piece / f"{k}.tif", np.ascontiguousarray(a))
    meta.update(stride=st, voxel_um=9.366)
    (piece / "meta.json").write_text(json.dumps(meta))
    surface = readable("original", piece, axis)
    store, bricks = store_for(control.SCROLL, control.SCAN, work / "ct", surface)
    margined, outward, m = surface
    hand = handedness(margined, outward)
    stack = sampler.flatten(margined, m["stride"], outward, store, layers=LAYERS).cube
    stack_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(stack_path, np.ascontiguousarray(np.asarray(stack), dtype=np.uint8))
    shutil.rmtree(work, ignore_errors=True)
    um_mm = 9.366 / 1000
    rows, cols = R1 - R0, C1 - C0
    cy, cx = (rows - 1) * st / 2, (cols - 1) * st / 2
    record = {
        "name": "piece",
        "unit": "20260220213127-w00",
        "piece": "crop",
        "crop": [0, rows, 0, cols],
        "layout": {
            "x_mm": 0.0,
            "y_mm": 0.0,
            "flip_rows": False,
            "flip_cols": False,
            "um": um_mm,
            "stride": st,
            "shape": [rows, cols],
            "area": float(rows * cols * (st * um_mm) ** 2),
        },
    }
    (out / "pieces.json").write_text(json.dumps({"axis": axis.tolist(), "pieces": [record]}, indent=1))
    spot = {
        "spot_id": KNOWN_ID,
        "scroll": control.SCROLL,
        "scan": control.SCAN,
        "x_mm": round(cx * um_mm, 4),
        "y_mm": round(cy * um_mm, 4),
        "area_cm2": round(math.pi * 0.5**2, 4),
        "place": "PHerc0841 w00 known-text crop",
    }
    hx_row = herculex_row(
        spot,
        xyz,
        (0, rows, 0, cols),
        st,
        um_mm,
        (cy, cx),
        5.0 / um_mm,
        "20260220213127-w00",
        f"rows {R0}-{R1 - 1} cols {C0}-{C1 - 1}",
        "open data",
    )
    manifest = {
        "spot": spot,
        "surfaces": {"m7": {"best_depth": 0}},
        "herculex": hx_row,
        "pipeline": {
            "role": "known-text",
            "side": control.SIDE,
            "bricks": bricks,
            "handedness": hand,
            "unmirrored_face": "from the scroll centre" if hand > 0 else "from outside" if hand < 0 else "unknown",
        },
        "note": "the positive control (pipeline.control's crop) as a spot: the yardstick for the blanks",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return hand


SEED = 20261125


def run(run_folder, blanks=3, pad_mm=4.0, scratch=None, with_known=True, seed=SEED):
    run_folder = Path(run_folder)
    out = run_folder / "spots"
    if (out / "DONE").exists():
        print("spot: done already", flush=True)
        return out
    if not (run_folder / "rank" / "DONE").exists():
        raise SystemExit("spot: the rank is not done")
    ranked = json.loads((run_folder / "ranked.json").read_text())
    scroll_row = json.loads((run_folder / "surfaces" / "scroll.json").read_text())
    scroll = scroll_row["scroll"]
    surfaces = run_folder / "surfaces"
    axis = axis_of_pieces([p for p in surfaces.iterdir() if p.is_dir()])
    scratch = Path(scratch or (Path.cwd() / "runtime" / "scratch")) / "spot"
    out.mkdir(parents=True, exist_ok=True)
    chosen = [(f"{scroll}-c{k:02d}", "candidate", w) for k, w in enumerate(ranked["top"], 1)]

    def apart(w, c):
        y, x, K = w["window_px"]
        y2, x2, K2 = c["window_px"]
        return w["piece"] != c["piece"] or abs(y - y2) >= max(K, K2) or abs(x - x2) >= max(K, K2)

    floor = min((w["score"] for w in ranked["top"]), default=1.0)
    low = [w for w in ranked.get("low", []) if w["score"] < floor and all(apart(w, c) for c in ranked["top"])]
    chosen += [(f"{scroll}-b{k:02d}", "blank", dict(w, blank_set="low-screen")) for k, w in enumerate(low[:blanks], 1)]
    pool = [
        {
            "piece": p,
            "side": sd,
            "window_px": [y, x, K],
            "score": sc,
            "crack": None,
            "blank_set": "random",
            "centre_px": [y + K // 2, x + K // 2],
            "centre_xyz": None,
        }
        for p, sd, y, x, K, sc in ranked.get("scored", [])
    ]
    pool = [w for w in pool if all(apart(w, c) for c in ranked["top"])]
    rng = np.random.default_rng(seed)
    picked = []
    for k in rng.permutation(len(pool)):
        if all(apart(pool[k], q) for q in picked):
            picked.append(pool[k])
        if len(picked) == blanks:
            break
    chosen += [(f"{scroll}-r{k:02d}", "blank", w) for k, w in enumerate(picked, 1)]
    began, rows = time.time(), []
    for spot_id, role, w in chosen:
        t0 = time.time()
        bricks, hand = build(run_folder, w, spot_id, role, axis, scroll_row, pad_mm, ranked["window_mm"], scratch)
        rows.append(
            {
                "spot_id": spot_id,
                "role": role,
                "blank_set": w.get("blank_set"),
                "side": w["side"],
                "score": w["score"],
                "crack": w["crack"],
                "centre_xyz": w["centre_xyz"],
                "bricks": bricks,
                "handedness": hand,
                "seconds": round(time.time() - t0, 1),
            }
        )
        print("spot", spot_id, role, w["side"], w["score"], rows[-1]["seconds"], "s", flush=True)
    if with_known:
        from pipeline import control

        t0 = time.time()
        hand = known(run_folder, scratch)
        rows.append(
            {
                "spot_id": KNOWN_ID,
                "role": "known-text",
                "side": control.SIDE,
                "score": None,
                "crack": None,
                "centre_xyz": None,
                "bricks": None,
                "handedness": hand,
                "seconds": round(time.time() - t0, 1),
            }
        )
        print("spot", KNOWN_ID, "known-text", round(time.time() - t0, 1), "s", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    (out / "spots.json").write_text(
        json.dumps({"spots": rows, "random_blank_seed": seed, "seconds": round(time.time() - began, 1)}, indent=1)
    )
    (out / "DONE").write_text("")
    return out


def main(argv):
    a = argparse.ArgumentParser(prog="pipeline.spot")
    a.add_argument("run")
    a.add_argument("--blanks", type=int, default=3)
    a.add_argument("--pad-mm", type=float, default=4.0)
    a.add_argument(
        "--scratch", help="the CT lives in DIR/scratch-spot-RUN and is deleted after (default: runtime/scratch)"
    )
    a.add_argument("--seed", type=int, default=SEED, help="the random blanks' seed (written to spots.json)")
    a.add_argument("--no-known", action="store_true", help="skip the known-text spot (the blanks' yardstick)")
    x = a.parse_args(argv)
    scratch = own_scratch(x.scratch, f"spot-{Path(x.run).resolve().name}")
    run(x.run, x.blanks, x.pad_mm, scratch, not x.no_known, x.seed)


if __name__ == "__main__":
    main(sys.argv[1:])
