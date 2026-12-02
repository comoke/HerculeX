"""Stage 1 of the pipeline, the screen: every piece of RUN/surfaces read by one reader at the surface, both stack orders.

    ./run.sh pipeline.screen RUN [--reader reader-v3] [--max-cm2 N] [--scratch DIR]
    ./run.sh pipeline.screen RUN --extra-arms studio [--scratch DIR]   (addendum 10f: Studio's two arms on a done --arms screen)

For each piece of stage 0 (`surfaces/<block>/piece-*/`, largest first, up to --max-cm2 cm2 in all): its surface as the
renderer reads it (spots.surfaces.readable), the CT bricks it touches fetched into a per-piece store under --scratch (the
scan's plain `-masked.zarr`, level 0), a 67-layer stack along the normals (sampling.column_sampling.flatten, HerculeX's own
renderer; no external tool), then the reader (spots.readers) on its 17-layer window at depth 0 in both orders. The CT store
and the stack are deleted as soon as the piece is read; only these stay in the run folder:

    screen/<block>__<piece>_{inward,outward}.npy   float16 probability maps, the stack's grid
    screen/<block>__<piece>_ct.npy                 uint8 surface CT layer (layer 33) for the crack test in stage 2
    screen/<block>__<piece>.json                   area, seconds, per-side p99 on the mesh
    screen/plan.json, timing.json, DONE

With --arms (PROTOCOL addendum 10d's search), each piece is also read by every z-mean member in both in-plane
orientations (mirror: the planes flipped left-right, the map flipped back), and after the last piece a z-mean arm per
orientation is written (each member's map as a z-score against its own mean and sd over the screened mesh, averaged):

    screen/arms/<arm>/<block>__<piece>_{inward,outward}.npy   arm = reader-v3, argus-v3, scribble-pu, z-mean, each also -mirrored
    screen/arms/stats.json                                    each member arm's mean and sd over the mesh

A coarse screen: one depth, the tile reader's own single pass. The claim stage reads the chosen spots in full.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from sampling import column_sampling as sampler
from sampling.piece_images import axis_of_pieces
from spots import readers
from spots.surfaces import LAYERS, MIDDLE, readable
from spots.sweep import SIDES
from storage.brick_store import UNKNOWN, BrickStore

BAD_SUFFIXES = (".vcd3d.zarr",)


def plan(surfaces, max_cm2, only=None):
    """(block, piece folder, cm2), largest first, until MAX_CM2; ONLY keeps block/piece names.

    A piece is keyed by block/piece: HerculeX numbers pieces from 0 in every height unit, so piece-0002 of two units is two
    different patches (until 2026-11-27 the key was the bare name, and a run over several units kept only the largest of
    each name). brak and tifxyz sheets are keyed by their uuid, one copy each.
    """
    seen, out, total = set(), [], 0.0
    found = []
    brak = (surfaces / "scroll.json").is_file() and json.loads((surfaces / "scroll.json").read_text()).get(
        "source"
    ) in ("brak", "tifxyz")
    for block in sorted(p for p in surfaces.iterdir() if p.is_dir()):
        for piece in sorted(block.glob("piece-*")):
            meta = json.loads((piece / "meta.json").read_text())
            key = meta["uuid"] if brak else f"{block.name}/{piece.name}"
            found.append((meta.get("area_mm2", 0) / 100, block.name, piece, key))
    for cm2, block, piece, key in sorted(found, key=lambda t: -t[0]):
        if only is not None and f"{block}/{piece.name}" not in only:
            continue
        if key in seen:
            continue
        if max_cm2 and total + cm2 > max_cm2:
            break
        seen.add(key)
        out.append((block, piece, round(cm2, 3)))
        total += cm2
    return out, round(total, 2)


SPACING_TOLERANCE = 0.10
SPACING_STOP_SHARE = 0.05


def spacing_ratio(piece):
    """The piece's median vertex spacing over the spacing its meta.json scale declares (1.0 when they agree), rows and columns."""
    meta = json.loads((piece / "meta.json").read_text())
    xyz, _ = sampler.load_surface(piece)
    P, ok = xyz.astype(np.float64), xyz[0] > 0
    du = np.linalg.norm(P[:, :, 1:] - P[:, :, :-1], axis=0)[ok[:, 1:] & ok[:, :-1]]
    dv = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=0)[ok[1:] & ok[:-1]]
    if not du.size or not dv.size:
        return None
    return round(float(np.median(dv) * meta["scale"][0]), 3), round(float(np.median(du) * meta["scale"][1]), 3)


def spacing_check(pieces):
    """Villa PR #2686's check at stage 0, with the stop rule the Mac fixed on another scroll's HerculeX pieces (2026-11-25)."""
    rows = {f"{b}/{p.name}": (spacing_ratio(p), cm2) for b, p, cm2 in pieces}
    off = {k: v for k, (v, _) in rows.items() if v and max(abs(r - 1) for r in v) > SPACING_TOLERANCE}
    measured = [v for v, _ in rows.values() if v]
    area = sum(cm2 for _, cm2 in rows.values())
    off_share = sum(rows[k][1] for k in off) / area if area else 0.0
    median = [round(float(np.median([v[k] for v in measured])), 3) for k in (0, 1)] if measured else None
    stop = None
    if median and max(abs(r - 1) for r in median) > SPACING_TOLERANCE:
        stop = f"the median vertex spacing over scale is {median[0]} (rows), {median[1]} (columns): more than 10% off 1"
    elif off_share > SPACING_STOP_SHARE:
        stop = (
            f"{len(off)} pieces, {off_share:.1%} of the planned area, have vertex spacing more than 10% off their scale"
        )
    return {
        "rule": "median vertex spacing x meta.json scale, rows and columns; a piece is off past 10%; the run stops when off "
        "pieces exceed 5% of the planned area or the median is more than 10% off (villa PR #2686)",
        "min": min((r for v in measured for r in v), default=None),
        "max": max((r for v in measured for r in v), default=None),
        "median": median,
        "off": off,
        "off_area_share": round(off_share, 4),
        "stop": stop,
    }


def store_for(scroll, scan, folder, surface):
    """A brick store of level 0 holding every brick the surface's 67 layers touch (spots.surfaces.ct_store, one piece)."""
    from sampling.touched_planes import mark_ranges

    store, url = sampler.scan_store(scroll, scan, folder, 0)
    if any(url.rstrip("/").rsplit("/", 1)[0].endswith(s) for s in BAD_SUFFIXES):
        raise SystemExit(f"screen: the scan resolved to {url}, not the plain -masked.zarr")
    ranges = np.empty((*store.grid, 2), dtype=np.int32)
    ranges[..., 0].fill(store.brick[0])
    ranges[..., 1].fill(-1)
    keep = sampler.LAYERS
    sampler.LAYERS = LAYERS
    try:
        margined, outward, meta = surface
        mark_ranges(ranges, store, margined, outward, meta["stride"])
    finally:
        sampler.LAYERS = keep
    indices = np.argwhere((ranges[..., 1] >= 0) & (store.offsets == UNKNOWN))

    def deliver(index, body):
        if body is not None and len(body) != store.size:
            raise ValueError(f"incomplete CT brick {index}")
        store.put(index, body)

    failures = sampler.fetched_all(url, [(tuple(i), "/".join(map(str, i))) for i in indices.tolist()], deliver)
    store.save()
    if failures:
        raise SystemExit(f"screen: {len(failures)} CT bricks failed")
    return BrickStore(folder), len(indices)


def no_ct(store):
    """True when no brick of the store holds data: the surface's shell touches no brick, or only bricks the scan never
    wrote (a 0-byte store, which numpy can't map; PHerc1667 12-01)."""
    return store.path.stat().st_size == 0


def skip(out, name, cm2, why):
    """Record a piece the screen can't read in OUT/skipped.json (no piece row is written, so rank never sees it)."""
    f = out / "skipped.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    if name not in {r["piece"] for r in rows}:
        rows.append({"piece": name, "cm2": cm2, "why": why})
        f.write_text(json.dumps(rows, indent=1))
    print(f"screen: skipped {name} ({cm2} cm2): {why}", flush=True)


def arm_names(extra=()):
    """Addendum 10d's 8 arms: each z-mean member and the z-mean, in both in-plane orientations; EXTRA readers (addendum
    10f: studio) add their own two arms after them."""
    return [f"{n}{m}" for n in (*readers.ZMEAN_MEMBERS, readers.ZMEAN, *extra) for m in ("", "-mirrored")]


def read_arms(members, stack, name, arms, base=None):
    """Every member's map of STACK in both orientations and both stack orders, into ARMS/<arm>/ (BASE: the screen's own
    reader, whose unmirrored maps are already in the screen folder and are copied, not read again)."""
    for r in members:
        for mirror in ("", "-mirrored"):
            folder = arms / f"{r.name}{mirror}"
            folder.mkdir(parents=True, exist_ok=True)
            for side in SIDES:
                if base is not None and r.name == base and not mirror:
                    shutil.copyfile(arms.parent / f"{name}_{side}.npy", folder / f"{name}_{side}.npy")
                    continue
                planes = readers.planes(r, stack, 0, side)
                if mirror:
                    planes = np.ascontiguousarray(planes[:, :, ::-1])
                m = np.asarray(r.read(planes), dtype=np.float32)
                if mirror:
                    m = m[:, ::-1]
                np.save(folder / f"{name}_{side}.npy", m.astype(np.float16))


def zmean_arms(out, names):
    """screen/arms/z-mean[-mirrored]: members' maps as z-scores against their own mean and sd over the mesh, averaged."""
    arms, stats = out / "arms", {}
    for r in readers.ZMEAN_MEMBERS:
        for mirror in ("", "-mirrored"):
            s = n = ss = 0.0
            for name in names:
                mesh = np.load(out / f"{name}_ct.npy") > 0
                for side in SIDES:
                    v = np.nan_to_num(np.load(arms / f"{r}{mirror}" / f"{name}_{side}.npy").astype(np.float64))[mesh]
                    s, ss, n = s + v.sum(), ss + (v * v).sum(), n + v.size
            mean = s / max(n, 1)
            stats[f"{r}{mirror}"] = [mean, float(np.sqrt(max(ss / max(n, 1) - mean * mean, 1e-12)))]
    (arms / "stats.json").write_text(json.dumps(stats, indent=1))
    for mirror in ("", "-mirrored"):
        folder = arms / f"{readers.ZMEAN}{mirror}"
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            for side in SIDES:
                z = sum(
                    (
                        np.load(arms / f"{r}{mirror}" / f"{name}_{side}.npy").astype(np.float32)
                        - stats[f"{r}{mirror}"][0]
                    )
                    / max(stats[f"{r}{mirror}"][1], 1e-6)
                    for r in readers.ZMEAN_MEMBERS
                ) / len(readers.ZMEAN_MEMBERS)
                np.save(folder / f"{name}_{side}.npy", z.astype(np.float16))
    return stats


def extra_arms(run_folder, names, scratch=None, stop=None):
    """Addendum 10f: more arms on a finished --arms screen. Every piece in screen/plan.json is rendered again exactly as
    the screen rendered it and read by each reader in NAMES in both orientations and both stack orders, into
    screen/arms/<name>[-mirrored]/. Resumes piece by piece (screen/arms/<name>/<piece>.done once all four maps of a
    piece are written); STOP: a file whose existence ends the pass before the next piece; screen/arms/<name>/DONE when all
    are read."""
    run_folder = Path(run_folder)
    surfaces, out = run_folder / "surfaces", run_folder / "screen"
    if not (out / "DONE").exists():
        raise SystemExit(f"screen: extra arms need a finished screen ({out})")
    todo = [n for n in names if not (out / "arms" / n / "DONE").exists()]
    if not todo:
        print(f"screen: extra arms {list(names)} done already", flush=True)
        return out
    scroll_row = json.loads((surfaces / "scroll.json").read_text())
    scroll, scan = scroll_row["scroll"], scroll_row["scan"]
    scratch = Path(scratch or (Path.cwd() / "runtime" / "scratch" / f"arms-{run_folder.name}"))
    planned = json.loads((out / "plan.json").read_text())["pieces"]
    axis = axis_of_pieces([p for p in surfaces.iterdir() if p.is_dir()])
    members = [readers.get(n) for n in todo]
    timing_path = out / "arms" / f"timing-{'-'.join(todo)}.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"pieces": 0, "cm2": 0.0, "seconds": 0.0}
    for block, piece_name, cm2 in planned:
        name = f"{block}__{piece_name}"
        if all((out / "arms" / n / f"{name}.done").exists() for n in todo):
            continue
        if stop and Path(stop).exists():
            print(f"screen: extra arms stopped before {name} ({stop}); rerun to resume", flush=True)
            return None
        t0 = time.time()
        surface = readable("original", surfaces / block / piece_name, axis)
        folder = scratch / "ct" / name
        store, _ = store_for(scroll, scan, folder, surface)
        if no_ct(store):
            shutil.rmtree(folder, ignore_errors=True)
            skip(out, name, cm2, "no CT in the surface's shell")
            for n in todo:
                (out / "arms" / n).mkdir(parents=True, exist_ok=True)
                (out / "arms" / n / f"{name}.done").write_text("")
            continue
        margined, outward, meta = surface
        stack = sampler.flatten(margined, meta["stride"], outward, store, layers=LAYERS).cube
        shutil.rmtree(folder, ignore_errors=True)
        read_arms(members, stack, name, out / "arms")
        del stack
        for n in todo:
            (out / "arms" / n / f"{name}.done").write_text("")
        timing["pieces"] += 1
        timing["cm2"] = round(timing["cm2"] + cm2, 3)
        timing["seconds"] = round(timing["seconds"] + time.time() - t0, 1)
        timing_path.write_text(json.dumps(timing, indent=1))
        print("arms", "+".join(todo), name, cm2, "cm2", round(time.time() - t0, 1), "s", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    for n in todo:
        (out / "arms" / n / "DONE").write_text("")
    return out


def run(run_folder, reader_name=readers.DEFAULT, max_cm2=0, scratch=None, pieces_file=None, arms=False):
    run_folder = Path(run_folder)
    surfaces, out = run_folder / "surfaces", run_folder / "screen"
    if (out / "DONE").exists():
        print(f"screen: done already ({out})", flush=True)
        return out
    if not (surfaces / "DONE").exists():
        raise SystemExit(f"screen: stage 0 not done ({surfaces})")
    scroll_row = json.loads((surfaces / "scroll.json").read_text())
    scroll, scan = scroll_row["scroll"], scroll_row["scan"]
    scratch = Path(scratch or (Path.cwd() / "runtime" / "scratch" / f"screen-{run_folder.name}"))
    out.mkdir(parents=True, exist_ok=True)
    only = None
    if pieces_file:
        only = {line.strip() for line in Path(pieces_file).read_text().splitlines() if line.strip()}
    pieces, total = plan(surfaces, max_cm2, only)
    if only is not None and len(pieces) < len(only):
        missing = sorted(only - {f"{b}/{p.name}" for b, p, _ in pieces})
        print(
            f"screen: {len(missing)} pieces of {pieces_file} not planned (absent, or a duplicate of an overlapping block): {missing[:5]}",
            flush=True,
        )
    spacing = spacing_check(pieces)
    if spacing["off"] and not spacing["stop"]:
        print(
            f"screen: WARNING {len(spacing['off'])} pieces' vertex spacing disagrees with their scale by more than 10% "
            "(villa PR #2686): renders squeezed, cm2 and $/cm2 off; see screen/plan.json",
            flush=True,
        )
    (out / "plan.json").write_text(
        json.dumps(
            {
                "reader": reader_name,
                "max_cm2": max_cm2,
                "cm2": total,
                "spacing": spacing,
                "pieces_file": str(pieces_file) if pieces_file else None,
                "arms": arm_names() if arms else None,
                "pieces": [[b, p.name, c] for b, p, c in pieces],
            },
            indent=1,
        )
    )
    if spacing["stop"]:
        raise SystemExit(f"screen: {spacing['stop']} (villa PR #2686: renders would be squeezed); see screen/plan.json")
    axis = axis_of_pieces([p for p in surfaces.iterdir() if p.is_dir()])
    reader = readers.get(reader_name)
    members = [reader if n == reader.name else readers.get(n) for n in readers.ZMEAN_MEMBERS] if arms else []
    timing, began, bricks = {"pieces": 0, "cm2": 0.0}, time.time(), 0
    for block, piece, cm2 in pieces:
        name = f"{block}__{piece.name}"
        if (out / f"{name}.json").exists():
            continue
        t0 = time.time()
        surface = readable("original", piece, axis)
        folder = scratch / "ct" / name
        store, n = store_for(scroll, scan, folder, surface)
        bricks += n
        if no_ct(store):
            shutil.rmtree(folder, ignore_errors=True)
            skip(out, name, cm2, "no CT in the surface's shell")
            timing["skipped"] = timing.get("skipped", 0) + 1
            continue
        t1 = time.time()
        margined, outward, meta = surface
        stack = sampler.flatten(margined, meta["stride"], outward, store, layers=LAYERS).cube
        shutil.rmtree(folder, ignore_errors=True)
        t2 = time.time()
        mesh = stack[MIDDLE] > 0
        stats = {}
        for side in SIDES:
            m = np.asarray(reader.read(readers.planes(reader, stack, 0, side)), dtype=np.float32)
            np.save(out / f"{name}_{side}.npy", m.astype(np.float16))
            stats[side] = float(np.percentile(m[mesh], 99)) if mesh.any() else None
        np.save(out / f"{name}_ct.npy", stack[MIDDLE])
        if arms:
            read_arms(members, stack, name, out / "arms", reader.name)
        del stack
        split = {"store": round(t1 - t0, 1), "render": round(t2 - t1, 1), "read": round(time.time() - t2, 1)}
        for k, v in split.items():
            timing[f"{k}_seconds"] = round(timing.get(f"{k}_seconds", 0.0) + v, 1)
        row = {
            "block": block,
            "piece": piece.name,
            "cm2": cm2,
            "seconds": round(time.time() - t0, 1),
            "split_seconds": split,
            "bricks": n,
            "p99": stats,
            "shape": list(mesh.shape),
            "reader": reader.name,
        }
        (out / f"{name}.json").write_text(json.dumps(row))
        timing["pieces"] += 1
        timing["cm2"] = round(timing["cm2"] + cm2, 3)
        print("screen", name, cm2, "cm2", row["seconds"], "s", flush=True)
    if arms:
        t = time.time()
        zmean_arms(out, [f"{b}__{p.name}" for b, p, _ in pieces])
        timing["zmean_seconds"] = round(time.time() - t, 1)
    timing.update(seconds=round(time.time() - began, 1), bricks=bricks, reader=reader.name, arms=bool(arms))
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    shutil.rmtree(scratch, ignore_errors=True)
    (out / "DONE").write_text("")
    return out


def main(argv):
    a = argparse.ArgumentParser(prog="pipeline.screen")
    a.add_argument("run")
    a.add_argument("--reader", default=readers.DEFAULT, choices=readers.names())
    a.add_argument(
        "--max-cm2", type=float, default=0, help="screen at most this many cm2, largest pieces first (0: all)"
    )
    a.add_argument(
        "--scratch",
        help="CT stores live in DIR/screen-RUN (or arms-RUN) while a piece is read (default: runtime/scratch)",
    )
    a.add_argument("--arms", action="store_true", help="PROTOCOL addendum 10d: every z-mean member, both orientations")
    a.add_argument(
        "--extra-arms", default="", help="addendum 10f: readers (e.g. studio) added to a finished --arms screen"
    )
    a.add_argument("--stop-file", help="with --extra-arms: stop before the next piece once this file exists")
    x = a.parse_args(argv)
    kind = "arms" if x.extra_arms else "screen"
    scratch = Path(x.scratch) / f"{kind}-{Path(x.run).resolve().name}" if x.scratch else None
    if x.extra_arms:
        extra_arms(x.run, [n for n in x.extra_arms.split(",") if n], scratch, x.stop_file)
    else:
        run(x.run, x.reader, x.max_cm2, scratch, arms=x.arms)


if __name__ == "__main__":
    main(sys.argv[1:])
