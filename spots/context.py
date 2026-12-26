"""claim_context.png: the claim's reader over 5 x 5 cm of surface round the spot, so a person can see whether a line of
text continues past the 1 cm circle.

    ./run.sh spots.context RUN SPOT_FOLDER --reader READER --side SIDE [--mirror] [--turn 0|180] [--out DIR]
    (pipeline.claim writes one next to every claim.png; this is the same step on its own)

The source is the screen's own ink map of the spot's surface, RUN/screen/<piece>_<side>.npy (RUN/screen/arms/<reader>/ for
a multi-reader search), so nothing is read again on the GPU. Where the claim's reader isn't the screen's and no map of it
exists, the screen reader's map is shown and the image says so ("context: <reader> screen map").

- Pieces cut from one sheet (pipeline.brak, or a tifxyz given with --surfaces PATH: their meta.json has sheet_row0 and
  sheet_col0) are laid side by side on that sheet's grid, so the box reaches across piece edges. This is flat placement on
  one grid, not 3-D stitching.
- A HerculeX piece stands alone (about 1.5 cm across), so its view ends where the piece ends: the image says
  "piece-limited". For a wider view, run the pipeline on brak's sheets (--surfaces brak) or on your own large tifxyz.
- Inside the box, where there is no surface: grey, with "surface ends here". Surface of the sheet whose screen map isn't
  in the run (not screened, or deleted by --keep-maps top) is a lighter grey, "surface not screened": never shown as an
  edge of the papyrus.
- Same display mapping as claim.png (z-score over the box's surface, levels from the 1 cm circle, ink dark over the CT
  page), the 1 cm circle, a 1 cm bar, and the claim's orientation (--mirror, --turn). When the source surface is larger
  than the box, a thumbnail of its footprint with the box drawn on it.

Nothing here changes claim.png, claim_controls.png or claim.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from spots.claim import (
    CIRCLE,
    OFF_SHEET,
    background,
    darkness,
    dashed_outline,
    font,
    framed,
    levels,
    oriented,
    rgb,
    wob,
    wob_levels,
    zscore,
)
from spots.images import MARGIN_CELLS
from storage.data_roots import own_scratch

BOX_MM = 50.0
THUMB_PX = 360
NOT_SCREENED = np.array([200, 200, 200], np.uint8)


def panel(ink, valid, ct, centre, radius_px, mirror, turn, display, unread, stretch=None):
    """One oriented view of the box (H, W arrays) with the circle drawn and the off-surface areas labelled (a PIL image)."""
    valid = valid & np.isfinite(ink)
    if display == "wob":
        low, high = stretch or wob_levels(ink, valid)
        page = wob(ink, valid, low, high)
    else:
        rr, cc = np.ogrid[: ink.shape[0], : ink.shape[1]]
        circle = ((rr - centre[0]) ** 2 + (cc - centre[1]) ** 2 <= radius_px**2) & valid
        mean, sd = zscore(ink, valid)
        z = (np.nan_to_num(ink) - mean) / sd
        lv = levels(z, circle if circle.any() else valid)
        d = darkness(z, lv, valid)
        page = rgb(d, background(np.nan_to_num(ct).astype(np.float32), valid), valid)
    page[~valid] = OFF_SHEET.astype(np.uint8)
    unread = (unread & ~valid) if unread is not None else np.zeros_like(valid)
    page[unread] = NOT_SCREENED
    img = Image.fromarray(oriented(page, turn, mirror))
    draw = ImageDraw.Draw(img)
    cy, cx = view_point(centre, ink.shape, mirror, turn)
    ring = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    dashed_outline(draw, np.stack([cx + radius_px * np.cos(ring), cy + radius_px * np.sin(ring)], 1), CIRCLE, width=4)
    for mask, text in ((~valid & ~unread, "surface ends here"), (unread, "surface not screened")):
        off = oriented(mask.astype(np.uint8), turn, mirror).astype(bool)
        if off.mean() > 0.02:
            ys, xs = np.nonzero(off)
            k = len(ys) // 2
            order = np.argsort(ys * off.shape[1] + xs)
            y0, x0 = int(ys[order[k]]), int(xs[order[k]])
            draw.text((max(5, x0 - 120), max(5, y0 - 15)), text, fill=(235, 90, 60), font=font(30))
    return img


def view_point(point, shape, mirror, turn):
    """Where box pixel POINT (row, col) lands after oriented(image, turn, mirror) (turn 0 or 180)."""
    cy, cx = point
    h, w = shape
    if turn == 180:
        cy, cx = h - 1 - cy, w - 1 - cx
    if mirror:
        cx = w - 1 - cx
    return cy, cx


def compose(
    ink,
    valid,
    ct,
    centre,
    radius_px,
    px_per_mm,
    header,
    footer,
    mirror=False,
    turn=0,
    thumb=None,
    unread=None,
    display="wob",
    views=None,
):
    """The context page from a box's ink map, surface mask and CT layer (H, W), the circle's CENTRE (row, col) and radius
    in pixels. VIEWS: [(mirror, turn, caption)], drawn side by side with one stretch (default: one view, MIRROR and TURN).
    THUMB: (footprint bool array, box (r0, c0, r1, c1) in its pixels) or None. UNREAD: surface without a map (bool, H x W)
    or None. Returns a PIL image."""
    views = views or [(mirror, turn, None)]
    ok = valid & np.isfinite(ink)
    stretch = wob_levels(ink, ok) if display == "wob" else None
    tiles = []
    for m, t, caption in views:
        img = panel(ink, valid, ct, centre, radius_px, m, t, display, unread, stretch)
        if caption:
            band = Image.new("RGB", (img.width, 50), "white")
            ImageDraw.Draw(band).text((10, 10), caption, fill=(15, 15, 15), font=font(30))
            both = Image.new("RGB", (img.width, img.height + 50), "white")
            both.paste(band, (0, 0))
            both.paste(img, (0, 50))
            img = both
        tiles.append(np.asarray(img))
    gap = np.full((tiles[0].shape[0], 30, 3), 255, np.uint8)
    body = Image.fromarray(np.hstack([x for t in tiles for x in (t, gap)][:-1]))
    if thumb is not None:
        foot, (b0, c0, b1, c1) = thumb
        scale = THUMB_PX / max(foot.shape)
        t = (
            Image.fromarray(np.where(foot, 200, 120).astype(np.uint8))
            .resize((max(1, round(foot.shape[1] * scale)), max(1, round(foot.shape[0] * scale))))
            .convert("RGB")
        )
        ImageDraw.Draw(t).rectangle([c0 * scale, b0 * scale, c1 * scale, b1 * scale], outline=(220, 40, 40), width=3)
        body.paste(t, (body.width - t.width - 10, 10 + (50 if views[-1][2] else 0)))
    return framed(np.asarray(body), header, footer, px_per_mm)


def piece_row(run_folder, piece):
    return json.loads((run_folder / "screen" / f"{piece}.json").read_text())


def map_path(run_folder, piece, side, reader):
    """(path of the ink map, the reader it holds)."""
    arm = run_folder / "screen" / "arms" / reader / f"{piece}_{side}.npy"
    if arm.exists():
        return arm, reader
    base = run_folder / "screen" / f"{piece}_{side}.npy"
    if not base.exists():
        return base, None
    return base, piece_row(run_folder, piece).get("reader", "reader-v3")


def sheet_place(run_folder, piece):
    """(sheet_row0, sheet_col0, stride) of a piece cut from one sheet, else None."""
    block, name = piece.split("__")
    meta = json.loads((run_folder / "surfaces" / block / name / "meta.json").read_text())
    if "sheet_row0" in meta and "sheet_col0" in meta:
        return meta["sheet_row0"], meta["sheet_col0"], meta["stride"]
    return None


def gather(run_folder, piece, side, reader, centre_px, half_px):
    """The box's ink, surface mask and CT layer (each 2*half_px square) round CENTRE_PX of PIECE's screen map, with the
    pieces of the same sheet laid in where the source is one sheet. Also: the reader shown, whether it's piece-limited,
    the source footprint and the box on it (for the thumbnail)."""
    size = 2 * half_px
    ink = np.full((size, size), np.nan, np.float32)
    ct = np.zeros((size, size), np.float32)
    have = np.zeros((size, size), bool)
    unread = np.zeros((size, size), bool)
    place = sheet_place(run_folder, piece)
    shown = set()

    def lay(p, oy, ox):
        """Lay piece P's map so that its screen pixel (0, 0) lands at box pixel (oy, ox)."""
        path, who = map_path(run_folder, p, side, reader)
        if not path.exists():
            # surface without a map: its nodes, each a stride-square, so it isn't drawn as the papyrus's edge
            block, name = p.split("__")
            pf = run_folder / "surfaces" / block / name
            if not (pf / "x.tif").exists():
                return
            import tifffile

            st = json.loads((pf / "meta.json").read_text())["stride"]
            nodes = np.kron(tifffile.imread(pf / "x.tif") > 0, np.ones((st, st), bool))
            ny, nx = oy + MARGIN_CELLS * st, ox + MARGIN_CELLS * st
            y0, x0 = max(0, ny), max(0, nx)
            y1, x1 = min(size, ny + nodes.shape[0]), min(size, nx + nodes.shape[1])
            if y1 > y0 and x1 > x0:
                unread[y0:y1, x0:x1] |= nodes[y0 - ny : y1 - ny, x0 - nx : x1 - nx]
            return
        m = np.load(path, mmap_mode="r")
        c = np.load(run_folder / "screen" / f"{p}_ct.npy", mmap_mode="r")
        y0, x0 = max(0, oy), max(0, ox)
        y1, x1 = min(size, oy + m.shape[0]), min(size, ox + m.shape[1])
        if y1 <= y0 or x1 <= x0:
            return
        src = (slice(y0 - oy, y1 - oy), slice(x0 - ox, x1 - ox))
        mesh = np.asarray(c[src]) > 0
        free = mesh & ~have[y0:y1, x0:x1]
        ink[y0:y1, x0:x1][free] = np.asarray(m[src], dtype=np.float32)[free]
        ct[y0:y1, x0:x1][free] = np.asarray(c[src], dtype=np.float32)[free]
        have[y0:y1, x0:x1] |= free
        shown.add(who)

    cy, cx = centre_px
    if place is None:
        lay(piece, half_px - cy, half_px - cx)
        foot, box, limited = None, None, True
    else:
        r0, c0, st = place
        # the spot's centre in sheet pixels (node (r0, c0) of the piece is its screen pixel (MARGIN * st, MARGIN * st))
        sy, sx = int(r0 * st + cy - MARGIN_CELLS * st), int(c0 * st + cx - MARGIN_CELLS * st)
        foots = []
        sheet = json.loads(
            (run_folder / "surfaces" / piece.split("__")[0] / piece.split("__")[1] / "meta.json").read_text()
        ).get("sheet")
        for blk in sorted(p for p in (run_folder / "surfaces").iterdir() if p.is_dir()):
            for pf in sorted(blk.glob("piece-*")):
                meta = json.loads((pf / "meta.json").read_text())
                if meta.get("sheet") != sheet or "sheet_row0" not in meta:
                    continue
                pr0, pc0 = meta["sheet_row0"], meta["sheet_col0"]
                foots.append((pr0, pc0, meta["rows"], meta["cols"]))
                top, left = int(pr0 * st - MARGIN_CELLS * st), int(pc0 * st - MARGIN_CELLS * st)
                if top > sy + half_px or left > sx + half_px:
                    continue
                if (
                    top + (meta["rows"] + 2 * MARGIN_CELLS) * st < sy - half_px
                    or left + (meta["cols"] + 2 * MARGIN_CELLS) * st < sx - half_px
                ):
                    continue
                lay(f"{blk.name}__{pf.name}", top - (sy - half_px), left - (sx - half_px))
        limited = False
        R0 = min(f[0] for f in foots)
        C0 = min(f[1] for f in foots)
        R1 = max(f[0] + f[2] for f in foots)
        C1 = max(f[1] + f[3] for f in foots)
        k = max(1, (max(R1 - R0, C1 - C0) // 600) + 1)
        foot = np.zeros(((R1 - R0) // k + 1, (C1 - C0) // k + 1), bool)
        for pr0, pc0, nr, nc in foots:
            foot[(pr0 - R0) // k : (pr0 - R0 + nr) // k + 1, (pc0 - C0) // k : (pc0 - C0 + nc) // k + 1] = True
        box = (
            ((sy - half_px) / st - R0) / k,
            ((sx - half_px) / st - C0) / k,
            ((sy + half_px) / st - R0) / k,
            ((sx + half_px) / st - C0) / k,
        )
        if foot.shape[0] * k * st <= size and foot.shape[1] * k * st <= size:
            foot = None
    return ink, have, ct, sorted(shown), limited, (None if foot is None else (foot, box)), unread


DEPTHS = tuple(range(-6, 7, 2))
TOP_DEPTHS = 3
ORIENT_EVIDENCE = (
    "rule fitted on known letters: the PHerc0846B winner's (brak's sheet drawn this way is his frame mirrored back; a "
    "HerculeX piece is his frame turned 180) and PHerc0306B's (Prodigle's top-to-bottom flip)"
)


def reading_views(scroll, scan, hand, row0):
    """[(mirror, turn, caption)]: the reading orientation, as seen from the scroll centre (HAND: +1 when the grid's own image
    already is) with up from the scroll's winner-upright rule; both choices side by side where either isn't settled."""
    from pipeline.claim import UPRIGHT, up_turn

    turn, upright = up_turn(scroll, scan, row0)
    up_known = (scroll, str(scan)) in UPRIGHT and row0 is not None
    if not hand:
        return [(False, turn, "unmirrored"), (True, turn, "mirrored")], "face unknown (no handedness): both shown"
    mirror = hand < 0
    if up_known:
        return [
            (mirror, turn, None)
        ], f"reading orientation: as seen from the scroll centre, {upright}; {ORIENT_EVIDENCE}"
    return (
        [(mirror, 0, "as seen from the scroll centre"), (mirror, 180, "the same, turned 180")],
        f"as seen from the scroll centre ({ORIENT_EVIDENCE}); up/down not settled for this scan by known text: both shown",
    )


def read_box(run_folder, piece, side, reader_name, centre_px, half_px, depths, scratch):
    """The box re-rendered from the stage-0 surface (pieces of one sheet joined on its grid; a HerculeX piece alone) and read
    by READER_NAME at each of DEPTHS: (ink = the max over the TOP_DEPTHS depths with the highest p99 over the view, valid,
    CT layer, {depth: p99}, chosen depths, bricks)."""
    import shutil

    import tifffile

    from pipeline.screen import store_for
    from sampling import column_sampling as sampler
    from sampling.piece_images import axis_of_pieces
    from spots import readers
    from spots.surfaces import LAYERS, MIDDLE, readable

    run_folder, scratch = Path(run_folder), Path(scratch)
    block, name = piece.split("__")
    meta = json.loads((run_folder / "surfaces" / block / name / "meta.json").read_text())
    st = meta["stride"]
    cy, cx = centre_px
    place = sheet_place(run_folder, piece)
    # the box in the joined grid's sheet pixels; node (r, c) of the grid sits at sheet pixel (r * st, c * st)
    if place is None:
        xyz_all, _ = sampler.load_surface(run_folder / "surfaces" / block / name)
        sy, sx = int(cy - MARGIN_CELLS * st), int(cx - MARGIN_CELLS * st)
    else:
        r0, c0, _ = place
        sy, sx = int(r0 * st + cy - MARGIN_CELLS * st), int(c0 * st + cx - MARGIN_CELLS * st)
    n0, n1 = (sy - half_px) // st - 1, -(-(sy + half_px) // st) + 1
    m0, m1 = (sx - half_px) // st - 1, -(-(sx + half_px) // st) + 1
    grid = np.full((3, n1 - n0, m1 - m0), -1.0, np.float32)
    if place is None:
        a0, a1, b0, b1 = max(n0, 0), min(n1, xyz_all.shape[1]), max(m0, 0), min(m1, xyz_all.shape[2])
        grid[:, a0 - n0 : a1 - n0, b0 - m0 : b1 - m0] = xyz_all[:, a0:a1, b0:b1]
    else:
        sheet = meta.get("sheet")
        for blk in sorted(q for q in (run_folder / "surfaces").iterdir() if q.is_dir()):
            for pf in sorted(blk.glob("piece-*")):
                mt = json.loads((pf / "meta.json").read_text())
                if mt.get("sheet") != sheet or "sheet_row0" not in mt:
                    continue
                pr0, pc0 = mt["sheet_row0"], mt["sheet_col0"]
                a0, a1 = max(n0, pr0), min(n1, pr0 + mt["rows"])
                b0, b1 = max(m0, pc0), min(m1, pc0 + mt["cols"])
                if a1 <= a0 or b1 <= b0:
                    continue
                xyz, _ = sampler.load_surface(pf)
                grid[:, a0 - n0 : a1 - n0, b0 - m0 : b1 - m0] = xyz[:, a0 - pr0 : a1 - pr0, b0 - pc0 : b1 - pc0]
    grid[:, ~(grid > 0).all(axis=0)] = -1.0
    cut = scratch / "surface"
    cut.mkdir(parents=True, exist_ok=True)
    for k, arr in zip("xyz", grid):
        tifffile.imwrite(cut / f"{k}.tif", np.ascontiguousarray(arr))
    (cut / "meta.json").write_text(json.dumps(dict(meta, rows=int(grid.shape[1]), cols=int(grid.shape[2]))))
    saved = run_folder / "axis.json"
    if saved.exists():
        axis = np.asarray(json.loads(saved.read_text())["axis"])
    else:
        axis = axis_of_pieces([q for q in (run_folder / "surfaces").iterdir() if q.is_dir()])
    scroll_row = json.loads((run_folder / "surfaces" / "scroll.json").read_text())
    surface = readable("original", cut, axis)
    store, bricks = store_for(scroll_row["scroll"], scroll_row["scan"], scratch / "ct", surface)
    margined, outward, m = surface
    stack = sampler.flatten(margined, m["stride"], outward, store, layers=LAYERS).cube
    shutil.rmtree(scratch / "ct", ignore_errors=True)
    r = readers.get(reader_name)
    size = 2 * half_px
    # the box's pixel (0, 0) in the render: sheet pixel (sy - half, sx - half), the render's (0, 0) at node (n0, m0) less the margin
    oy, ox = (sy - half_px) - (n0 - MARGIN_CELLS) * st, (sx - half_px) - (m0 - MARGIN_CELLS) * st

    def boxed(a, fill):
        out = np.full((size, size), fill, np.float32)
        y0, x0 = max(0, oy), max(0, ox)
        y1, x1 = min(a.shape[0], oy + size), min(a.shape[1], ox + size)
        if y1 > y0 and x1 > x0:
            out[y0 - oy : y1 - oy, x0 - ox : x1 - ox] = a[y0:y1, x0:x1]
        return out

    ct = boxed(np.asarray(stack[MIDDLE], np.float32), 0)
    valid = ct > 0
    maps, p99 = {}, {}
    for d in depths:
        try:
            readers.check_window(r, d)
        except SystemExit:
            continue
        maps[d] = boxed(np.asarray(r.read(readers.planes(r, stack, d, side)), np.float32), np.nan)
        v = maps[d][valid & np.isfinite(maps[d])]
        p99[d] = round(float(np.percentile(v, 99)), 4) if v.size else -1.0
    del stack
    shutil.rmtree(scratch, ignore_errors=True)
    ink, chosen = depth_max(maps, p99)
    return (ink if chosen else np.full((size, size), np.nan)), valid, ct, p99, chosen, bricks


def depth_max(maps, p99, top=TOP_DEPTHS):
    """(the pixelwise max over the TOP offsets with the highest P99, those offsets in order) from MAPS {offset: (H, W)}."""
    chosen = sorted(sorted(p99, key=lambda d: -p99[d])[:top])
    if not chosen:
        return None, []
    return np.nanmax(np.stack([maps[d] for d in chosen]), axis=0), chosen


def write(
    run_folder,
    spot_folder,
    reader,
    side,
    out,
    mirror=False,
    turn=0,
    face="",
    display="wob",
    depths=DEPTHS,
    orient="reading",
    scratch=None,
):
    """claim_context.png in OUT for a pipeline spot (its manifest's window). Returns the path, or None with no source.
    ORIENT "reading": the reading orientation (reading_views), whatever claim folder it lands in; "claim": MIRROR and TURN.
    DEPTHS other than (0,) re-read the box with READER at those offsets (fast public readers only; display only)."""
    from spots import readers

    run_folder, spot_folder, out = Path(run_folder), Path(spot_folder), Path(out)
    man = json.loads((spot_folder / "manifest.json").read_text())
    w = man.get("pipeline", {}).get("window")
    if not w or not (run_folder / "screen" / f"{w['piece']}.json").exists():
        return None
    scroll = json.loads((run_folder / "surfaces" / "scroll.json").read_text())
    um = float(scroll["um"])
    px_per_mm = 1000.0 / um
    half = round(BOX_MM / 2 * px_per_mm)
    y, x, K = w["window_px"]
    centre_px = (y + K // 2, x + K // 2)
    ink, valid, ct, shown, limited, thumb, unread = gather(run_folder, w["piece"], side, reader, centre_px, half)
    depths = tuple(depths)
    reread = depths != (0,) and reader in readers.PUBLIC
    if reread:
        cache = spot_folder / "context" / f"{reader}-{side}.npz"
        if cache.exists():
            z = np.load(cache)
            ink, valid, ct = z["ink"], z["valid"], z["ct"]
            p99 = {int(k): v for k, v in json.loads(str(z["p99"])).items()}
            chosen = [int(d) for d in z["chosen"]]
        else:
            ink, valid, ct, p99, chosen, _ = read_box(
                run_folder,
                w["piece"],
                side,
                reader,
                centre_px,
                half,
                depths,
                Path(scratch) if scratch else run_folder / "context-scratch" / spot_folder.name,
            )
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, ink=ink, valid=valid, ct=ct, p99=json.dumps(p99), chosen=np.array(chosen))
        unread = None
        source = (
            f"context: {reader} read again on this box at offsets {', '.join(f'{d:+d}' for d in sorted(p99))}; "
            f"shown: the max over {', '.join(f'{d:+d}' for d in chosen)} (the {TOP_DEPTHS} with the highest p99 over the view)"
        )
    else:
        source = f"context: {', '.join(shown)} screen map, depth 0" + (
            "" if shown == [reader] else f" (the claim reads with {reader})"
        )
    if not valid.any():
        return None
    if orient == "reading":
        from pipeline.claim import piece_row0

        hand = man.get("pipeline", {}).get("handedness", 0)
        views, orient_text = reading_views(scroll["scroll"], scroll["scan"], hand, piece_row0(run_folder, spot_folder))
    else:
        views, orient_text = [(mirror, turn, None)], f"turn {turn}, mirror {mirror}; {face}"
    header = [
        f"{man['spot']['spot_id']}: 5 x 5 cm round the claim's 1 cm circle, {side} side",
        source
        + (
            "; piece-limited (a HerculeX piece, about 1.5 cm): for a wider view use brak's sheets or a large tifxyz"
            if limited
            else "; pieces of one sheet laid flat on its grid"
        ),
    ]
    footer = [
        orient_text,
        "display only: the claim's numbers (p99, other order, controls, rank) are its depth-0 reads, unchanged"
        if reread
        else "",
        "Look here first: a real line of text continues past the circle.",
    ]
    page = compose(
        ink,
        valid,
        ct,
        (half, half),
        K / 2,
        px_per_mm,
        header,
        [t for t in footer if t],
        mirror,
        turn,
        thumb,
        unread,
        display,
        views,
    )
    out.mkdir(parents=True, exist_ok=True)
    page.save(out / "claim_context.png")
    return out / "claim_context.png"


def main(argv):
    a = argparse.ArgumentParser(prog="spots.context")
    a.add_argument("run")
    a.add_argument("spot")
    a.add_argument("--reader", default="reader-v3")
    a.add_argument("--side", required=True)
    a.add_argument("--mirror", action="store_true")
    a.add_argument("--turn", type=int, default=0)
    a.add_argument("--out")
    a.add_argument("--face", default="")
    a.add_argument("--display", choices=("wob", "classic"), default="wob")
    a.add_argument(
        "--context-depths",
        default=",".join(str(d) for d in DEPTHS),
        help="offsets read again for the view (fast public readers), the max over the 3 highest; 0: the screen map alone",
    )
    a.add_argument("--orient", choices=("reading", "claim"), default="reading")
    a.add_argument("--scratch", help="the CT lives in DIR/scratch-context-SPOT and is deleted after (default: in RUN)")
    x = a.parse_args(argv)
    depths = tuple(int(d) for d in x.context_depths.split(",") if d.strip())
    out = Path(x.out) if x.out else Path(x.spot) / "claim" / (x.reader + ("-mirrored" if x.mirror else ""))
    scratch = own_scratch(x.scratch, f"context-{Path(x.spot).resolve().name}")
    print(write(x.run, x.spot, x.reader, x.side, out, x.mirror, x.turn, x.face, x.display, depths, x.orient, scratch))


if __name__ == "__main__":
    main(sys.argv[1:])
