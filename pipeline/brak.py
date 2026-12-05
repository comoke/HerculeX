"""Stage 0 of the pipeline, `--surfaces brak`: brak's public HerculeX winding sheet of SCROLL/SCAN, cut into tifxyz pieces.

    ./run.sh pipeline.brak SCROLL --scan SCAN --run RUN [--max-cm2 N] [--band-rows 128] [--tile-cols 256]

The sheet (Hugging Face broekzak/herculex_sheets at the pinned revision BRAK_REV, SCROLL/SCROLL-hx5-SCAN/tifxyz; --surfaces-rev hx6 for
the hx6 sheets at HX6_REV: x.tif, y.tif, z.tif, float32, uncompressed,
one strip, grid scale 1/16) is read by HTTP range, only the rows of the bands taken; nothing else of it is downloaded.
Bands of --band-rows grid rows are taken top-down, each cut into tiles of --tile-cols columns with >= 5% valid nodes, until
--max-cm2 of tile area is reached (0: the whole sheet). Each tile is a HerculeX-style piece the screen reads unchanged:

    RUN/surfaces/band-<row0>/piece-<col0>/{x,y,z}.tif + meta.json   (scale 1/16, stride 16, area_mm2, scan, place on the sheet)
    RUN/surfaces/scroll.json   {scroll, scan, volume_url (the plain -masked.zarr, via the HerculeX resolver), um, source: "brak",
                                sheet, sheet_commit, max_cm2, area_cm2, pieces}
    RUN/surfaces/DONE

The voxel size um comes from the scan's name (.../<scan>-9.362um-...-masked.zarr), never from the zarr's .zattrs scale,
which is in voxel units (1.0) and would make every area about 87 times too small. Credit: brak's
sheets (Hugging Face broekzak/herculex_sheets, CC BY-NC 4.0; pipeline.claim labels every image made from them); HerculeX (Adam Betka, MIT).
"""

import argparse
import json
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import tifffile

from scans.chunks.resolve_scan import array_root

REPO = "https://huggingface.co/datasets/broekzak/herculex_sheets"
API = "https://huggingface.co/api/datasets/broekzak/herculex_sheets"
# brak moved every sheet from SCROLL-hx5-SCAN to SCROLL-hx6-SCAN on 2026-11-30 (HerculeX v1.5; hx5 to old/). The default
# stays the hx5 sheets every registered result is on, pinned to revision 06fe915 (2026-11-22, "README: PHerc0175B hx5
# complete"), the last revision before the move. --surfaces-rev hx6 opts in to the hx6 sheets, pinned to 65a0167
# (2026-11-30 20:40 UTC) so a run stays reproducible. --surfaces-rev main (or another sha) reads that revision, finding the
# sheet's folder (SCROLL-hxN-SCAN) from its tree.
HX5_REV = "06fe915fb2dc1e3826df665644ea3559f3bb5dfd"
HX6_REV = "65a0167fb3b28b93e5fc6f8f8256dc90054410f1"
BRAK_REV = HX5_REV  # the default
REVS = {"hx5": HX5_REV, "hx6": HX6_REV}
TAGS = {HX5_REV: "hx5", HX6_REV: "hx6"}
SHEET = "{scroll}-{tag}-{scan}"


def resolve_rev(rev=None):
    """A --surfaces-rev value (None or hx5: the default; hx6, main or a sha) as the revision to read."""
    return REVS.get(rev or "hx5", rev)


def sheet_tag(scroll, scan, rev):
    """The sheet's layout tag (hx5, hx6, ...) at REV: known for the pinned revisions, else read from REV's tree."""
    if rev in TAGS:
        return TAGS[rev]
    with urllib.request.urlopen(f"{API}/tree/{rev}/{scroll}", timeout=120) as f:
        names = [e["path"].rsplit("/", 1)[-1] for e in json.loads(f.read()) if e.get("type") == "directory"]
    found = sorted(
        (n.split("-")[1] for n in names if re.fullmatch(rf"{re.escape(scroll)}-hx\d+-{re.escape(scan)}", n)),
        key=lambda tag: int(tag[2:]),
    )
    if not found:
        raise SystemExit(f"brak: no {scroll}-hxN-{scan} sheet at revision {rev} ({names})")
    return found[-1]


def sheet_urls(scroll, scan, rev=BRAK_REV):
    """(sheet name, base URL of its tifxyz files, tree API URL), all at revision REV."""
    rev = resolve_rev(rev)
    name = SHEET.format(scroll=scroll, tag=sheet_tag(scroll, scan, rev), scan=scan)
    return name, f"{REPO}/resolve/{rev}/{scroll}/{name}/tifxyz", f"{API}/tree/{rev}/{scroll}/{name}"


def get_once(url, r0, r1):
    """Bytes R0 to R1 of URL by one range request; a short read raises."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={r0}-{r1 - 1}"})
    with urllib.request.urlopen(req, timeout=300) as f:
        b = f.read()
    if len(b) != r1 - r0:
        raise OSError(f"short read {len(b)} of {r1 - r0}")
    return b


def get(url, r0, r1, tries=6):
    """Bytes R0 to R1 of URL, retried with a growing pause."""
    for k in range(tries - 1):
        try:
            return get_once(url, r0, r1)
        except Exception:
            time.sleep(5 * (k + 1))
    return get_once(url, r0, r1)


def header(url):
    b = get(url, 0, 65536)
    e = "<" if b[:2] == b"II" else ">"
    off = struct.unpack(e + "I", b[4:8])[0]
    n = struct.unpack(e + "H", b[off : off + 2])[0]
    p, tags = off + 2, {}
    for _ in range(n):
        t, ty = struct.unpack(e + "HH", b[p : p + 4])
        v = b[p + 8 : p + 12]
        tags[t] = struct.unpack(e + {3: "H", 4: "I"}[ty], v[: {3: 2, 4: 4}[ty]])[0] if ty in (3, 4) else None
        p += 12
    assert tags.get(258) == 32 and tags.get(339) == 3 and tags.get(259) == 1, f"not float32 uncompressed: {tags}"
    return tags[256], tags[257], tags[273], e


def scan_um(scroll, scan):
    """(the plain -masked.zarr URL, its voxel size in um from the scan's name, never the zarr's .zattrs scale)."""
    url, _level = array_root(scroll, scan)
    if url.rstrip("/").endswith(".vcd3d.zarr") or "-masked" not in url:
        raise SystemExit(f"surfaces: the scan resolved to {url}, not the plain -masked.zarr")
    m = re.search(r"-(\d+(?:\.\d+)?)um-", url)
    if not m:
        raise SystemExit(f"surfaces: no voxel size (NNum) in the scan URL {url}")
    um_vox = float(m.group(1))
    assert 1.0 < um_vox < 50.0, um_vox
    return url, um_vox


def cut(read_rows, W, H, scale, um_vox, name, scan, out, max_cm2, band_rows, tile_cols, min_valid=0.05):
    """A sheet of H x W grid nodes, read band by band through READ_ROWS(r0, r1) -> (X, Y, Z), cut into tifxyz pieces."""
    total, n, t0 = 0.0, 0, time.time()
    stride = round(1 / scale)
    for r0 in range(0, H, band_rows):
        if max_cm2 and total >= max_cm2:
            break
        r1 = min(H, r0 + band_rows)
        X, Y, Z = read_rows(r0, r1)
        valid = (X > 0) & (Y > 0) & (Z > 0)
        for c0 in range(0, W, tile_cols):
            if max_cm2 and total >= max_cm2:
                break
            sl = slice(c0, min(W, c0 + tile_cols))
            v = valid[:, sl]
            if v.mean() < min_valid:
                continue
            x, y, z = (np.where(v, A[:, sl], -1.0).astype(np.float32) for A in (X, Y, Z))
            P = np.stack([x, y, z], -1)
            du, dv = P[:-1, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, :-1]
            ok = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1]
            area_mm2 = float(np.linalg.norm(np.cross(du, dv), axis=-1)[ok].sum()) * (um_vox / 1000) ** 2
            d = out / f"band-{r0:05d}" / f"piece-{c0:06d}"
            d.mkdir(parents=True, exist_ok=True)
            for k, A in zip("xyz", (x, y, z)):
                tifffile.imwrite(d / f"{k}.tif", A)
            meta = {
                "format": "tifxyz",
                "type": "seg",
                "scale": [scale, scale],
                "stride": stride,
                "voxel_um": um_vox,
                "area_mm2": area_mm2,
                "scan": scan,
                "uuid": f"{name}-r{r0}-c{c0}",
                "sheet": name,
                "sheet_row0": r0,
                "sheet_col0": c0,
                "rows": int(x.shape[0]),
                "cols": int(x.shape[1]),
                "valid_share": round(float(v.mean()), 4),
            }
            (d / "meta.json").write_text(json.dumps(meta))
            total += area_mm2 / 100
            n += 1
        print(f"surfaces: band {r0}-{r1}: {n} pieces, {total:.1f} cm2, {time.time() - t0:.0f} s", flush=True)
    return total, n, time.time() - t0


def finish(out, row, seconds):
    """scroll.json, timing.json and DONE for stage 0."""
    (out / "scroll.json").write_text(json.dumps(row, indent=1) + "\n")
    (out / "timing.json").write_text(json.dumps({"seconds": round(seconds, 1)}) + "\n")
    (out / "DONE").write_text("")
    return out


def run(scroll, scan, run_folder, max_cm2=0.0, band_rows=128, tile_cols=256, min_valid=0.05, rev=BRAK_REV):
    """brak's sheet of SCROLL/SCAN at revision REV, read by HTTP range one band at a time, cut into pieces up to MAX_CM2."""
    out = Path(run_folder) / "surfaces"
    if (out / "DONE").exists():
        print(f"brak: done already ({out})", flush=True)
        return out
    rev = resolve_rev(rev)
    name, base, tree = sheet_urls(scroll, scan, rev)
    with urllib.request.urlopen(tree, timeout=120) as f:
        sheet_commit = f.headers.get("X-Repo-Commit") or rev
    W, H, off, e = header(f"{base}/x.tif")
    url, um_vox = scan_um(scroll, scan)
    out.mkdir(parents=True, exist_ok=True)
    dt = np.dtype(e + "f4")

    def read_rows(r0, r1):
        return tuple(
            np.frombuffer(get(f"{base}/{k}.tif", off + r0 * W * 4, off + r1 * W * 4), dt).reshape(r1 - r0, W)
            for k in "xyz"
        )

    total, n, seconds = cut(read_rows, W, H, 0.0625, um_vox, name, scan, out, max_cm2, band_rows, tile_cols, min_valid)
    row = {
        "scroll": scroll,
        "scan": scan,
        "volume_url": url,
        "um": um_vox,
        "source": "brak",
        "sheet": name,
        "sheet_commit": sheet_commit,
        "sheet_rev": rev,
        "max_cm2": max_cm2,
        "area_cm2": round(total, 2),
        "pieces": n,
    }
    return finish(out, row, seconds)


def grid_of(path):
    """One coordinate grid of a tifxyz, memory-mapped when the file allows it, else read whole."""
    try:
        return tifffile.memmap(path)
    except ValueError:
        return tifffile.imread(path)


def run_folder_sheet(scroll, scan, folder, run_folder, max_cm2=0.0, band_rows=128, tile_cols=256, min_valid=0.05):
    """Any local tifxyz folder (x.tif, y.tif, z.tif, meta.json with its scale), such as a VC3D segment, cut the same way."""
    folder, out = Path(folder).resolve(), Path(run_folder) / "surfaces"
    if (out / "DONE").exists():
        print(f"surfaces: done already ({out})", flush=True)
        return out
    meta = json.loads((folder / "meta.json").read_text())
    scale = float(meta["scale"][0])
    if abs(float(meta["scale"][1]) - scale) > 1e-9:
        raise SystemExit(f"surfaces: {folder} has unequal row and column scales {meta['scale']}")
    X, Y, Z = (grid_of(folder / f"{k}.tif") for k in "xyz")
    H, W = X.shape
    url, um_vox = scan_um(scroll, scan)
    out.mkdir(parents=True, exist_ok=True)

    def read_rows(r0, r1):
        return tuple(np.asarray(A[r0:r1], dtype=np.float32) for A in (X, Y, Z))

    name = folder.name
    total, n, seconds = cut(read_rows, W, H, scale, um_vox, name, scan, out, max_cm2, band_rows, tile_cols, min_valid)
    row = {
        "scroll": scroll,
        "scan": scan,
        "volume_url": url,
        "um": um_vox,
        "source": "tifxyz",
        "sheet": str(folder),
        "sheet_commit": None,
        "max_cm2": max_cm2,
        "area_cm2": round(total, 2),
        "pieces": n,
    }
    return finish(out, row, seconds)


def main(argv):
    a = argparse.ArgumentParser(prog="pipeline.brak")
    a.add_argument("scroll")
    a.add_argument("--scan", required=True)
    a.add_argument("--run", required=True)
    a.add_argument("--max-cm2", type=float, default=0)
    a.add_argument("--band-rows", type=int, default=128)
    a.add_argument("--tile-cols", type=int, default=256)
    a.add_argument(
        "--surfaces-rev",
        default="hx5",
        help=f"brak's dataset revision: hx5 (default, pinned {HX5_REV[:7]}), hx6 (opt-in, pinned {HX6_REV[:7]}), main or a sha",
    )
    x = a.parse_args(argv)
    run(x.scroll, x.scan, x.run, x.max_cm2, x.band_rows, x.tile_cols, rev=x.surfaces_rev)


if __name__ == "__main__":
    main(sys.argv[1:])
