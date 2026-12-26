"""The pipeline's positive control, run first: does this machine read known ink with the pipeline's own path?

    ./run.sh pipeline.control RUN [--reader reader-v3] [--scratch DIR]

It renders a public crop of known text with exactly the renderer the screen uses (spots.surfaces.readable +
sampling.column_sampling.flatten, CT from the scan's plain -masked.zarr through HerculeX's brick store), reads it with the
reader at depth 0 in both stack orders, and scores it against the organisers' published ink labels:

- the crop: PHerc0841 segment 20260220213127-w00, its 9.366 um tifxyz (open-data bucket), grid rows 88-152, columns
  132-196 (1280 x 1280 px, 6.4 cm2 of surface, about 250 CT bricks);
- the labels: the segment's published ink-labels (2.403um-volume-20260319124803/20260918, inklabels + supervision, level 2),
  carried onto the 9.366 um grid by scale 1.028 and shift (-6, -14) px, the registration fixed on 2026-11-19;
- scored: ROC AUC inside supervision on the rendered mesh. The text reads in the "inward" order (the order is fixed in
  advance, not picked from the scores); the other order is reported beside it and should be far lower.

    RUN/control/CONTROL        first line "PASS" or "FAIL: <why>", then the numbers
    RUN/control/control.json   AUC both orders, pixels, seconds, bricks, reader, device

PASS needs AUC >= 0.85 in the inward order (stock Reader v3 on this machine's HerculeX render: 0.866; reversed 0.614; the
published Reader v3 map on the same crop: 0.889). A machine without a GPU reader writes "FAIL: cuda unavailable" at once.
The CT is fetched into --scratch and deleted after. A network miss (DNS, a reset, CT bricks that didn't come) is retried
up to 3 times with backoff (20 s, 60 s) and noted in control.json; only a reader result below the bar, or a lasting
failure, writes FAIL. Data: Vesuvius Challenge open data (PHerc0841 w00 and its labels).
"""

import argparse
import json
import platform
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

from storage.data_roots import own_scratch

SCROLL, SCAN = "PHerc0841", "20250821151531"
SEGMENT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00"
MESH = f"{SEGMENT}/mesh/20260220213127-on-20250821151531-9.366um.tifxyz"
LABELS = f"{SEGMENT}/ink-labels/2.403um-volume-20260319124803/20260918"
ROWS, COLS = (88, 153), (132, 197)
SCALE, SHIFT = 1.028, (-6.0, -14.0)
SIDE, BAR = "inward", 0.85


def fetch(url, timeout=120):
    """The bytes at URL, retried four times with a growing pause."""
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as f:
                return f.read()
        except Exception:
            time.sleep(5 * (k + 1))
    with urllib.request.urlopen(url, timeout=timeout) as f:
        return f.read()


def scan_axis(scroll=SCROLL, scan=SCAN):
    """The scroll axis as the scan volume's centre line (x, y at half the volume's width and height), never a segment's middle."""
    from scans.chunks.resolve_scan import array_root

    url, _level = array_root(scroll, scan)
    _z, height, width = json.loads(fetch(f"{url.rstrip('/')}/0/.zarray"))["shape"]
    return np.array([[0.0, width / 2, height / 2], [1e7, width / 2, height / 2]])


def shard_level(url):
    """A 2-D uint8 zarr v3 array of one shard (sharding_indexed: bytes + blosc inner chunks, index at the end)."""
    from numcodecs import Blosc

    meta = json.loads(fetch(f"{url}/zarr.json"))
    shape, conf = meta["shape"], meta["codecs"][0]["configuration"]
    outer, inner = meta["chunk_grid"]["configuration"]["chunk_shape"], conf["chunk_shape"]
    assert (
        meta["data_type"] == "uint8" and conf["index_location"] == "end" and all(o >= s for o, s in zip(outer, shape))
    )
    body = fetch(f"{url}/c/0/0")
    grid = [o // i for o, i in zip(outer, inner)]
    n = grid[0] * grid[1]
    index = np.frombuffer(body[-(16 * n + 4) : -4], dtype="<u8").reshape(n, 2)
    out = np.zeros(outer, dtype=np.uint8)
    for k, (off, size) in enumerate(index):
        if off == 2**64 - 1:
            continue
        r, c = divmod(k, grid[1])
        tile = np.frombuffer(Blosc().decode(body[off : off + size]), dtype=np.uint8).reshape(inner)
        out[r * inner[0] : (r + 1) * inner[0], c * inner[1] : (c + 1) * inner[1]] = tile
    return out[: shape[0], : shape[1]]


def labels_on(px_rows, px_cols):
    """(ink, supervision) booleans on render pixels PX_ROWS x PX_COLS of the full segment grid (nearest label pixel)."""
    rr, cc = np.meshgrid(np.arange(*px_rows), np.arange(*px_cols), indexing="ij")
    lr = np.rint((rr - SHIFT[0]) / SCALE).astype(int)
    lc = np.rint((cc - SHIFT[1]) / SCALE).astype(int)
    out = []
    for name in ("inklabels", "supervision"):
        a = shard_level(f"{LABELS}/{name}.zarr/2")
        ok = (lr >= 0) & (lr < a.shape[0]) & (lc >= 0) & (lc < a.shape[1])
        out.append(np.where(ok, a[lr.clip(0, a.shape[0] - 1), lc.clip(0, a.shape[1] - 1)], 0) > 0)
    return out


def auc(y, s):
    from scipy.stats import rankdata

    y = np.asarray(y, bool)
    P, N = int(y.sum()), int((~y).sum())
    r = rankdata(s)
    return float((r[y].sum() - P * (P + 1) / 2) / (P * N))


NET_TRIES = 3


def network(error):
    """Whether ERROR is the network's (worth a retry), not the reader's or the code's."""
    import socket
    import urllib.error

    if isinstance(error, (urllib.error.URLError, socket.gaierror, socket.timeout, TimeoutError, ConnectionError)):
        return True
    text = str(error)
    return any(
        k in text for k in ("CT bricks failed", "name resolution", "timed out", "Connection reset", "Temporary failure")
    )


def device():
    if platform.system() == "Darwin":
        return "apple"
    try:
        import torch

        return f"cuda:{torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else None
    except Exception:
        return None


def measure(work, reader_name):
    import tifffile

    from pipeline.screen import store_for
    from sampling import column_sampling as sampler
    from spots import readers
    from spots.surfaces import LAYERS, MIDDLE, readable

    t0 = time.time()
    full = work / "mesh"
    full.mkdir(parents=True, exist_ok=True)
    for k in ("x.tif", "y.tif", "z.tif", "meta.json"):
        (full / k).write_bytes(fetch(f"{MESH}/{k}"))
    xyz = np.stack([tifffile.imread(full / f"{k}.tif") for k in "xyz"])
    meta = json.loads((full / "meta.json").read_text())
    stride = round(1 / meta["scale"][0])
    axis = scan_axis()
    piece = work / "piece-0841w00"
    piece.mkdir(exist_ok=True)
    for k, a in zip("xyz", xyz):
        tifffile.imwrite(piece / f"{k}.tif", np.ascontiguousarray(a[slice(*ROWS), slice(*COLS)]))
    meta.update(stride=stride, voxel_um=9.366)
    (piece / "meta.json").write_text(json.dumps(meta))
    surface = readable("original", piece, axis)
    store, bricks = store_for(SCROLL, SCAN, work / "ct", surface)
    margined, outward, m = surface
    stack = sampler.flatten(margined, m["stride"], outward, store, layers=LAYERS).cube
    shutil.rmtree(work / "ct", ignore_errors=True)
    edge = (margined.shape[1] - (ROWS[1] - ROWS[0])) // 2 * stride
    size = (ROWS[1] - ROWS[0] - 1) * stride
    crop = (slice(edge, edge + size), slice(edge, edge + size))
    ink, sup = labels_on((ROWS[0] * stride, ROWS[0] * stride + size), (COLS[0] * stride, COLS[0] * stride + size))
    scored = sup & (np.asarray(stack[MIDDLE])[crop] > 0)
    reader = readers.get(reader_name)
    result = {}
    for side in ("inward", "outward"):
        p = np.asarray(reader.read(readers.planes(reader, stack, 0, side)), dtype=np.float32)[crop]
        result[side] = round(auc(ink[scored], np.nan_to_num(p[scored])), 4)
    return {
        "auc": result,
        "scored_px": int(scored.sum()),
        "ink_px": int(ink[scored].sum()),
        "bricks": bricks,
        "seconds": round(time.time() - t0, 1),
        "reader": reader.name,
        "reader_sha256": reader.sha256,
    }


def run(run_folder, reader_name="reader-v3", scratch=None):
    out = Path(run_folder) / "control"
    out.mkdir(parents=True, exist_ok=True)
    work = Path(scratch or (Path.cwd() / "runtime" / "scratch")) / "control"
    row = {
        "crop": f"{SCROLL} 20260220213127-w00 rows {ROWS[0]}-{ROWS[1] - 1} cols {COLS[0]}-{COLS[1] - 1}",
        "side": SIDE,
        "bar": BAR,
    }
    try:
        row["device"] = device()
        if row["device"] is None:
            verdict = "FAIL: cuda unavailable"
        else:
            for attempt in range(NET_TRIES):
                try:
                    row.update(measure(work, reader_name))
                    break
                except (Exception, SystemExit) as error:
                    if not network(error) or attempt == NET_TRIES - 1:
                        raise
                    row.setdefault("network_retries", []).append(f"{type(error).__name__}: {str(error)[:120]}")
                    shutil.rmtree(work, ignore_errors=True)
                    time.sleep(20 * 3**attempt)
            a = row["auc"][SIDE]
            verdict = "PASS" if a >= BAR else f"FAIL: {row['reader']} read the known-text crop at AUC {a} < {BAR}"
    except (
        Exception,
        SystemExit,
    ) as error:
        traceback.print_exc()
        verdict = f"FAIL: {type(error).__name__}: {str(error).splitlines()[0][:200] if str(error) else ''}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    row["verdict"] = verdict
    (out / "control.json").write_text(json.dumps(row, indent=1) + "\n")
    lines = [verdict]
    if "auc" in row:
        lines.append(
            f"AUC {row['auc'][SIDE]} ({SIDE}, bar {BAR}); other order {row['auc']['outward']}; "
            f"{row['scored_px']} px scored; {row['seconds']} s; {row['device']}"
        )
    (out / "CONTROL").write_text("\n".join(lines) + "\n")
    print("control:", " | ".join(lines), flush=True)
    return verdict.startswith("PASS")


def main(argv):
    a = argparse.ArgumentParser(prog="pipeline.control")
    a.add_argument("run")
    a.add_argument("--reader", default="reader-v3")
    a.add_argument(
        "--scratch", help="the CT lives in DIR/scratch-control-RUN and is deleted after (default: runtime/scratch)"
    )
    x = a.parse_args(argv)
    scratch = own_scratch(x.scratch, f"control-{Path(x.run).resolve().name}")
    sys.exit(0 if run(x.run, x.reader, scratch) else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
