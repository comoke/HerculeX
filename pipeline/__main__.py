"""The pipeline in one command: surfaces of a scroll, screened for ink, ranked, with a positive control run first.

    ./run.sh pipeline SCROLL --scan SCAN [--surfaces hx|brak|TIFXYZ] [--out DIR] [--reader reader-v3] [--max-cm2 N]
                      [--scratch DIR] [--band-rows 128] [--tile-cols 256] [--keep-maps all|top] [--top 5] [--window-mm 10] [--fit-windows] [--blanks 3] [--keep-stacks] [--rate-usd-h X] [--no-claim] [--no-control]
                      [--display wob|classic] [--context-depths -6,-4,-2,0,2,4,6|0] [--surfaces-rev REV]

    ./run.sh pipeline readers [list|fetch NAME|all] [--json]   the reader registry (spots.readers): source, revision,
                      sha256, licence and held-out AUC / AP of every public reader; fetch checks the sha256

Stages, each skipped when its DONE marker is already there (a stopped run resumes):

    control   pipeline.control: known text (public PHerc0841 w00 crop) read through this machine's render + reader path.
              OUT/control/CONTROL's first line is PASS or "FAIL: why"; on FAIL the run stops there.
    0 surfaces  hx: HerculeX's own unwrap (pipeline.surfaces); brak: brak's public winding sheet cut into pieces
              (pipeline.brak), up to --max-cm2; TIFXYZ: any local tifxyz folder (a VC3D segment, say), cut the same way.
    1 screen  pipeline.screen: every piece read at the surface, both stack orders, CT fetched per piece into --scratch
              and deleted after.
    2 rank    pipeline.rank: label-free windows, Yupeng Tang's crack test on each, crack-like windows never ranked.
    3 spots   pipeline.spot: each top window (and --blanks of the lowest) rendered as a spot folder.
    4 claim   pipeline.claim: spots.claim on each candidate at the screen's depth and side, every control, the blanks.
    5 gallery RUN/gallery.json (public: false), with cost.json below.

Everything the run writes is under OUT (default $HERCULEX_OUTPUTS/pipeline/SCROLL-SCAN, or runtime/pipeline/...); CT and
renders live in a folder of their own, --scratch/SCROLL-SCAN (default OUT/../scratch-SCROLL-SCAN), never in OUT, and that
folder alone is deleted at the end. While it runs, OUT/HEARTBEAT is rewritten every 60 s (time, stage, seconds in stage).
At the end:

    OUT/timing.json   seconds per stage
    OUT/cost.json     seconds, the hourly rate (--rate-usd-h, else $VAST_DPH, else 0) and the dollars it implies
    OUT/pipeline.log  ends with "PIPELINE_END ok" or "PIPELINE_END fail: why"

--keep-maps top deletes the screen maps of pieces that hold no ranked window (their CT layer and stats stay).
"""

import argparse
import contextlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path


class Run:
    def __init__(self, out):
        self.out, self.stage, self.since, self.began = out, "start", time.time(), time.time()
        self.timing, self._stop = {}, threading.Event()
        out.mkdir(parents=True, exist_ok=True)
        self.beat()
        threading.Thread(target=self._beat_loop, daemon=True).start()

    def log(self, text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print("pipeline:", text, flush=True)
        with open(self.out / "pipeline.log", "a") as f:
            f.write(line + "\n")

    def beat(self):
        row = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "stage": self.stage,
            "stage_seconds": round(time.time() - self.since),
            "run_seconds": round(time.time() - self.began),
            "pid": os.getpid(),
        }
        tmp = self.out / "HEARTBEAT.tmp"
        tmp.write_text(json.dumps(row) + "\n")
        tmp.replace(self.out / "HEARTBEAT")

    def _beat_loop(self):
        while not self._stop.wait(60):
            with contextlib.suppress(OSError):
                self.beat()

    def step(self, name, fn):
        self.stage, self.since = name, time.time()
        self.beat()
        self.log(f"{name}: start")
        result = fn()
        self.timing[name] = round(time.time() - self.since, 1)
        self.log(f"{name}: {self.timing[name]} s")
        return result

    def finish(self, verdict, rate, source):
        self._stop.set()
        self.stage = "end"
        self.beat()
        seconds = round(time.time() - self.began, 1)
        try:
            before = json.loads((self.out / "cost.json").read_text())
            seconds = round(seconds + before.get("seconds", 0), 1)
            self.timing = {
                k: round(self.timing.get(k, 0) + before.get("stages", {}).get(k, 0), 1)
                for k in {*self.timing, *before.get("stages", {})}
            }
            self.attempts = before.get("attempts", 1) + 1
        except (OSError, ValueError):
            self.attempts = 1
        (self.out / "timing.json").write_text(json.dumps(dict(self.timing, total=seconds), indent=1) + "\n")
        cost = {
            "seconds": seconds,
            "hours": round(seconds / 3600, 4),
            "rate_usd_h": rate,
            "usd": round(seconds / 3600 * rate, 4),
            "rate_source": source,
            "stages": self.timing,
            "attempts": self.attempts,
        }
        cost.update(volume(self.out))
        cost["summary"] = summary(cost)
        (self.out / "cost.json").write_text(json.dumps(cost, indent=1) + "\n")
        self.log(f"cost: {cost['summary']}")
        self.log(f"PIPELINE_END {verdict}")


def volume(out):
    """What the run covered, for the cost line: scrolls, cm2 screened, pieces, spots claimed, claim images."""
    row = {"scrolls": 1}
    try:
        plan = json.loads((out / "screen" / "plan.json").read_text())
        row.update(cm2=round(plan["cm2"], 2), pieces=len(plan["pieces"]))
        row["spacing_off_pieces"] = len(plan.get("spacing", {}).get("off", {}))
    except (OSError, KeyError, ValueError):
        pass
    try:
        g = json.loads((out / "gallery.json").read_text())
        row.update(
            spots_claimed=len({c["spot_id"] for c in g["claims"] if c.get("role", "candidate") == "candidate"}),
            claim_images=sum(len(o["images"]) for c in g["claims"] for o in c["orientations"]),
        )
    except (OSError, KeyError, ValueError):
        pass
    return row


def summary(cost):
    """The cost in Adam Betka's format (HerculeX, 11-17: "15 scroll pages in ~11 h at $1.37/h"), plus $/cm2 and $/spot."""
    usd, rate = cost["usd"], cost["rate_usd_h"]
    cm2, spots = cost.get("cm2") or 0, cost.get("spots_claimed") or 0
    if cm2:
        cost["usd_per_cm2"] = round(usd / cm2, 5)
    if spots:
        cost["usd_per_spot"] = round(usd / spots, 4)
    per = [f"${cost['usd_per_cm2']:.4f}/cm2"] if cm2 else []
    per += [f"${cost['usd_per_spot']:.3f}/spot"] if spots else []
    return (
        f"{cost['scrolls']} scroll, {cm2:g} cm2 screened, {spots} spots claimed in {cost['hours']:.2f} h at ${rate:.2f}/h"
        f" = ${usd:.2f}"
        + (f" ({', '.join(per)})" if per else "")
        + (
            f"; cm2 unverified: {cost['spacing_off_pieces']} pieces' spacing off their scale"
            if cost.get("spacing_off_pieces")
            else ""
        )
    )


def command_record(argv):
    """The exact command, this checkout's commit, and whether the checkout had local changes (then it isn't public code)."""
    import subprocess

    here = Path(__file__).resolve().parents[1]

    def git(*args):
        done = subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, check=False)
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "command": "./run.sh pipeline " + " ".join(argv),
        "commit": git("rev-parse", "HEAD"),
        "local_changes": bool(status) if status is not None else None,
        "remote": git("remote", "get-url", "origin"),
    }


def keep_top_maps(out):
    ranked = json.loads((out / "ranked.json").read_text())
    keep = {w["piece"] for w in ranked["top"]}
    freed = 0
    for f in (out / "screen").glob("*_*ward.npy"):
        if f.name.rsplit("_", 1)[0] not in keep:
            freed += f.stat().st_size
            f.unlink()
    return keep, freed


def folders(name, out, scratch=None):
    """The run's OUT and the scratch folder it deletes at the end: NAME inside --scratch, so nothing else there is lost."""
    out = Path(out).resolve()
    scratch = Path(scratch).resolve() / name if scratch else out.parent / f"scratch-{name}"
    if scratch == out or out in scratch.parents or scratch in out.parents:
        raise SystemExit(f"pipeline: --out {out} and the scratch folder {scratch} must not hold one another")
    return out, scratch


def main(argv):
    if argv[:1] == ["readers"]:
        from spots import readers

        if argv[1:2] == ["fetch"]:
            for name in argv[2:] if argv[2:] != ["all"] else list(readers.PUBLIC):
                readers.fetch(name)
        else:
            readers.show("--json" in argv)
        return 0
    a = argparse.ArgumentParser(prog="pipeline")
    a.add_argument("scroll")
    a.add_argument("--scan", required=True)
    a.add_argument("--surfaces", default="hx", help="hx, brak, or the path of a local tifxyz folder")
    a.add_argument("--out")
    a.add_argument("--reader", default="reader-v3")
    a.add_argument("--max-cm2", type=float, default=0)
    a.add_argument("--scratch")
    a.add_argument("--band-rows", type=int, default=128, help="brak: sheet grid rows per band")
    a.add_argument("--tile-cols", type=int, default=256, help="brak: sheet grid columns per piece")
    a.add_argument("--pieces", help="screen only these pieces: a file of block/piece names, one per line")
    a.add_argument("--units", default="", help="hx: only these HerculeX units or height slabs, rows-AAAA-BBBB,...")
    a.add_argument("--keep-maps", choices=("all", "top"), default="all")
    a.add_argument(
        "--surfaces-rev",
        default=None,
        help="--surfaces brak: brak's dataset revision: hx5 (default, the sheets every registered result used, pinned pipeline.brak.HX5_REV), hx6 (opt-in, brak's current sheets, pinned HX6_REV), main or a sha",
    )
    a.add_argument(
        "--display",
        choices=("wob", "classic"),
        default="wob",
        help="claim pictures: white ink on black over the whole view (default) or the earlier classic look",
    )
    a.add_argument(
        "--context-depths",
        default="-6,-4,-2,0,2,4,6",
        help="claim_context.png: offsets read again (fast public readers), the max over the 3 highest; 0 = the screen map",
    )
    a.add_argument("--top", type=int, default=5)
    a.add_argument("--window-mm", type=float, default=10.0)
    a.add_argument(
        "--fit-windows",
        action="store_true",
        help="rank only windows whose full square fits inside the piece (off by default; see pipeline.rank)",
    )
    a.add_argument("--rate-usd-h", type=float)
    a.add_argument("--blanks", type=int, default=3, help="blank controls: the screen's lowest-scoring windows")
    a.add_argument("--keep-stacks", action="store_true", help="keep the spots' 67-layer stacks after the claims")
    a.add_argument(
        "--spots", default="", help="human-circled spots to claim too: HerculeX catalogue IDs or spot folders"
    )
    a.add_argument("--no-claim", action="store_true", help="stop after the rank (stages 0-2)")
    a.add_argument(
        "--arms", action="store_true", help="screen with every z-mean member in both orientations (addendum 10d search)"
    )
    a.add_argument("--no-control", action="store_true", help="skip the positive control (not for a paid run)")
    x = a.parse_args(argv)

    name = f"{x.scroll}-{x.scan}"
    base = Path(os.environ.get("HERCULEX_OUTPUTS") or (Path.cwd() / "runtime")) / "pipeline"
    out, scratch = folders(name, x.out or base / name, x.scratch)
    base_reader = "reader-v3" if x.reader == "all" else x.reader
    rate = x.rate_usd_h if x.rate_usd_h is not None else float(os.environ.get("VAST_DPH") or 0)
    source = "--rate-usd-h" if x.rate_usd_h is not None else ("VAST_DPH" if os.environ.get("VAST_DPH") else "none")
    run = Run(out)
    run.log(
        f"{name} surfaces={x.surfaces} reader={x.reader} max_cm2={x.max_cm2} keep_maps={x.keep_maps} out={out} scratch={scratch}"
    )
    from pipeline import preflight

    run.log(preflight.free_line([out, scratch]))
    (out / "command.json").write_text(json.dumps(command_record(argv), indent=1) + "\n")
    verdict = "fail: interrupted"
    try:
        from pipeline import control, rank, screen

        mark = out / "control" / "CONTROL"
        passed = mark.exists() and mark.read_text().startswith("PASS")
        if not x.no_control and not passed and not run.step("control", lambda: control.run(out, base_reader, scratch)):
            first = (out / "control" / "CONTROL").read_text().splitlines()[0]
            verdict = f"fail: control {first}"
            return 1
        if x.units and x.surfaces != "hx":
            raise SystemExit("pipeline: --units picks HerculeX units, so it needs --surfaces hx")
        if x.surfaces not in ("hx", "brak"):
            from pipeline import brak

            if not (Path(x.surfaces) / "x.tif").is_file():
                raise SystemExit(
                    f"pipeline: --surfaces {x.surfaces}: not hx, brak or a tifxyz folder (x.tif, y.tif, z.tif, meta.json)"
                )
            run.step(
                "surfaces",
                lambda: brak.run_folder_sheet(x.scroll, x.scan, x.surfaces, out, x.max_cm2, x.band_rows, x.tile_cols),
            )
        elif x.surfaces == "brak":
            from pipeline import brak

            run.step(
                "surfaces",
                lambda: brak.run(
                    x.scroll, x.scan, out, x.max_cm2, x.band_rows, x.tile_cols, rev=brak.resolve_rev(x.surfaces_rev)
                ),
            )
        else:
            from pipeline import surfaces

            units = [u for u in x.units.split(",") if u]
            run.step("surfaces", lambda: surfaces.run(x.scroll, x.scan, out, units=units))
        run.step("screen", lambda: screen.run(out, base_reader, x.max_cm2, scratch, x.pieces, x.arms))
        run.step("rank", lambda: rank.run(out, x.top, x.window_mm, x.fit_windows))
        if not x.no_claim:
            from pipeline import claim, spot

            run.step("spots", lambda: spot.run(out, x.blanks, 4.0, scratch))
            run.step(
                "claim",
                lambda: claim.run(
                    out,
                    x.reader,
                    x.keep_stacks,
                    [s for s in x.spots.split(",") if s],
                    rate,
                    x.display,
                    x.context_depths,
                ),
            )
        if x.keep_maps == "top":
            kept, freed = keep_top_maps(out)
            run.log(f"keep-maps top: kept {len(kept)} pieces' maps, freed {freed / 1e6:.0f} MB")
        verdict = "ok"
        return 0
    except SystemExit as error:
        verdict = f"fail: {error}"
        return 1
    except BaseException as error:
        traceback.print_exc()
        verdict = f"fail: {type(error).__name__}: {str(error)[:200]}"
        return 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        run.finish(verdict, rate, source)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
