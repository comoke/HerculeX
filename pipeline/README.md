# Sift

![Sift's 5 x 5 cm view of known text from PHerc0306B, read by Argus V3, round a 1 cm spot; a line of Greek runs past the circle](images/known-text-0306B-context.png)
*Sift's 5 × 5 cm view round a 1 cm spot, on known text from PHerc0306B (Argus V3, on SirProdigle's sheet, CC BY-NC 4.0): a line of Greek runs past the circle.*

I kept hitting the same wall with HerculeX unwraps and brak's sheets: thousands of cm² and no idea where to look. Sift is
one command on top of HerculeX that screens the surfaces you give it with the fast readers (Reader v3, Argus V3, ScribblePU), ranks
every window, and draws the top spots in the First Letters format, with Studio or jeff's fine-tune if you want them. Each
spot comes with a 5 × 5 cm view round it, so you can see whether a stroke carries on into a line, and its checks beside
it: the other face of the sheet and shuffled depth, with a known-text read before anything else so you know your machine
is reading right.

You look at ten spots instead of a slab. A 99.76 cm² run took 31 minutes on a rented RTX 3090 and cost $0.15; a 99.63 cm²
run took 1.04 h on an M5 Pro Mac (HerculeX's own Apple lane) for $0.

To test it I wrote each test down before running it, then gave it the part of each slab around a prize sheet without
saying where the sheet was. On 0306B it put the prize sheet 2nd and 4th of 1,510 windows; on 0846B, 1st and 10th of 901.
A second, larger search hit 0306B and 0846B again. On 0846A the first search missed; a second search over the whole slab
ranked the prize sheet above the rest, but put just one of its windows in the top ten, short of a hit.
The prize-sheet windows it ranked pass the other-face check in 11 of 12 readings, as do about 1 in 5 random windows of a
written sheet, so a pass filters rather than proves; the one that fails is named below.

```
git clone https://github.com/comoke/HerculeX && cd HerculeX
HERCULEX_LANE=cuda ./run.sh setup    # NVIDIA
HERCULEX_LANE=apple ./run.sh setup   # Mac
./run.sh pipeline PHerc0846A --scan 20250728152254 --surfaces brak --out out --scratch scratch --max-cm2 5
```

Run one of the two setup lines; the pipeline command itself needs no lane. On an M5 Pro this took about 7 minutes
(4.25 cm² screened, 5 spots drawn). `--max-cm2` takes whole pieces up to the cap, so a run can screen a little under it.

**December update: a sheet-wide chunk store.** Neighbouring pieces touch the same CT chunks, and before this update every
piece downloaded its own (4.5× the distinct chunks on PHerc0846B, 17.3× on PHerc0846A). The screen now keeps each chunk
it fetches in one store per sheet under `--scratch` and reads pieces in a snake through the scan, so neighbours come
together. The maps are byte-identical with it on or off. On an M5 Pro, a whole prize sheet (PHerc0846B, PHerc0846A)
screened at about 880–950 cm² an hour with 0.05–0.13 GiB fetched per cm², against 0.50–0.56 GiB per cm² without it (4× and
12× less download). Without it we estimate about 280–360 cm² an hour (the measured per-piece fetch time plus the same read
time), so about 2.4–3.4× slower.
`--chunk-cache-gb N` caps the store (default 15), `--chunk-cache-floor-gb N` sets the free space it never takes the
disc under (default 25), and `--no-chunk-cache` switches it off. Run one screen at a time per disc. The store is bound
to the volume's published revision and is safe for several processes to fill, the revision fix of
[villa PR #2733](https://github.com/ScrollPrize/villa/pull/2733) applied to our store.

Built on HerculeX (Adam Betka), Reader v3 and ScribblePU (domenicor046, KLAVIS on Discord), Argus V3
([Louis De Puyfontaine (ruiconte)](https://huggingface.co/ruiconte/argus-v3)), Studio (Priyank Aranke) and brak's
sheets. To retrain or fine-tune a reader on a 12 GB card, and run it on a Mac, see
[first-letters-12gb](https://github.com/comoke/first-letters-12gb). Every number, test and limit is below.

---

## The record (every number, rule and disclosure)

One command, from a scroll's surfaces to controlled claim images:

```
./run.sh pipeline SCROLL --scan SCAN --surfaces hx|brak|TIFXYZ --out DIR --scratch DIR --max-cm2 N [--reader reader-v3|argus-v3|scribble-pu|z-mean|all|studio|jeff-sub8] [--spots ID,...]
```

`--surfaces brak` reads brak's hx5 sheets, the ones every registered result used, pinned to dataset revision 06fe915.
`--surfaces-rev hx6` opts in to brak's current hx6 sheets (HerculeX v1.5, which brak moved every sheet to on 2026-11-30),
pinned to 65a0167; `--surfaces-rev main` or another revision reads that revision.

Every claim says whether it is reproducible from public material: each spot's `SUBMISSION.md` lists the CT, surface and
reader (URL, sha256, licence), the exact command and the code's commit, and says **NOT PUBLIC** in bold when any input
isn't.

Stages: control (known text read through this machine's path; `OUT/control/CONTROL` says PASS or FAIL first), surfaces,
screen, rank (with Yupeng Tang's crack test), spots, claim, gallery. Each module's docstring holds its details:
`control.py`, `brak.py`, `surfaces.py`, `screen.py`, `rank.py`, `spot.py`, `claim.py`, `__main__.py`.

**December fix: one read face, and a strict rediscovery rule.** The ranker read both faces of each piece in one list; it now reads only the face towards the scroll's centre, chosen by geometry (`pipeline.rank.READ_FACE`). On PHerc0846B's winning surface ([brkzak/Pherc0846B_submission](https://github.com/brkzak/Pherc0846B_submission), Brian Koenders) that face matches the winner's own Reader v3 read at r 0.935, the other face at 0.30. The rediscovery scorer counted a window as truth when its centre lay within 0.3 mm (32 voxels) of the winners' mesh, which reached onto neighbouring wraps; `rediscover score` now also reports a strict rule (inward face only, within 6 voxels of the mesh along its normal) with an oracle row (the same windows ranked by the winners' own read), a shuffle row and matched controls. Re-scored under the strict rule, A0 on PHerc0846B: AUC 0.72 (p 0.009, K 9 truth windows). The oracle row validates the truth labels, not the ranker; its footprint was aligned with the truth rule after two failing attempts (AUC 0.897, then 0.934). **Correction (December): the second searches' hit counts.** They used the 0.3 mm rule on both faces. Re-scored under the strict rule from their stored arm rankings (the same 8-arm search, 10,000 shared shuffles, seed 20261125; the registered numbers reproduce exactly), PHerc0306B is 2 of 10 on Argus V3, not 4, and PHerc0846B is 2 of 10 on ScribblePU mirrored, not 4. Both searches stay HITs: search p 0.0001 on PHerc0306B (the smallest 10,000 shuffles can give; best arm Argus V3 mirrored, 3 of 10) and 0.011 on PHerc0846B (best arm Reader v3, 2 of 10). Strict truth is small (7 windows on PHerc0306B and 13 on PHerc0846B, across all arms), so AUCs on it are fragile. The first searches' prize-sheet windows all pass the strict rule (2.4 to 3.8 voxels from the mesh along its normal); their p values are under the registered rule. The corrected rows are in the rediscovery sections and the tables below.

**Known limitation (December): windows on small pieces.** The rank scores 1 cm windows, but on a piece smaller than 1 cm in
either direction the window is clipped to the piece and scores over that smaller area: a fully meshed 3 × 4 mm piece passes
the 50% mesh test. On HerculeX's level pieces (about 2 cm or less) that is about half the ranked windows (52% in one band
we measured). `--fit-windows` ranks only windows whose full square fits inside the piece. It is off by default, so existing
rankings are unchanged.

**Surface QA (December): tiny meshes.** sean (Vesuvius Challenge Discord, 2026-12-17) reported that tiny meshes on prediction errors, one of them a fibre, can invent wraps. We treat this as the same failure class as a fold or a crust. Sift has no size filter on pieces: by default a window on a piece smaller than the 1 cm window is clipped and still ranked (see above). `--fit-windows` ranks only windows that fit inside the piece; without it, treat a top window on a small piece as suspect until it has been checked like a fold or a crust.

`--surfaces PATH` reads a tifxyz folder (`x.tif`, `y.tif`, `z.tif`, `meta.json`) and nothing else. Resample an `.sfc`
surface to an even grid and export it as tifxyz first: its nodes aren't evenly spaced (about 6 voxels apart along
columns, not 4, as Johannes pointed out), so a 4-voxels-per-node canvas squeezes it along the columns.

On someone else's surfaces: `--surfaces PATH` ran on 4 of Adrien's published PHerc0358 windings
(github.com/www-adri1/pherc0358-spiral-windings, CC BY-NC 4.0 data; w064, w065, w066 and w068, from the z9400–10400
band), 37.3 cm² screened, with the known-text control run in the first of the four (w068, AUC 0.8655) and skipped in
the other three, on the same RTX 4070, in 1.8 h of pipeline time for $0. The other 44 of his 48 windings ran on an M5 Pro
Mac: 413.5 cm² in 2.78 h for the whole loop, control included (AUC 0.8652).

What it costs: from a fresh clone, one command ran PHerc0846A end to end on a rented RTX 3090 at $0.24/h, with 99.76 cm²
screened, 3 spots claimed and the control passing (AUC 0.8655). It took 0.50 h of pipeline time, $0.12 by its own cost
line ($0.0012/cm²), and with the rented box's setup, 31 minutes and $0.15 billed. The same command screened 99.63 cm²
of a fresh unwrap on an M5 Pro Mac in 1.04 h at $0, our run on HerculeX's own Apple lane at this release's pre-v1.5 base (the control on this release's code reads AUC 0.8652 on Apple); Adam Betka's upstream HerculeX at 23755c2 (v1.5) reads ink with native Metal/Core ML on its `apple` lane and has native Apple silicon ports of lasagna, scrollfiesta, spiral and surface in `ports/` ([upstream HerculeX README @23755c2](https://github.com/adambetka2/HerculeX/blob/23755c2/README.md)); v1.6 (427906b) extends that lane with Metal crests and stitching, MPSGraph m7 and Metal level detection ([upstream HerculeX README @427906b](https://github.com/adambetka2/HerculeX/blob/427906b/README.md)).

<a id="known-issue-disk"></a>Known issue, disk: the run doesn't check free space before it starts; it logs the free space on each disk it writes to at
its start, and a stopped run resumes from its finished stages and pieces when the same command is run again. The screen
keeps its maps until the run ends: about 14 MiB per cm² screened with one reader (14.3–15.3 MiB measured on PHerc0846B
and PHerc0846A; both stack orders in float16 plus the CT layer), and about 95 MiB per cm² with `--arms` (measured on
PHerc0846B's 8-arm search: 63.2 GiB of maps for 683.6 cm²). A finer scan needs more: PHerc0306B at 8.64 µm would need
about 120 MiB per cm² with `--arms`, scaled from its one-reader run, not measured. A check that refuses a run too big
for its disk is planned for the next release.

Base: built on HerculeX 90937f4, before v1.5. Our `.vcd3d.zarr` resolver fix was merged upstream into v1.5
([adambetka2/HerculeX#7](https://github.com/adambetka2/HerculeX/pull/7)); this release carries its own copy for 90937f4.
Upstream HerculeX moved to a C codebase at v1.5, and its unwrap has defaulted to WSM since 2026-12-11; Sift stays on the Python
HerculeX it was tested on. Upstream writes each unwrapped piece as a tifxyz folder, the format Sift reads with `--surfaces PATH`
(one folder per run); we have not yet run a WSM piece through Sift.

## Is my image real?

Check these in order, on brak's sheets, a HerculeX unwrap or any tifxyz of yours (`--surfaces PATH`), with your spot
passed as `--spots`:

1. **The context:** look at `claim_context.png` first: a real line of text continues past the 1 cm circle; a blob that
   stops at its edge isn't a line. It shows the reader's map as white ink on black, smoothed 1 px and stretched over the
   whole 5 × 5 cm view (not the circle), with no CT underneath, because on the PHerc0846B winner's letters our earlier
   display (dark ink on the CT, levels from the circle) turned letters into blobs and this one shows them. A fast public
   reader reads the view again at offsets −6 to +6 and the picture is the max over the three offsets with the highest
   p99; that sharpens strokes, and it is display only: every number (claim p99, other order, controls, rank) stays the
   depth-0 read. Grey with "surface ends here" is off the papyrus. A HerculeX piece (`--surfaces hx`) is small, so its
   view is piece-limited and says so: for a wider view, run on brak's sheets (`--surfaces brak`) or your own large
   tifxyz. `--display classic` and `--context-depths 0` bring back the earlier look and the single depth-0 map.
   Checked on known text: the PHerc0306B spot above and the PHerc0846B winner's letters read as letters in this view;
   our PHerc0841 w00 known-text spot still doesn't show readable letters in it, so we don't show it.
2. **The control:** `OUT/control/CONTROL` must say PASS (known text read at AUC ≥ 0.85 through your machine's path). On
   FAIL, nothing else this machine draws means anything.
3. **The other face:** the same spot read in the other stack order should read lower by 0.10. Real ink sits on one face;
   noise and cracks show on both. This is the fastest real-versus-noise check (KLAVIS's reverse-face test).
   Known text passes it in every run we have (Reader v3 +0.21 to +0.30 on three known spots; Argus V3 +0.150 and
   ScribblePU mirrored +0.206 on PHerc0841 w00). About 1 in 5 random windows of a written sheet pass it too (8 of 38,
   Reader v3, on the side the screen ranked them), so a pass filters out most windows; it doesn't prove letters.
   It's also why every spot is scored in both orders instead of one being guessed: on scroll segments, where both ends of
   the window are papyrus, the air-side texture rule in EconLearn's
   [villa PR #2748](https://github.com/ScrollPrize/villa/pull/2748) measured first-to-last texture ratios of 1.00 to 1.36
   (three segments from two scrolls) against its 2× bar, so it couldn't pick the depth order there.
4. **The shuffle:** the depth-shuffled planes should read well below the claim. Ink that survives shuffling isn't layered ink.
5. **The random windows (context, not a verdict):** where your claim's raw p99 sits among random windows of its sheet
   (`raw_probability` in `claim.json`). This was a pass/fail margin (best random window + 0.10) until 11-30, when
   addendum 16 retired it as a gate, because it rejects known text: on a sheet covered in writing, random windows hold
   ink too. The PHerc0841 w00 known-text crop clears its own segment's best random window by only 0.004, and the
   PHerc0846B winner's own letters spot reads above 17 of 19 random windows, not all 19 (the tables under Blanks).
   On PHerc0846A's inward side random blanks read as high as the candidates and the known text, so no PHerc0846A spot
   from this command is shown as letters (Blanks has the numbers).

The context image is drawn in the reading orientation (Orientation, below); `claim.png` is still drawn both ways:
letters read the right way round in only one. The crack ratio flags marks that follow cracks (2 or more). It flags sheet jumps; it doesn't fix them: conservative
graph solves (cycle consistency, loop closure) avoid them upstream at a cost in surface area (sean, Discord #general,
2026-11-25). Passing all of this says ink is likely; only a person
reading letters makes a First Letters claim.

Whether a reader invents letters: we ran pscamillo's ink-or-hallucination
([github.com/pscamillo/ink-or-hallucination @ a5ce775](https://github.com/pscamillo/ink-or-hallucination/tree/a5ce7753dbb4c87032f65a3ed9e9118d061e549c), MIT)
as shipped on 2026-11-29. It needs three or more readers' maps of a spot in both stack orders, and of the known-text spot
and four prize-sheet windows we tried, only one had them: PHerc0306B's rank-2 prize-sheet window (Reader v3, Argus V3
and both Studio files). Its verdict there was "Look closer". No flagged share could be computed, because each map had
fewer windows with strokes than the tool's 20-window minimum.

## Box requirements (CUDA)

NVIDIA driver 580+, `uv`, a C compiler and the libcurl headers: `apt-get install -y gcc libc6-dev libcurl4-openssl-dev`.
The CUDA lane compiles at run time (Triton's kernels, and `scans/chunks/fetch_urls.c`, which includes `curl/curl.h`); a
bare CUDA image has neither (CONTROL then fails with `FileNotFoundError: 'cc'` or a missing `curl/curl.h`).
`HERCULEX_LANE=cuda ./run.sh setup` checks both first. `cudnn.benchmark` stays off: on an RTX 4070 it gave no gain (piece
shapes vary, so its autotune repeats), and the known-text control read the same either way.

Apple Silicon: it runs on HerculeX's own Apple lane (`HERCULEX_LANE=apple`) at this release's pre-v1.5 base. Adam Betka's upstream HerculeX at 23755c2 (v1.5) reads ink with native Metal/Core ML on its `apple` lane and has native Apple silicon ports of lasagna, scrollfiesta, spiral and surface in `ports/` ([upstream HerculeX README @23755c2](https://github.com/adambetka2/HerculeX/blob/23755c2/README.md)); v1.6 (427906b) extends that lane with Metal crests and stitching, MPSGraph m7 and Metal level detection ([upstream HerculeX README @427906b](https://github.com/adambetka2/HerculeX/blob/427906b/README.md)). This release's Apple reader is checked against the CUDA control: on the same PHerc0841 known-text crop it read AUC 0.8652 on an M5 Pro (2026-11-28, this release's code) against 0.8655 on an RTX 4070. There's also the M5 build on the `m5` branch of
[comoke/HerculeX](https://github.com/comoke/HerculeX/tree/m5) (built on the same pre-v1.5 base; its M5 reader: the Neural Engine with a Metal tensor stem).
From the December update, that Metal tensor stem is this release's Apple default (`HERCULEX_STEM=depth` gives the older depth stem), and our December runs used it. Maps from different readers agree to float rounding, not byte for byte: the tensor and depth stems differ by at most 0.0074 on a 0–1 map (PHerc0846B and PHerc0846A pieces). Maps from the Apple (Metal) and NVIDIA (CUDA) builds differ by at most 0.0071 on a 0–1 map (mean under 0.0004 on each of the 6 maps measured); the CT layer they read already differs by ±1 grey level on about 0.2% of pixels, so part of that gap comes from the input.
Measured on an M5 Pro: the control 0.8652, and the screen stage (Reader v3, both orders, cold: CT fetch included,
fresh clone) ran at 7.2 s/cm² over 29 cm² of brak's PHerc0846B sheet on the stock path (an earlier run on PHerc0846A's HerculeX pieces, on the M5 build, ran at 9.8); those are our runs on the pre-v1.5 base, not upstream's native port ([upstream HerculeX README @23755c2](https://github.com/adambetka2/HerculeX/blob/23755c2/README.md)).

## Orientation: both faces, never one picked

A claim image has two independent orientations. The pipeline shows both and picks neither:

- **Stack order (depth):** the reader reads the layers outward or inward. The claim uses the side the screen ranked the
  window on, fixed before any claim read. The other order is a control on every image.
- **Handedness (in-plane):** a surface's grid can be left- or right-handed relative to its outward normal. About a fifth
  of HerculeX's pieces of another scroll and of PHerc0846A are opposite-handed, so an unmirrored image can be the surface seen from
  outside, and its writing is then mirrored. `pipeline.spot` records each spot's handedness (the sign of the median of
  cross(Pu, Pv) · outward), and `pipeline.claim` draws every candidate both ways, labelled "as seen from the scroll
  centre" and "mirrored (as seen from outside)". The order-control numbers sit beside both. `gallery.json` has
  `"picked": null`.

The depth control alone can't catch a mirrored image, because it flips layers, not handedness. Credit: Johnsmr429's
HerculeX PR #3 (the `turn` fault in the viewer's pages, merged into v1.5) prompted this check. The pipeline builds its surfaces through
`spots.surfaces.readable()`, which recomputes the outward normal, so the `turn` fault itself doesn't reach it.

The same per-spot check also counts the whole sheet: `gallery.json`'s `sheet_handedness` counts its spots by handedness
and warns when every one reads -1. That is the grid's own geometry (its columns × rows points inward), not a layout
setting. Johnsmr429's HerculeX issue #4 prompted the count; his correction there traces the mirrored HerculeX layouts
to the layout's `flips()` (HerculeX PR #5, merged into v1.5). `flips()` only sets the flip flags in HerculeX's `layout.json`; this
pipeline never reads that file, it reads each piece's own grid. The claim images stay right-way-round either way, since
both faces are drawn and labelled.

- **Up and down (display only):** handedness fixes the face, not which edge is up; a 180° turn keeps the face. A grid's
  rows can run either way along the scan's z: brak's PHerc0846B sheet has row 0 at the high-z edge, HerculeX's PHerc0846B
  pieces at the low-z edge. `pipeline.claim` keeps a per-scan table of which way is upright, filled only where a winner's
  published letters were seen upright through this code: PHerc0846B (the winner's segment d80dd1db, row 0 at the
  high-z edge) and PHerc0306B (Prodigle's reading orientation, which flips his mesh top to bottom: row 0 at the low-z
  edge; labelled "up/down as Prodigle's reading orientation; face not checked against theirs"). The two scans run
  opposite ways, so there is no rule from the z axis alone. On a listed scan a piece whose rows run the other way is drawn turned 180° (`spots.claim --turn`, which
  turns the pictures and nothing a reader or a score sees), and the label says so. Every other scan is drawn as its grid
  runs and labelled "up/down follows the scan's z axis; not checked against a winner's upright". The table was measured
  on pieces made at 90937f4. v1.5 merged PR #3 (every piece read along its centre-facing normal) and PR #5 (the layout
  never shows a piece mirrored), so v1.5's piece flipping may differ and its pieces would need the same check.

- **The reading orientation (claim_context.png):** the context image is drawn as seen from the scroll centre (the
  spot's handedness), with up from the table above. That one rule reproduces the known letters on every surface we
  could check: the PHerc0846B winner's spot on brak's sheet (whose own grid shows the papyrus from outside, so it is
  mirrored back), on HerculeX's piece there (which faces the centre but runs the other way along z, so it is turned
  180°), and PHerc0306B, where it gives Prodigle's own top-to-bottom flip of his mesh. Where a scan's up/down isn't in
  the table, the image shows the view both ways up, side by side; where a spot's handedness is unknown, both faces.

HerculeX's `keep()` (its own ink reading keeps a window only with 40 GiB free, so a re-read on a full disk could pick up
the earlier read's window; HerculeX 0055777) isn't in this command's path: stage 0 runs only HerculeX's `sheets` and
`pieces` stages, and the screen and claim read through `spots.readers`, which never call it. HerculeX PR #6 also teaches
that ink reading (`ink/reading/piece_reading.py`) to read Studio; this command takes only PR #6's loader
(`ink/model/studio_reader.py`), so `keep()` still isn't in its path.

Stage 0's spacing check (villa PR #2686, LynnHenry): a tifxyz whose `meta.json` scale disagrees with its real vertex
spacing renders squeezed. The screen compares the two on every piece and records them in `screen/plan.json`. A piece
more than 10% off is warned, counted in `cost.json` and marked in the cost line; the run stops when such pieces exceed 5%
of the planned area, or when the median ratio is more than 10% off on either axis. On another scroll's HerculeX pieces the 52
planned pieces read 0.993 to 1.038, and 1 of 1,500 random pieces (a 3.3 mm2 sliver) is off.

## Blanks

**Retired as a gate (addendum 16, 2026-11-30).** The random-blank margin below rejects known text: the 11-25 table shows
the PHerc0841 w00 crop clearing its own segment's best random window by 0.004 and PHerc0306B fd13d776 by 0.097, and
addendum 12 (11-27) found the PHerc0846B winner's letters spot above 17 of 19 random windows. On a written scroll a random
window isn't blank. So from 11-30 the claim rule's other conjunct stands alone, unchanged: the other stack order + 0.10.
The random windows stay on every controls sheet as context (a rank), with no verdict. The retirement was decided after the
rediscovery verdicts below were seen, so the face-check results there are recorded values under the surviving conjunct,
read from the original claim files; nothing was re-run or re-tuned, and no further claim rule is added before a set of
papyrus certified free of ink exists. The tables below are kept as recorded.

Every claim is shown against two blank sets of the same count, labelled on the controls sheet and in `gallery.json`:

- **random blanks:** drawn at random from every scored window of the run's sheet, with no score filter. The draw is
  seeded and the seed is in `spots/spots.json`.
- **low-screen blanks:** each piece and side's best window of its bottom third, scoring below every candidate. These are
  low by construction, so "the claim reads higher than its blanks" is partly built in. Quote the random blanks first.

Beside the dark share (a claim-relative display number, which reads about 0 for any blank), each row reports the reader's
raw probability inside its circle (`raw_probability`: p99 and mean).

The controls' rule, fixed before its test run: a claim reads as text-like when its raw p99 is at least the best random
blank's p99 + 0.10 and at least its other stack order's p99 + 0.10. Whether known text passes depends on where the blanks
come from (the table below): against blanks from another scroll's sheet it passes; against random windows of its own
text-bearing segment the PHerc0841 crop fails the blank margin while clearing the other-order margin. A window where neither the screen nor the reader sees ink fails it, in the same run as
known text that passes (PHerc0846A, 30 cm2: the window 0.41 against random blanks 0.50, 0.57, 0.43 and its other order
0.63; the PHerc0841 known text 0.83 against random blanks 0.45, 0.71, 0.46 and its other order 0.57). Known text cleared
the best random blank by 0.13, against a 0.10 bar. PHerc0846A is a hard background: its sheet carries writing, and one
random blank read 0.71. "No ink" means neither the screen nor the reader sees any, not a sheet a person has confirmed
blank.

Known-text spots under the rule, by blank source (Reader v3, raw p99 inside a 1 cm circle, 2026-11-25):

| known-text spot | claim p99 | other order (margin) | blanks from another scroll's sheet: best (margin), verdict | blanks from the same segment: best (margin), verdict | same-segment blanks passing as claims |
|---|---|---|---|---|---|
| PHerc0841 w00 crop, claim run | 0.83 | 0.57 (+0.26) | PHerc0846A, 3 seeded: 0.71 (+0.13), passes | | |
| PHerc0841 w00 crop, its segment's screen maps | 0.828 | 0.594 (+0.23) | | 9 seeded: 0.824 (+0.004), fails | 0 of 9 |
| PHerc0306B G1 spot | 0.79 | 0.59 (+0.20) | | 3 chosen "blank by V3", not random: 0.49 (+0.30) | |
| PHerc0306B fd13d776 (G1's spot), random blanks | 0.795 | 0.639 (+0.156) | | same band, 3 seeded: 0.698 (+0.097), fails | not measured |
| PHerc0846B prize sheet, rank-1 truth window (Argus V3, the 8-arm search's best arm) | 0.954 | 0.870 (+0.084) | | same slab, 3 seeded: 0.912 (+0.042), fails; dark share 15.5% against 6.2% for the highest blank (descriptive, no registered rule) | not measured |

Same-segment random windows come from the run's scored windows, seeded (20261125), a window width from the known circle
and from each other. Where a segment is small, fewer than 10 fit (9 on PHerc0841 w00's 12.5 cm2). On PHerc0306B the
three came from the whole band that holds fd13d776 (rows-0033-0045, the same sheet), each at least 16 mm from it.

So random blanks drawn from the same sheet fail the 0.10 margin on both known-text yardsticks: PHerc0841 w00 by a
hair (0.828 against 0.824) and PHerc0306B narrowly (0.795 against 0.698, 0.610 and 0.641). The dark share separates on
PHerc0306B: 3.9% inside the known-text circle against 1.3%, 0.4% and 0.7% for its random blanks. On the PHerc0841 w00
yardstick it barely does: 8.4% inside the known-text circle against 7.6% for the best of its 9 random blanks (the others
1.1% to 5.1%), and 0.6% for the other stack order (Reader v3 on the run's screen maps, the same blanks as the p99 row).
The dark share has no registered pass rule.

Addendum 12's check (added 11-27, after the margin failed on known text; judged only on windows nobody had read): 19
fresh random windows of the same sheet (seed 20261127, no score filter, each a window width from the spot and from each
other), read on 10g's Reader v3 maps; the spot passes if its raw p99 inside the 1 cm circle reads above all 19, which a
random window of its sheet does one time in 20. The old rule's verdicts above are unchanged.

| known-text spot (inward, Reader v3, 10g maps) | spot p99 | other order | best of 19 random windows | above k of 19 | addendum 12 | old rule (best blank + 0.10, other order + 0.10) | random windows passing as claims |
|---|---|---|---|---|---|---|---|
| PHerc0306B, our known-text spot fd13d776 (piece 3000041, on the winners' line) | 0.7627 | 0.5493 | 0.6689 | 19 | **pass** | fails by 0.006 (against 0.7689) | 0 of 19 |
| PHerc0846B, the winner's letters spot (the centre the 11-25 orientation check recorded, 3654.9, 3521.4, 4694.2) | 0.7388 | 0.4397 | 0.7866 | 17 | fails | fails: above all 10 of addendum 11's blanks (best 0.7271, seed 20261125) but not by 0.10 | 0 of 19 (1 of addendum 11's 10) |

PHerc0846A, the G4 run (`--reader all`, 98.5 cm2 screened): the four readers agree in shape and order on every spot,
but on the inward side the random blanks read as high as the candidates and the known text (raw p99 0.78 and 0.80,
against 0.78 to 0.81 for the candidates and 0.83 for the PHerc0841 known text), the other stack order reads higher
on one candidate, and no candidate shows legible letters. Its spots are screen output whose controls don't separate on
this sheet, not letters.

Other yardsticks, the same reader and circle:

| | p99 |
|---|---|
| random blanks, PHerc0846A, 30 cm2 run (3, seeded), at the PHerc0841 known text's side | 0.45, 0.71, 0.46 |
| low-screen blank, same run (1) | 0.32 |
| PHerc0306B G1 blanks ("blank by V3", 3) | 0.44, 0.45, 0.49 |
| known text, PHerc0306B (our known-text spot fd13d776, G1, the right order / the wrong one) | 0.79 / 0.59 |
| known text, PHerc0841 w00 crop (this pipeline's render) | 0.83 |
| PHerc0841 w00 on the organisers' published map: known-text circle / 10 random circles on the same text-bearing segment | 0.82 / 0.56 to 0.81 |

The circle means barely move (0.27 to 0.33 everywhere), so p99 is the number to watch. A random circle on a sheet with
text can read as high as known text, so a high p99 means ink is likely present somewhere in the circle; it doesn't prove
letters.

## Rediscovery: given no location inside the slab, does the command rank the prize sheet near the top?

Each scroll was searched twice with the same 8 arms. The first run screened a label-blind part of the slab ([what was
screened](#selection-as-run), below). The second (addendum 10g of our protocol) ran the selection as registered: every
piece on the prize sheet plus a seeded sample of the slab. On PHerc0306B and PHerc0846B both are a HIT. PHerc0846A's
first run is a MISS on all 8 arms; its second, on the whole slab, is ENRICHED: not a HIT, but the search ranks the
prize sheet above the rest of the slab.

**PHerc0306B: HIT across 8 arms.** Run on part of the slab of PHerc0306B that holds the prize sheet: 927 of its 4,512
pieces (1,163.6 of 2,360.5 cm²), holding 14 of its 45 truth pieces ([what was screened](#selection-as-run), below);
1,510 windows in the best arm (addendum 10's pre-written sentence says "letters", but the truth set is defined by the
winners' sheet mesh, so this README says "sheet", with the criterion unchanged), the 8-arm search ranked a window on the prize sheet 2nd, and a second one 4th, in Argus
V3's top 10. A random window makes the top 10 one time in 151. Against the same 8-arm search over 10,000 shuffles,
p = 0.0044. It is not enriched beyond the top 10: the best AUC, 0.6545 (Reader v3), has p 0.152 after the search.

And run again on the selection as registered (every piece on the prize sheet plus a seeded sample, 599.8 cm²: 441
pieces, all 45 truth pieces), the search ranked the prize sheet in the top 10 at the registered bar (4 of 10, ranks 2, 3,
6 and 8 on Argus V3; search p 0.0009). It is a second search after a seen verdict; 2 of its top-10 prize-sheet windows
were already in the first run's top 10. The four are separate spots. It is not enriched beyond the top 10
either: the best AUC, 0.5281, has p 0.716 after the search.

Correction (December): under the strict rule only ranks 2 and 3 are on the prize sheet; ranks 6 and 8 are outward-face windows, 18.7 and 7.5 voxels off the mesh along its normal. Re-scored strictly, the search is still a HIT: 3 of 10 on Argus V3 mirrored (ranks 2, 5 and 10), search p 0.0001.

The HIT is a ranking result, not a reading. The face check on these windows is in the table after PHerc0846B below.

**PHerc0846B: HIT across 8 arms.** Run on part of the slab of PHerc0846B that holds the prize sheet: 580 of its 6,216
pieces (683.6 of 2,983.5 cm²), holding 13 of its 142 truth pieces ([what was screened](#selection-as-run), below); 901
windows in the best arm, the 8-arm search ranked a window on the prize sheet 1st, and a second one 10th, in Argus V3's
top 10. A random window makes the top 10 one time in 90. Against the same 8-arm search over 10,000 shuffles, p = 0.0151.
It is not enriched beyond the top 10: the best AUC, 0.6763 (Argus V3), has p 0.112 after the search.

And run again on the selection as registered (every piece on the prize sheet plus a seeded sample, 599.4 cm²: 511
pieces, all 142 truth pieces), the search ranked the prize sheet in the top 10 at the registered bar (4 of 10, ranks 4,
8, 9 and 10 on ScribblePU mirrored; search p 0.0120). It is a second search after a seen verdict; 1 of its top-10
prize-sheet windows was already in the first run's top 10. They are four separate spots, two of which touch along a
tile seam. It is not enriched beyond the top 10: the best AUC, 0.5338, has p 0.511 after the search.

Correction (December): under the strict rule only ranks 4 and 10 are on the prize sheet; ranks 8 and 9 lie 27.2 and 18.7 voxels off the mesh along its normal. Re-scored strictly, the search is still a HIT: 2 of 10 on Reader v3 (ranks 2 and 9), search p 0.011. The best strict AUC, 0.8718 (ScribblePU, 11 truth windows), has p 0.0078 after the search.

This HIT is a ranking result, not a reading, too.

**The face check on the prize-sheet windows** (other stack order + 0.10, the claim rule's surviving conjunct after
addendum 16; values read from the claim files of 11-26 and 11-27, raw p99 inside the 1 cm circle):

| run (reader) | window | claim p99 | other order | margin | face check |
|---|---|---|---|---|---|
| 0306B first (Argus V3) | rank 2 | 0.946 | 0.843 | +0.103 | pass, by 0.003 |
| 0306B first (Argus V3) | rank 4 | 0.947 | 0.377 | +0.570 | pass |
| 0846B first (Argus V3) | rank 1 | 0.954 | 0.870 | +0.084 | **fail** |
| 0846B first (Argus V3) | rank 10 | 0.926 | 0.746 | +0.180 | pass |
| 0306B second (Argus V3) | rank 2 (first-run rank 2) | 0.946 | 0.843 | +0.103 | pass, by 0.003 |
| 0306B second (Argus V3) | rank 3 (first-run rank 4) | 0.947 | 0.377 | +0.570 | pass |
| 0306B second (Argus V3) | rank 6 (off the sheet, strict rule) | 0.935 | 0.416 | +0.520 | pass |
| 0306B second (Argus V3) | rank 8 (off the sheet, strict rule) | 0.937 | 0.478 | +0.460 | pass |
| 0846B second (ScribblePU mirrored) | rank 4 (first-run rank 1) | 0.834 | 0.672 | +0.162 | pass |
| 0846B second (ScribblePU mirrored) | rank 8 (off the sheet, strict rule) | 0.778 | 0.577 | +0.201 | pass |
| 0846B second (ScribblePU mirrored) | rank 9 (off the sheet, strict rule) | 0.789 | 0.465 | +0.323 | pass |
| 0846B second (ScribblePU mirrored) | rank 10 | 0.797 | 0.559 | +0.237 | pass |
| PHerc0841 w00 known text, the three Argus V3 runs | | 0.954 | 0.805 | +0.150 | pass |
| PHerc0841 w00 known text, 0846B second run (ScribblePU mirrored) | | 0.848 | 0.642 | +0.206 | pass |

12 readings of 9 distinct prize-sheet windows: 11 pass and 1 fails. Correction (December): under the strict rule four of those windows are off the prize sheet (marked), so it is 8 readings of 5 distinct prize-sheet windows: 7 pass and 1 fails. The failure is PHerc0846B's best-ranked window on
Argus V3 (+0.084); the same window passes under ScribblePU mirrored in the second run (+0.162). Top-10 windows off the
prize sheet pass at similar rates (0306B first run 3 of 8, 0846B first run 6 of 8; second runs 1 of 6 and 4 of 6, or 3 of 8 and 6 of 8 counting the four strict-rule off-sheet windows), so the
check doesn't favour the prize sheet: it's a filter for face-specific signal, not evidence that a window is on a prize
sheet, and Sift surfaces that signal in unread places too. On 0846B's random windows the screen's chosen side often has
the lower circle p99 (12 of 19 read higher on the other side), so the screen score and the claim statistic can disagree
about which face is inked. On PHerc0306B two of these windows are in-sample for the +0.10 margin, which was set on the
fd13d776 known-text spot: the rank-2 window's centre is 5.4 mm from it (their 1 cm circles overlap) and the second run's
rank 8 is 0.6 mm from it. Rank 4 (17.7 mm) is clear of it. A pass says ink is likely; only a person reading
letters makes a claim.

**PHerc0846A: MISS across 8 arms.** The first run screened 87 of the slab's 1,806 pieces (135.5 of 709.1 cm²), holding
9 of its 76 truth pieces ([what was screened](#selection-as-run), below). No arm reached the bar: search p 0.40 for the
top 10 and 0.45 for the AUC (the table and the notes below).

And run again on the whole slab as registered (all 1,806 pieces, 709.1 cm², all 76 truth pieces), the top 10 held 1
window on the prize sheet (rank 6 on Reader v3), short of what a HIT needs here (search p 0.270, against the registered
0.05), but the search ranked the prize sheet above the rest overall (search p for AUC 0.0001). Every arm ranks it above
the rest of the slab: AUC 0.67 to 0.82, each with permutation p 0.0001; the best is Argus V3 mirrored's 0.8155. It is a
second search after a seen verdict; its one top-10 prize-sheet window was not in the first run's top 10. ENRICHED is a
ranking result, not a reading: no PHerc0846A spot image from this command is presented as letters.

Each run was written down before it started. The first searches had one run per scroll, with no second seed or re-cut; the second search (10g) was written down after those verdicts were seen, as stated above; one ruling, on a step that
failed after scoring, was made after the result was seen ([10d-3, disclosed below](#ruling-10d-3)). The slab was chosen from the
published location; inside it the command is given no location. Truth comes from the winners' published mesh: a truth
piece has at least 25% of its nodes within 0.3 mm of it, and the window rule is "a truth window is a ranked window on a
truth piece whose centre node is within 0.3 mm" (addendum 10 of our protocol). N is every ranked window, K the truth
windows among them, k10 the truth windows in the top 10, r1 the best truth window's rank, and p the chance of k10 or
more in a random top 10. A single run is a HIT if k10 ≥ 1 and p ≤ 0.05. A search over several readers takes its best
arm, and that arm's p is compared with the best arm of the same search on shuffled truth (addendum 10d), so every try is
paid for: HIT needs k10 ≥ 1 and p ≤ 0.05 after the search.

<a id="selection-as-run"></a>**What was screened, disclosed (found by review on 2026-11-27, after all three verdicts).** Each search
screened part of its slab, not all of it. The planner (`pipeline.screen`) kept one piece per piece name, but HerculeX
numbers its pieces from 0 in every height unit, so on an unwrap with several units it kept the largest piece of each name
and dropped the rest, without saying so. The part screened was fixed by piece names and areas before any screen ran,
with no labels and no reader output, and the shuffle test is run on the windows that were screened, so the numbers below
hold for those windows. They are not a search of the whole slab. Counted correctly, the PHerc0306B and PHerc0846B slabs
are over addendum 10's 1,200 cm², so its rule would have screened every truth piece plus a seeded sample; no search was
re-run. This release fixes the planner (pieces are keyed by unit and piece).

| scroll | slab pieces | screened | slab cm² | screened cm² | truth pieces screened | truth cm² screened |
|---|---|---|---|---|---|---|
| PHerc0306B (HIT) | 4,512 | 927 | 2,360.5 | 1,163.6 | 14 of 45 | 20.8 of 36.9 |
| PHerc0846B (HIT) | 6,216 | 580 | 2,983.5 | 683.6 | 13 of 142 | 17.7 of 82.9 |
| PHerc0846A (MISS) | 1,806 | 87 | 709.1 | 135.5 | 9 of 76 | 14.1 of 36.8 |

PHerc0846B's slab is three units, and its slab area counts the two rows each pair of units shares twice.

| scroll (winners' mesh) | reader | verdict | N | K | k10 | r1 | p | AUC (permutation p) |
|---|---|---|---|---|---|---|---|---|
| PHerc0306B (SirProdigle, pherc0306b-first-letters @ 7e40c10) | the 8-arm search, best arm Argus V3 | **HIT** | 3,687 (all arms) | 29 (all arms) | 2 (Argus V3) | 2 (Argus V3) | best of 8 arms 0.0021 (Argus V3), 0.0044 after the search | 0.6545 (Reader v3; 0.152 after the search) |
| PHerc0306B | Reader v3, run alone first | MISS | 1,568 | 9 | 1 | 3 | 0.056 | 0.6545 (0.054) |
| PHerc0306B, second search (10g, the selection as registered, 599.8 cm²) | the 8-arm search, best arm Argus V3 | **HIT** | 1,794 (all arms) | 59 (all arms) | 4 (Argus V3) | 2 (Argus V3) | best of 8 arms 0.00027 (Argus V3), 0.0009 after the search | 0.5281 (z-mean mirrored; 0.716 after the search) |
| PHerc0306B, second search, re-scored under the strict rule (December) | the 8-arm search, best arm Argus V3 mirrored | **HIT** | 1,794 (all arms) | 7 (all arms) | 3 (Argus V3 mirrored) | 2 (Argus V3 mirrored) | best of 8 arms 0.000019 (Argus V3 mirrored), 0.0001 after the search | 0.9934 (Reader v3 mirrored, K 2; 0.0052 after the search) |
| PHerc0846B (brkzak, Pherc0846B_submission @ daabe53) | the 8-arm search, best arm Argus V3 | **HIT** | 1,795 (all arms) | 21 (all arms) | 2 (Argus V3) | 1 (Argus V3) | best of 8 arms 0.0058 (Argus V3), 0.0151 after the search | 0.6763 (Argus V3; 0.112 after the search) |
| PHerc0846B | Reader v3, run alone first | MISS | 911 | 12 | 1 | 3 | 0.125 | 0.581 (0.172) |
| PHerc0846B, second search (10g, the selection as registered, 599.4 cm²) | the 8-arm search, best arm ScribblePU mirrored | **HIT** | 1,577 (all arms) | 103 (all arms) | 4 (ScribblePU mirrored) | 4 (ScribblePU mirrored) | best of 8 arms 0.0031 (ScribblePU mirrored), 0.0120 after the search | 0.5338 (z-mean mirrored; 0.511 after the search) |
| PHerc0846B, second search, re-scored under the strict rule (December) | the 8-arm search, best arm Reader v3 | **HIT** | 1,577 (all arms) | 13 (all arms) | 2 (Reader v3) | 2 (Reader v3) | best of 8 arms 0.0049 (Reader v3), 0.011 after the search | 0.8718 (ScribblePU, K 11; 0.0078 after the search) |
| PHerc0846A (jeff-j-chen, HercUeNet @ 720bd904) | the 8-arm search, best arm Argus V3 | MISS (9 of the 76 truth pieces screened) | 331 (all arms) | 19 (all arms) | 1 (Argus V3) | 9 (Argus V3) | 0.52 (Argus V3 alone); best of 8 arms 0.22 (Argus V3 mirrored, k10 2, r1 2), 0.40 after the search | 0.6075 (Argus V3; 0.45 after the search) |
| PHerc0846A, second search (10g, the slab whole, 709.1 cm²) | the 8-arm search; top 10: Reader v3, AUC: Argus V3 mirrored | **ENRICHED** | 3,413 (all arms) | 73 (all arms) | 1 (Reader v3) | 6 (Reader v3) | best of 8 arms 0.186 (Reader v3), 0.270 after the search | 0.8155 (Argus V3 mirrored; 0.0001 after the search) |

PHerc0306B's search, every arm with its own numbers. The p column is each arm's own, before the search pays for its 8
tries; an arm under 0.05 on its own is not the result, the search's 0.0044 is.

| arm | N | K | k10 | r1 | p, this arm alone | AUC (permutation p) |
|---|---|---|---|---|---|---|
| Reader v3 | 1,568 | 9 | 1 | 3 | 0.056 | 0.6545 (0.054) |
| Reader v3, mirrored | 1,566 | 8 | 1 | 1 | 0.050 | 0.6476 (0.075) |
| **Argus V3 (best arm)** | 1,510 | 11 | 2 | 2 | 0.0021 | 0.5875 (0.156) |
| Argus V3, mirrored | 1,492 | 12 | 2 | 2 | 0.0026 | 0.5938 (0.131) |
| ScribblePU | 1,657 | 12 | 1 | 10 | 0.070 | 0.5943 (0.125) |
| ScribblePU, mirrored | 1,649 | 10 | 1 | 9 | 0.059 | 0.6342 (0.069) |
| z-mean of the readers | 1,584 | 10 | 1 | 4 | 0.062 | 0.5992 (0.142) |
| z-mean, mirrored | 1,563 | 10 | 1 | 2 | 0.062 | 0.6447 (0.059) |

PHerc0846B's search, every arm with its own numbers; as above, the result is the search's 0.0151.

| arm | N | K | k10 | r1 | p, this arm alone | AUC (permutation p) |
|---|---|---|---|---|---|---|
| Reader v3 | 911 | 12 | 1 | 3 | 0.125 | 0.5812 (0.172) |
| Reader v3, mirrored | 926 | 11 | 1 | 4 | 0.113 | 0.6361 (0.057) |
| **Argus V3 (best arm)** | 901 | 11 | 2 | 1 | 0.0058 | 0.6763 (0.021) |
| Argus V3, mirrored | 889 | 13 | 1 | 2 | 0.138 | 0.6390 (0.043) |
| ScribblePU | 957 | 12 | 1 | 4 | 0.119 | 0.5872 (0.149) |
| ScribblePU, mirrored | 954 | 12 | 1 | 2 | 0.119 | 0.5927 (0.137) |
| z-mean of the readers | 920 | 12 | 1 | 3 | 0.124 | 0.5631 (0.222) |
| z-mean, mirrored | 920 | 11 | 1 | 3 | 0.114 | 0.6333 (0.068) |

- **PHerc0306B, the 8-arm search: HIT.** Reader v3, Argus V3, ScribblePU and their z-mean, each in both in-plane
  orientations, scored as one test against the same search over 10,000 shuffles (seed 20261125). The search's Reader v3
  arm reproduces the run of Reader v3 alone to the last digit. Shots on this scroll: 9, the run of Reader v3 alone and
  the 8 arms; the arms share training labels and are not independent, which is why they are scored as one test.
- **Found first by someone else.** neg-0's Ink Prospector found this sheet first: seeded with a scan box, its blind scan
  ranked a patch on the prize sheet first. Ours ranks windows on a label-blind part of the slab that holds the prize sheet (927
  of its 4,512 pieces), with a max-over-search null written down before the run.
- **PHerc0306B's search was restarted once, written down first.** It first stopped on the network after 82 of 927 pieces
  of the screen, with nothing ranked or scored. One identical restart was written down before it started (correction
  10d-1, committed 2026-11-25 23:16 ET), with a second failure losing the scroll.
- <a id="ruling-10d-3"></a>**How this verdict was ruled, disclosed.** The search scored all 8 arms and wrote its result file, then the claim step
  after it stopped on a full disk, so the run's end line said "fail". The ruling that the verdict stands (correction
  10d-3 of our protocol) was made after the HIT line was seen. It reads our earlier rule, that a second failure loses the
  scroll, as covering runs that end with nothing scored, and this one had scored. Readers can judge that: the result file, `search.json`, has sha256
  `0974a579c8f64fa2be2eb12bf1c4a48900a9c866afbe5f2b5daedd5606b309d6`, written 2026-11-26 05:56:25 ET, after the
  screen and rank finished at 05:01:50 ET, at fork 2c84ec9. The claim step re-ran once from that file (07:40 to 07:51
  ET), with no new screen or score, and the file's sha256 was the same afterwards.
- **PHerc0306B, Reader v3 alone: MISS.** The rank-1 window lies on a truth piece and overlaps the sheet (54% of its nodes
  within 0.3 mm), but its centre node is 1.0 mm off, so by the registered rule it is not a truth window.
- **PHerc0846B, the 8-arm search: HIT.** The same 8 arms, null and seed. The search's Reader v3 arm reproduces the run
  of Reader v3 alone to the last digit. Shots on this scroll: 9, the run of Reader v3 alone and the 8 arms, which share
  training labels and are scored as one test. The search first ran on our PC and stopped on its own disk guard after
  68 of 580 pieces of the screen, with nothing ranked or scored. One identical restart, on the Mac, was written down
  before it started (correction 10d-2, committed 2026-11-26 00:21 ET; the restart began 07:52 ET), with a second failure
  losing the scroll. Its result file, `search.json`, has sha256
  `c2c817214701c4403048de5457e4335572d0f88a510ac0a23a33e4d09cd5b3d9`, at fork 2c84ec9.
- **PHerc0846B, Reader v3 alone: MISS.** Our unwrap cuts small pieces, so the winner's sheet spans 142 of them against
  Johnsmr429's 29; the piece-count check was waived before the screen for that reason, and the 0.3 mm kept.
- **PHerc0846A, the 8-arm search: MISS.** The same 8 arms and null. The run screened 87 of the slab's 1,806 pieces
  (135.5 of 709.1 cm²), and 9 of the 76 truth pieces among them, so the MISS is on those 9 ([what was screened](#selection-as-run)).
  The 76 truth pieces were above the registered 10 to
  60; before the screen they were accepted because they cover 85.5% of the winners' mesh within 0.3 mm. They cover 3.1
  times the prize sheet's area (36.8 against 11.8 cm2), which dilutes the test rather than favouring a HIT. This scroll
  isn't unseen by us: earlier checks of this pipeline ran on it.
- **The second search (addendum 10g).** Fork 76786eb: the first runs' commit plus the planner key, two lines of
  `pipeline/claim.py` and README text. The same 8 arms, truth files, seed 20261125 and 10,000 shared shuffles; the
  selection hashes were pushed before any screen, and a gate re-screened the first runs' truth pieces and matched their
  maps within 0.01 (`GATE10G pass` on both scrolls) before the long screen. Its result files, `search.json`, have sha256
  `0ced30087180b485b5bd28eeb471384477dfe64204a1cc8af373e5340a812f49` (PHerc0306B) and
  `82c4e4d912832231283208bd688e97b96051963c58b65f78917f8f4198d2c0a8` (PHerc0846B) and
  `2f91a6bd116b03773d83caecec3cb2b76a368abd59c960fc8279bb49115baed0` (PHerc0846A, the slab whole, so its selection is
  every piece; its gate rests on the other two scrolls' gates). Windows whose centre node is a hole
  can't count as truth: 117 of Argus V3's 732 ranked windows on PHerc0306B (1 in its top 10), and 172 of ScribblePU
  mirrored's 832 on PHerc0846B (2 in its top 10), and 960 of Reader v3's 2,115 on PHerc0846A (3 in its top 10). PHerc0846B's registered duplicate rule (two truth windows from
  different units within 3 mm count once) doesn't apply: its four are in one unit, at least 5.5 mm apart.
- **Checking the second search's ranking files.** After `search10g.sha256` was written, the claim step wrote into the
  best arm's `ranked.json`: it saved `top` as `ranked_top_before_claims` and set `top` to its claim list. On PHerc0306B
  and PHerc0846B the claim list is the top 10 itself; on PHerc0846A it adds the best prize-sheet window as an 11th. Put
  `top` back from the saved key and drop the key, and the original hash comes back:
  `python -c "import hashlib,json,sys; r=json.load(open(sys.argv[1])); r['top']=r.pop('ranked_top_before_claims',r['top']); print(hashlib.sha256(json.dumps(r,indent=1).encode()).hexdigest())" search/ARM/ranked.json`
  prints the value in `search10g.sha256` for every arm on all three scrolls.
- **Release notes: an unregistered sensitivity.** Folding windows that share surface into one (the best rank kept),
  across each arm's whole ranking, at thresholds from any touch to 25% shared, and re-running the second searches (10g)
  with the registered seed: PHerc0306B's search p is 0.0001 to 0.0011, and PHerc0846B's best of 8 holds at 0.0032 to 0.0118 by
  threshold; PHerc0846A's search p for the top 10 stays above 0.05, 0.057 to 0.26. It wasn't registered; the verdicts above stand as registered. One limit it doesn't address: the shuffle null
  treats windows on the same sheet as exchangeable.
- Shots in all: PHerc0306B 1 + 8 + 8, PHerc0846B 1 + 8 + 8, PHerc0846A 8 + 8.

## Readers

`./run.sh spots.readers` lists them: each one's source, pinned revision, sha256 and licence. The default readers are all
MIT: Reader v3 by default, and `--reader all` runs only the MIT readers. Studio (Priyank Aranke's model,
github.com/priyankaranke/vesuvius-studio-multiscroll-cpt; code MIT, weights CC BY-NC 4.0; read through jeff-j-chen's
loader from HerculeX PR #6, merged into HerculeX main) runs only when named
(`--reader studio`, or its two arms with `pipeline.screen RUN --extra-arms studio`). The file it loads is named by path
and sha256: the soft-loss EMA, `studio-softloss-20261023-ema.safetensors` (sha256 96b32628…), the same file HerculeX
lists as `studio`; it is not the plain base release. Upstream [PR #8](https://github.com/adambetka2/HerculeX/pull/8) measured float16's worst-case error against fp32 at about a tenth of bfloat16's (0.012 against 0.117), at the same speed. This release reads in bfloat16. Upstream v1.5 (23755c2) defaults to float16 (#8); this release, on 90937f4, reads bfloat16. On our four windows we measured it against fp32: the largest pixel difference was 0.05, 0.2–0.4% of pixels crossed 0.5, and the scored spot's p99 moved by at most 0.0003. `--reader jeff-sub8` is jeff-j-chen's PHerc0846 Studio fine-tune
(his Submission 8, step 500; huggingface.co/pscamillo/jeff-0846a-submission-8 @ 7fe23e6, `studio_000500.safetensors`,
sha256 de0740c2…), run as he asked, in the forward depth order his training script uses. Its licence is CC BY-NC 4.0
through Studio's weights. It trained on PHerc0846 and PHerc0306B, so `pipeline.rediscover` refuses it as an arm. CC BY-NC inputs (brak's sheets,
Adrien's windings, Studio's weights) are credited and used as published. `--reader all` claims with every reader, then with `z-mean`: each reader's map
z-scored against its own reads of the run's blank spots, then averaged. That is the z-score ensemble of three readers
from the PHerc0846A winners' write-up; the blank calibration and every control are ours. Averaging isn't a free win: on
held-out PHerc0841 an averaged ensemble read below Reader v3 alone.

Reader V4 (Domenico Russo, domenicor046, [github.com/DomRusso2/reader-v4](https://github.com/DomRusso2/reader-v4), MIT, released 11-28; checkpoint sha256 d3bf96b9…) is the same network as Reader v3, so it drops in as a checkpoint swap with no code change: `./run.sh ink.model.models add reader-v4 "Reader V4" reader-v4.pth`, then `--reader reader-v4`. Run that way through `pipeline.control` on 11-28, it passed the known-text control at AUC 0.857 (other order 0.520), against Reader v3's 0.866 (0.614) on the same machine and crop. It trained on Reader v3's corpus (PHerc0139, 0814, 0500P2, 0009B, 0343P and 0172), not on PHerc0841. It isn't part of any registered search above.

What the default readers trained on, per their cards and code (pinned): Reader v3 and Argus V3 on PHerc0139, 0814,
0500P2, 0009B, 0343P, 0172, 1667 and Paris 4 (Argus V3 never on PHerc0841 or 1447); ScribblePU on hand marks on PHerc0139,
0814, 1667 and Paris 4. None lists PHerc0306B or PHerc0846B; ScribblePU's card shows a PHerc0306B row as its test example.

## Related work

On a CPU, jamiejmann's vesuvius-cpu-reader runs Reader v3 with no GPU or compiler (github.com/jamiejmann/vesuvius-cpu-reader,
MIT); his [model comparison page](https://jamiejmann.github.io/scroll-gallery/compare-models.html) shows four public readers side by side on the same patches.
On small GPUs, villa's open [#2785](https://github.com/ScrollPrize/villa/pull/2785) (jtmcc24-ux) streams activations
through system RAM so villa's full-size 3D ink models run on low-memory cards (the PR shows a 3 GB GTX 1060). On Apple Silicon, villa's own 3D U-Nets now run 3D convolutions through 2D kernels on MPS (ScrollPrize/villa#2634,
merged 2026-11-25); our Apple reader doesn't use that path. AndreasHad04's open villa PRs bring other parts of the field to Macs: spiral fitting and flattening on MPS
(ScrollPrize/villa#2697) and `optimized_inference`'s local quick start on macOS (ScrollPrize/villa#2704). Agents already
drive VC3D through its agent bridge: ChaseHendrick's measurement overlays are each one bridge call (ScrollPrize/villa#2690,
open), and his Scrolls workbench (github.com/ChaseHendrick/Scrolls, Apache-2.0) plans, checks and records villa runs.
Earlier work: Ink Prospector (neg-0, public since 2026-11-18, MIT; github.com/neg-0/vesuvius-research, `ink-prospector/`)
finds and ranks likely ink, either before any unwrap (it grows small patches on the public surface prediction and ranks
them with Reader v3; on PHerc0306B a blind scan ranked a patch on the prize sheet first) or on any tifxyz, HerculeX's
included (`score_tifxyz.py`, since e1820b5: Reader v3 on both faces, then its rank). This command adds the checks the
prize form asks for (blanks, shuffled depth, both stack orders, and for a search over several readers a null that pays
for every try), `--reader all` with its averaged row, the cost line, and the First Letters-format image.
Stroke Score (skuzbucket1, [github.com/skuzbucket1/scroll-prize @ 8ae8be3](https://github.com/skuzbucket1/scroll-prize/tree/8ae8be3ef0554e6ef94b956c995fcb93d5439790/tools/stroke-score), `tools/stroke-score`, MIT)
ranks segments by how much stroke-shaped ink an ink-model ensemble shows on the reading side of a sheet against the
blind side of the same sheet, with `score` and `rank` commands and review crops for a quick human look, and a known-text
control kit that scores known text the way a search band of your height would see it.
ink-sdk (LimeGS and pscamillo, [github.com/LimeGS/ink-sdk @ ae56588](https://github.com/LimeGS/ink-sdk/tree/ae56588), MIT)
runs the public ink readers from 24 sha-pinned profiles (Reader V4, Argus V2 and V3, TRACE v3B, the PHerc0306B A-hn
seeds and jeff's PHerc0846A Submission 8 models among them; its Reader v3, Argus V3 and Reader V4 pins are the same
checkpoints as ours), from a rendered surface volume or from a tifxyz mesh plus a local CT, in both depth orders, on
CUDA, MPS or CPU, and combines maps by mean or product. This command adds the ranking of every window across a scroll's
surfaces, draws just the top spots, and runs the checks the prize form asks for on each, with the First Letters-format image. jeff's
PHerc0846A Submission 8 models are pinned there (huggingface.co/pscamillo/jeff-0846a-submission-8 @ 7fe23e6): a Reader v3
fine-tune, 1,000 steps on ten native 9.36 µm scrolls with PHerc0846A weighted 4x (MIT), and Studio and v8-in fine-tunes
(CC BY-NC 4.0). Of these, only the Studio fine-tune runs here (`--reader jeff-sub8`, above).
Surface side: mihajlon1999's SurfNet and recto local solver (github.com/nestorvfx/RectoLocalScrollSolvers @ 54435f4, MIT)
correct or grow a sheet from its approved cells and write tifxyz, so their output is one more input for `--surfaces PATH`
(not run here).
VSkinox's Surface Enhancer (github.com/vincentl065/surface-enhancer @ 942ca63, MIT) retouches a traced segment by hand
and exports a new tifxyz (`x.tif`, `y.tif`, `z.tif`, `meta.json`), so a corrected sheet is another `--surfaces PATH` input
(not run here). LimeGS's ink-viewer (github.com/LimeGS/ink-viewer @ 23a989a, MIT) browses, compares and labels 2D ink maps
in the browser; our maps are float16 `.npy` on each piece's grid, which it doesn't read as they are.

Credits: HerculeX (Adam Betka, MIT); Reader v3 and ScribblePU (domenicor046); Argus V3 ([Louis De Puyfontaine (ruiconte)](https://huggingface.co/ruiconte/argus-v3)); Studio (Priyank Aranke; code MIT, weights CC BY-NC 4.0, named only) and its loader (jeff-j-chen, HerculeX PR #6); brak's winding sheets
(Hugging Face broekzak/herculex_sheets, CC BY-NC 4.0: every image made from them says so in its footer and in
`gallery.json`); the crack test (Yupeng Tang, MIT); the chunk store's revision binding (villa PR #2733's revision fix); the claim display (SirProdigle's PHerc0306B
claim, MIT); the reverse-face test as the fastest real-versus-noise check (KLAVIS); screening before unwrapping, earlier than ours, and a blind
rank that found PHerc0306B's prize sheet (neg-0's Ink Prospector, MIT); Vesuvius Challenge open data.
