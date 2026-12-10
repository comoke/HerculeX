"""Rediscovery: does the one command, given no location, rank windows on a winner's published letters near the top?

    ./run.sh pipeline.rediscover locate RUN --mesh TIFXYZ [--mm 0.3] [--share 0.25]
    ./run.sh pipeline.rediscover select RUN --truth RUN/truth.json [--whole-cm2 1200] [--sample-cm2 600] [--seed 20261125]
    ./run.sh pipeline.rediscover score RUN --truth TRUTH.json [--seed 20261125] [--shuffles 10000]
    ./run.sh pipeline.rediscover search RUN --truth TRUTH.json   (addendum 10d: RUN screened with --arms)

The rule is PROTOCOL addendum 10 (vesuvius hunt), fixed before any run:

- locate: every piece of RUN/surfaces against the winners' published mesh (a tifxyz in scan voxels). A truth piece has at
  least --share of its mesh nodes within --mm of the mesh's nearest node. Writes RUN/truth.json: each piece's share, the
  truth pieces, their units (rows-AAAA-BBBB) and areas.
- select: the one HerculeX height slab holding the truth pieces (every unit that holds one). When the slab's planned area
  (screen.plan, blocks deduplicated) is at most --whole-cm2, all of it is screened; else every truth piece plus a seeded
  draw of the slab's other pieces of 1 cm2 or more, up to --sample-cm2 in all. Writes RUN/pieces.txt and
  RUN/selection.json (S, T, U, the slab, the seed).
- score: ranked.json's ranked_all (every window after the crack test and the three-per-piece-and-side rule, by score).
  A truth window is a window on a truth piece whose centre node lies within --mm of the mesh. N windows, K truth windows,
  k10 in the top 10, r1 the best truth window's rank; p = P(k10 or more | random ranking), hypergeometric on N, K, 10, checked
  with seeded shuffles; AUC of truth windows against the rest by score, with a seeded permutation p. Truth windows the crack
  test removed are counted apart. Verdict: HIT (k10 >= 1 and p <= 0.05), ENRICHED (not HIT, AUC p <= 0.05), MISS.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pipeline.rank import READ_FACE
from sampling import column_sampling as sampler

SEED = 20261125


def mesh_tree(mesh_folder):
    """A k-d tree of the published mesh's valid nodes, in scan voxels."""
    from scipy.spatial import cKDTree

    xyz, _ = sampler.load_surface(Path(mesh_folder))
    good = xyz[0] > 0
    return cKDTree(np.stack([xyz[k][good] for k in range(3)], -1).astype(np.float64)), int(good.sum())


def pieces_of(surfaces):
    """Every piece folder of a run's stage 0, as (block, piece folder)."""
    return [
        (b.name, p)
        for b in sorted(surfaces.iterdir())
        if b.is_dir()
        for p in sorted(b.glob("piece-*"))
        if (p / "x.tif").exists()
    ]


def locate(run_folder, mesh_folder, mm=0.3, share=0.25):
    """RUN/truth.json: each piece's share of nodes within MM of the mesh, and the truth pieces."""
    run_folder = Path(run_folder)
    um = json.loads((run_folder / "surfaces" / "scroll.json").read_text())["um"]
    tree, nodes = mesh_tree(mesh_folder)
    reach = mm * 1000 / um
    rows, truth = {}, []
    for block, piece in pieces_of(run_folder / "surfaces"):
        xyz, meta = sampler.load_surface(piece)
        good = xyz[0] > 0
        if not good.any():
            continue
        d, _ = tree.query(
            np.stack([xyz[k][good] for k in range(3)], -1).astype(np.float64), distance_upper_bound=reach * 4
        )
        near = float((d <= reach).mean())
        key = f"{block}/{piece.name}"
        rows[key] = {"share": round(near, 4), "cm2": round(float(meta.get("area_mm2", 0)) / 100, 3)}
        if near >= share:
            truth.append(key)
    out = {
        "rule": f"a truth piece has >= {share:.0%} of its nodes within {mm} mm of the published mesh's nearest node",
        "mesh": str(Path(mesh_folder).resolve()),
        "mesh_nodes": nodes,
        "mm": mm,
        "share": share,
        "um": um,
        "truth_pieces": truth,
        "truth_units": sorted({k.split("/")[0] for k in truth}),
        "truth_cm2": round(sum(rows[k]["cm2"] for k in truth), 2),
        "pieces": rows,
    }
    (run_folder / "truth.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"locate: {len(truth)} truth pieces ({out['truth_cm2']} cm2) in {out['truth_units']}", flush=True)
    return out


def select(run_folder, truth_path, whole_cm2=1200.0, sample_cm2=600.0, seed=SEED):
    """RUN/pieces.txt and RUN/selection.json: the slab whole, or its truth pieces plus a seeded sample, by the slab's area."""
    from pipeline import screen

    run_folder = Path(run_folder)
    truth = json.loads(Path(truth_path).read_text())
    units = set(truth["truth_units"])
    if not units:
        raise SystemExit(
            "select: no truth piece in this unwrap; the scroll is not testable on it (addendum 10, rule 5)"
        )
    surfaces = run_folder / "surfaces"
    planned, everything = screen.plan(surfaces, 0)
    slab = [(b, p, c) for b, p, c in planned if b in units]
    slab_cm2 = round(sum(c for _, _, c in slab), 2)
    truth_set = set(truth["truth_pieces"])
    if slab_cm2 <= whole_cm2:
        chosen, how = slab, "whole slab"
    else:
        must = [w for w in slab if f"{w[0]}/{w[1].name}" in truth_set]
        rest = [w for w in slab if f"{w[0]}/{w[1].name}" not in truth_set and w[2] >= 1.0]
        chosen, total = list(must), sum(c for _, _, c in must)
        for k in np.random.default_rng(seed).permutation(len(rest)):
            if total + rest[k][2] > sample_cm2:
                continue
            chosen.append(rest[k])
            total += rest[k][2]
        how = f"truth pieces plus a seeded sample of the slab (seed {seed}), up to {sample_cm2} cm2"
    names = [f"{b}/{p.name}" for b, p, _ in chosen]
    (run_folder / "pieces.txt").write_text("\n".join(names) + "\n")
    planned_truth = [f"{b}/{p.name}" for b, p, _ in slab if f"{b}/{p.name}" in truth_set]
    out = {
        "how": how,
        "slab_units": sorted(units),
        "slab_cm2": slab_cm2,
        "S_searched_cm2": round(sum(c for _, _, c in chosen), 2),
        "T_text_cm2": round(sum(c for b, p, c in slab if f"{b}/{p.name}" in truth_set), 2),
        "U_unwrap_cm2": everything,
        "pieces": len(chosen),
        "truth_pieces_planned": len(planned_truth),
        "seed": seed,
        "whole_cm2": whole_cm2,
        "sample_cm2": sample_cm2,
    }
    out["S_to_T"] = round(out["S_searched_cm2"] / out["T_text_cm2"], 1) if out["T_text_cm2"] else None
    (run_folder / "selection.json").write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"select: {how}: {out['pieces']} pieces, S {out['S_searched_cm2']} cm2, T {out['T_text_cm2']} cm2, slab {slab_cm2} cm2",
        flush=True,
    )
    return out


def hypergeom_p(N, K, n, k):
    """P(at least K-of-N-type draws >= k in n draws without replacement)."""
    from scipy.stats import hypergeom

    return float(hypergeom.sf(k - 1, N, K, n)) if k > 0 else 1.0


def auc(scores, labels):
    """The ROC AUC of LABELS by SCORES, ties shared (Mann-Whitney)."""
    from scipy.stats import rankdata

    labels = np.asarray(labels, bool)
    pos, neg = labels.sum(), (~labels).sum()
    if not pos or not neg:
        return None
    r = rankdata(scores)
    return float((r[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def score(run_folder, truth_path, seed=SEED, shuffles=10000):
    """RUN/rediscovery.json: N, K, k10, r1, the hypergeometric and shuffled p, AUC and its permutation p, the verdict."""
    run_folder = Path(run_folder)
    truth = json.loads(Path(truth_path).read_text())
    ranked = json.loads((run_folder / "ranked.json").read_text())
    tree, _ = mesh_tree(truth["mesh"])
    reach = truth["mm"] * 1000 / truth["um"]
    truth_pieces = {k.replace("/", "__") for k in truth["truth_pieces"]}

    def is_truth(w):
        if w["piece"] not in truth_pieces or w.get("side", READ_FACE) != READ_FACE:  # the text face only, by geometry
            return False
        d, _ = tree.query(np.asarray(w["centre_xyz"], dtype=np.float64))
        return bool(d <= reach)

    rows = sorted(ranked["ranked_all"], key=lambda w: -w["score"])
    labels = np.array([is_truth(w) for w in rows], bool)
    scores = np.array([w["score"] for w in rows], float)
    N, K = len(rows), int(labels.sum())
    k10 = int(labels[:10].sum())
    r1 = int(np.argmax(labels)) + 1 if K else None
    rng = np.random.default_rng(seed)
    hits = sum(int(rng.permutation(labels)[:10].sum() >= k10) for _ in range(shuffles)) if k10 else shuffles
    a = auc(scores, labels)
    perm = None
    if a is not None:
        rng = np.random.default_rng(seed)
        perm = (1 + sum(int(auc(scores, rng.permutation(labels)) >= a) for _ in range(shuffles))) / (shuffles + 1)
    removed = [w for w in ranked.get("crack_like_all", []) if is_truth(w)]
    p = hypergeom_p(N, K, min(10, N), k10)
    verdict = "HIT" if k10 >= 1 and p <= 0.05 else ("ENRICHED" if perm is not None and perm <= 0.05 else "MISS")
    best = rows[r1 - 1] if r1 else None
    out = {
        "rule": "PROTOCOL addendum 10 (vesuvius hunt)",
        "N_windows": N,
        "K_truth_windows": K,
        "k10": k10,
        "r1": r1,
        "p_hypergeometric": round(p, 6),
        "p_shuffled": round(hits / shuffles, 6),
        "shuffles": shuffles,
        "seed": seed,
        "auc": round(a, 4) if a is not None else None,
        "auc_permutation_p": round(perm, 6) if perm is not None else None,
        "truth_windows_crack_removed": len(removed),
        "best_truth_window": best,
        "verdict": verdict,
        "strict": strict_rows(rows, truth, seed, min(shuffles, 2000)),
        "top10": [dict(w, truth=bool(t)) for w, t in zip(rows[:10], labels[:10])],
    }
    (run_folder / "rediscovery.json").write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"score: {verdict}: N {N}, K {K}, k10 {k10}, r1 {r1}, p {p:.4g}, AUC {out['auc']} (p {out['auc_permutation_p']})",
        flush=True,
    )
    st = out["strict"]
    print(
        f"score, strict rule: K {st['K_truth_windows']}, k10 {st['k10']}, r1 {st['r1']}, p {st['p_hypergeometric']:.4g}, "
        f"AUC {st['auc']} (p {st['auc_permutation_p']}); matched {st.get('matched_controls')}; oracle {st['oracle']}; "
        f"shuffle {st['shuffle']}",
        flush=True,
    )
    return out


NORMAL_VX = 6.0  # strict truth: the window centre within this many voxels of the published mesh along its normal


def mesh_normals(mesh_folder):
    """The published mesh's valid nodes (N, 3) and unit normals (N, 3), from the grid's row and column differences."""
    xyz, _ = sampler.load_surface(Path(mesh_folder))
    g = np.moveaxis(np.asarray(xyz, dtype=np.float64), 0, -1)
    good = g[..., 0] > 0
    dr = np.gradient(g, axis=0)
    dc = np.gradient(g, axis=1)
    n = np.cross(dr, dc)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return g[good], n[good]


def oracle_scores(rows, truth, nodes, normals, tree, reach):
    """The known-answer score: each window ranked by the winners' own published read (truth["oracle_read"], one value per
    mesh node, the mesh's grid shape): the mean of the top 2% of the values at mesh nodes in the strict truth footprint of
    the window's centre (within the lateral reach and within NORMAL_VX along their normals: the same sheet, not a
    neighbouring wrap), on the read face; 0 off the mesh. Returns None when the truth file names no oracle read."""
    path = truth.get("oracle_read")
    if not path:
        return None
    xyz, _ = sampler.load_surface(Path(truth["mesh"]))
    good = np.asarray(xyz)[0] > 0
    vals = np.load(path).astype(np.float64)[good]
    out = []
    for w in rows:
        if w.get("side", READ_FACE) != READ_FACE:
            out.append(0.0)
            continue
        c = np.asarray(w["centre_xyz"], dtype=np.float64)
        idx = np.asarray(tree.query_ball_point(c, r=reach), int)
        if len(idx):
            idx = idx[np.abs(np.einsum("ij,ij->i", c - nodes[idx], normals[idx])) <= NORMAL_VX]
        v = vals[idx]
        out.append(float(np.mean(np.sort(v)[-max(1, len(v) // 50) :])) if len(v) else 0.0)
    return np.asarray(out, float)


def strict_rows(rows, truth, seed=SEED, shuffles=2000):
    """The strict rule beside the registered one (December): a truth window is on the read face, on a truth piece, and its
    centre lies within the lateral reach of the published mesh AND within NORMAL_VX voxels of it along the mesh's normal.
    Rows: the run's ranking under the strict labels (k10, r1, p, AUC and its permutation p); matched controls (each truth
    window against a seeded non-truth window of the same piece's unit, AUC); the oracle (the same windows ranked by the
    winners' own read: the scorer works only if this AUC is 0.95 or more); the shuffle (strict labels permuted: about 0.5)."""
    from scipy.spatial import cKDTree

    nodes, normals = mesh_normals(truth["mesh"])
    tree = cKDTree(nodes)
    reach = truth["mm"] * 1000 / truth["um"]
    truth_pieces = {k.replace("/", "__") for k in truth["truth_pieces"]}

    def strict(w):
        if w["piece"] not in truth_pieces or w.get("side", READ_FACE) != READ_FACE:
            return False
        c = np.asarray(w["centre_xyz"], dtype=np.float64)
        d, i = tree.query(c)
        return bool(d <= reach and abs(float(np.dot(c - nodes[i], normals[i]))) <= NORMAL_VX)

    labels = np.array([strict(w) for w in rows], bool)
    scores = np.array([w["score"] for w in rows], float)
    N, K = len(rows), int(labels.sum())
    k10 = int(labels[:10].sum())
    rng = np.random.default_rng(seed)
    a = auc(scores, labels)
    perm = None
    if a is not None:
        perm = (1 + sum(int(auc(scores, rng.permutation(labels)) >= a) for _ in range(shuffles))) / (shuffles + 1)
    out = {
        "rule": f"read face {READ_FACE}; truth piece; within {truth['mm']} mm laterally and {NORMAL_VX} vx along the mesh normal",
        "N_windows": N,
        "K_truth_windows": K,
        "k10": k10,
        "r1": int(np.argmax(labels)) + 1 if K else None,
        "p_hypergeometric": round(hypergeom_p(N, K, min(10, N), k10), 6),
        "auc": round(a, 4) if a is not None else None,
        "auc_permutation_p": round(perm, 6) if perm is not None else None,
    }
    unit = lambda w: w["piece"].split("__")[0]  # noqa: E731
    pool = {}
    for j, (w, t) in enumerate(zip(rows, labels)):
        if not t:
            pool.setdefault(unit(w), []).append(j)
    rng = np.random.default_rng(seed)
    pairs = [(i, int(rng.choice(pool[unit(rows[i])]))) for i in np.flatnonzero(labels) if pool.get(unit(rows[i]))]
    if pairs:
        t_s, c_s = scores[[i for i, _ in pairs]], scores[[j for _, j in pairs]]
        out["matched_controls"] = {
            "pairs": len(pairs),
            "auc": round(auc(np.r_[t_s, c_s], np.r_[np.ones(len(t_s), bool), np.zeros(len(c_s), bool)]), 4),
            "truth_above_control": round(float(np.mean(t_s > c_s)), 4),
        }
    o = oracle_scores(rows, truth, nodes, normals, tree, reach)
    out["oracle"] = (
        None if o is None or a is None else {"auc": round(auc(o, labels), 4), "pass": bool(auc(o, labels) >= 0.95)}
    )
    rng = np.random.default_rng(seed + 1)
    sh = [auc(scores, rng.permutation(labels)) for _ in range(min(shuffles, 200))] if a is not None else []
    out["shuffle"] = {"median_auc": round(float(np.median(sh)), 4), "n": len(sh)} if sh else None
    return out


def arm_run(search_root, run_folder, arm):
    """SEARCH/<arm>/: a run folder whose screen is ARM's maps (links to the run's surfaces, CT layers and rows)."""
    run_folder = Path(run_folder).resolve()
    folder, screen = search_root / arm, search_root / arm / "screen"
    screen.mkdir(parents=True, exist_ok=True)
    if not (folder / "surfaces").exists():
        (folder / "surfaces").symlink_to(run_folder / "surfaces", target_is_directory=True)
    src = run_folder / "screen"
    for f in [*src.glob("*__piece-*.json"), *src.glob("*_ct.npy"), src / "plan.json", src / "DONE"]:
        if not (screen / f.name).exists():
            (screen / f.name).symlink_to(f)
    for f in (src / "arms" / arm).glob("*.npy"):
        if not (screen / f.name).exists():
            (screen / f.name).symlink_to(f)
    return folder


SHOTS = {
    "PHerc0306B": "1 v3-only run (addendum 10) + 8 arms of this search",
    "PHerc0846B": "1 v3-only run (addendum 10) + 8 arms of this search (counted only if eligible under 10d)",
    "PHerc0846A": "8 arms of this search (addendum 10e; no v3-only run)",
}
SHOTS_SOURCE = "PROTOCOL addendum 10e, the shot-count line"


def shots_stated(run_folder):
    """The shot count for the run's scroll, from addendum 10e's shot-count line."""
    scroll = json.loads((Path(run_folder) / "surfaces" / "scroll.json").read_text())["scroll"]
    shots = SHOTS.get(scroll, "8 arms of this search (no addendum line for this scroll)")
    return f"{shots}; the arms share labels, not independent ({SHOTS_SOURCE})"


def restate_shots(run_folder):
    """Rewrite only search.json's shots_stated from SHOTS; every number stays as the search wrote it."""
    path = Path(run_folder) / "search.json"
    out = json.loads(path.read_text())
    out["shots_stated"] = shots_stated(run_folder)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"shots: {out['shots_stated']}", flush=True)
    return out


SHOTS_10F = {
    "PHerc0846B": "1 v3-only run (addendum 10) + 8 arms (10d) + 2 Studio arms (10f), scored as one 10-arm search",
    "PHerc0846A": "8 arms (10e) + 2 Studio arms (10f), scored as one 10-arm search; no v3-only run",
}


def search(run_folder, truth_path, seed=SEED, shuffles=10000, window_mm=10.0, extra=()):
    """RUN/search.json, PROTOCOL addendum 10d: rank and score every arm of an --arms screen, then the search's best arm
    against the same search over seeded shuffles of the truth labels (one permutation shared by all arms per shuffle).
    EXTRA (addendum 10f: studio): the same search over the 8 arms plus EXTRA's arms, into RUN/search-10f/ and
    RUN/search10f.json; RUN/search.json and RUN/search/ are not touched, and the 8 arms' rows must equal search.json's."""
    from scipy.stats import hypergeom, rankdata

    from pipeline import rank
    from pipeline import screen as screen_stage

    run_folder = Path(run_folder)
    if "jeff-sub8" in extra:
        raise SystemExit("rediscover: jeff-sub8 trained on PHerc0846 and PHerc0306B; it is never a rediscovery arm")
    arms = screen_stage.arm_names(extra)
    missing = [a for a in arms if not (run_folder / "screen" / "arms" / a).is_dir()]
    if missing:
        raise SystemExit(f"search: the screen has no maps for {missing} (run the pipeline with --arms)")
    root = run_folder / ("search-10f" if extra else "search")
    truth = json.loads(Path(truth_path).read_text())
    tree, _ = mesh_tree(truth["mesh"])
    reach = truth["mm"] * 1000 / truth["um"]
    truth_pieces = {k.replace("/", "__") for k in truth["truth_pieces"]}
    keys, rows = {}, {}
    for arm in arms:
        folder = arm_run(root, run_folder, arm)
        rank.run(folder, 10, window_mm)
        score(folder, truth_path, seed, shuffles)
        ranked = json.loads((folder / "ranked.json").read_text())
        ws = sorted(ranked["ranked_all"], key=lambda w: -w["score"])
        idx = []
        for w in ws:
            key = (w["piece"], w["side"], *w["window_px"][:2])
            if key not in keys:
                d = (
                    tree.query(np.asarray(w["centre_xyz"], dtype=np.float64))[0]
                    if w["piece"] in truth_pieces and w.get("side", READ_FACE) == READ_FACE
                    else np.inf
                )
                keys[key] = (len(keys), bool(d <= reach))
            idx.append(keys[key][0])
        rows[arm] = (np.array(idx, int), rankdata([w["score"] for w in ws]))
    labels = np.zeros(len(keys), bool)
    for i, t in keys.values():
        labels[i] = t

    def stats(lab):
        best_p, best_auc = 1.0, 0.0
        per = {}
        for arm, (idx, ranks) in rows.items():
            a = lab[idx]
            N, K = len(a), int(a.sum())
            k10 = int(a[: min(10, N)].sum())
            p = float(hypergeom.sf(k10 - 1, N, K, min(10, N))) if k10 else 1.0
            auc_ = float((ranks[a].sum() - K * (K + 1) / 2) / (K * (N - K))) if 0 < K < N else None
            per[arm] = (k10, p, auc_)
            best_p = min(best_p, p)
            best_auc = max(best_auc, auc_ or 0.0)
        return best_p, best_auc, per

    obs_p, obs_auc, per = stats(labels)
    rng = np.random.default_rng(seed)
    le_p = ge_auc = 0
    for _ in range(shuffles):
        p_, a_, _ = stats(rng.permutation(labels))
        le_p += int(p_ <= obs_p)
        ge_auc += int(a_ >= obs_auc)
    hit_any = any(k10 >= 1 for k10, _, _ in per.values())
    p_hit = (1 + le_p) / (1 + shuffles) if hit_any else 1.0
    p_auc = (1 + ge_auc) / (1 + shuffles)
    verdict = "HIT" if hit_any and p_hit <= 0.05 else ("ENRICHED" if p_auc <= 0.05 else "MISS")
    best_arm = min(per, key=lambda a: per[a][1]) if verdict == "HIT" else max(per, key=lambda a: per[a][2] or 0.0)
    table = {}
    for arm in arms:
        r = json.loads((root / arm / "rediscovery.json").read_text())
        table[arm] = {
            k: r[k]
            for k in (
                "N_windows",
                "K_truth_windows",
                "k10",
                "r1",
                "p_hypergeometric",
                "p_shuffled",
                "auc",
                "auc_permutation_p",
                "verdict",
            )
        }
    rule = "PROTOCOL addendum 10d (vesuvius hunt): best arm of 8 against the same search over shared shuffles"
    if extra:
        rule = f"PROTOCOL addendum 10f (vesuvius hunt): best arm of {len(arms)} against the same search over shared shuffles"
    out = {
        "rule": rule,
        "arms": arms,
        "windows_union": len(keys),
        "truth_windows_union": int(labels.sum()),
        "best_p_hypergeometric": round(obs_p, 6),
        "p_search_hit": round(p_hit, 6),
        "best_auc": round(obs_auc, 4),
        "p_search_auc": round(p_auc, 6),
        "shuffles": shuffles,
        "seed": seed,
        "verdict": verdict,
        "best_arm": best_arm,
        "per_arm_10": table,
        "shots_stated": shots_stated(run_folder),
    }
    if extra:
        scroll = json.loads((run_folder / "surfaces" / "scroll.json").read_text())["scroll"]
        out["shots_stated"] = (
            f"{SHOTS_10F.get(scroll, 'no 10f line for this scroll')}; the arms share labels, not independent"
        )
        earlier = json.loads((run_folder / "search.json").read_text())["per_arm_10"]
        out["earlier_8_arms_reproduced"] = all(table[a] == earlier[a] for a in earlier)
    (run_folder / ("search10f.json" if extra else "search.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"search: {verdict}: best arm {best_arm}, best p {obs_p:.4g} (search p {p_hit:.4g}), "
        f"best AUC {obs_auc:.4f} (search p {p_auc:.4g}) over {len(arms)} arms",
        flush=True,
    )
    return out


def main(argv):
    a = argparse.ArgumentParser(prog="pipeline.rediscover")
    a.add_argument("command", choices=("locate", "select", "score", "search", "shots"))
    a.add_argument("run")
    a.add_argument("--mesh")
    a.add_argument("--truth")
    a.add_argument("--mm", type=float, default=0.3)
    a.add_argument("--share", type=float, default=0.25)
    a.add_argument("--whole-cm2", type=float, default=1200.0)
    a.add_argument("--sample-cm2", type=float, default=600.0)
    a.add_argument("--seed", type=int, default=SEED)
    a.add_argument("--shuffles", type=int, default=10000)
    a.add_argument("--extra-arms", default="", help="addendum 10f: the 8 arms plus these readers' arms (e.g. studio)")
    x = a.parse_args(argv)
    if x.command == "locate":
        locate(x.run, x.mesh, x.mm, x.share)
    elif x.command == "select":
        select(x.run, x.truth or Path(x.run) / "truth.json", x.whole_cm2, x.sample_cm2, x.seed)
    elif x.command == "search":
        extra = tuple(n for n in x.extra_arms.split(",") if n)
        search(x.run, x.truth or Path(x.run) / "truth.json", x.seed, x.shuffles, extra=extra)
    elif x.command == "shots":
        restate_shots(x.run)
    else:
        score(x.run, x.truth or Path(x.run) / "truth.json", x.seed, x.shuffles)


if __name__ == "__main__":
    main(sys.argv[1:])
