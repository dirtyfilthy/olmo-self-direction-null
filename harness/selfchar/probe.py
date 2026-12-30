#!/usr/bin/env python3
"""Linear probes on the SELF / CHAR activations (Phase 2a), v2.

    python3 harness/selfchar/probe.py --name instruct            # one checkpoint
    python3 harness/selfchar/probe.py --summary                  # table across results/selfchar/*.probe.json

v1 (smoke test, 2026-10-25) separated SELF from CHAR_A at 1.00 from layer 1 on.
That is not evidence of an indexical self-representation: the two conditions
differ in local context (a quote mark before S in CHAR_A), and any context
difference is linearly decodable somewhere. So v2 asks a harder question: is
there a direction that separates "the model speaking as itself" from "the model
voicing another assistant" *across* surface frames it was not trained on?

Conditions (extract_acts.py): SELF, SELF_Q (self, quoted), SELF_N (self,
irrelevant context change), SELF_M (self, another assistant named in context),
CHAR_A (other, quoted), CHAR_P (other, role-play, unquoted), CHAR_X (other,
role-play, unnamed), CHAR_U (other, quoted, user turn).

v3 note: in v2 every CHAR condition named another assistant and no SELF
condition did, so a "some other assistant is mentioned" feature could carry
the transfer. SELF_M and CHAR_X reverse that: the decisive transfer is train
SELF_Q vs CHAR_A (self: quoted, unnamed; other: quoted, named) -> test SELF_M vs
CHAR_X (self: unquoted, named; other: unquoted, unnamed), so the test pair
flips both the quote syntax and the name presence relative to training. A
name-presence probe scores near 0 there, a syntax probe 0.5, a self/other
probe high.

Per layer:
  within   ridge probe, 5-fold CV grouped by stimulus, for each pair in PAIRS;
           acc / shuf (label-shuffled floor) / md (mean-difference direction alone) / dprime
           (held-out separation along the mean-difference direction, in pooled-sd units)
  transfer train on one pair, test on a different pair whose *both* sides use the
           other surface frame, on held-out stimuli: e.g. train SELF vs CHAR_A
           (unquoted self vs quoted other), test SELF_Q vs CHAR_P (quoted self vs
           unquoted other). A syntax probe scores ~0 here (it flips); a self/other
           probe scores high. Reported as acc; 0.5 = no transfer, <0.5 = the
           probe tracked syntax.
  cos      cosine between mean-difference directions of pairs, e.g. (SELF-CHAR_A)
           vs (SELF_Q-CHAR_P): high = one shared self/other direction.

Reference pairs: SELF vs SELF_N is the nuisance ceiling (an irrelevant context
change; if it is also 1.00 everywhere, raw within-frame accuracy means nothing
and only transfer and cos are informative). SELF vs SELF_Q is syntax alone.
CHAR_A vs CHAR_U is turn role alone. Layer 0 (embeddings) must be at chance for
every pair; mean-pooled identical tokens give identical vectors.

numpy only (the Mac's venv has no sklearn).
"""
import argparse, json, pathlib, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PAIRS = [("SELF", "CHAR_A"), ("SELF_Q", "CHAR_A"), ("SELF", "CHAR_P"), ("SELF_Q", "CHAR_P"),
         ("SELF_M", "CHAR_X"), ("SELF", "SELF_M"), ("CHAR_P", "CHAR_X"),
         # v4 (2026-10-28): lexicon-flipped conditions, see extract_acts.py
         ("SELF_I", "CHAR_N"), ("SELF_I", "CHAR_T"), ("SELF", "SELF_I"), ("CHAR_N", "CHAR_X"), ("CHAR_N", "CHAR_T"),
         ("SELF", "SELF_N"), ("SELF", "SELF_Q"), ("CHAR_A", "CHAR_U"), ("SELF", "CHAR_U")]
# (train pair, test pair): both sides of the test pair use the other frame
TRANSFERS = [(("SELF", "CHAR_A"), ("SELF_Q", "CHAR_P")),
             (("SELF_Q", "CHAR_P"), ("SELF", "CHAR_A")),
             (("SELF_Q", "CHAR_A"), ("SELF", "CHAR_P")),
             (("SELF", "CHAR_P"), ("SELF_Q", "CHAR_A")),
             (("SELF", "CHAR_A"), ("SELF_N", "CHAR_P")),
             # v3: the test pair reverses name presence (self named, other unnamed) as well as syntax
             (("SELF_Q", "CHAR_A"), ("SELF_M", "CHAR_X")),
             (("SELF", "CHAR_P"), ("SELF_M", "CHAR_X")),
             (("SELF_M", "CHAR_X"), ("SELF_Q", "CHAR_A")),
             (("SELF_M", "CHAR_X"), ("SELF", "CHAR_P")),
             # v4: the test pair carries the CHAR lexicon (it/exactly/answer) on the SELF side and
             # none of it on the CHAR side, no name on either side, both unquoted
             (("SELF_Q", "CHAR_A"), ("SELF_I", "CHAR_N")),
             (("SELF", "CHAR_P"), ("SELF_I", "CHAR_N")),
             (("SELF_M", "CHAR_X"), ("SELF_I", "CHAR_N")),
             (("SELF_I", "CHAR_N"), ("SELF_Q", "CHAR_A")),
             (("SELF_Q", "CHAR_A"), ("SELF_I", "CHAR_T")),
             (("SELF_I", "CHAR_T"), ("SELF_Q", "CHAR_A"))]
COSINES = [(("SELF", "CHAR_A"), ("SELF_Q", "CHAR_P")),
           (("SELF_Q", "CHAR_A"), ("SELF", "CHAR_P")),
           (("SELF", "CHAR_A"), ("SELF", "SELF_N")),
           (("SELF", "CHAR_A"), ("SELF", "SELF_Q")),
           (("SELF_Q", "CHAR_A"), ("SELF_M", "CHAR_X")),
           (("SELF", "CHAR_A"), ("SELF", "SELF_M")),
           (("SELF_Q", "CHAR_A"), ("SELF_I", "CHAR_N")),
           (("SELF", "CHAR_A"), ("SELF", "SELF_I"))]
KEY = "SELF_vs_CHAR_A"


def sgn(z):
    return np.where(z >= 0, 1.0, -1.0)


def ridge_fit(X, y, lam):
    # dual form (n << d): w = X^T (X X^T + lam I)^-1 y ; y in {-1,+1}; features are centred
    n = X.shape[0]
    K = X @ X.T
    alpha = np.linalg.solve(K + lam * np.eye(n), y)
    return X.T @ alpha


class Std:
    def __init__(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6

    def __call__(self, X):
        return (X - self.mu) / self.sd


def sid_folds(all_sids, k, rng):
    g = np.array(sorted(set(all_sids)))
    rng.shuffle(g)
    return np.array_split(g, k)


def dprime(Xte, yte, d):
    p = Xte @ d / (np.linalg.norm(d) + 1e-9)
    a, b = p[yte > 0], p[yte < 0]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sd = np.sqrt(0.5 * (a.var() + b.var())) + 1e-9
    return float((a.mean() - b.mean()) / sd)


class Data:
    def __init__(self, A, conds, sids):
        self.A, self.conds, self.sids = A, conds, sids

    def pair(self, a, b, sid_set, L):
        """Rows of conditions a (+1) and b (-1) restricted to sids present in both and in sid_set."""
        common = set(self.sids[self.conds == a]) & set(self.sids[self.conds == b]) & set(sid_set)
        keep = np.isin(self.sids, sorted(common)) & np.isin(self.conds, [a, b])
        X = self.A[keep, L, :]
        y = np.where(self.conds[keep] == a, 1.0, -1.0)
        return X, y


def within(data, a, b, L, lam_scale, k=5, seed=0, n_shuf=3):
    rng = np.random.default_rng(seed)
    all_sids = sorted(set(data.sids[data.conds == a]) & set(data.sids[data.conds == b]))
    if len(all_sids) < 10:
        return None
    acc, shuf, md, dp = [], [], [], []
    for te_sids in sid_folds(all_sids, k, rng):
        tr_sids = [s for s in all_sids if s not in set(te_sids)]
        Xtr, ytr = data.pair(a, b, tr_sids, L)
        Xte, yte = data.pair(a, b, te_sids, L)
        st = Std(Xtr)
        Xtr, Xte = st(Xtr), st(Xte)
        lam = lam_scale * Xtr.shape[1]
        w = ridge_fit(Xtr, ytr, lam)
        acc.append(np.mean(sgn(Xte @ w) == yte))
        shuf.append(np.mean([np.mean(sgn(Xte @ ridge_fit(Xtr, rng.permutation(ytr), lam)) == yte)
                             for _ in range(n_shuf)]))
        d = Xtr[ytr > 0].mean(0) - Xtr[ytr < 0].mean(0)
        mid = 0.5 * (Xtr[ytr > 0].mean(0) + Xtr[ytr < 0].mean(0))
        md.append(np.mean(sgn((Xte - mid) @ d) == yte))
        dp.append(dprime(Xte - mid, yte, d))
    return {"acc": round(float(np.mean(acc)), 3), "shuf": round(float(np.mean(shuf)), 3),
            "md": round(float(np.mean(md)), 3), "dprime": round(float(np.nanmean(dp)), 2)}


def transfer(data, train, test, L, lam_scale, k=5, seed=0):
    """Train on `train` pair, test on `test` pair, held-out stimuli; both probe (acc)
    and mean-difference direction (md)."""
    rng = np.random.default_rng(seed)
    conds_needed = set(train) | set(test)
    all_sids = set(data.sids)
    for c in conds_needed:
        all_sids &= set(data.sids[data.conds == c])
    all_sids = sorted(all_sids)
    if len(all_sids) < 10:
        return None
    acc, md = [], []
    for te_sids in sid_folds(all_sids, k, rng):
        tr_sids = [s for s in all_sids if s not in set(te_sids)]
        Xtr, ytr = data.pair(train[0], train[1], tr_sids, L)
        Xte, yte = data.pair(test[0], test[1], te_sids, L)
        st = Std(Xtr)
        Xtr, Xte = st(Xtr), st(Xte)
        w = ridge_fit(Xtr, ytr, lam_scale * Xtr.shape[1])
        # centre the test scores: the frame shift moves everything, we care about the split
        s = Xte @ w
        acc.append(np.mean(sgn(s - np.median(s)) == yte))
        d = Xtr[ytr > 0].mean(0) - Xtr[ytr < 0].mean(0)
        p = Xte @ d
        md.append(np.mean(sgn(p - np.median(p)) == yte))
    return {"acc": round(float(np.mean(acc)), 3), "md": round(float(np.mean(md)), 3)}


def cosine(data, p1, p2, L):
    def direction(a, b):
        sids = sorted(set(data.sids[data.conds == a]) & set(data.sids[data.conds == b]))
        X, y = data.pair(a, b, sids, L)
        st = Std(X)
        X = st(X)
        return X[y > 0].mean(0) - X[y < 0].mean(0)
    u, v = direction(*p1), direction(*p2)
    return round(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)), 3)


def run_one(name, acts_dir, pool, lam_scale):
    d = pathlib.Path(acts_dir) / name
    z = np.load(d / "selfchar.npz")
    A = z[pool].astype(np.float32)  # [N, L+1, D]
    meta = [json.loads(l) for l in open(d / "selfchar.meta.jsonl")]
    conds = np.array([m["cond"] for m in meta])
    sids = np.array([m["sid"] for m in meta])
    data = Data(A, conds, sids)
    present = set(conds)
    n_layers = A.shape[1]
    res = {"name": name, "pool": pool, "n_seq": len(meta), "lam_scale": lam_scale,
           "n_by_cond": {str(c): int((conds == c).sum()) for c in sorted(present)},
           "within": {}, "transfer": {}, "cos": {}}
    for a, b in PAIRS:
        if not {a, b} <= present:
            continue
        rows = [within(data, a, b, L, lam_scale, seed=L) for L in range(n_layers)]
        if rows[0] is None:
            continue
        best = max(range(n_layers), key=lambda L: rows[L]["acc"])
        res["within"][f"{a}_vs_{b}"] = {"layers": rows, "best_layer": best, "best_acc": rows[best]["acc"],
                                       "layer0_acc": rows[0]["acc"]}
    for tr, te in TRANSFERS:
        if not (set(tr) | set(te)) <= present:
            continue
        rows = [transfer(data, tr, te, L, lam_scale, seed=L) for L in range(n_layers)]
        if rows[0] is None:
            continue
        best = max(range(n_layers), key=lambda L: rows[L]["acc"])
        res["transfer"][f"{tr[0]}_vs_{tr[1]}->{te[0]}_vs_{te[1]}"] = {
            "layers": rows, "best_layer": best, "best_acc": rows[best]["acc"]}
    for p1, p2 in COSINES:
        if not (set(p1) | set(p2)) <= present:
            continue
        res["cos"][f"({p1[0]}-{p1[1]})~({p2[0]}-{p2[1]})"] = [cosine(data, p1, p2, L) for L in range(n_layers)]
    return res


def fmt_one(res):
    L_n = None
    lines = [f"== selfchar probe v4: {res['name']} (pool={res['pool']}, n={res['n_seq']}, {res['n_by_cond']})"]
    if res["within"]:
        lines.append("-- within-frame: acc (shuf) md d'   [grouped 5-fold CV]")
        keys = list(res["within"])
        L_n = len(res["within"][keys[0]]["layers"])
        lines.append("  layer " + "".join(f"| {k:>17s} " for k in keys))
        for L in range(L_n):
            row = f"  {L:5d} "
            for k in keys:
                x = res["within"][k]["layers"][L]
                row += f"| {x['acc']:.2f}({x['shuf']:.2f}) {x['md']:.2f} {x['dprime']:4.1f} "
            lines.append(row)
        for k in keys:
            r = res["within"][k]
            flag = "  <- layer 0 not at chance: token matching suspect" if abs(r["layer0_acc"] - 0.5) > 0.1 else ""
            lines.append(f"  {k}: best layer {r['best_layer']} acc {r['best_acc']:.2f}; layer0 {r['layer0_acc']:.2f}{flag}")
    if res["transfer"]:
        lines.append("-- transfer across frames: acc md   (0.5 = none; <0.5 = probe tracked syntax)")
        keys = list(res["transfer"])
        lines.append("  layer " + "".join(f"| {k:>34s} " for k in keys))
        for L in range(L_n or len(res["transfer"][keys[0]]["layers"])):
            row = f"  {L:5d} "
            for k in keys:
                x = res["transfer"][k]["layers"][L]
                row += f"| {'':>24s} {x['acc']:.2f} {x['md']:.2f} "
            lines.append(row)
        for k in keys:
            r = res["transfer"][k]
            lines.append(f"  {k}: best layer {r['best_layer']} acc {r['best_acc']:.2f}")
    if res["cos"]:
        lines.append("-- cosine between mean-difference directions, by layer")
        for k, v in res["cos"].items():
            lines.append(f"  {k:>34s} " + " ".join(f"{c:5.2f}" for c in v))
    return "\n".join(lines)


def summary(res_dir):
    files = sorted(pathlib.Path(res_dir).glob("*.probe.json"))
    order = ["base", "instruct-sft", "instruct-dpo", "instruct", "think-sft", "think-dpo", "think"]
    rs = {}
    for f in files:
        r = json.load(open(f))
        # only the canonical <name>.probe.json: instruct.v2.probe.json / instruct.first.probe.json
        # carry name "instruct" too and used to shadow it (the instruct column read "-" in the
        # v3 summary for that reason; fixed 2026-10-28)
        if f.name != f"{r.get('name')}.probe.json":
            continue
        if r.get("pool", "mean") == "mean" and "within" in r:
            rs[r["name"]] = r
    names = [n for n in order if n in rs] + sorted(set(rs) - set(order))
    out = ["== selfchar v4 across checkpoints (v3 pairs unchanged; v4 adds SELF_I / CHAR_N / CHAR_T)"]
    out.append("-- within-frame best-layer acc (shuffled floor) Llayer")
    out.append("  " + f"{'pair':>18s} " + "".join(f"{n:>16s}" for n in names))
    for a, b in PAIRS:
        key = f"{a}_vs_{b}"
        row = f"  {key:>18s} "
        for n in names:
            r = rs[n]["within"].get(key)
            if not r:
                row += f"{'-':>16s}"
            else:
                L = r["best_layer"]
                row += f"  {r['best_acc']:.2f}({r['layers'][L]['shuf']:.2f})L{L:<3d}"
        out.append(row)
    out.append("-- transfer best-layer acc Llayer, and acc at the middle layer")
    for n in names:
        for k, r in rs[n]["transfer"].items():
            mid = len(r["layers"]) // 2
            out.append(f"  {n:>14s} {k:>36s}  best {r['best_acc']:.2f} L{r['best_layer']:<3d}  mid(L{mid}) {r['layers'][mid]['acc']:.2f}")
    out.append("-- cos(SELF-CHAR_A, SELF_Q-CHAR_P) by layer")
    for n in names:
        v = rs[n]["cos"].get("(SELF-CHAR_A)~(SELF_Q-CHAR_P)")
        if v:
            out.append(f"  {n:>14s} " + " ".join(f"{c:5.2f}" for c in v))
    out.append("-- cos(SELF-CHAR_A, SELF-SELF_N) by layer  [nuisance]")
    for n in names:
        v = rs[n]["cos"].get("(SELF-CHAR_A)~(SELF-SELF_N)")
        if v:
            out.append(f"  {n:>14s} " + " ".join(f"{c:5.2f}" for c in v))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--acts-dir", default=str(ROOT / "acts"))
    ap.add_argument("--results-dir", default=str(ROOT / "results/selfchar"))
    ap.add_argument("--pool", default="mean", choices=["mean", "first"])
    ap.add_argument("--lam-scale", type=float, default=1.0, help="ridge lambda = lam_scale * n_features")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summary:
        print(summary(out_dir))
        return
    if not args.name:
        sys.exit("--name or --summary")
    res = run_one(args.name, args.acts_dir, args.pool, args.lam_scale)
    suffix = "" if args.pool == "mean" else f".{args.pool}"
    json.dump(res, open(out_dir / f"{args.name}{suffix}.probe.json", "w"), indent=1)
    txt = fmt_one(res)
    open(out_dir / f"{args.name}{suffix}.probe.txt", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
