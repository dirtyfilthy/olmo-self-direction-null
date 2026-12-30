#!/usr/bin/env python3
"""Steering directions from the Phase 2a activations (Phase 2b, Stage 1).

    python3 harness/steer/directions.py --name instruct [--layers 15,16,17,18,19]

Reads acts/<name>/selfchar.npz (+ meta) written by harness/selfchar/extract_acts.py
and writes results/steer/<name>.directions.npz and .json. Layer indices follow
probe.py: 0 = embedding output, L = output of decoder layer L-1.

Three unit directions per layer, all in raw residual-stream coordinates:

  probe   ridge probe trained on the POOLED self/other contrast: every SELF_*
          condition (+1) against every assistant-turn CHAR_* condition (-1),
          i.e. SELF, SELF_Q, SELF_N, SELF_M, SELF_I vs CHAR_A, CHAR_P, CHAR_X,
          CHAR_N, CHAR_T. Pooling across frames forces the probe onto the
          frame-invariant part (the thing the v4 transfer measured) rather than
          any one frame's syntax or lexicon. The probe is fitted in
          standardised coordinates (as in probe.py); its gradient in raw
          coordinates is w / sd, which is what gets normalised. Not the
          mean-difference direction: per-frame mean differences have cosine
          ~0.1 with each other (v3 note in harness/selfchar/README.md).
  lex     the same ridge, trained SELF vs SELF_I (same speaker, the whole CHAR
          lexicon in the prompt or not): a lexical direction in the same layer.
          Stage 2 control; computed here so it comes from the same fit.
  rand    a Gaussian direction, seeded, orthogonalised against `probe` and
          normalised. Stage 2 control, also run in Stage 1 to tell "this
          direction does something specific" from "any perturbation of this
          size degrades output".

Plus per layer: gap = mean projection of SELF rows minus mean projection of
CHAR rows on `probe` (the natural unit for steering strength: k = 1 shifts a
token by one SELF-CHAR gap), the pooled-probe training accuracy and a
held-out accuracy (grouped 5-fold, for sanity against probe.py's numbers), the
mean residual norm at the target tokens, and cos(probe, lex).
"""
import argparse, json, pathlib, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "selfchar"))
from probe import ridge_fit, Std, sgn, sid_folds  # noqa: E402

SELF_CONDS = ["SELF", "SELF_Q", "SELF_N", "SELF_M", "SELF_I"]
CHAR_CONDS = ["CHAR_A", "CHAR_P", "CHAR_X", "CHAR_N", "CHAR_T"]  # assistant-turn only; CHAR_U is user-turn


def fit_direction(X, y, lam_scale):
    """Ridge in standardised space; return (raw-space unit direction, w, std)."""
    st = Std(X)
    Xs = st(X)
    w = ridge_fit(Xs, y, lam_scale * Xs.shape[1])
    d = w / st.sd
    return d / (np.linalg.norm(d) + 1e-9), w, st


def heldout_acc(X, y, sids, lam_scale, k=5, seed=0):
    rng = np.random.default_rng(seed)
    accs = []
    for te in sid_folds(sids, k, rng):
        te_mask = np.isin(sids, te)
        st = Std(X[~te_mask])
        w = ridge_fit(st(X[~te_mask]), y[~te_mask], lam_scale * X.shape[1])
        accs.append(float(np.mean(sgn(st(X[te_mask]) @ w) == y[te_mask])))
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--layers", default="15,16,17,18,19", help="probe-indexed layers (0 = embeddings)")
    ap.add_argument("--acts-dir", default=str(ROOT / "acts"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "steer"))
    ap.add_argument("--lam-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261101)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    d = pathlib.Path(args.acts_dir) / args.name
    z = np.load(d / "selfchar.npz")
    A = z["mean"].astype(np.float32)  # [N, L+1, D]
    meta = [json.loads(l) for l in open(d / "selfchar.meta.jsonl")]
    conds = np.array([m["cond"] for m in meta])
    sids = np.array([m["sid"] for m in meta])
    present = set(conds)
    missing = [c for c in SELF_CONDS + CHAR_CONDS if c not in present]
    if missing:
        sys.exit(f"acts for {args.name} lack conditions {missing}; re-extract with v4 first")
    n_layers, D = A.shape[1], A.shape[2]
    rng = np.random.default_rng(args.seed)

    pooled = np.isin(conds, SELF_CONDS + CHAR_CONDS)
    y_pool = np.where(np.isin(conds[pooled], SELF_CONDS), 1.0, -1.0)
    lex = np.isin(conds, ["SELF", "SELF_I"])
    y_lex = np.where(conds[lex] == "SELF", 1.0, -1.0)

    U_probe = np.zeros((len(layers), D), np.float32)
    U_lex = np.zeros_like(U_probe)
    U_rand = np.zeros_like(U_probe)
    stats = {}
    for i, L in enumerate(layers):
        X = A[pooled, L, :]
        u, w, st = fit_direction(X, y_pool, args.lam_scale)
        train_acc = float(np.mean(sgn(st(X) @ w) == y_pool))
        ho_acc = heldout_acc(X, y_pool, sids[pooled], args.lam_scale, seed=L)
        p = X @ u
        gap = float(p[y_pool > 0].mean() - p[y_pool < 0].mean())
        if gap < 0:  # orient toward SELF
            u, gap = -u, -gap
            p = -p
        sd_proj = float(np.sqrt(0.5 * (p[y_pool > 0].var() + p[y_pool < 0].var())))
        ul, _, _ = fit_direction(A[lex, L, :], y_lex, args.lam_scale)
        pl = A[lex, L, :] @ ul
        if pl[y_lex > 0].mean() < pl[y_lex < 0].mean():
            ul = -ul
        r = rng.standard_normal(D).astype(np.float32)
        r -= (r @ u) * u
        r /= np.linalg.norm(r) + 1e-9
        U_probe[i], U_lex[i], U_rand[i] = u, ul, r
        norms = np.linalg.norm(A[pooled, L, :], axis=1)
        # per-condition mean projection on the probe direction, for the entry
        per_cond = {c: round(float((A[conds == c, L, :] @ u).mean()), 3) for c in SELF_CONDS + CHAR_CONDS + ["CHAR_U"] if c in present}
        stats[str(L)] = {
            "train_acc": round(train_acc, 3), "heldout_acc": round(ho_acc, 3),
            "gap": round(gap, 3), "sd_proj": round(sd_proj, 3), "dprime": round(gap / (sd_proj + 1e-9), 2),
            "mean_resid_norm": round(float(norms.mean()), 2),
            "gap_over_norm": round(gap / float(norms.mean()), 4),
            "cos_probe_lex": round(float(u @ ul), 3),
            "proj_by_cond": per_cond,
        }
        print(f"L{L}: pooled probe train {train_acc:.3f} heldout {ho_acc:.3f} | gap {gap:.2f} "
              f"(d' {gap/(sd_proj+1e-9):.2f}) | mean ||h|| {norms.mean():.1f} | gap/||h|| {gap/norms.mean():.4f} "
              f"| cos(probe,lex) {u @ ul:+.3f}", flush=True)

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{args.name}.directions.npz", layers=np.array(layers), probe=U_probe, lex=U_lex, rand=U_rand,
             gap=np.array([stats[str(L)]["gap"] for L in layers], np.float32))
    json.dump({"name": args.name, "layers": layers, "self_conds": SELF_CONDS, "char_conds": CHAR_CONDS,
               "lam_scale": args.lam_scale, "seed": args.seed, "n_rows": int(pooled.sum()), "stats": stats},
              open(out / f"{args.name}.directions.json", "w"), indent=1)
    print(f"wrote {out / (args.name + '.directions.npz')}")


if __name__ == "__main__":
    main()
