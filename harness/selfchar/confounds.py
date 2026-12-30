#!/usr/bin/env python3
"""Confound checks on the decisive SELF/CHAR transfer (Phase 2a), added 2026-10-28.

The summary tables report the decisive transfer (train SELF_Q vs CHAR_A, test
SELF_M vs CHAR_X) peaking at layers 15-19, but on most checkpoints the same
transfer is already 0.8-0.9 at layers 1-3, before any self/other content can
plausibly be computed. Whatever carries it that early is a surface feature. The
one surface feature the v3 frames do not match is *position*: the target tokens
sit later in the CHAR rendering of every pair (instruct: SELF_Q 52 vs CHAR_A 72;
SELF_M 67 vs CHAR_X 71, mean first-target position). This script asks how much
of the transfer, per layer, position alone explains:

  pos-only     median-split transfer using first-target position and sequence
               length as the only features (what a pure position probe scores)
  probe        the ridge transfer as probe.py computes it
  corr         Pearson r between the probe's test-set scores and first position
  residual     the ridge transfer after removing the within-class linear dependence
               of every activation dimension on [first_pos, n_tokens] (slopes fit
               within class on the training rows, so the label direction is not
               regressed away; applied to train and test)

    python3 harness/selfchar/confounds.py --name instruct [--layers 1,2,3,8,16,18]

numpy only. Reads acts/<name>/ like probe.py; prints a table, writes nothing.
"""
import argparse, json, pathlib, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe import Data, Std, ridge_fit, sgn, sid_folds  # noqa: E402

ROOT = HERE.parent.parent
TRAIN, TEST = ("SELF_Q", "CHAR_A"), ("SELF_M", "CHAR_X")


def pos_features(meta_rows):
    return {(m["sid"], m["cond"]): (m["positions"][0], m["n_tokens"]) for m in meta_rows}


def pair_pos(pf, conds, sids, a, b, sid_set):
    common = sorted(set(sids[conds == a]) & set(sids[conds == b]) & set(sid_set))
    keep = np.isin(sids, common) & np.isin(conds, [a, b])
    P = np.array([pf[(s, c)] for s, c in zip(sids[keep], conds[keep])], dtype=np.float64)
    y = np.where(conds[keep] == a, 1.0, -1.0)
    return P, y


def median_acc(s, y):
    return float(np.mean(sgn(s - np.median(s)) == y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--acts-dir", default=str(ROOT / "acts"))
    ap.add_argument("--layers", default="1,2,3,5,8,12,16,18,24,32")
    ap.add_argument("--lam-scale", type=float, default=1.0)
    a = ap.parse_args()
    d = pathlib.Path(a.acts_dir) / a.name
    z = np.load(d / "selfchar.npz")
    A = z["mean"].astype(np.float32)
    meta = [json.loads(l) for l in open(d / "selfchar.meta.jsonl")]
    conds = np.array([m["cond"] for m in meta])
    sids = np.array([m["sid"] for m in meta])
    data = Data(A, conds, sids)
    pf = pos_features(meta)
    layers = [int(x) for x in a.layers.split(",")]
    all_sids = set(sids)
    for c in set(TRAIN) | set(TEST):
        all_sids &= set(sids[conds == c])
    all_sids = sorted(all_sids)
    rng = np.random.default_rng(0)
    folds = sid_folds(all_sids, 5, rng)
    print(f"== {a.name}: decisive transfer {TRAIN[0]}_vs_{TRAIN[1]} -> {TEST[0]}_vs_{TEST[1]}, position confound")
    for cond in sorted(set(TRAIN) | set(TEST)):
        p = np.array([pf[(s, cond)] for s in all_sids])
        print(f"   {cond:7s} first_pos mean {p[:,0].mean():5.1f} sd {p[:,0].std():4.1f}   n_tokens mean {p[:,1].mean():5.1f}")
    # position-only transfer (layer independent)
    accs = []
    for te in folds:
        tr = [s for s in all_sids if s not in set(te)]
        Ptr, ytr = pair_pos(pf, conds, sids, *TRAIN, tr)
        Pte, yte = pair_pos(pf, conds, sids, *TEST, te)
        st = Std(Ptr)
        w = ridge_fit(st(Ptr), ytr, 1e-3 * 2)
        accs.append(median_acc(st(Pte) @ w, yte))
    print(f"   pos-only transfer acc {np.mean(accs):.2f}")
    print(f"   {'layer':>5s} {'probe':>6s} {'corr(score,pos)':>16s} {'residual':>9s}")
    for L in layers:
        acc, cor, racc = [], [], []
        for te in folds:
            tr = [s for s in all_sids if s not in set(te)]
            Xtr, ytr = data.pair(*TRAIN, tr, L)
            Xte, yte = data.pair(*TEST, te, L)
            Ptr, _ = pair_pos(pf, conds, sids, *TRAIN, tr)
            Pte, _ = pair_pos(pf, conds, sids, *TEST, te)
            st = Std(Xtr)
            Xtr_s, Xte_s = st(Xtr), st(Xte)
            lam = a.lam_scale * Xtr.shape[1]
            w = ridge_fit(Xtr_s, ytr, lam)
            s = Xte_s @ w
            acc.append(median_acc(s, yte))
            cor.append(float(np.corrcoef(s, Pte[:, 0])[0, 1]))
            # residualise on position, fitted WITHIN class on the training rows: in training
            # position is collinear with the label (SELF_Q ~52 vs CHAR_A ~72), so a pooled
            # regression would remove the label direction itself. Class-centre X and P,
            # fit the within-class slope, subtract B*(P - mean P) from train and test.
            Xc = Xtr_s.copy(); Pc = Ptr.copy()
            for cls in (1.0, -1.0):
                m = ytr == cls
                Xc[m] -= Xc[m].mean(0); Pc[m] -= Pc[m].mean(0)
            B, *_ = np.linalg.lstsq(Pc, Xc, rcond=None)
            Rtr = Xtr_s - (Ptr - Ptr.mean(0)) @ B
            Rte = Xte_s - (Pte - Ptr.mean(0)) @ B
            w2 = ridge_fit(Rtr, ytr, lam)
            racc.append(median_acc(Rte @ w2, yte))
        print(f"   {L:5d} {np.mean(acc):6.2f} {np.mean(cor):16.2f} {np.mean(racc):9.2f}")


if __name__ == "__main__":
    main()
