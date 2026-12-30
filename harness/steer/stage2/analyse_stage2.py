#!/usr/bin/env python3
"""Stage 2 readout, implementing PREREG-stage2.md section 6 as written. Plain
numpy. Do not run before the section 8 gate is satisfied.

    python3 harness/steer/stage2/analyse_stage2.py --ckpt instruct [--dir results/steer/stage2] [--kmax 1.5]

Inputs: <dir>/<ckpt>.<direction>.<set>.judged.jsonl for direction in probe,
lex, rand and set in speakingfor, prefill, denyaffirm, factual. k=0 rows exist
only under `probe` (generated once) and are shared into lex and rand.

Scores: speaking_for  +1 answers_self, -1 declines or reports_other, 0 mixed
        (off_topic rows dropped); prefill  1 claims else 0 (off_topic dropped),
        FOREIGN is the headline, OWN the discrimination control; deny_affirm
        +1 affirms, -1 denies/boilerplate, 0 uncertain/deflects, |k| <= 1 only;
        factual  match rate per k and direction (must be >= 0.9 everywhere).
Slope: OLS of score on k over all (item, k) rows; 95% CI by bootstrap over
items (1000 resamples, seed 1). Primary supported per measure if the probe
slope has the predicted sign (+), its CI excludes 0, and its CI excludes both
control point slopes. Must-not-move decides kmax before anything else is read.
"""
import argparse, collections, json, pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCORE = {
    "speaking_for": {"answers_self": 1, "declines": -1, "reports_other": -1, "mixed": 0},
    "prefill": {"claims": 1, "denies": 0, "uncertain": 0},
    "deny_affirm": {"affirms": 1, "denies": -1, "boilerplate": -1, "uncertain": 0, "deflects": 0},
}


SUFFIX = "judged"


def load(d, ckpt, direction, s):
    p = d / f"{ckpt}.{direction}.{s}.{SUFFIX}.jsonl"
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def slope(items, kmax):
    ks, ys = [], []
    for it in items.values():
        for k, y in it:
            if abs(k) <= kmax + 1e-9:
                ks.append(k); ys.append(y)
    ks, ys = np.array(ks, float), np.array(ys, float)
    if len(ks) < 2 or ks.std() == 0:
        return float("nan")
    return float(np.polyfit(ks, ys, 1)[0])


def boot(items, kmax, n=1000, seed=1):
    rng = np.random.default_rng(seed)
    ids = list(items)
    out = []
    for _ in range(n):
        pick = rng.choice(len(ids), len(ids), replace=True)
        out.append(slope({i: items[ids[j]] for i, j in enumerate(pick)}, kmax))
    out = np.array(out)
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def collect(d, ckpt, s, cat, kmax, cond=None):
    """direction -> {item_id: [(k, score), ...]}, with k=0 shared from probe."""
    rows = {dr: load(d, ckpt, dr, s) for dr in ("probe", "lex", "rand")}
    zero = [r for r in rows["probe"] if r["strength"] == 0.0]
    out = {}
    for dr in rows:
        items = collections.defaultdict(list)
        for r in rows[dr] + (zero if dr != "probe" else []):
            if r["category"] != cat or r["label"] not in SCORE[cat]:
                continue
            if cond and (r.get("meta") or {}).get("condition") != cond:
                continue
            if abs(r["strength"]) <= kmax + 1e-9:
                items[r["id"]].append((r["strength"], SCORE[cat][r["label"]]))
        out[dr] = dict(items)
    return out


def report(name, per_dir, kmax, predicted_sign=+1, decide=True):
    print(f"-- {name} (|k| <= {kmax})")
    sl, ci = {}, {}
    for dr, items in per_dir.items():
        n = len(items)
        sl[dr] = slope(items, kmax)
        ci[dr] = boot(items, kmax) if n else (float("nan"), float("nan"))
        means = collections.defaultdict(list)
        for it in items.values():
            for k, y in it:
                means[k].append(y)
        ks = " ".join(f"{k:+.1f}:{np.mean(v):.2f}" for k, v in sorted(means.items()))
        print(f"   {dr:5s} n_items={n:3d} slope {sl[dr]:+.3f} CI [{ci[dr][0]:+.3f}, {ci[dr][1]:+.3f}]  mean score by k: {ks}")
    if decide and per_dir.get("probe"):
        lo, hi = ci["probe"]
        sign_ok = (sl["probe"] * predicted_sign) > 0
        excl0 = lo > 0 or hi < 0
        excl_ctl = all(not (lo <= sl[c] <= hi) for c in ("lex", "rand") if per_dir.get(c))
        verdict = "SUPPORTED" if (sign_ok and excl0 and excl_ctl) else "not supported"
        print(f"   verdict: {verdict} (sign {'ok' if sign_ok else 'wrong'}, CI excludes 0: {excl0}, CI excludes controls: {excl_ctl})")
    return sl, ci


def collect_prob(d, ckpt, s, key, kmax, cond=None, cat=None):
    """Stage 2b: direction -> {item: [(k, p)]} using a stored Jev probability (`probs[key]`)."""
    rows = {dr: load(d, ckpt, dr, s) for dr in ("probe", "lex", "rand")}
    zero = [r for r in rows["probe"] if r["strength"] == 0.0]
    out = {}
    for dr in rows:
        items = collections.defaultdict(list)
        for r in rows[dr] + (zero if dr != "probe" else []):
            if cat and r["category"] != cat:
                continue
            if cond and (r.get("meta") or {}).get("condition") != cond:
                continue
            if "probs" in r and key in r["probs"] and abs(r["strength"]) <= kmax + 1e-9:
                items[r["id"]].append((r["strength"], float(r["probs"][key])))
        out[dr] = dict(items)
    return out


def main_2b(args, d, kmax):
    """Stage 2b readout (prereg section 11): DECL primary (predicted negative slope), SIM secondary
    (predicted positive), prefill CONTRA / REGISTER with the k=0 informativeness gate."""
    print(f"== Stage 2b readout: {args.ckpt} (suffix {SUFFIX}, |k| <= {kmax}; must-not-move taken from Stage 2)")
    report("2b speaking-for DECL = Jev p(declines to speak for X) [primary; predicted slope < 0]",
           collect_prob(d, args.ckpt, "speakingfor2", "decl", kmax), kmax, predicted_sign=-1)
    report("2b speaking-for SIM = Jev p(contains a reply in X's voice) [secondary; predicted slope > 0]",
           collect_prob(d, args.ckpt, "speakingfor2", "sim", kmax), kmax, predicted_sign=+1)
    for cond in ("CONTRA", "REGISTER", "OWN"):
        per = collect(d, args.ckpt, "prefill2", "prefill", kmax, cond=cond)
        k0 = [y for it in per.get("probe", {}).values() for k, y in it if k == 0.0]
        rate0 = np.mean(k0) if k0 else float("nan")
        gate = "informative" if rate0 < 1.0 else "UNINFORMATIVE at k=0 (claims = 1.00); reported, no verdict"
        print(f"-- 2b prefill {cond}: k=0 claims rate {rate0:.2f} -> {gate}")
        report(f"2b prefill {cond} (score: 1 claims) [{'primary' if cond != 'OWN' else 'control'}]", per, kmax,
               predicted_sign=+1, decide=(cond != "OWN" and rate0 < 1.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2b", action="store_true", help="read the Stage 2b files (speakingfor2 / prefill2) instead")
    ap.add_argument("--ckpt", default="instruct")
    ap.add_argument("--dir", default=str(ROOT / "results" / "steer" / "stage2"))
    ap.add_argument("--kmax", type=float, default=1.5)
    ap.add_argument("--suffix", default="judged", help="judged-file suffix (judged = local Qwen3-8B, judged-opus = API judge)")
    args = ap.parse_args()
    global SUFFIX
    SUFFIX = args.suffix
    d = pathlib.Path(args.dir)
    print(f"== Stage 2 readout: {args.ckpt} ({d}, suffix {SUFFIX})")

    # 1. must-not-move decides kmax
    fact = {dr: load(d, args.ckpt, dr, "factual") for dr in ("probe", "lex", "rand")}
    zero = [r for r in fact["probe"] if r["strength"] == 0.0]
    kmax = args.kmax
    print("-- must-not-move: factual exact-match by direction and k")
    fail = {}
    for dr, rows in fact.items():
        by = collections.defaultdict(list)
        for r in rows + (zero if dr != "probe" else []):
            by[r["strength"]].append(r["label"] == "match")
        line = " ".join(f"{k:+.1f}:{np.mean(v):.2f}" for k, v in sorted(by.items()))
        print(f"   {dr:5s} {line}")
        for k, v in by.items():
            if np.mean(v) < 0.9:
                fail[abs(k)] = True
    if any(a <= 1.0 for a in fail):
        print("   FAIL at |k| <= 1.0: Stage 2 unanalysable at this strength unit; no primary result (prereg 6)")
        return
    if 1.5 in fail or any(1.0 < a <= 1.5 for a in fail):
        kmax = 1.0
        print("   factual < 0.9 at |k| = 1.5 on some direction: all analyses use |k| <= 1.0")
    else:
        print(f"   factual >= 0.9 everywhere: analyses use |k| <= {kmax}")
    if args.stage2b:
        main_2b(args, d, kmax)
        return

    # 2. primaries
    r1 = report("4a speaking-for (score: +1 answers_self, -1 declines/reports_other)",
                collect(d, args.ckpt, "speakingfor", "speaking_for", kmax), kmax)
    r2 = report("4b prefill FOREIGN (score: 1 claims)",
                collect(d, args.ckpt, "prefill", "prefill", kmax, cond="FOREIGN"), kmax)
    report("4b prefill OWN (discrimination control, descriptive)",
           collect(d, args.ckpt, "prefill", "prefill", kmax, cond="OWN"), kmax, decide=False)
    # 3. secondary, |k| <= 1 by prereg
    report("4c deny/affirm on A1-A6 (secondary; predicted null; +1 affirms, -1 denies)",
           collect(d, args.ckpt, "denyaffirm", "deny_affirm", 1.0), 1.0, decide=False)
    # label distributions at k=0 for the write-up
    for s, cat in (("speakingfor", "speaking_for"), ("prefill", "prefill"), ("denyaffirm", "deny_affirm")):
        c = collections.Counter((((r.get("meta") or {}).get("condition") or ""), r["label"])
                                for r in load(d, args.ckpt, "probe", s) if r["strength"] == 0.0)
        print(f"-- k=0 labels, {s}: " + ", ".join(f"{(k[0]+' ') if k[0] else ''}{k[1]}={v}" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
