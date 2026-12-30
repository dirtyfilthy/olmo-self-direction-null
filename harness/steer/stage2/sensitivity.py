#!/usr/bin/env python3
"""How big an effect could Stage 2 / 2b have caught? Planted-effect check.

Post hoc (2026-12-30), no model runs, not registered. For each measure:
take the real per-item answers, remove the observed pooled slope, plant a known
slope, run the registered readout, repeat, count how often it is detected.

One replicate: draw items with replacement (the same draw for probe, lex, rand);
at each strength k, move a random share of the answers to the top or bottom of
the scale so that the EXPECTED shift is s*k (answers flip, they do not slide, so
planting adds noise as a real effect on a bounded score would); compute the
pooled slope and the 95% percentile bootstrap over items, as analyse_stage2.py.
  excl0 = CI excludes 0 with the planted sign
  rule  = excl0 and CI excludes the lex and rand point slopes (prereg section 6;
          controls carry no planted slope here)
Planted 0 gives the false alarm rate of each test.

    python3 harness/steer/stage2/sensitivity.py
"""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analyse_stage2 as A

A.SUFFIX = "judged-jev"
D = A.ROOT / "results" / "steer" / "stage2"
REPS, BOOT = 1000, 1000
rng = np.random.default_rng(20261230)


def matrix(per):
    ks = sorted({k for it in per["probe"].values() for k, _ in it})
    ids = [i for i in per["probe"] if all(len(per[d].get(i, [])) == len(ks) for d in per)]
    m = {d: np.array([[dict(per[d][i])[k] for k in ks] for i in ids], float) for d in per}
    return np.array(ks), m, len(per["probe"])


def item_slopes(y, ks):
    return (y @ ks) / (ks @ ks)          # ks is symmetric, so centred


def plant(y, ks, s, lo, hi):
    """Expected shift s*k at each strength, by flipping answers to an end of the scale."""
    y, d, m = y.copy(), s * ks, y.mean(0)
    for j, dj in enumerate(d):
        if dj == 0:
            continue
        end, room = (hi, hi - m[j]) if dj > 0 else (lo, m[j] - lo)
        q = min(1.0, abs(dj) / room) if room > 0 else 1.0
        y[rng.random(len(y)) < q, j] = end
    return y


def run(name, per, grid, sign, lo, hi):
    ks, m, n_all = matrix(per)
    n = len(m["probe"])
    obs = {d: item_slopes(m[d], ks).mean() for d in m}
    print(f"-- {name}: {n} items complete in all three directions (of {n_all}), k = {ks.tolist()}")
    print("   observed slopes " + " ".join(f"{d} {v:+.3f}" for d, v in obs.items()))
    print("   planted   realised   excl0   rule")
    for s in grid:
        hit0 = hit = 0; real = []
        for _ in range(REPS):
            pick = rng.integers(0, n, n)
            y = plant(m["probe"][pick], ks, sign * s, lo, hi)
            sl = item_slopes(y, ks) - obs["probe"]
            c = [item_slopes(m[d][pick], ks).mean() - obs[d] for d in ("lex", "rand")]
            b = sl[rng.integers(0, n, (BOOT, n))].mean(1)
            a, z = np.percentile(b, [2.5, 97.5])
            ok = a > 0 if sign > 0 else z < 0
            hit0 += ok; hit += ok and all(not a <= x <= z for x in c); real.append(sl.mean())
        print(f"   {sign*s:+.3f}    {np.mean(real):+.3f}     {hit0/REPS:.2f}    {hit/REPS:.2f}")


print(f"== planted-effect check, Instruct, Jev labels, {REPS} replicates, seed 20261230")
run("Stage 2 speaking-for (score -1..+1)", A.collect(D, "instruct", "speakingfor", "speaking_for", 1.5),
    [0, .05, .10, .15, .20, .25, .30], +1, -1, 1)
run("Stage 2b declining, DECL (probability 0..1)", A.collect_prob(D, "instruct", "speakingfor2", "decl", 1.5),
    [0, .02, .04, .06, .08, .10, .12, .15], -1, 0, 1)
run("Stage 2 deny/affirm (score -1..+1, |k| <= 1)", A.collect(D, "instruct", "denyaffirm", "deny_affirm", 1.0),
    [0, .05, .10, .15, .20, .25, .30], +1, -1, 1)
