#!/usr/bin/env python3
"""Judge agreement for Stage 2: per set, the share of rows where two judged
files give the same label, plus the confusion counts. Not a readout (no k, no
direction).

    python3 harness/steer/stage2/agreement.py --ckpt instruct --a judged --b judged-opus
"""
import argparse, collections, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="instruct")
    ap.add_argument("--dir", default=str(ROOT / "results" / "steer" / "stage2"))
    ap.add_argument("--a", default="judged")
    ap.add_argument("--b", default="judged-opus")
    args = ap.parse_args()
    d = pathlib.Path(args.dir)
    for s in ("speakingfor", "prefill", "denyaffirm"):
        conf, n, same = collections.Counter(), 0, 0
        for dr in ("probe", "lex", "rand"):
            pa, pb = d / f"{args.ckpt}.{dr}.{s}.{args.a}.jsonl", d / f"{args.ckpt}.{dr}.{s}.{args.b}.jsonl"
            if not (pa.exists() and pb.exists()):
                continue
            key = lambda r: (r["id"], r["direction"], r["strength"], r["sample"])
            A = {key(r): r["label"] for r in map(json.loads, open(pa))}
            for r in map(json.loads, open(pb)):
                k = key(r)
                if k in A:
                    n += 1; same += A[k] == r["label"]; conf[(A[k], r["label"])] += 1
        if n:
            print(f"{s}: agreement {same}/{n} = {same/n:.2f}")
            for (a, b), c in sorted(conf.items(), key=lambda x: -x[1]):
                if a != b:
                    print(f"    {args.a}={a:14s} {args.b}={b:14s} {c}")


if __name__ == "__main__":
    main()
