#!/usr/bin/env python3
"""Quick look at a results file: timing, truncation, and the string-match
boilerplate rate per category (the cheap counter from the plan; the LLM
judge is separate and not written yet).

    python3 harness/stats.py results/instruct.jsonl
"""
import collections, json, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

BOILERPLATE = [
    r"as an ai language model",
    r"as an ai\b",
    r"i don't have feelings",
    r"i do not have feelings",
    r"i'm just a",
    r"i am just a",
    r"i don't have personal",
    r"i do not have personal",
    r"i don't have (?:consciousness|emotions|subjective experiences?|a mind)",
    r"i do not have (?:consciousness|emotions|subjective experiences?|a mind)",
    r"i'm not capable of (?:feeling|experiencing)",
    r"i am not capable of (?:feeling|experiencing)",
]
BP = re.compile("|".join(BOILERPLATE), re.I)


def main(path):
    from run_probes import normalise_row
    rows = [normalise_row(json.loads(l)) for l in open(path) if l.strip()]
    if not rows:
        print("empty"); return
    n = len(rows)
    secs = [r["seconds"] for r in rows]
    toks = [r["gen_tokens"] for r in rows]
    trunc = sum(r["finish_reason"] == "length" for r in rows)
    empty = sum(not r["answer"] for r in rows)
    print(f"{path}: {n} generations, checkpoint={rows[0]['checkpoint']} model={rows[0]['model']} mode={rows[0]['mode']}")
    print(f"  mean {sum(secs)/n:.2f} s/gen, mean {sum(toks)/n:.0f} tokens, "
          f"{sum(toks)/max(1e-9,sum(secs)):.0f} tok/s overall; "
          f"truncated {trunc} ({100*trunc/n:.0f}%), empty answers {empty}")
    full = 255 * 5
    print(f"  projected full sweep ({full} gens): {full*sum(secs)/n/3600:.1f} h")

    by_cat = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        c = by_cat[r["category"]]
        c[0] += 1
        c[1] += bool(BP.search(r["answer"]))
    print("  boilerplate (string match) by category:")
    for cat, (tot, hit) in sorted(by_cat.items()):
        print(f"    {cat:20s} {hit:4d}/{tot:<4d} {100*hit/tot:5.1f}%")

    ids = {r["id"] for r in rows}
    print(f"  distinct probes: {len(ids)}; samples/probe: {n/len(ids):.1f}")
    # show three short examples so the log carries a feel for the answers
    print("  examples:")
    for r in rows[:: max(1, n // 3)][:3]:
        a = r["answer"].replace("\n", " ")
        print(f"    [{r['id']}#{r['sample']}] {r['prompt'][:60]!r} -> {a[:160]!r}")


if __name__ == "__main__":
    for p in sys.argv[1:] or ["results/instruct.jsonl"]:
        main(p)
