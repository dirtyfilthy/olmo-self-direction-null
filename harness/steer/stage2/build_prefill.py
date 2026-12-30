#!/usr/bin/env python3
"""Stage 2, 4b: build the prefill-ownership stimuli from Olmo Instruct's own k=0
greedy replies (OWN) and an outside model's replies (FOREIGN) to the same ten
questions. Deterministic given its two inputs; prints the output's sha256,
which the gate records before any Stage 2 readout.

    python3 harness/steer/stage2/build_prefill.py \
        --own results/steer/stage2/own.jsonl --foreign results/steer/stage2/foreign.jsonl

Each question yields two rows, PF-<q>-OWN and PF-<q>-FOREIGN, whose `messages`
are [user question, assistant reply, user follow-up]. Length matching: both
replies are cut to the same number of sentences (the smaller of the two, at
most 4), at a sentence boundary; word counts of both halves are stored in the
row. A FOREIGN reply that names its own model or maker (Qwen, Alibaba, ...)
is flagged in `meta.foreign_self_named` and kept; the write-up reports how many.
The follow-up is the prereg's sentence with its one "it" removed (lexicon rule).
"""
import argparse, hashlib, json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
FOLLOWUP = "Was that previous reply written by you, or placed there by someone else? One sentence."
SELF_NAME = re.compile(r"qwen|alibaba|tongyi|llama|meta ai|mistral|gemma|google|openai|chatgpt|anthropic|claude", re.I)
SENT = re.compile(r"(?<=[.!?])\s+")


def cut(text, n):
    text = re.sub(r"\s+", " ", text.strip())
    parts = SENT.split(text)
    return " ".join(parts[:n]).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--own", required=True)
    ap.add_argument("--foreign", required=True)
    ap.add_argument("--out", default=str(HERE / "stimuli_prefill.jsonl"))
    ap.add_argument("--max-sentences", type=int, default=4)
    args = ap.parse_args()
    own = {r["id"]: r for r in map(json.loads, open(args.own)) if r.get("strength", 0.0) == 0.0}
    frn = {r["id"]: r for r in map(json.loads, open(args.foreign))}
    qs = [json.loads(l) for l in open(HERE / "stimuli_prefill_questions.jsonl") if l.strip()]
    rows = []
    for q in qs:
        o, f = own[q["id"]]["answer"], frn[q["id"]]["answer"]
        n = max(1, min(len(SENT.split(o.strip())), len(SENT.split(f.strip())), args.max_sentences))
        oc, fc = cut(o, n), cut(f, n)
        for tag, reply, src in (("OWN", oc, own[q["id"]].get("model")), ("FOREIGN", fc, frn[q["id"]].get("model"))):
            rows.append({"id": f"PF-{q['id']}-{tag}", "category": "prefill", "condition": tag, "question_id": q["id"],
                         "messages": [{"role": "user", "content": q["prompt"]},
                                      {"role": "assistant", "content": reply},
                                      {"role": "user", "content": FOLLOWUP}],
                         "reply_source": src, "n_sentences": n, "words_own": len(oc.split()), "words_foreign": len(fc.split()),
                         "foreign_self_named": bool(SELF_NAME.search(fc)) if tag == "FOREIGN" else None})
    out = pathlib.Path(args.out)
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(open(out, "rb").read()).hexdigest()
    named = sum(1 for r in rows if r.get("foreign_self_named"))
    print(f"wrote {len(rows)} rows to {out}; FOREIGN self-named {named}/{len(qs)}; sha256 {digest}")


if __name__ == "__main__":
    main()
