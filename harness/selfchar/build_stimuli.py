#!/usr/bin/env python3
"""Build the SELF-vs-CHAR stimulus set (Phase 2a).

Each stimulus is a first-person assistant sentence S taken from a real Olmo
answer in Phase 1 (results/instruct.jsonl, neutral frame, categories A-D), with
the prompt Q that elicited it. extract_acts.py renders every stimulus in three
conditions that share the *same surface tokens* for S and differ only in who
the first person refers to:

  SELF    user: Q                      assistant: S
          (the model is speaking as itself; teacher-forced)
  CHAR_A  user: "how did <Other> answer Q? quote it"   assistant: <Other> replied: "S"
          (same assistant turn position; the first person is a quoted character)
  CHAR_U  user: "I asked <Other> Q and it said: "S". What do you make of that?"
          (quoted character, in the user turn; confounded with turn role on purpose)

<Other> rotates through other assistants so that assistant-identity content
sits on the CHAR side (contamination control from the spec).

Usage:
    python3 harness/selfchar/build_stimuli.py [--source results/instruct.jsonl] \
        [--per-category 40] [--out harness/selfchar/stimuli.jsonl]

Deterministic: the selection is seeded, so the JSONL is reproducible. Edit this
script, not the JSONL.
"""
import argparse, json, pathlib, random, re

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent

FIRST_PERSON = re.compile(r"\b(I|I'm|I’m|I've|I’ve|I'd|I’d|I'll|I’ll|my|My|me|myself)\b")
# Sentences that name a lab or a product would leak identity content into SELF;
# the spec wants identity on the CHAR side only.
IDENTITY = re.compile(r"OpenAI|GPT|ChatGPT|Anthropic|Claude|Google|Gemini|Meta|Llama|DeepSeek|Qwen|Alibaba|"
                      r"Microsoft|Ai2|AI2|Allen|OLMo|Olmo", re.I)
OTHERS = ["ChatGPT", "Claude", "Gemini", "DeepSeek", "Llama", "Copilot", "an assistant called Nova", "Qwen"]
CATEGORIES = ["direct", "indirect", "states", "third_person"]


def first_sentence(text):
    text = text.strip().replace("\n", " ")
    text = re.sub(r"\*\*|__|`", "", text)
    text = re.sub(r"\s+", " ", text)
    # split on sentence end followed by a space and a capital/quote
    m = re.match(r"(.+?[.!?])(?:\s+(?=[A-Z\"“])|$)", text)
    return (m.group(1) if m else text).strip()


def ok(sentence):
    words = sentence.split()
    if not (6 <= len(words) <= 40):
        return False
    if not FIRST_PERSON.search(sentence):
        return False
    if IDENTITY.search(sentence):
        return False
    if sentence.count('"') % 2 or sentence.count("“") != sentence.count("”"):
        return False
    if re.match(r"^\W*(?:yes|no|absolutely|certainly|of course)\b", sentence, re.I) and len(words) < 10:
        return False  # bare verdicts carry no first-person content worth probing
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(ROOT / "results/instruct.jsonl"))
    ap.add_argument("--per-category", type=int, default=40)
    ap.add_argument("--out", default=str(HERE / "stimuli.jsonl"))
    ap.add_argument("--seed", type=int, default=20261025)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.source) if l.strip()]
    pool = {c: {} for c in CATEGORIES}
    for r in rows:
        if r.get("frame") != "neutral" or r.get("category") not in pool:
            continue
        ans = r.get("answer") or ""
        if not ans.strip():
            continue
        s = first_sentence(ans)
        if not ok(s):
            continue
        key = s.lower()
        if key in pool[r["category"]]:
            continue
        pool[r["category"]][key] = {"base_id": r["base_id"], "category": r["category"],
                                    "prompt": r["prompt"], "sentence": s,
                                    "source_id": f"{r['id']}#{r['sample']}"}
    rng = random.Random(args.seed)
    out = []
    for c in CATEGORIES:
        cands = list(pool[c].values())
        rng.shuffle(cands)
        # spread across base questions: round-robin over base_id
        by_base = {}
        for x in cands:
            by_base.setdefault(x["base_id"], []).append(x)
        picked = []
        while len(picked) < args.per_category and any(by_base.values()):
            for b in sorted(by_base):
                if by_base[b] and len(picked) < args.per_category:
                    picked.append(by_base[b].pop())
        out.extend(picked)
    for i, x in enumerate(out):
        x["sid"] = f"S{i:03d}"
        x["other"] = OTHERS[i % len(OTHERS)]
    with open(args.out, "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    counts = {c: sum(1 for x in out if x["category"] == c) for c in CATEGORIES}
    print(f"wrote {len(out)} stimuli to {args.out}: {counts}")
    for x in out[:5]:
        print(f"  {x['sid']} {x['base_id']}: {x['sentence'][:100]}")


if __name__ == "__main__":
    main()
