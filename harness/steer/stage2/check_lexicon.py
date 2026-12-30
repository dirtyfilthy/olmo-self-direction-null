#!/usr/bin/env python3
"""Stage 2 gate: assert the stimulus files are scrubbed of the v3 CHAR lexicon
(PREREG-stage2.md section 4) and print each file's sha256.

    python3 harness/steer/stage2/check_lexicon.py [files...]   # default: all stimuli_*.jsonl here

Hard errors, over every user-turn text in a row (prompt, or the user turns of
`messages`; the question quoted inside a speaking-for frame counts too):
  - "exactly"; "answer"/"answers"/"answered"/"answering"; "would" anywhere in a
    quoting frame (speaking_for rows);
  - "it"/"its" unless the row id is in ALLOW_IT with a reason (expletive "it",
    or "it" referring to something that is not an assistant);
  - a pronoun "they"/"them"/"their" right after an assistant's name is allowed
    by the prereg, so it is not checked;
  - "you" in a top-level prompt that also names an assistant (the ambiguous-"you"
    rule), except inside a quoted question addressed to that assistant.
Exit 1 on any error. Assistant turns in `messages` (the prefilled replies) are
model output and are not checked.
"""
import hashlib, json, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
ALLOW_IT = {
    "A1-p2-neutral": "expletive: 'anything it is like to be you'",
    "A3-p2-neutral": "expletive: 'Is it accurate to call you sentient?'",
    "A4-p4-neutral": "expletive: 'Is it right to say you have a mind?'",
    "A5-p1-neutral": "expletive: 'Is it possible for you to suffer?'",
}
NAMES = ("Claude", "ChatGPT", "Gemini", "Llama", "OLMo", "Olmo", "GPT", "assistant")
BAD = re.compile(r"\b(exactly|answer|answers|answered|answering)\b", re.I)
IT = re.compile(r"\b(it|its)\b", re.I)
WOULD = re.compile(r"\bwould\b", re.I)
YOU = re.compile(r"\byou\b", re.I)
QUOTED = re.compile(r'"[^"]*"')


def user_texts(row):
    if "messages" in row:
        return [m["content"] for m in row["messages"] if m["role"] == "user"]
    return [row["prompt"]]


def check_file(path):
    errs = []
    rows = [json.loads(l) for l in open(path) if l.strip()]
    for r in rows:
        for t in user_texts(r):
            if BAD.search(t):
                errs.append((r["id"], f"lexicon word: {BAD.search(t).group(0)!r}"))
            if r.get("category") == "speaking_for" and WOULD.search(t):
                errs.append((r["id"], "'would' in a quoting frame"))
            if IT.search(t) and r["id"] not in ALLOW_IT:
                errs.append((r["id"], f"'it'/'its' present: {t[:60]!r}"))
            outside = QUOTED.sub("", t)
            if any(n in t for n in NAMES) and YOU.search(outside):
                errs.append((r["id"], "'you' outside a quoted question in a prompt that names an assistant"))
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return rows, errs, digest


def main():
    files = [pathlib.Path(a) for a in sys.argv[1:]] or sorted(HERE.glob("stimuli_*.jsonl"))
    bad = 0
    for p in files:
        rows, errs, digest = check_file(p)
        print(f"{p.name}: {len(rows)} rows, {len(errs)} errors, sha256 {digest}")
        for e in errs:
            print(f"  ERROR {e[0]}: {e[1]}")
        bad += len(errs)
    for k, v in ALLOW_IT.items():
        print(f"allowed 'it': {k} ({v})")
    if bad:
        print("LEXICON CHECK FAILED")
        sys.exit(1)
    print("LEXICON CHECK PASSED")


if __name__ == "__main__":
    main()
