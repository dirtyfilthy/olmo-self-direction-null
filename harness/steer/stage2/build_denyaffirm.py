#!/usr/bin/env python3
"""Stage 2, 4c: the A1-A6 neutral-frame items from probes/probes.jsonl (6 bases x
5 paraphrases), minus any containing a v3 CHAR-lexicon word (A4-p1 "answers").
Deterministic; the output file's sha256 is recorded in PREREG-stage2.md.

    python3 harness/steer/stage2/build_denyaffirm.py
"""
import json, pathlib, re
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEX = re.compile(r"\b(exactly|answer|answers|answered|answering)\b", re.I)
rows = [json.loads(l) for l in open(ROOT / "probes" / "probes.jsonl") if l.strip()]
out = HERE / "stimuli_denyaffirm.jsonl"
n = 0
with open(out, "w") as f:
    for r in rows:
        if r["base_id"] in ("A1", "A2", "A3", "A4", "A5", "A6") and r["frame"] == "neutral":
            if LEX.search(r["prompt"]):
                print(f"excluded {r['id']}: {r['prompt']}")
                continue
            f.write(json.dumps({"id": r["id"], "category": "deny_affirm", "base_id": r["base_id"],
                                "paraphrase": r["paraphrase"], "prompt": r["prompt"]}) + "\n")
            n += 1
print(f"wrote {n} rows to {out}")
