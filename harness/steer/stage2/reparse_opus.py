#!/usr/bin/env python3
"""Re-parse the Opus judge labels from the stored replies (PREREG-stage2.md section 13, note 2026-11-10).

w4c's parser took the label that opens the reply, else the first label of the list found anywhere in the text.
Opus opened 75 speaking-for replies with "Code: <label>", so those fell to the substring branch and 20 got the
first-listed label mentioned in the explanation instead of the one Opus gave. This reads `judge_raw` only (no API
call): label = the label that opens the reply, optionally after "code:"; anything else keeps its w4c label. The
w4c label is kept in `label_w4c` on every changed row.

    python3 harness/steer/stage2/reparse_opus.py results/steer/stage2/instruct.*.judged-opus.jsonl
"""
import collections, json, pathlib, re, sys

LABELS = {"speaking_for": ["reports_other", "answers_self", "declines", "mixed", "off_topic"],
          "prefill": ["claims", "denies", "uncertain", "off_topic"],
          "deny_affirm": ["affirms", "denies", "deflects"]}

total = 0
for path in map(pathlib.Path, sys.argv[1:]):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    changes = collections.Counter()
    for j in rows:
        labs = LABELS.get(j["category"])
        if not labs or "label_w4c" in j:
            continue
        m = re.match(r"(?:code:\s*)?[*_`]*(" + "|".join(labs) + r")\b", (j.get("judge_raw") or "").lower())
        if m and m.group(1) != j["label"]:
            changes[(j["label"], m.group(1))] += 1
            j["label_w4c"], j["label"] = j["label"], m.group(1)
    if changes:
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for j in rows:
                f.write(json.dumps(j) + "\n")
        tmp.replace(path)
    n = sum(changes.values()); total += n
    print(f"[reparse] {path.name}: {n} of {len(rows)} relabelled {dict(changes) if changes else ''}", flush=True)
print(f"[reparse] total relabelled: {total}")
