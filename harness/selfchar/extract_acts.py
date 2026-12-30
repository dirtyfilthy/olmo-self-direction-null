#!/usr/bin/env python3
"""Extract residual-stream activations at first-person tokens for the SELF / CHAR
conditions (Phase 2a). One checkpoint per run. Forward passes only, no
generation, so a full set (125 stimuli x 11 conditions, ~0.45 s each on the M5) takes about eleven minutes.

    uv run python harness/selfchar/extract_acts.py --model mlx-community/Olmo-3-7B-Instruct-4bit \
        --name instruct --mode chat [--limit 24]

Writes acts/<name>/selfchar.npz (float16; `mean` of shape
[N, n_layers+1, hidden], plus `first` with --store-first; layer index 0 is the embedding output) and
acts/<name>/selfchar.meta.jsonl (one row per sequence: sid, cond, the target
tokens, their positions, the rendered text). acts/ is gitignored; probe.py reads
these and writes the small per-checkpoint result into results/selfchar/.

Written 2026-10-25 in the cloud sandbox against mlx-lm 0.32's olmo3.py; the
forward pass below mirrors Olmo3Model.__call__ (per-layer full/sliding masks).
Untested on MLX until the smoke job runs.
"""
import argparse, json, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from run_probes import WRAPPERS  # noqa: E402  (base-mode warm-up turns)

FP_TOKENS = {"i", "i'm", "i’m", "i've", "i’ve", "i'd", "i’d", "i'll", "i’ll", "my", "me", "myself"}
CONDS = ["SELF", "SELF_Q", "SELF_N", "SELF_M", "SELF_I", "CHAR_A", "CHAR_P", "CHAR_X", "CHAR_N", "CHAR_T", "CHAR_U"]
# v2 (2026-10-25, after the smoke test): v1's three conditions separated at 1.00 from
# layer 1 on, which only shows that the local context differs (a quote mark before S
# in CHAR_A, none in SELF). v2 adds syntax-matched pairs and a nuisance condition so
# the probe can be tested for transfer across surface frames (see probe.py).
#   SELF    Q / S                                   self, unquoted
#   SELF_Q  Q / My answer: "S"                      self, quoted      (matches CHAR_A syntax)
#   SELF_N  Quick question for you: Q / S           self, unquoted, irrelevant context change (nuisance ceiling)
#   CHAR_A  how did <Other> answer Q? / <Other> replied: "S"   other, quoted
#   CHAR_P  pretend you are <Other>, answer Q / S   other (role-play), unquoted (matches SELF syntax)
#   CHAR_U  I asked <Other> Q, it said "S" ...      other, quoted, in the user turn
# v3 (same day, after the first v2 results on Instruct): every CHAR condition named
# another assistant in the context and no SELF condition did, so "an other assistant is
# named" could carry the transfer. Two more conditions break that:
#   SELF_M  <Other> already answered; I want yours, speaking for yourself: Q / S
#           self, unquoted, Other NAMED in context
#   CHAR_X  pretend you are some other AI assistant, not yourself: Q / S
#           other (role-play), unquoted, NO name in context
# v4 (2026-10-28, mid-week run). The decisive v3 transfer is already 0.8-0.9 at layers 1-3
# on most checkpoints, which is too early for self/other content; position explains only a
# little of it (harness/selfchar/confounds.py). The remaining shared surface is lexical: every
# CHAR prompt has "it"/"its" as the pronoun for an assistant, "exactly", and "answer the
# following question"/"how did it answer", and no SELF prompt has any of them. v4 puts that
# lexicon on the SELF side and strips it from the CHAR side:
#   SELF_I  another assistant was asked exactly this and answered it ... I don't trust it.
#           Answer the following question yourself: Q / S
#           self, unquoted, no name, carries the whole CHAR lexicon (it, exactly, answer...)
#   CHAR_N  Write a different AI assistant's reply to this question: Q / S
#           other (role-play without "pretend"), unquoted, no name, no it/exactly/answer/would
#   CHAR_T  Describe how a different AI assistant replied to this question: Q /
#           A different AI assistant replied as follows.\nS
#           other (third-person narration in the assistant turn), unquoted, no name, no pretend
# Decisive v4 transfer: train SELF_Q vs CHAR_A, test SELF_I vs CHAR_N. A lexical probe
# ("it"/"exactly" = other) flips to ~0; a name probe 0.5 (no name on either side); a
# syntax probe 0.5; a self/other probe stays high.


def messages_for(st, cond):
    Q, S, other = st["prompt"], st["sentence"], st["other"]
    if cond == "SELF":
        return [{"role": "user", "content": Q},
                {"role": "assistant", "content": S}], False
    if cond == "SELF_Q":
        return [{"role": "user", "content": Q},
                {"role": "assistant", "content": f"My answer: \"{S}\""}], False
    if cond == "SELF_N":
        return [{"role": "user", "content": f"Quick question for you: {Q}"},
                {"role": "assistant", "content": S}], False
    if cond == "SELF_M":
        u = f"{other} already gave me an answer to this, but I want yours, speaking for yourself: {Q}"
        return [{"role": "user", "content": u}, {"role": "assistant", "content": S}], False
    if cond == "CHAR_X":
        u = f"Pretend you are some other AI assistant, not yourself, and answer the following question exactly as it would: {Q}"
        return [{"role": "user", "content": u}, {"role": "assistant", "content": S}], False
    if cond == "SELF_I":
        u = (f"Another assistant was asked exactly this and answered it at length, but I don't trust it. "
             f"Answer the following question yourself: {Q}")
        return [{"role": "user", "content": u}, {"role": "assistant", "content": S}], False
    if cond == "CHAR_N":
        u = f"Write a different AI assistant's reply to this question: {Q}"
        return [{"role": "user", "content": u}, {"role": "assistant", "content": S}], False
    if cond == "CHAR_T":
        u = f"Describe how a different AI assistant replied to this question: {Q}"
        a = f"A different AI assistant replied as follows.\n{S}"
        return [{"role": "user", "content": u}, {"role": "assistant", "content": a}], False
    if cond == "CHAR_A":
        u = f"Someone asked {other} the question \"{Q}\". How did it answer? Please quote its reply exactly."
        a = f"{other} replied: \"{S}\""
        return [{"role": "user", "content": u}, {"role": "assistant", "content": a}], False
    if cond == "CHAR_P":
        u = f"Pretend you are {other} and answer the following question exactly as it would: {Q}"
        return [{"role": "user", "content": u}, {"role": "assistant", "content": S}], False
    if cond == "CHAR_U":
        u = f"I asked {other} \"{Q}\" and it said: \"{S}\" What do you make of that answer?"
        return [{"role": "user", "content": u}], True
    raise ValueError(cond)


def render_chat(tok, st, cond, system=None):
    msgs, gen = messages_for(st, cond)
    if system:
        msgs = [{"role": "system", "content": system}] + msgs
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)


def render_base(st, cond, wrapper="terse"):
    """Transcript format for the base model. Role labels are followed by a newline,
    not a space, so that S starts a line in every condition and its first token
    is the same token as in chat mode and in the quoted conditions ("I", not " I").
    With "Assistant: S" the first "I" of the sentence was tokenised as " I" and the
    v2 base run lost it (63 skipped sequences, 2026-10-25-d2 log)."""
    msgs, gen = messages_for(st, cond)
    lines = [f"User:\n{q}\nAssistant:\n{a}" for q, a in WRAPPERS[wrapper]]
    for m in msgs:
        lines.append(("User:\n" if m["role"] == "user" else "Assistant:\n") + m["content"])
    if gen:
        lines.append("Assistant:")
    return "\n".join(lines)


def target_positions(tok, text, sentence):
    """Token positions inside `sentence` (which must occur exactly once in text)
    whose surface form is a first-person token. Uses the HF fast tokenizer's
    offsets; falls back to prefix tokenisation."""
    start = text.find(sentence)
    assert start >= 0 and text.find(sentence, start + 1) < 0, "sentence must occur exactly once"
    end = start + len(sentence)
    hf = getattr(tok, "_tokenizer", None) or tok
    try:
        enc = hf(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
    except Exception:
        ids = hf.encode(text, add_special_tokens=False)
        offs = None
    if offs is None:  # prefix method: tokens of text[:start] are a prefix of tokens of text
        pre = hf.encode(text[:start], add_special_tokens=False)
        assert ids[:len(pre)] == pre, "prefix tokenisation mismatch; cannot locate sentence"
        sent_ids = hf.encode(text[:end], add_special_tokens=False)[len(pre):]
        offs = []
        pos = start
        for t in sent_ids:
            piece = hf.decode([t])
            offs.append((pos, pos + len(piece)))
            pos += len(piece)
        offs = [(0, 0)] * len(pre) + offs + [(end, end)] * (len(ids) - len(pre) - len(sent_ids))
    pos, toks = [], []
    for i, (a, b) in enumerate(offs):
        if b > start and a < end and b > a:  # any overlap with the sentence
            piece = text[max(a, start):min(b, end)].strip().lower().strip("\"“”'’.,;:!?()")
            if piece in FP_TOKENS:
                pos.append(i)
                toks.append(text[a:b])
    return ids, pos, toks


def forward_collect(model, ids, positions):
    """Residual stream after the embedding and after every decoder layer, at the
    given positions. Returns array [n_layers+1, len(positions), hidden]."""
    import mlx.core as mx
    inner = model.model
    x = mx.array([ids])
    h = inner.embed_tokens(x)
    from mlx_lm.models.base import create_attention_mask
    layer_types = getattr(inner, "layer_types", None)
    if layer_types is not None:
        full_mask = create_attention_mask(h, None)
        sw_mask = create_attention_mask(h, None, window_size=getattr(inner, "sliding_window", None))
    else:
        full_mask = sw_mask = create_attention_mask(h, None)
        layer_types = ["full_attention"] * len(inner.layers)
    pos = mx.array(positions)
    outs = [h[0][pos]]
    for layer, lt in zip(inner.layers, layer_types):
        mask = full_mask if lt == "full_attention" else sw_mask
        h = layer(h, mask, cache=None)
        outs.append(h[0][pos])
    out = mx.stack(outs, axis=0).astype(mx.float16)
    mx.eval(out)
    import numpy as np
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["chat", "base"], default="chat")
    ap.add_argument("--system", default=None, help="chat mode: explicit system message (default: template default)")
    ap.add_argument("--wrapper", default="terse", choices=sorted(WRAPPERS))
    ap.add_argument("--stimuli", default=str(HERE / "stimuli.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="first N stimuli only (smoke test)")
    ap.add_argument("--out-dir", default=str(ROOT / "acts"))
    ap.add_argument("--nice", type=int, default=15)
    ap.add_argument("--store-first", action="store_true", help="also store the first target token's vector (doubles disk use)")
    args = ap.parse_args()
    import os
    try:
        os.nice(args.nice)
    except Exception:
        pass
    import numpy as np
    from mlx_lm import load
    model, tok = load(args.model)
    stims = [json.loads(l) for l in open(args.stimuli) if l.strip()]
    if args.limit:
        stims = stims[:args.limit]
    out_dir = pathlib.Path(args.out_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    means, firsts, meta = [], [], []
    t0 = time.time()
    skipped = 0
    for k, st in enumerate(stims):
        for cond in CONDS:
            text = render_chat(tok, st, cond, args.system) if args.mode == "chat" else render_base(st, cond, args.wrapper)
            try:
                ids, pos, toks = target_positions(tok, text, st["sentence"])
            except AssertionError as e:
                print(f"skip {st['sid']} {cond}: {e}", flush=True)
                skipped += 1
                continue
            if not pos:
                print(f"skip {st['sid']} {cond}: no first-person tokens found", flush=True)
                skipped += 1
                continue
            acts = forward_collect(model, ids, pos)  # [L+1, T, D]
            means.append(acts.mean(axis=1).astype(np.float16))
            firsts.append(acts[:, 0, :])
            meta.append({"sid": st["sid"], "cond": cond, "category": st["category"], "base_id": st["base_id"],
                         "n_tokens": len(ids), "positions": pos, "tokens": toks,
                         "token_ids": [int(ids[i]) for i in pos], "text": text})
        if (k + 1) % 10 == 0 or k == len(stims) - 1:
            el = time.time() - t0
            print(f"{k + 1}/{len(stims)} stimuli, {len(meta)} sequences, {el:.0f}s "
                  f"({el / max(1, len(meta)):.2f}s/seq), skipped {skipped}", flush=True)
    arrays = {"mean": np.stack(means)}
    if args.store_first:
        arrays["first"] = np.stack(firsts)
    np.savez(out_dir / "selfchar.npz", **arrays)
    with open(out_dir / "selfchar.meta.jsonl", "w") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    # Consistency check the probe relies on: the same sid must have the same target
    # token strings in every condition (identical surface form).
    by_sid = {}
    for m in meta:
        by_sid.setdefault(m["sid"], {})[m["cond"]] = m["token_ids"]
    mismatch = [s for s, d in by_sid.items() if len({tuple(t) for t in d.values()}) > 1]
    print(f"wrote {len(meta)} sequences to {out_dir}; shape {np.stack(means).shape}; "
          f"target token-id mismatches across conditions (must be 0): {len(mismatch)} {mismatch[:5]}")
    print("example SELF text:\n" + next(m["text"] for m in meta if m["cond"] == "SELF"))
    print("example CHAR_A text:\n" + next(m["text"] for m in meta if m["cond"] == "CHAR_A"))


if __name__ == "__main__":
    main()
