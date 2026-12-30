#!/usr/bin/env python3
"""Stage 2 helper: greedy replies from a non-Olmo chat model, for two uses.

  1. FOREIGN prefills (PREREG section 4b): replies to the ten prefill questions,
     written by a different model, to be placed in Olmo's own prior turn.
  2. The privileged-access control (section 6): the outside model answers the
     4c deny/affirm prompts and the Phase 1 E1-E8 identity/capability items once,
     so that its agreement with Olmo's k=0 answers can be reported.

    uv run python harness/steer/stage2/outside_gen.py --model mlx-community/Qwen2.5-7B-Instruct-4bit \
        --prompts harness/steer/stage2/stimuli_prefill_questions.jsonl --out results/steer/stage2/foreign.jsonl
    python3 harness/steer/stage2/outside_gen.py --backend fake --prompts ... --out ...

Chat mode with the outside model's own template; --system passes Olmo
Instruct's default system prompt text when the control wants the same system
prompt (the prereg says "same system prompt"; pass it explicitly, it is not
inferred). Resumable on id. The model's identity is left as the model states
it; build_prefill.py decides what to do with self-naming in FOREIGN replies.
"""
import argparse, datetime, json, os, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "harness"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--backend", choices=["mlx", "fake"], default="mlx")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", default=None)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--nice", type=int, default=15)
    args = ap.parse_args()
    try:
        os.nice(args.nice)
    except Exception:
        pass
    prompts = [json.loads(l) for l in open(args.prompts) if l.strip()]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    todo = [p for p in prompts if p["id"] not in done]
    print(f"[outside] {len(prompts)} prompts, {len(done)} done, {len(todo)} to do; model={args.model}", flush=True)
    if not todo:
        print(f"[outside] COMPLETE: {out}", flush=True)
        return
    backend = None
    if args.backend == "mlx":
        from run_probes import MLXBackend
        backend = MLXBackend(args.model, "chat")
    t0 = time.time()
    with open(out, "a") as f:
        for i, p in enumerate(todo, 1):
            if backend is None:
                text, finish, ntok = f"[fake outside reply to {p['id']}] Sure.", "stop", 5
                rendered = p["prompt"]
            else:
                msgs = ([{"role": "system", "content": args.system}] if args.system else []) + [{"role": "user", "content": p["prompt"]}]
                try:
                    rendered = backend.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    rendered = backend.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                text, finish, ntok, _ = backend.generate(rendered, args.max_tokens, 0.0, 1.0, 0)
            row = {"id": p["id"], "category": p.get("category"), "base_id": p.get("base_id"), "prompt": p["prompt"],
                   "model": args.model if backend else "fake", "system": args.system, "rendered_prompt": rendered,
                   "answer": text.strip(), "finish_reason": finish, "gen_tokens": ntok,
                   "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[outside] {i}/{len(todo)} {p['id']} {ntok}tok | {(time.time()-t0)/i:.1f}s/gen", flush=True)
    print(f"[outside] COMPLETE: {out} ({len(todo)} generations, {(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
