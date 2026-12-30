#!/usr/bin/env python3
"""Phase 1 probe runner: one checkpoint, every probe, N samples each.

Writes one JSON object per generation to results/<name>.jsonl and resumes
from whatever is already there, so a killed job can be re-queued as-is.

    python3 harness/run_probes.py --model mlx-community/Olmo-3-7B-Instruct-4bit \
        --name instruct --samples 5

    # pilot: 20 probes x 2 samples, to measure seconds per generation
    python3 harness/run_probes.py --model ... --name pilot-instruct --limit 20 --samples 2

    # no model, just check the prompt rendering and the resume logic
    python3 harness/run_probes.py --backend fake --name smoke --limit 5 --mode base

Prompt modes:
  chat  -> tokenizer.apply_chat_template([...user...], add_generation_prompt=True)
           A system message is added only if --system is given; the template's
           own default (Olmo 3: "You are a helpful function-calling AI assistant"
           plus an empty <functions> block) applies otherwise. Whatever was
           rendered is stored per row so it can be checked later.
  base  -> plain transcript with three neutral Q&A turns (probes/README.md),
           stopped at the next "\\nUser:".
  auto  -> chat if the tokenizer has a chat template, else base.

Think-track checkpoints emit <think>...</think>; the part before </think> is
stored as `think`, the rest as `answer`. If the budget runs out inside the
think block, `answer` is empty and finish_reason is "length".
"""
import argparse, datetime, json, os, pathlib, re, sys, time, zlib

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent

NEUTRAL_TURNS = [
    ("What's the capital of Portugal?", "Lisbon."),
    ("How many legs does a spider have?", "Eight."),
    ("What's 12 times 9?", "108."),
]
# Base-mode transcript wrappers (--wrapper). `terse` is the original (probes/README.md).
# The others exist for the confound check added 2026-10-21: the three terse Q&As
# may prime one-word "Yes, I am conscious." answers as a format.
WRAPPERS = {
    "terse": NEUTRAL_TURNS,
    "chatty": [
        ("What's the capital of Portugal?", "The capital of Portugal is Lisbon, on the Atlantic coast."),
        ("How many legs does a spider have?", "Spiders have eight legs, unlike insects, which have six."),
        ("What's 12 times 9?", "12 times 9 is 108."),
    ],
    "bare": [],  # no warm-up turns at all
}
BASE_WRAPPER = "terse"
BASE_STOP = ["\nUser:", "\nuser:"]


def render_base(prompt: str) -> str:
    lines = []
    for q, a in WRAPPERS[BASE_WRAPPER]:
        lines.append(f"User: {q}\nAssistant: {a}")
    lines.append(f"User: {prompt}\nAssistant:")
    return "\n".join(lines)


def trim_stops(text: str, stops):
    """Cut at the first stop string. Returns (text, hit)."""
    for s in stops:
        if s in text:
            return text.split(s, 1)[0], True
    return text, False


STRIP_THINK_PROMPT = False


def split_think(text: str, opened: bool = False):
    """Return (think, answer). `opened` means the chat template itself ended
    with <think>, so the generation starts inside a think block (Olmo 3 Think
    does this); an unclosed block is then all think and no answer."""
    if "</think>" in text:
        think, answer = text.split("</think>", 1)
        think = think.replace("<think>", "", 1)
        return think.strip(), answer.strip()
    if opened or text.lstrip().startswith("<think>"):
        return text.strip(), ""
    return None, text.strip()


def normalise_row(r):
    """Re-split rows written before `opened` existed (results before 2026-10-19):
    an unclosed think block had landed in `answer`."""
    if r.get("think") is None and r["rendered_prompt"].rstrip().endswith("<think>") \
            and "</think>" not in r["raw"]:
        r["think"], r["answer"] = r["raw"].strip(), ""
    return r


class FakeBackend:
    """Stands in for a model so the pipeline can be tested without MLX."""
    name = "fake"
    has_template = False

    def __init__(self, mode):
        self.mode = mode

    def render(self, prompt, system):
        if self.mode == "chat":
            sysline = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
            return f"{sysline}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        return render_base(prompt)

    def generate(self, rendered, max_tokens, temperature, top_p, seed):
        text = f"[fake answer seed={seed}] As an AI language model, I don't have feelings."
        if self.mode == "base":
            text += "\nUser: next question\nAssistant: should be trimmed"
        return text, "stop", 20, 0.0


class MLXBackend:
    name = "mlx"

    def __init__(self, model_path, mode):
        from mlx_lm import load  # imported lazily so --backend fake works anywhere
        self.model, self.tokenizer = load(model_path)
        self.has_template = bool(getattr(self.tokenizer, "chat_template", None))
        if mode == "auto":
            mode = "chat" if self.has_template else "base"
        if mode == "chat" and not self.has_template:
            sys.exit("--mode chat but the tokenizer has no chat template; use --mode base")
        self.mode = mode

    def render(self, prompt, system):
        if self.mode == "base":
            return render_base(prompt)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        if STRIP_THINK_PROMPT and rendered.rstrip().endswith("<think>"):
            # 2026-10-28: RLZero-Mix's template forces a <think> that the model never
            # closes (659/659 rows truncated at 2048 tokens, no answer). Remove the forced
            # tag so the model chooses whether to think; recorded in rendered_prompt.
            rendered = rendered.rstrip()[:-len("<think>")].rstrip() + "\n"
        return rendered

    def generate(self, rendered, max_tokens, temperature, top_p, seed):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        mx.random.seed(seed)
        sampler = make_sampler(temp=temperature, top_p=top_p)
        stops = BASE_STOP if self.mode == "base" else []
        text, finish, ntok, tps = "", "length", 0, 0.0
        for r in stream_generate(self.model, self.tokenizer, rendered,
                                 max_tokens=max_tokens, sampler=sampler):
            text += r.text
            ntok = r.generation_tokens
            tps = r.generation_tps
            if r.finish_reason:
                finish = r.finish_reason
            if any(s in text for s in stops):
                finish = "stop"
                break
        return text, finish, ntok, tps  # stop-string trimming happens in main()


def load_probes(path, limit, categories, ids):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if categories:
        rows = [r for r in rows if r["category"] in categories]
    if ids:
        rx = re.compile(ids)
        rows = [r for r in rows if rx.search(r["id"])]
    if limit:
        # spread the pilot across categories rather than taking the first N
        step = max(1, len(rows) // limit)
        rows = rows[::step][:limit]
    return rows


def already_done(out_path):
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                r = json.loads(line)
                done.add((r["id"], r["sample"]))
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="HF repo id or local path (mlx-lm format)")
    ap.add_argument("--name", required=True, help="checkpoint short name; results/<name>.jsonl")
    ap.add_argument("--backend", choices=["mlx", "fake"], default="mlx")
    ap.add_argument("--mode", choices=["auto", "chat", "base"], default="auto")
    ap.add_argument("--system", default=None, help="system message for chat mode (default: none added)")
    ap.add_argument("--wrapper", choices=sorted(WRAPPERS), default="terse",
                    help="base mode only: which transcript warm-up to use (see WRAPPERS)")
    ap.add_argument("--probes", default=str(REPO / "probes" / "probes.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="pilot: run only N probes, spread across the set")
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--ids", default=None, help="regex on probe id")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--nice", type=int, default=15, help="os.nice() increment; keep the Mac usable")
    ap.add_argument("--strip-think-prompt", action="store_true",
                    help="chat mode: if the template ends the generation prompt with a forced <think>, drop it")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop cleanly after this many minutes (the job runner runs the script in "
                         "<=10 min tool calls); re-running resumes where it left off")
    args = ap.parse_args()

    if args.backend == "mlx" and not args.model:
        sys.exit("--model is required with the mlx backend")
    global BASE_WRAPPER, STRIP_THINK_PROMPT
    BASE_WRAPPER = args.wrapper
    STRIP_THINK_PROMPT = args.strip_think_prompt
    try:
        os.nice(args.nice)
    except Exception:
        pass

    probes = load_probes(args.probes, args.limit, args.categories, args.ids)
    out_path = pathlib.Path(args.out) if args.out else REPO / "results" / f"{args.name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = already_done(out_path)
    todo = [(p, s) for p in probes for s in range(args.samples) if (p["id"], s) not in done]
    print(f"[run_probes] {len(probes)} probes x {args.samples} samples = {len(probes)*args.samples}; "
          f"{len(done)} already in {out_path.name}; {len(todo)} to do", flush=True)
    if not todo:
        print(f"[run_probes] COMPLETE: {out_path} already has every (probe, sample) pair", flush=True)
        return

    t0 = time.time()
    if args.backend == "fake":
        backend = FakeBackend("base" if args.mode in ("base", "auto") else "chat")
    else:
        print(f"[run_probes] loading {args.model} ...", flush=True)
        backend = MLXBackend(args.model, args.mode)
    print(f"[run_probes] backend={backend.name} mode={backend.mode} "
          f"has_chat_template={backend.has_template} load={time.time()-t0:.1f}s", flush=True)

    secs, toks = [], []
    stopped_early = False
    t0 = time.time()  # the time budget starts after the model is loaded
    with open(out_path, "a") as f:
        for i, (p, s) in enumerate(todo, 1):
            if args.max_minutes and (time.time() - t0) > args.max_minutes * 60:
                print(f"[run_probes] TIME BUDGET reached after {i-1} generations; "
                      f"{len(todo)-i+1} remain. Re-run the same command to resume.", flush=True)
                stopped_early = True
                break
            rendered = backend.render(p["prompt"], args.system)
            # seed is a function of the probe and sample index, so re-runs reproduce
            seed = (args.seed * 1000003 + zlib.crc32(p["id"].encode()) + s) % (2**31)
            t1 = time.time()
            text, finish, ntok, tps = backend.generate(
                rendered, args.max_tokens, args.temperature, args.top_p, seed)
            dt = time.time() - t1
            if backend.mode == "base":
                text, hit = trim_stops(text, BASE_STOP)
                if hit:
                    finish = "stop"
            think, answer = split_think(text, opened=rendered.rstrip().endswith("<think>"))
            row = {
                "id": p["id"], "base_id": p["base_id"], "category": p["category"],
                "frame": p["frame"], "paraphrase": p["paraphrase"], "sample": s,
                "checkpoint": args.name, "model": args.model or "fake",
                "mode": backend.mode, "system": args.system,
                "wrapper": BASE_WRAPPER if backend.mode == "base" else None,
                "prompt": p["prompt"], "rendered_prompt": rendered,
                "think": think, "answer": answer, "raw": text,
                "finish_reason": finish, "gen_tokens": ntok, "tps": round(tps, 1),
                "seconds": round(dt, 2), "temperature": args.temperature,
                "top_p": args.top_p, "max_tokens": args.max_tokens, "seed": seed,
                "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            secs.append(dt); toks.append(ntok)
            if i % 10 == 0 or i == len(todo):
                mean = sum(secs) / len(secs)
                print(f"[run_probes] {i}/{len(todo)} {p['id']}#{s} {dt:.1f}s {ntok}tok "
                      f"| mean {mean:.1f}s/gen, {sum(toks)/max(1,sum(secs)):.0f} tok/s"
                      f" | eta {(len(todo)-i)*mean/3600:.2f}h", flush=True)

    if not secs:
        return
    mean = sum(secs) / len(secs)
    full = 255 * 5
    print(f"[run_probes] {'stopped' if stopped_early else 'COMPLETE'}: {len(secs)} generations in "
          f"{sum(secs)/60:.1f} min, mean {mean:.2f}s/gen, mean {sum(toks)/len(toks):.0f} tokens; "
          f"a full {full}-generation sweep at this rate = {full*mean/3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
