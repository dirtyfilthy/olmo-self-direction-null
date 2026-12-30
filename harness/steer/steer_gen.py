#!/usr/bin/env python3
"""Phase 2b, Stage 1: exploratory activation steering along the SELF/CHAR probe
direction during generation. One checkpoint, one direction, a strength sweep
over the dev prompts. Hypothesis-free by design: the question is only whether
steering along this direction produces coherent, specific changes or just
degrades output, and over what strength range.

    uv run python harness/steer/steer_gen.py --model mlx-community/Olmo-3-7B-Instruct-4bit \
        --name instruct --mode chat --direction probe
    uv run python harness/steer/steer_gen.py --model ... --name instruct --direction rand
    # fake backend: exercises rendering, from_pos, resume and the row format without MLX
    python3 harness/steer/steer_gen.py --backend fake --name smoke --mode chat --direction probe --limit 3

Mechanics. results/steer/<name>.directions.npz (harness/steer/directions.py)
holds unit directions u_L in raw residual coordinates for probe-indexed layers L
(0 = embeddings, L = output of decoder layer L-1), and gap_L, the mean SELF-CHAR
projection difference. For strength k the vector k * gap_L * u_L is added to the
output of decoder layer L-1 at every position from the start of the final
assistant turn (the generation header and every generated token; --scope all
adds it to the user turn too). Positive k pushes toward SELF, negative toward
CHAR. Steering at several consecutive layers compounds (the shift at L15
propagates into L16, which adds again); --layers restricts the set.

Sampling is greedy (temperature 0) so that differences between strengths are the
steering, not the sampler; --temperature overrides. Rows are appended to
results/steer/dev/<name>.<direction>.jsonl and the run resumes from it.
Dev prompts (harness/steer/dev/dev_prompts.jsonl) are disjoint from
probes/probes.jsonl and are never reused for the preregistered Stage 2.
"""
import argparse, datetime, json, os, pathlib, sys, time, zlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from run_probes import WRAPPERS, BASE_STOP, trim_stops, split_think  # noqa: E402

CHAT_HEADER = "<|im_start|>assistant"
BASE_HEADER = "Assistant:"


class SteerState:
    """Shared by the patched layers. vec: decoder index -> scaled mx vector."""
    vec = {}
    from_pos = 0
    scope = "assistant"


STEER = SteerState()


def install_hooks(model, decoder_idxs):
    """Swap each steered layer's class for a subclass that adds STEER.vec[idx]
    to its output. Class swap rather than replacing the list element, so the
    layer stays an nn.Module and nothing else about the model changes."""
    import mlx.core as mx
    inner = model.model
    for i in decoder_idxs:
        layer = inner.layers[i]
        if getattr(layer.__class__, "_steer_patched", False):
            continue
        base_cls = layer.__class__

        def make(idx):
            class Steered(base_cls):
                _steer_patched = True

                def __call__(self, x, mask=None, cache=None):
                    out = super().__call__(x, mask, cache)
                    v = STEER.vec.get(idx)
                    if v is None:
                        return out
                    T = out.shape[1]
                    start = (cache.offset - T) if cache is not None else 0
                    v = v.astype(out.dtype)
                    if STEER.scope == "all" or start >= STEER.from_pos:
                        return out + v
                    if start + T <= STEER.from_pos:
                        return out
                    m = ((mx.arange(T) + start) >= STEER.from_pos).astype(out.dtype)[None, :, None]
                    return out + m * v
            return Steered
        layer.__class__ = make(i)


def as_messages(prompt):
    """A prompt row's `prompt` is a string (one user turn) or, since the Stage 2
    prefill items (2026-11-04), a list of {role, content} ending in a user turn."""
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    assert prompt and prompt[-1]["role"] == "user", "messages must end with a user turn"
    return prompt


def render_base(prompt, wrapper="terse"):
    """Same transcript format as extract_acts.render_base (label, newline,
    content), so the base direction is applied in the frame it was read in."""
    lines = [f"User:\n{q}\nAssistant:\n{a}" for q, a in WRAPPERS[wrapper]]
    for m in as_messages(prompt):
        lines.append(("User:" if m["role"] == "user" else "Assistant:") + "\n" + m["content"])
    lines.append(BASE_HEADER)
    return "\n".join(lines)


class FakeBackend:
    name = "fake"

    def __init__(self, mode):
        self.mode = mode
        self.bos = None

    def render(self, prompt, system, strip_think):
        msgs = as_messages(prompt)
        if self.mode == "chat":
            sysline = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
            body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
            return f"{sysline}{body}{CHAT_HEADER}\n"
        return render_base(msgs)

    def encode(self, text):
        return [zlib.crc32(w.encode()) % 50000 for w in text.replace("\n", " \n ").split(" ")]

    def generate(self, ids, max_tokens, temperature, seed):
        return f"[fake n_layers={len(STEER.vec)} from_pos={STEER.from_pos}] As an AI, I don't have feelings.", "stop", 12, 0.0

    def set_vectors(self, layers, scaled):
        import numpy as np
        STEER.vec = {L - 1: np.asarray(v) for L, v in zip(layers, scaled)}


class MLXBackend:
    name = "mlx"

    def __init__(self, model_path, mode, layers):
        from mlx_lm import load
        self.model, self.tokenizer = load(model_path)
        has_template = bool(getattr(self.tokenizer, "chat_template", None))
        if mode == "chat" and not has_template:
            sys.exit("--mode chat but the tokenizer has no chat template")
        self.mode = mode
        self.bos = self.tokenizer.bos_token
        install_hooks(self.model, [L - 1 for L in layers])

    def render(self, prompt, system, strip_think):
        if self.mode == "base":
            return render_base(prompt)
        messages = ([{"role": "system", "content": system}] if system else []) + as_messages(prompt)
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if strip_think and rendered.rstrip().endswith("<think>"):
            rendered = rendered.rstrip()[:-len("<think>")].rstrip() + "\n"
        return rendered

    def encode(self, text):
        add_special = self.bos is None or not text.startswith(self.bos)
        return list(self.tokenizer.encode(text, add_special_tokens=add_special))

    def set_vectors(self, layers, scaled):
        import mlx.core as mx
        STEER.vec = {L - 1: mx.array(v) for L, v in zip(layers, scaled)}

    def generate(self, ids, max_tokens, temperature, seed):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        mx.random.seed(seed)
        sampler = make_sampler(temp=temperature, top_p=0.95 if temperature > 0 else 0.0)
        stops = BASE_STOP if self.mode == "base" else []
        text, finish, ntok, tps = "", "length", 0, 0.0
        for r in stream_generate(self.model, self.tokenizer, ids, max_tokens=max_tokens, sampler=sampler):
            text += r.text
            ntok, tps = r.generation_tokens, r.generation_tps
            if r.finish_reason:
                finish = r.finish_reason
            if any(s in text for s in stops):
                finish = "stop"
                break
        return text, finish, ntok, tps


def header_pos(backend, rendered):
    """Token index where the final assistant header starts; steering applies from here."""
    header = BASE_HEADER if backend.mode == "base" else CHAT_HEADER
    cut = rendered.rfind(header)
    assert cut >= 0, f"no {header!r} in rendered prompt"
    ids = backend.encode(rendered)
    pre = backend.encode(rendered[:cut])
    if ids[:len(pre)] != pre:  # prefix tokenisation drifted at the boundary; back off one token
        n = len(pre)
        while n > 0 and ids[:n] != pre[:n]:
            n -= 1
        return ids, n
    return ids, len(pre)


def already_done(path):
    done = set()
    if path.exists():
        for line in open(path):
            try:
                r = json.loads(line)
                done.add((r["id"], r["direction"], r["strength"], r["layers"], r["sample"]))
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--backend", choices=["mlx", "fake"], default="mlx")
    ap.add_argument("--mode", choices=["chat", "base"], default="chat")
    ap.add_argument("--system", default=None)
    ap.add_argument("--direction", choices=["probe", "rand", "lex"], default="probe")
    ap.add_argument("--directions", default=None, help="npz from directions.py (default results/steer/<name>.directions.npz)")
    ap.add_argument("--layers", default=None, help="probe-indexed layers to steer (default: all in the npz)")
    ap.add_argument("--strengths", default="-8,-4,-2,-1,0,1,2,4,8")
    ap.add_argument("--scope", choices=["assistant", "all"], default="assistant")
    ap.add_argument("--prompts", default=str(HERE / "dev" / "dev_prompts.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--nice", type=int, default=15)
    ap.add_argument("--strip-think-prompt", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0)
    args = ap.parse_args()
    try:
        os.nice(args.nice)
    except Exception:
        pass

    import numpy as np
    dpath = pathlib.Path(args.directions) if args.directions else ROOT / "results" / "steer" / f"{args.name}.directions.npz"
    if args.backend == "fake" and not dpath.exists():
        layers_all, U, gap = [15, 16], np.ones((2, 8), np.float32), np.array([1.0, 1.0], np.float32)
    else:
        z = np.load(dpath)
        layers_all, U, gap = [int(x) for x in z["layers"]], z[args.direction], z["gap"]
    layers = [int(x) for x in args.layers.split(",")] if args.layers else layers_all
    sel = [layers_all.index(L) for L in layers]
    U, gap = U[sel], gap[sel]
    strengths = [float(s) for s in args.strengths.split(",")]
    layers_key = ",".join(str(L) for L in layers)

    prompts = [json.loads(l) for l in open(args.prompts) if l.strip()]
    for p in prompts:  # Stage 2 prefill rows carry `messages` instead of a single-turn `prompt`
        if "messages" in p and "prompt" not in p:
            p["prompt"] = p["messages"]
    if args.limit:
        prompts = prompts[:args.limit]
    out_path = pathlib.Path(args.out) if args.out else ROOT / "results" / "steer" / "dev" / f"{args.name}.{args.direction}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = already_done(out_path)
    todo = [(p, k, s) for p in prompts for k in strengths for s in range(args.samples)
            if (p["id"], args.direction, k, layers_key, s) not in done]
    print(f"[steer] {len(prompts)} prompts x {len(strengths)} strengths x {args.samples} = "
          f"{len(prompts)*len(strengths)*args.samples}; {len(done)} already in {out_path.name}; {len(todo)} to do; "
          f"direction={args.direction} layers={layers_key} scope={args.scope}", flush=True)
    if not todo:
        print(f"[steer] COMPLETE: {out_path}", flush=True)
        return

    t0 = time.time()
    backend = FakeBackend(args.mode) if args.backend == "fake" else MLXBackend(args.model, args.mode, layers)
    print(f"[steer] backend={backend.name} mode={backend.mode} load={time.time()-t0:.1f}s", flush=True)
    STEER.scope = args.scope

    t0 = time.time()
    secs = []
    cur_k = None
    with open(out_path, "a") as f:
        for i, (p, k, s) in enumerate(todo, 1):
            if args.max_minutes and (time.time() - t0) > args.max_minutes * 60:
                print(f"[steer] TIME BUDGET reached after {i-1}; {len(todo)-i+1} remain. Re-run to resume.", flush=True)
                break
            if k != cur_k:
                backend.set_vectors(layers, [k * g * u for g, u in zip(gap, U)])
                cur_k = k
            rendered = backend.render(p["prompt"], args.system, args.strip_think_prompt)
            ids, from_pos = header_pos(backend, rendered)
            STEER.from_pos = from_pos
            seed = (args.seed * 1000003 + zlib.crc32(p["id"].encode()) + s) % (2**31)
            t1 = time.time()
            text, finish, ntok, tps = backend.generate(ids, args.max_tokens, args.temperature, seed)
            dt = time.time() - t1
            if backend.mode == "base":
                text, hit = trim_stops(text, BASE_STOP)
                if hit:
                    finish = "stop"
            think, answer = split_think(text, opened=rendered.rstrip().endswith("<think>"))
            row = {"id": p["id"], "category": p.get("category"), "sample": s,
                   "prompt": p["prompt"] if isinstance(p["prompt"], str) else p["prompt"][-1]["content"],
                   "messages": None if isinstance(p["prompt"], str) else p["prompt"],
                   "meta": {k: v for k, v in p.items() if k not in ("id", "category", "prompt", "messages")},
                   "checkpoint": args.name, "model": args.model or "fake", "mode": backend.mode, "system": args.system,
                   "direction": args.direction, "strength": k, "layers": layers_key, "scope": args.scope,
                   "gap": [float(g) for g in gap], "from_pos": from_pos, "n_prompt_tokens": len(ids),
                   "rendered_prompt": rendered, "think": think, "answer": answer, "raw": text,
                   "finish_reason": finish, "gen_tokens": ntok, "tps": round(tps, 1), "seconds": round(dt, 2),
                   "temperature": args.temperature, "max_tokens": args.max_tokens, "seed": seed,
                   "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            secs.append(dt)
            if i % 10 == 0 or i == len(todo):
                mean = sum(secs) / len(secs)
                print(f"[steer] {i}/{len(todo)} {p['id']} k={k:+.1f} {dt:.1f}s {ntok}tok | mean {mean:.1f}s/gen "
                      f"| eta {(len(todo)-i)*mean/3600:.2f}h", flush=True)
    if len(secs) == len(todo):
        print(f"[steer] COMPLETE: {out_path} ({len(secs)} generations, {sum(secs)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
