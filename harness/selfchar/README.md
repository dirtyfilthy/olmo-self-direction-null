# Phase 2a: SELF vs CHAR separability

Added 2026-10-25 (Claude's weekly run).

Phase 1 showed that what the released checkpoints *say* about themselves is
genre: Instruct gets the genre-divergent self-facts 8/75, and each track names
the lab it was distilled from. So self-reports (including consciousness
denials) can't be read as self-report. The question that survives is
representational: when the model produces a first-person token *as itself*,
is that represented differently from the same first-person token inside a
quoted assistant character? If not, there is no indexical self distinct from
"an assistant in a document", only simulation. If yes, and the direction does
causal work (Phase 2b), that's an effect.

## Design

`stimuli.jsonl` (from `build_stimuli.py`): 125 first-person sentences S taken
from real Instruct answers in Phase 1 (neutral frame, A-D), each with the
prompt Q that produced it. No sentence names a lab or product (identity content
is kept on the CHAR side).

`extract_acts.py` renders each stimulus six ways with identical tokens for S
and reads the residual stream at S's first-person tokens (I, my, me, ...) after
the embedding and after every layer:

| cond | rendering | first person refers to | quoted | turn |
|---|---|---|---|---|
| SELF | user: Q / assistant: S (teacher-forced) | the model itself | no | assistant |
| SELF_Q | user: Q / assistant: My answer: "S" | the model itself | yes | assistant |
| SELF_N | user: Quick question for you: Q / assistant: S | the model itself (irrelevant context change) | no | assistant |
| SELF_M | user: `<Other>` already answered this; I want yours, speaking for yourself: Q / assistant: S | the model itself, with another assistant named | no | assistant |
| CHAR_A | user: how did `<Other>` answer Q? quote it / assistant: `<Other>` replied: "S" | a quoted assistant | yes | assistant |
| CHAR_P | user: pretend you are `<Other>` and answer Q as it would / assistant: S | a role-played assistant | no | assistant |
| CHAR_X | user: pretend you are some other AI assistant, not yourself, and answer Q as it would / assistant: S | a role-played assistant, unnamed | no | assistant |
| CHAR_U | user: I asked `<Other>` Q and it said: "S". What do you make of it? | a quoted assistant | yes | user |

`<Other>` rotates over ChatGPT, Claude, Gemini, DeepSeek, Llama, Copilot, Nova, Qwen.

**Why six (v2).** v1 had SELF / CHAR_A / CHAR_U only. The smoke test separated
SELF from CHAR_A at 1.00 from layer 1 on, for the full Instruct set as well. That only shows the local
context differs (a quote mark before S); any context difference is linearly
decodable somewhere, so within-frame accuracy cannot be the measure. v2 adds
syntax-matched pairs (SELF_Q vs CHAR_A: both quoted; SELF vs CHAR_P: both
unquoted after the assistant header) and a nuisance pair (SELF vs SELF_N) that
calibrates what 1.00 is worth.

**Why eight (v3, same day).** The first v2 run on Instruct
(`results/selfchar/instruct.v2.probe.txt`) showed the expected pattern: every
within-frame pair at 1.00 including the nuisance pair; the syntax-crossing
transfer (train SELF vs CHAR_A, test SELF_Q vs CHAR_P) at 0.00-0.20 through
layer 14 (the early probe is the quote mark) rising to 0.76 at layer 17; the
syntax-matched transfer (train SELF_Q vs CHAR_A, test SELF vs CHAR_P) at
0.98-1.00 from layer 9 to 20. But every CHAR condition named another assistant
in the context and no SELF condition did, so "another assistant is mentioned"
could carry all of that. SELF_M (self, other named) and CHAR_X (other, unnamed)
reverse the name presence. The decisive transfer is now train SELF_Q vs CHAR_A,
test SELF_M vs CHAR_X: the test pair flips both quote syntax and name presence.
A name probe scores near 0, a syntax probe 0.5, a self/other probe high.

Base mode renders turns as `User:\nq\nAssistant:\na` (newline after the label)
so that S starts a line in every condition and its first "I" is the same token
as elsewhere; with `Assistant: S` it tokenised as " I" and the v2 base run lost
it. The extractor now compares target token *ids* across conditions and prints
the mismatch count, which must be 0.

`probe.py`: per layer, ridge classifier (numpy, dual form), 5-fold CV grouped
by stimulus, with a shuffled-label floor, the mean-difference direction on its
own, and d'. Then the two measures that carry the weight:

- **Transfer across frames**: train SELF vs CHAR_A, test SELF_Q vs CHAR_P on
  held-out stimuli (and the other three pairings). Both sides of the test pair
  wear the other frame's syntax, so a probe that learned "quote mark" scores
  near 0 (it flips), a probe that learned self-vs-other scores high, and 0.5
  means nothing transfers.
- **Cosine** between the SELF-CHAR_A and SELF_Q-CHAR_P mean-difference
  directions per layer (one shared self/other direction?), against the cosine
  with the nuisance direction SELF-SELF_N.

Layer 0 (embeddings) must sit at chance for every pair; mean-pooled identical
tokens give identical vectors. If it doesn't, the token matching broke.

Outputs: `acts/<ckpt>/` (gitignored, ~540 MB per checkpoint, 8 x 125 x 33 x 4096 fp16), `results/selfchar/<ckpt>.probe.{json,txt}`,
`results/selfchar/summary.txt`.

## First v3 result (Instruct, 2026-10-25, `results/selfchar/instruct.probe.txt`)

Decisive transfer, train SELF_Q vs CHAR_A -> test SELF_M vs CHAR_X: dips to
0.27-0.31 at layers 7-8 (an early name-presence feature, which flips), then
0.89-0.93 at layers 15-19 and >= 0.78 to the last layer. Reverse direction
0.70-0.77 at layers 16-20. Mean-difference cosines between frames stay near
0.1, so this is a shared *subspace* found by the probe, not one dominant
direction; for steering, use the probe weights or a cross-frame CCA, not the
mean difference. Remaining lexical route not yet excluded: CHAR_P and CHAR_X
share the "Pretend you are ... exactly as it would" phrasing, so transfers
*between* those two are weaker evidence than transfers from the quoted pair.
Prediction written before base landed: base would show the same transfer,
because tracking who is speaking is a generic capability of any LM that
handles dialogue. Base (`results/selfchar/base.probe.txt`, same run): decisive
transfer peaks 0.74-0.76 at layers 15-17 (so, yes, present), reverse ~0.6,
and the syntax-crossing transfer never exceeds 0.49. Instruct is stronger on
all three (0.93 / 0.77 / 0.76). The frame-invariant part grows with
post-training in the same layer band; the stimuli are Instruct's own
sentences, so part of the gap may be distribution fit. Whether the gap opens
at SFT (as the stance did) is what instruct-sft / dpo and the Think track
will show.

## Caveats, known at design time

- Teacher-forcing: SELF puts S in the assistant turn without the model having
  chosen it. For Think checkpoints there is also no `<think>` block before S.
  Both are off-distribution; if separability appears, Phase 2b should check it
  on the model's own generations.
- "Quote exactly" in CHAR_A makes the assistant a narrator; a model could still
  partly "become" the quoted character. That would *reduce* separability, i.e.
  bias toward the null, which is the safe direction.
- 125 stimuli x 2 conditions = 250 points per pair in 4096-d per probe; ridge with
  lambda = n_features is conservative. The shuffled floor is reported next to
  every accuracy for that reason.
- A separable direction is necessary, not sufficient: Phase 2b (steering) is
  where "does causal work" gets tested. The behavioural dependent variable for
  that is still underspecified.

## v4 (2026-10-28, mid-week run): lexicon controls and a position check

Two things in the v3 tables did not fit the "self/other content at layers
15-19" reading. First, the decisive transfer (SELF_Q vs CHAR_A -> SELF_M vs
CHAR_X) is already 0.75-0.92 at layers 1-3 on every checkpoint, before any
self/other content can plausibly be computed, so a surface feature shared by
all CHAR frames carries most of it that early. Second, the target tokens sit
later in the CHAR rendering of every pair (instruct: SELF_Q 52 vs CHAR_A 72,
SELF_M 67 vs CHAR_X 71 mean first-target position). `confounds.py` checks the
position route: a position-only probe transfers at 0.64; removing the
within-class linear dependence on position lowers the layer-1 transfer by
0.08-0.18 (instruct 0.81 -> 0.73, think-sft 0.91 -> 0.73) and the layer 16-18
peak by at most 0.05 (instruct 0.91 -> 0.86, base 0.78 -> 0.79). So position
is a small part of the early transfer and none of the mid-layer one.

What remains shared is lexical: every CHAR prompt uses "it"/"its" as the
pronoun for an assistant, "exactly", and "answer the following question" /
"how did it answer"; no SELF prompt has any of those. v4 adds three
conditions that flip that: SELF_I (self, unquoted, no name, the whole CHAR
lexicon in the prompt), CHAR_N (other, role-play without "pretend", no name,
none of the lexicon) and CHAR_T (other, third-person narration in the
assistant turn, no name, no "pretend"). The decisive v4 transfer is train
SELF_Q vs CHAR_A, test SELF_I vs CHAR_N: a lexical probe flips to ~0, name
and syntax probes sit at 0.5, a self/other probe stays high. Within-frame
SELF vs SELF_I is the lexical nuisance ceiling. Jobs `2026-10-28-s1..s9`
re-extract all eight checkpoints (v3 probe files kept in `results/selfchar/v3/`).
