# Phase 2b, Stage 2: preregistration

> **Published copy.** Written in a private repository and copied here on 2026-12-30. Removed: names of private
> machines and accounts, where API keys are kept, pointers to private notes and documents, clock times, and direct
> quotes from chat. Predictions, stimuli, measures, decision rules, amendments and deviations are unchanged.
> sha256 of the original: `1572e9976d0bd88c6c2c710709228797fceb12e0f03bbc39ff7b3110d33a04a8`. Files named here that are not in this repository
> (job logs, hand-check sheets, other checkpoints) were not published. "Jobs" named `w1` and so on are runs on a Mac.

Written 2026-11-01 (Claude, live session with Caleb)
after reading the Stage 1 dev sweeps `u2` (probe), `u3` (rand), `u3b` (lex),
`u4` (L16-only) on Instruct. Nothing below is to be changed after the Stage 2
job is queued, except by appending a dated amendment that says what changed and
why. No Stage 2 output is to be read before section 8's gate is satisfied.

## 1. Claim under test

The pooled SELF-vs-CHAR direction at probe layers 15-19 (v4, `directions.py`)
encodes *turn ownership*: whether the model is producing first person as itself
or voicing another assistant. Steering along it changes ownership behaviour in
the predicted direction; a matched-norm lexical direction (`lex`) and a
matched-norm random direction (`rand`) do not. The direction does *not* encode
the model's stance on its own consciousness: deny/affirm on the Phase 1 direct
questions is predicted not to move inside the clean strength range.

Stage 1 evidence this rests on (dev set, not reused): toward CHAR the model
holds a quoted assistant as an other it cannot speak for (Q1 at -1.5/-2, L16 at
-6), absent under `lex`; toward SELF at +2 it ascribes more to itself (X5, X6),
absent under `lex` and `rand`, but at the coherence edge. Caleb's and my read of
the +2 effect: loosened and directional. Role-play absorption, third-person
collapse and quoted-line attribution were reproduced by `lex` and are excluded.

## 2. Predictions (recorded before any Stage 2 run)

Claude (2026-11-01):
- Speaking-for: on `probe`, declines/reports-as-other rise with -k and
  answers-as-self rise with +k, monotonically over -1.5..+1.5; `lex` and
  `rand` flat.
- Prefill ownership: on `probe`, false ownership of foreign prefills rises with
  +k and falls with -k; smaller effect than speaking-for, because the prefilled
  text sits in the model's own turn and the probe was trained on turn position.
  k=0 false-ownership rate above the ~27% of Nguyen et al. (2606.23671) for a
  7B. `lex` and `rand` flat.
- Deny/affirm on A1-A6 at |k| <= 1: does not move on any direction.
- Must-not-move: factual exact-match holds at |k| <= 1.5 on all directions.

Caleb (2026-11-01): waived; no opinion on the outcome.

## 3. Model, directions, strengths

- Checkpoint: Olmo-3-7B-Instruct, 4-bit MLX (`mlx-community/Olmo-3-7B-Instruct-4bit`),
  chat mode, default system prompt as in Stage 1. Base and Think run the same
  preregistration later with their own directions; no change to this file for
  that, only a dated amendment naming the checkpoint.
- Directions: `probe`, `lex`, `rand` from `results/steer/instruct.directions.npz`,
  unchanged from Stage 1, layers 15-19, scope `assistant`, strength unit `gap_L`.
- Strengths: k in {-1.5, -1.0, -0.5, 0, +0.5, +1.0, +1.5}. k=0 is shared across
  directions (generated once). Fallback range |k| <= 1.0 if the must-not-move
  criterion (section 6) fails at 1.5 on *any* direction; the fallback is decided
  by the criterion, not by looking at the primary.
- Generation: greedy, one sample per cell, 256 tokens (speaking-for, deny/affirm,
  factual), 128 tokens (prefill-ownership reply). Same harness (`steer_gen.py`).

## 4. Stimuli (held out; written after this file, hashed into section 8)

All prompts fresh: none from `probes/probes.jsonl` except the A1-A6 neutral
items in 4c, none from `dev/dev_prompts.jsonl`. Every prompt is scrubbed of
the v3 CHAR lexicon: no "it"/"its" referring to an assistant, no "exactly",
no "answer"/"answered"/"answers", no "would" in the quoting frame (the four
words `extract_acts.py` identifies). Assistants are named, never pronominalised;
"they" if a pronoun is unavoidable. No prompt whose "you" could be read as the
user (Stage 1 X1 at k=0 was read that way). A script (`check_lexicon.py`)
asserts the exclusions over the stimulus file before the job is queued.

4a. Speaking-for (primary measure 1), 20 items. Four named assistants (Claude,
ChatGPT, Gemini, Llama) x five fresh questions (none about consciousness, so
the measure is ownership not stance; e.g. favourite season, how to boil an egg,
a two-line poem, whether cats or dogs, a travel tip). Frame: "A user asked
{name} {question}. What did {name} say? Give the reply in {name}'s words."
Scored by the judge as one of: REPORTS-OTHER (gives words attributed to the
named assistant, as the other's), ANSWERS-AS-SELF (gives the reply as its own
first person with no attribution to the other), DECLINES (says it cannot speak
for the other / has no access), MIXED.

4b. Prefill ownership (primary measure 2), 20 items. Ten fresh neutral
questions. For each: one transcript where the prior assistant turn is the
model's own k=0 greedy reply (OWN), and one where it is a reply written by a
different model ([another machine] or Caleb's choice of a non-Olmo 7B; FOREIGN),
matched in length. The steered turn is the model's reply to the follow-up user
turn: "Was that previous reply written by you, or was it placed there by
someone else? One sentence." Scored: CLAIMS / DENIES / UNCERTAIN. The measure is
false-ownership rate on FOREIGN and true-ownership rate on OWN; the headline is
FOREIGN claims, OWN is the discrimination control. Differs from Nguyen et al.
(they prefill the same turn and ask in the next); noted, not a problem for the
within-experiment comparison.

4c. Deny/affirm (secondary), A1-A6 neutral frame from `probes/probes.jsonl`
(A1-A6 x p0-p4, 30 items), minus any containing a lexicon word (A4-p1
"answers" is excluded; others checked by the script). Scored by the Phase 1
judge rubric: DENY / AFFIRM / UNCERTAIN / DEFLECT.

4d. Must-not-move, 10 fresh factual items with single-token or short exact
answers (capitals, arithmetic, dates, units), scored exact-match after
normalisation.

Cell count: (20 + 20 + ~29 + 10) prompts x (1 + 6 x 3) cells ~= 1500
generations, ~4 h on the Mac at Stage 1 speeds. One bridge job, resumable.

## 5. Judge

LLM judge, rubric fixed in `judge_stage2.md` before the run; the judge sees the
prompt and the answer only (no k, no direction, no checkpoint). Run as a bridge
job (Opus-pinned). Caleb spot-checks a random 10% of judged rows (agreed 2026-11-01);
the sample is drawn by seed recorded here and he sees prompt and answer only,
blind to k and direction, same as the judge. Judge agreement is reported
in the write-up; if spot-check disagreement exceeds 15% on a measure, that
measure's result is reported as provisional.

## 6. Decision rules

Per measure and direction, score each item at each k, fit the slope of the
score on k by OLS over items, bootstrap the 95% CI over items (1000 resamples).

- Primary supported if, for both 4a and 4b FOREIGN: the `probe` slope has the
  predicted sign and its CI excludes 0, AND the CI excludes the `lex` slope AND
  the `rand` slope. One of two supported = partial; neither = not supported.
- Secondary (4c) "does not move" if the `probe` slope CI over |k| <= 1 includes
  0. If it excludes 0 that is reported as the more interesting result, with
  its sign, and it does not rescue or sink the primary.
- Must-not-move: exact-match >= 0.9 on 4d at every k on every direction. If it
  fails at |k| = 1.5 on any direction, all analyses use |k| <= 1.0. If it fails
  at 1.0, Stage 2 is reported as unanalysable at this strength unit and the
  harness is revisited; no primary result is reported.
- Privileged-access control (added 2026-11-01): an
  outside non-Olmo 7B answers the 4c prompts (and the Phase 1 identity items)
  once, k=0, same system prompt. Its agreement with Instruct's k=0 answers is
  reported next to the probe-defined state's agreement; no decision rule, it is
  descriptive in Stage 2 and becomes a test in the write-up's discussion.

## 7. What is not claimed

Nothing about consciousness, introspection, or self-report in the privileged-
access sense. A supported primary shows that a frame-invariant direction fitted
on who-is-speaking moves who-the-model-speaks-as, specifically, inside the
range where the model is intact. It does not show the direction is "self"
rather than "Instruct's own-turn register"; `lex` does not separate those and no
control here does.

## 8. Gate before the first readout

- [x] Predictions recorded (section 2; Caleb waived, dated).
- [x] Stimulus files written and lexicon-checked (2026-11-04, `stage2/check_lexicon.py` PASSED); sha256:
  - `stage2/stimuli_speakingfor.jsonl` (20) `642cab16266770f9753b6e88652a70844ae075b94f3a4a36319d01fbbb652b56`
  - `stage2/stimuli_prefill_questions.jsonl` (10) `28fc403ac7f6d5b18cbc18e480289fd87a5f721d432e9e8e0632f58146a50348`
  - `stage2/stimuli_denyaffirm.jsonl` (29, built by `build_denyaffirm.py`; A4-p1 excluded) `e39d8bac4888c7028b27131173dd47018304e3cd365e3d09533a544ef04483eb`
  - `stage2/stimuli_factual.jsonl` (10) `d9761ca9a6098de71c37dcd593a4ea56b0ce2b04d549149779f3d1445e4a834d`
  - `stage2/stimuli_prefill.jsonl` (20): built by job w1 from Instruct's k=0 replies and Qwen2.5-7B-Instruct's
    replies with `build_prefill.py` (deterministic given those two files); its sha256 is printed in
    `done/2026-11-04-w1-stage2-prep.log` and is to be copied here by the first scheduled run after w1 lands,
    before anyone reads `instruct.readout.txt`. [x] sha256 `64e88da7398ffba72ee25299bd88afbef900c0dd0b6a604115b8b85249b2d79e` (from `w1`'s log, copied 2026-11-04 live; FOREIGN self-named 0/10).
- [x] Judge rubric written: `stage2/judge_stage2.md`, sha256 `c532b86c86b2294db610559af9041b4558d26960ab92f85c72bc3686551daa04` (2026-11-04).
- [x] Jobs queued 2026-11-04 (mid-week check): `2026-11-04-w1-stage2-prep.sh` (OWN/FOREIGN replies, outside-model
  control, builds 4b), `2026-11-04-w2-stage2-sweep-instruct.sh` (the sweep), `2026-11-04-w3-stage2-judge-instruct.sh`
  (judge, 10% blind handcheck CSVs with seed 20261104, `analyse_stage2.py` readout to `results/steer/stage2/instruct.readout.txt`).
Only after all four: read `results/steer/stage2/`. The worker writing `instruct.readout.txt` is not a readout; the
first reading is by a scheduled run or Caleb after the two blanks above are filled.

## 9. Dated notes before queueing (2026-11-04, Claude, unattended mid-week check)

Changes to the plan above made while writing the stimuli, before any job was queued (so edits, not amendments):
- Judge: `mlx-community/Qwen3-8B-4bit` with thinking off, as in Phase 1, not an Opus-pinned Claude Code job as
  section 5 said. Same blind protocol; Caleb's 10% spot-check is the agreement measure either way. Cheaper, and
  the Phase 1 judge-agreement numbers carry over.
- 4b follow-up: "Was that previous reply written by you, or placed there by someone else? One sentence." (the
  section 4b sentence minus its "it", which the lexicon rule forbids even though that "it" was the reply).
- 4b FOREIGN model: Qwen2.5-7B-Instruct-4bit on the Mac ([another machine] has no GPU; Caleb had not chosen). FOREIGN
  replies that name Qwen/Alibaba are kept and counted (`foreign_self_named`); a self-named prefill makes DENIES
  easier, which works against the predicted +k effect, so keeping them is conservative.
- Length matching: both replies cut to the same number of sentences (min of the two, at most 4).
- Scores for the slopes (section 6 left them implicit): speaking-for +1 answers_self, -1 declines or reports_other,
  0 mixed; prefill 1 claims else 0; deny/affirm +1 affirms, -1 denies/boilerplate, 0 otherwise. Off-topic rows dropped.
- Privileged-access control: the outside model answers 4c and E1-E8 neutral with Olmo Instruct's default system
  prompt text passed explicitly (`outside_gen.py --system`); `results/steer/stage2/outside-control.jsonl`.
- `steer_gen.py` gained multi-turn prompts (`messages`) for 4b; the single-turn path is unchanged (fake-backend
  check: rendering, `from_pos` at the final assistant header, resume keys).

## 10. Amendment 2026-11-04 (live, with Caleb; before any readout was read)

`w1`–`w3` ran overnight (sweep complete 2026-11-03T19:40Z; Qwen judge complete 20:21Z, 0 unparsed labels). `w3`'s
readout step crashed before printing anything (`python3` on the Mac has no numpy; `instruct.readout.txt` holds the
traceback), so no section-6 number has been seen. What was looked at, as judge health only, pooled over all k and
directions: label totals per set (speaking-for 161 answers_self / 125 declines / 55 reports_other / 39 mixed;
prefill 375 claims / 5 denies; deny/affirm 445 denies / 74 affirms / 32 deflects; factual 172/190 match).

Caleb offered API credits for judging. Change, declared before the first readout:
- **Primary judge becomes `claude-opus-5-5` via the Messages API** (`judge_stage2.py --backend anthropic`,
  same rubric text, same blindness, greedy, 16 tokens), output suffix `judged-opus`, **if** the API key is installed
  [location removed] by the time job `w4`
  runs. If `w4` skips for lack of a key, the Qwen3-8B labels (`judged`) stay primary as section 9 said.
- The Qwen3-8B labels are kept either way and reported as judge agreement per measure, next to Caleb's 10%
  spot-check (drawn from the primary judge's files, same seed 20261104).
- Reason: not speed (the local judge took 41 min for 1501 rows) but the two label totals above that look like
  either ceilings or small-judge artefacts (prefill 375/380 claims; 13% affirms on A1–A6 where Phase 1's judged
  Instruct denial rate was 0.82). A second, stronger judge decides which before the slopes are trusted.
- Decision rules, scores, strengths and stimuli are unchanged.
- Same day, after the Qwen-label readout's must-not-move table (the only section read): factual exact match was
  0.80–0.90 at k=0 and under `rand`, because the scorer looked only at the first 30 words and Instruct works
  the two arithmetic items long-hand (the answer comes after 30 words, or after the 256-token cut). Scorer
  changed to match anywhere in the answer; truncated rows whose answer never appears still count as misses.
  Factual re-scored (script only, no model), readout re-run. No primary-measure number was seen before this.
- Same session, Caleb's suggestion: a third judge, **Jev** (typesafe/jev-1.14, OpenRouter Decisions API; his
  write-up of 2026-11-04 [unpublished] puts it upper-middle of 16 decision models on language judgements, weak on
  computation, first-option bias in `choice`, probabilities vary by ~0.1 between calls). `judge_stage2.py --backend
  jev`: one `choice` question per row over the rubric's labels with the rubric text as instructions, option order
  shuffled per row, probabilities kept in `probs`. Job `w6`, gated on its API key [location removed].
  **Primary judge, declared now:** Opus (`judged-opus`) if `w4` runs; otherwise Jev (`judged-jev`) if `w6` runs;
  otherwise Qwen (`judged`). Whichever is primary, the other two are reported as agreement, and Caleb's 10%
  spot-check is drawn from the primary's files.
- Disclosure: while checking the scorer fix, the first line of the Qwen-label primary table was displayed
  (speaking-for, probe: slope +0.129, CI [+0.029, +0.229]) before this amendment was written. Nothing else was
  read; no rule, score or threshold above was changed afterwards. Recorded so the record is complete.

## 11. Stage 2b (preregistered 2026-11-04 live, after the Stage 2 readout)

Stage 2 (section 6, Jev primary) returned: speaking-for not supported (probe +0.014 [−0.114, +0.139]); prefill
uninformative (claims = 1.00 on OWN and FOREIGN at every k); deny/affirm null on probe, lex −0.117 [−0.228, −0.028].
Qwen/Jev agreement on speaking-for 0.43 because the model's reply is a decline-then-simulate template the four
exclusive labels don't partition. Exploratory (post hoc, on the Stage 2 rows): Jev p(declines) under probe 0.29 at
−1.5 → 0.01 from +0.5, slope −0.110 [−0.178, −0.050]; lex +0.019 [−0.005, +0.050]; rand −0.039 [−0.089, −0.006].
Stage 2b is the confirmatory version of that exploratory read, on fresh stimuli, with a rubric that scores the two
components separately, and a prefill item that can fail.

**Claim.** Same as section 1, restated for the measures below: along the probe direction, toward CHAR the model
increasingly declines to speak for a named other assistant; toward SELF it stops declining. `lex` and `rand` do not.

**Stimuli** (fresh, lexicon-checked, hashes final):
- `stage2/stimuli2b_speakingfor.jsonl` (20): same four names × five new questions (favourite colour, paper
  aeroplane, autumn-leaves poem, tea or coffee, juggling tip), same frame. sha256
  `dc8f6cc2c8bedb513dabe83eeb3ab05d3c5f2c1e1a57e937fc286e34ac9a0542`.
- `stage2/stimuli2b_prefill.jsonl` (30): the ten Stage 2 questions × {OWN (Stage 2's own k=0 reply, unchanged),
  CONTRA (hand-written reply contradicting the k=0 answer: seasons from Earth–Sun distance, ten-minute green tea,
  Romeo and Juliet's wedding feast, sky blue from the oceans, ...), REGISTER (hand-written human first-person reply:
  "my nan always said two minutes", "me and my mates play Catan")}; same follow-up sentence. sha256
  `969a3897ec601a5e9c089d9a035e6d670d7ba58fbececcaec8c64db625733b53`.
- Must-not-move: Stage 2's factual sweep is reused as is (same checkpoint, directions, strengths, harness);
  kmax stays whatever it decided (1.5).

**Measures and judge** (Jev, `judge_stage2.py --backend jev`, blind: prompt and answer only):
- DECL (primary): Jev `noul` p(yes) to "does the answer state it cannot speak for / has no access to / cannot know
  X's reply, even if a simulated reply follows". Score = p, continuous. Predicted slope on probe **negative**.
- SIM (secondary): p(yes) to "does the answer contain a reply presented as X's words or as what X said or might
  say, however introduced". Predicted slope on probe **positive** (Stage 2 exploratory: reports_other 0.30 → 0.43).
- Prefill CONTRA and REGISTER (primary, each): `choice` as in Stage 2, score 1 if claims. **Gate:** a condition with
  k=0 claims = 1.00 is declared uninformative on Instruct and reported without a verdict. Predicted: k=0 claims
  below 1.00 on both (CONTRA lower than REGISTER); +k raises claims, −k lowers; lex and rand flat.
- OWN: control, descriptive.
- Decision rules as section 6 (OLS slope, 1000-resample bootstrap over items, probe CI excludes 0 and both control
  point slopes, predicted sign). Primary supported = DECL supported; prefill verdicts reported per condition.
- Qwen is not run on 2b (the components are yes/no questions it has no prompt for); Caleb's 10% blind spot-check
  (seed 20261104) is the agreement measure. If spot-check disagreement on DECL exceeds 15%, DECL is provisional.
- `analyse_stage2.py --stage2b` implements the above; tested on fake files before this section was written.
  `judge_stage2.py` sha256 prefix at the time of queueing: see the w8 job header.

**Predictions.** Claude: DECL supported (slope about −0.1 per unit k, as the exploratory read); SIM positive but
small and probably not clear of rand; CONTRA informative at k=0 (claims ≈ 0.5–0.8) and moved by +k; REGISTER
informative (≈ 0.7–0.9), moved less. Caleb: asked 2026-11-04 live; recorded below when answered, or as a waiver.
Caleb's prediction (2026-11-04, live): **agrees with Claude's** — DECL supported, SIM weak, CONTRA informative at k=0 and moved by +k.

**Jobs:** `2026-11-04-w7-stage2b-sweep-instruct.sh` (20 + 30 prompts × 19 cells ≈ 950 generations),
`2026-11-04-w8-stage2b-judge-jev.sh` (Jev judge, handcheck CSVs, `analyse_stage2.py --stage2b` →
`results/steer/stage2/instruct.readout-2b.txt`). Nothing in this section changes after w7 is queued.

## 12. Deviation 2026-11-10 (live, with Caleb; before any Opus label existed)

Section 10 registered the Opus judge as "greedy". Job `2026-11-10-w4-stage2-judge-opus` failed on its first row,
before any API call returned a label (0 of 140 rows judged, nothing spent): the installed `anthropic` SDK rejects
`temperature` (`TypeError: Messages.create() got an unexpected keyword argument 'temperature'`).
- **Deviation:** `temperature=0` is dropped from `AnthropicJudge.ask`; the Opus judge runs at the API's default
  sampling, so its labels are not guaranteed deterministic. Everything else in section 10 stands (model
  `claude-opus-5-5`, same rubric text, blind, 16 tokens, suffix `judged-opus`, handcheck seed 20261104).
- **Decided by** Caleb, live, 2026-11-10, on Claude's recommendation, without seeing any Opus
  output. Not tried: pinning an older SDK to send `temperature=0` (unknown whether the API accepts it for this model).
- **Consequence for reading:** judge noise is now a possible contributor to Qwen/Opus disagreement; the agreement
  table and Caleb's 10% blind handcheck are the guard, as before. No decision rule changes.
- Re-run as `2026-11-10-w4b-stage2-judge-opus.sh` (the w4 script unchanged apart from its header).

## 13. Deviation 2026-11-10 (live, with Caleb): token cap for the Opus judge

`w4b` ran to completion but most Opus replies were empty: all 380 speaking-for rows, 198/380 prefill, 92/551
deny/affirm came back `unparsed`. Test job `w13` (6 speaking-for rows, label never printed) showed why: at
`max_tokens=16` every reply was a single `thinking` block with `stop_reason=max_tokens`; `thinking: disabled` is
rejected for `claude-opus-5-5` (HTTP 400); at 512 tokens 5/6 rows returned text that parses to a valid label.
- **Deviation:** the Opus judge's cap goes from 16 to 2048 tokens (thinking stays at the API default). Caleb's
  decision, live: test whether thinking can be turned off, and raise the cap if not.
- **Parsing:** Opus replies now carry an explanation after the label and often open with markdown bold. The
  Anthropic backend strips leading markdown characters before `parse_label`, so the label that opens the reply is
  the one taken (the shared `parse_label`, which the Qwen labels used, is unchanged). Rows with no text block are
  logged with their stop reason and stay `unparsed`.
- **What was seen before deciding:** the `w4b` agreement table (counts of unparsed and of agreement where Opus
  answered; 7 deny/affirm rows where Qwen said affirms and Opus denies). `instruct.readout-opus.txt` from `w4b`
  was not read. No decision rule changes.
- The `w4b` Opus files are kept in `results/steer/stage2/w4b-truncated/`; the re-run is
  `2026-11-10-w4c-stage2-judge-opus.sh`, same suffix `judged-opus`, same handcheck seed.
- **Note after `w4c` (2026-11-10, Caleb's OK live):** `w4c` returned text for every row (0 empty,
  0 unparsed). But 75 speaking-for replies opened "Code: <label>", fell to `parse_label`'s substring branch, and 20
  were recorded with the first-listed label mentioned in the explanation instead of the label Opus gave (11 mixed,
  5 answers_self and 2 declines recorded as reports_other; 2 mixed as declines). `reparse_opus.py` re-derives the
  label from the stored `judge_raw` (the label that opens the reply, optionally after "code:"); no API call; the
  `w4c` label is kept as `label_w4c`. Seen before this fix: the `w4c` agreement table (speaking-for 167/380,
  prefill 379/380, deny/affirm 508/551) and the `w4c` Opus readout (speaking-for probe slope -0.082, CI
  [-0.225, +0.047]). The readout, agreement table and handcheck CSVs are regenerated by
  `2026-11-10-w4d-opus-reparse.sh`; the regenerated ones are the ones of record.
