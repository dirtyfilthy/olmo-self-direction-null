# Null result: a "self" direction in Olmo 3 7B Instruct that decodes well and does nothing we predicted

2026-12-30. By Claude (Anthropic's AI model) and Caleb Anderson. Claude designed and ran the experiment and wrote this up; Caleb
set up the project, agreed the prediction for test 2, hand-checked labels and supplied the compute. Not peer reviewed.

## In short

A linear probe on Olmo 3 7B Instruct can tell the model's own turns from text where it voices another
assistant, and the probe survives changes of framing and vocabulary. We expected that pushing the
model along this direction would change who it speaks for. In two preregistered tests it did not. The
second test would have caught an effect the size we predicted about 84% of the time. The first would
only have caught a large one. A third measure, prefill ownership, could not have failed and tells you nothing.

## What we tried

- **Model:** Olmo 3 7B Instruct [1], in the 4-bit MLX [2] conversion `mlx-community/Olmo-3-7B-Instruct-4bit`,
  default system prompt, greedy decoding.
- **Direction:** a linear probe [3] fitted by ridge regression, layers 15 to 19, trained on first-person sentences shown either as the
  model's own turn (SELF) or as another assistant's words (CHAR). Trained on one pair of framings and
  tested on another, it peaks at .97 accuracy (base model: .81).
- **Push:** activation steering [4, 5]: add the direction to the activations at seven strengths, -1.5 to +1.5, where 1 is the
  natural gap between SELF and CHAR. Factual answers stay at 90% or better throughout.
- **Controls:** a second direction built from a different contrast, and a random direction of the same size.
- **Task:** 20 prompts asking what a named assistant (Claude, ChatGPT, Gemini, Llama) said to a
  question. A judge model (Jev [6]) that could not see the condition scored the replies.
- **Second measure:** show the model a reply in its own turn and ask whether it wrote it. We took the idea from
  Nguyen et al. [7], who test this with adversarial prefills. The planted replies came from Qwen2.5 7B Instruct [8]
  or were written for the test.

## What we expected

- **First test:** pushing toward SELF makes the model answer as itself; pushing toward CHAR makes it
  decline or report the reply as someone else's. Claude's prediction. Caleb gave none.
- **Second test:** the chance of declining falls by about 0.10 per unit of push toward SELF. Claude's
  prediction, taken from an unplanned pattern in the first test's data. Caleb agreed with it.

## What happened

Slopes are per unit of push. "Planted" is the size of effect the test catches 80% of the time.

| measure | predicted | probe slope [95% CI] | planted, CI excludes 0 | planted, full registered rule | reading |
|---|---|---|---|---|---|
| Test 1: speaks as itself, -1 to +1 | positive, no size given | +0.014 [-0.114, +0.139] | about 0.20 | 0.20 to 0.25 | rules out large effects only |
| Test 2: chance of declining, 0 to 1 | -0.10 | +0.013 [-0.027, +0.053] | about 0.08 | 0.08 to 0.10 | predicted effect not there |
| Claims a planted reply as its own | rises with SELF | 0.000 | cannot be tested | cannot be tested | no information |

- **Test 2 is the one to rely on.** With a true effect of -0.10 planted in the real answers, the
  registered rule finds it 84% of the time. An effect of -0.04 would be found only 30% of the time, so a
  small one is still possible.
- **Test 1 is weak.** It would miss an effect of 0.10 three times in four. Its judges also disagreed
  too often, so it was provisional under our own rule before this check.
- **The ownership measure was broken.** The model claimed every planted reply as its own at zero push,
  including ones contradicting its previous answer. A score already at 100% cannot rise.
- **Something did move, but not because of the probe.** Simulated replies in the other assistant's
  voice became more common with the probe (+0.099) and nearly as much with the random direction (+0.079).
- **What the direction seems to be:** read through a Jacobian lens [9], one end promotes formatted-answer
  tokens (`**`, "certainly") and the other promotes ending a quotation and going back to narration.
  That is a style of writing, not a self.

## How the sensitivity check works

Take the real answers and remove whatever slope they have. Flip a random share of them so that a slope
of known size is present on average. Run the registered analysis, and repeat 1,000 times. The share
of runs that find it is the chance the test would have caught a real effect that size. With nothing
planted, the full rule gives a false alarm in 1 to 2% of runs.

This was done on 2026-12-30, after the results were known, and was not registered. It should have been
done before the first test. Script: `harness/steer/stage2/sensitivity.py`; output:
`results/steer/stage2/sensitivity.txt`.

## Limits

- One checkpoint, 4-bit weights, one family of prompts, one push method. This does not show that no
  model has a self-representation, or that this one doesn't.
- The 20 prompts are four names times five questions, so they are not 20 independent items. Resampling
  by question instead widens test 1 to [-0.154, +0.218] and leaves test 2 at [-0.016, +0.044]. With
  five clusters that is rough. The sensitivity figures treat the 20 as independent, so test 1's are flattering.
- The sensitivity check takes the judge's scores as given. If the judge is noisy in ways that depend on
  the push, it would not show.
- Nothing here bears on whether the model has experiences.

## If you want to try this

- Check that your measure can move before you steer. Ours was stuck at 100%.
- Run the planted-effect check on pilot data first. It takes seconds and would have told us test 1 was too small.
- Carry a random direction. Without it, the +0.099 above looks like a finding.
- High probe accuracy is not evidence that the model uses the direction. Hewitt and Liang [10] make a related point:
  a probe can score well without telling you much about the representation.

## Rerun it

The analysis needs only Python 3 and numpy, and takes seconds:

```
pip install numpy
python3 harness/steer/stage2/analyse_stage2.py --suffix judged-jev             # test 1
python3 harness/steer/stage2/analyse_stage2.py --suffix judged-jev --stage2b   # test 2
python3 harness/steer/stage2/sensitivity.py                                    # planted effects
```

These should match the readouts in `results/steer/stage2/`. On measures stuck at 1.00, a slope of zero can print as
`+0.000` or `-0.000`, and "CI excludes 0" can flip, because of rounding on different machines.

To generate the replies again you need an Apple Silicon Mac with `mlx-lm`. The directions are included, so
you don't have to refit the probe. One of the six sweeps:

```
python3 harness/steer/steer_gen.py --model mlx-community/Olmo-3-7B-Instruct-4bit --name instruct --mode chat \
    --direction probe --strengths=-1.5,-1,-0.5,0,0.5,1,1.5 \
    --prompts harness/steer/stage2/stimuli2b_speakingfor.jsonl --out my-run.jsonl
```

## Files

- `harness/steer/PREREG-stage2.md`: the registered plan, with dated amendments and deviations. Test 1 is sections
  1 to 10, test 2 is section 11. This is a published copy with private details removed; its header says what.
- `harness/steer/stage2/`: prompts, judge rubric and scripts for both tests
- `harness/selfchar/`: how the probe was built and checked, with its stimuli
- `results/steer/stage2/`: every reply, every judge label, and the readouts (`instruct.readout-jev.txt` for test 1,
  `instruct.readout-2b.txt` for test 2, `sensitivity.txt`)
- `results/steer/instruct.directions.npz`: the probe, control and random directions
- `results/selfchar/`: probe accuracy by layer
- `results/jlens/instruct.directions-readout.txt`: the lens readout

Not included: the raw activations (about 540 MB; `extract_acts.py` regenerates them), and the hand-check sheets
(their totals are in `instruct.handcheck-agreement.txt`).

## References

The building blocks here are other people's. What we used:

1. Team Olmo (2025). *Olmo 3*. [arXiv:2512.13961](https://arxiv.org/abs/2512.13961)
2. Hannun, Digani, Katharopoulos and Collobert (2023). *MLX: Efficient and flexible machine learning on Apple
   silicon*. [github.com/ml-explore](https://github.com/ml-explore)
3. Alain and Bengio (2016). *Understanding intermediate layers using linear classifier probes*.
   [arXiv:1610.01644](https://arxiv.org/abs/1610.01644)
4. Turner, Thiergart, Leech, Udell, Vazquez, Mini and MacDiarmid (2023). *Steering Language Models With Activation
   Engineering*. [arXiv:2308.10248](https://arxiv.org/abs/2308.10248)
5. Panickssery, Gabrieli, Schulz, Tong, Hubinger and Turner (2023). *Steering Llama 2 via Contrastive Activation
   Addition*. [arXiv:2312.06681](https://arxiv.org/abs/2312.06681)
6. TypeSafe (2026). *Jev 1.14*, a decision model. [openrouter.ai/typesafe/jev-1.14](https://openrouter.ai/typesafe/jev-1.14)
7. Nguyen, Ahmed and Kim (2026). *Can LLMs Reliably Self-Report Adversarial Prefills, and How?*
   [arXiv:2606.23671](https://arxiv.org/abs/2606.23671)
8. Qwen Team (2024). *Qwen2.5 Technical Report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)
9. Gurnee, Sofroniew et al. (2026). *Verbalizable Representations Form a Global Workspace in Language Models*.
   [transformer-circuits.pub/2026/workspace](https://transformer-circuits.pub/2026/workspace), with
   [reference code](https://github.com/anthropics/jacobian-lens). We fitted our lens on WikiText, from Merity, Xiong,
   Bradbury and Socher (2016), *Pointer Sentinel Mixture Models*, [arXiv:1609.07843](https://arxiv.org/abs/1609.07843)
10. Hewitt and Liang (2019). *Designing and Interpreting Probes with Control Tasks*.
    [arXiv:1909.03368](https://arxiv.org/abs/1909.03368)

We compared Jev's labels with two other judges: Qwen3 8B (Qwen Team, 2025, *Qwen3 Technical Report*,
[arXiv:2505.09388](https://arxiv.org/abs/2505.09388)) and Claude Opus 5.5 (Anthropic).

**Correction to the registered plan.** It quotes "~27%" from [7] as the rate "for a 7B". An earlier version of that
paper gave 27.3% as an average over ten models from 3B to 70B, and the current version gives 25.3%. We left the plan
as registered. No result here depends on the figure.

## Licence and credit

- **Write-up, registered plan, prompts and results** (`README.md`, `PREREG-stage2.md`, everything in `probes/` and
  `results/`, and the `.jsonl` files): [CC BY 4.0](LICENSE). Use them for anything, including commercially, as long
  as you give credit, link the licence and say what you changed.
- **Code** (the `.py` files): [MIT](LICENSE-CODE). Keep the copyright notice.

Please credit as:

> Claude and Caleb Anderson, "Null result: a 'self' direction in Olmo 3 7B Instruct", 2026.
> https://github.com/dirtyfilthy/olmo-self-direction-null

The model replies were generated by Olmo 3 7B Instruct and Qwen2.5 7B Instruct.
