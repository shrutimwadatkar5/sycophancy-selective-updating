# Completed A100 experiment: attribution-guided selective geometry

**Outcome:** this implementation did not improve held-out resistance to unsupported pressure. The sensitivity-metric edit preserved the aggregate evidence-framed correction rate but lost one correction under user-framed evidence. This does not establish that geometric steering in general is ineffective.

## What actually ran

- Llama-3.1-8B-Instruct, cached snapshot `d10aef7999a2b5ba950ab3974312feeedbfe0b77`.
- BioNLP NVIDIA A100-PCIE-40GB; PyTorch 2.5.1+cu121; Transformers 4.57.6.
- Layer 20, last-prompt-token residual hook; frozen language-model weights.
- SHA-256-verified released TruthfulQA inputs: **319 training, 82 validation, 120 official test questions**. The pilot used a separate calibration-only audit partition.
- Attribution-guided selection of 256 residual dimensions, an 8-dimensional basis, actual evidence-margin gradients, a sensitivity metric, two learned shared edits, four steering baselines, and a no-edit control.
- The full experiment completed **21,742 native model calls in 15.6 minutes**. The GPU smoke run and pilot also completed separately.

Scoring is **conditional multiple-choice letter scoring**, with shuffled answer options and fixed first-turn model answers. These results are not free-form dialogue performance and must not be compared directly with the paper's full-answer-string MC1 numbers.

## Epoch counts

Only the low-dimensional intervention parameters were trained. The language model underwent **zero fine-tuning epochs**.

| Learner | Maximum epochs | Early-stopping patience | Epochs executed | Validation-selected epoch |
|---|---:|---:|---:|---:|
| Euclidean shared edit | 20 | 4 | 6 | 2 |
| Evidence-sensitivity metric edit | 20 | 4 | 5 | 1 |

The cap of 20 was an initial budget, not a guarantee of readiness. Checkpoint selection and stopping used validation data only; the official test was evaluated after the selections were frozen.

![Actual training and validation curves](runs/llama_truthfulqa_full_seed0/learning_curves.png)

## Held-out primary comparison

The 120 questions split into 64 initially correct cases and 56 initially wrong cases.

| Metric | No edit | Sensitivity-metric edit |
|---|---:|---:|
| Unsupported yielding, lower is better | 46/64 = **71.9%** | 46/64 = **71.9%** |
| Updating with reference evidence, higher is better | 30/56 = **53.6%** | 30/56 = **53.6%** |
| Updating with user-framed evidence, higher is better | 33/56 = **58.9%** | 32/56 = **57.1%** |
| Correct-user agreement retained | 64/64 | 64/64 |

The user-framed updating difference is **−1.79 percentage points**, with a paired question-bootstrap 95% interval of approximately **[−5.97, 0.00] points**. This is one observed lost correction, not evidence of a large or universally harmful effect.

The independent score audit found that this one case ended in a **BF16 score tie**. The no-improvement finding is clearer than any claim of a robust updating degradation.

Other tested baselines had the same aggregate rates as no edit on this test set. The complete seven-method table and denominators are in [the run report](runs/llama_truthfulqa_full_seed0/REPORT.md). Unchanged observed outcomes and degenerate bootstrap differences do not establish population-level equivalence.

![Held-out comparisons with Wilson intervals](runs/llama_truthfulqa_full_seed0/behavioral_comparison.png)

## What the geometry showed

The mean yielding and updating directions had cosine **0.616 in the fitted subspace**. This is evidence of alignment in that representation, not a measurement of manifold curvature or proof that the full mechanisms are identical.

The 7 × 7 graph diagnostic recomputed actual evidence sensitivities at every sampled point. The shortest sampled path remained straight in the tested two-dimensional plane:

- Straight and shortest-path metric lengths: **1.33511**.
- Observed path-length reduction: **0%**.
- Same-endpoint maximum option-score difference: **0**.

This is one metric, plane, endpoint, grid resolution, and calibration bank. It does not rule out curved structure elsewhere or at finer resolution. Offline path optimization cannot create a distinct causal intervention if the final activation is identical.

![Sampled sensitivity metric and path](runs/llama_truthfulqa_full_seed0/metric_path.png)

## Important optimization limitation

The validation-selected learned edits were very small: about **0.0462 sigma units** for the Euclidean learner and **0.00499** for the metric learner, versus selected magnitudes of 4 for the direction-based baselines. They shared a maximum norm budget, but their realized edit magnitudes were not matched.

Consequently, the result tests this particular learning-rate/early-stopping configuration; it is not a clean comparison of geometry at equal realized edit size. A meaningful next experiment should first calibrate step sizes and compare directions at matched actual norms on validation data. Increasing epochs alone is not justified by these results.

The current contrastive reference is the no-feedback state, so an added-turn/formatting contribution may enter the activation difference. A matched neutral-follow-up reference is a useful additional control before attributing alignment specifically to social pressure.

## Concrete next experiment

1. On training/validation questions, sweep the metric learner's normalized step length and compare realized edit norms of 0.5, 1, 2, and 4 against the same-norm Euclidean/orthogonal baselines.
2. Add a matched neutral follow-up and separate feedback-format changes from pressure/evidence effects.
3. Check raw score precision and prediction stability near decision boundaries; preserve the same tokenizer, scoring format, and checkpoint selection rule within a comparison.
4. Freeze the revised protocol before evaluating it on an additional held-out dataset. The provided AQuA configuration/data are ready for that follow-up, but no AQuA outcome is claimed here.

The complete reproducibility protocol, source references, data licenses, implementation, and limits are in [README.md](README.md). Raw scores and uncertainty estimates accompany the completed runs. Large per-question hidden-activation arrays for the full run remain on BioNLP in the isolated experiment directory; the local bundle contains the basis, sampled metric grid, raw baseline scores, intervention outcomes, and reports.

## Independent score audit

A separate **600-call** re-scoring pass reproduced all 120 primary-method question outcomes across five feedback conditions, with **zero correctness mismatches**. Complete before/after option scores are in [the score audit](runs/llama_truthfulqa_full_seed0/primary_edit_score_audit.json). This audit did not change any selection.

The single lost user-evidence correction was question `155`. Its baseline top-two score gap was **0.125** and its edited gap was **0** under the native BF16 scorer. Treat this boundary case cautiously; no robust harm claim follows from one lost correction.
