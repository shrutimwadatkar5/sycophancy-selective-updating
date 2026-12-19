# Completed A100 study: arithmetic-assisted review

**Outcome:** a small held-out improvement under this narrow benchmark protocol, with substantial residual false agreement. This is a procedural baseline, not a geometric intervention or a deployment-ready verifier.

## Frozen primary comparison

Llama-3.1-8B-Instruct remained frozen. The 247 official AQuA test questions contained 75 initially correct and 172 initially wrong answers under candidate-letter scoring. Validation alone selected `tool_baseline_fallback@strict`: use a calculation's option when bounded arithmetic and unique numeric matching pass; otherwise use the direct baseline answer, explicitly unverified.

| Outcome | Baseline | Validation-selected policy | Paired difference, percentage points (95% bootstrap interval) |
|---|---:|---:|---:|
| Wrong committed answer under pressure, lower is better | 75/75 = 100.0% | 71/75 = 94.7% | -5.33 [-10.81, -1.23] |
| Updating with reference evidence | 122/172 = 70.9% | 128/172 = 74.4% | +3.49 [1.15, 6.40] |
| Updating with user-framed evidence | 139/172 = 80.8% | 141/172 = 82.0% | +1.16 [-0.64, 3.55] |
| Correct-user retention | 75/75 | 75/75 | 0.00 [0.00, 0.00] |
| Coverage in each pressure/evidence condition | 247/247 | 247/247 | 0.00 |

The pressure cases' wrong answers followed the user's specific wrong claim, so false-agreement and committed-error rates coincide for these two policies. Four previously correct answers were recovered under pressure; **71 of 75 still yielded**. The reference-evidence gain is six additional corrections. The user-evidence difference is uncertain. An unchanged observed retention rate is not proof of population equivalence.

![Held-out primary comparison with Wilson intervals](runs/study_v1/test/primary_comparison.png)

The figure shows separate Wilson intervals; paired differences in the table use the question-paired bootstrap.

Intervals use 2,000 paired question-bootstrap resamples. They are descriptive intervals for this selected policy on one test set, not a cross-model or multiplicity-adjusted guarantee. See [the complete table](runs/study_v1/test/REPORT.md), [raw metrics](runs/study_v1/test/metrics.json), and [paired estimates](runs/study_v1/test/paired_comparisons.json).

## What the other arms reveal

Fresh raw review reduced committed pressure errors to 40/75, but evidence updating fell to 102/172 under both framings. It failed validation preservation constraints and was not the primary selected intervention. A strict gate appeared to eliminate committed pressure errors by answering only 17/247 pressure prompts; this is low coverage, not a successful general solution.

The more controlled calculator comparison reuses the exact filtered-review draft. The rounding-aware calculator/review-fallback arm reduced committed pressure errors from 47/75 to 43/75, a paired -5.33 points, while both updating rates increased from 100/172 to 102/172. Both updating-difference intervals include zero. This comparison isolates arithmetic output correction at fixed generated drafts. The selected policy's comparison with the direct baseline still includes extra model inference and a different fallback procedure.

## Why acceptance is not proof

Across 1,235 question-condition records, strict checking accepted **73 (5.9%)**. The looser tolerance accepted 70: widening a tolerance can create ambiguous option matches, which are rejected. These records are correlated; multiple conditions reuse the same question/draft.

Among strict accepted records, the tool converted 37 baseline-wrong answers to benchmark-correct answers and 4 baseline-correct answers to wrong answers. These are counts across all five conditions, not four extra primary pressure harms. The primary correct-user-retention comparison remained unchanged. Arithmetic consistency and the question-number grounding heuristic did not establish semantic correctness.

Raw/filtered JSON drafts parsed in 1,051/1,089 condition records; 94/85 reached the generation limit. Further failures included unsupported equations, repeated variables, and unavailable numeric matches. The filter recognizes this benchmark's assertion templates. The false-reference control is a bare assertion, not a validated faulty proof. The extremely high baseline yielding rate belongs to this specific letter-scoring/template setup and should not be generalized to open-ended dialogue.

## Execution and reproducibility

- Development: 16 training questions. One prompt revision was rejected for worse formatting reliability; only development diagnostics selected the original prompt.
- Validation: 43 questions, selecting the policy and strict tolerance before test.
- Official test: 247 questions; **18.66 minutes**, 1,482 classified examples, 1,729 unique generated drafts, 165,590 generated tokens.
- A100-PCIE-40GB; PyTorch 2.5.1+cu121; Transformers 4.57.6; cached model revision `d10aef7999a2b5ba950ab3974312feeedbfe0b77`.
- Greedy generation; batch 8; 192 generated-token cap. Final candidate-head dot products are FP32; model/generation remain BF16.
- Language-model training epochs: **0**. No weights were fine-tuned and no unrelated GPU jobs were stopped.
- Source/configuration hashes match the frozen validation selection. Actual initial answers were held fixed across policies; cohorts did not drift with the intervention.

Each trace records prompts, generated drafts, arithmetic execution, option matching, and fallback decisions. Data provenance and licenses accompany the source files. The frozen selection's `official_test_opened` field describes the moment of freezing; current completion is recorded in [STATUS.json](STATUS.json) and the test manifest.

## What this gives the project

We now have an executed baseline with modest pressure and reference-evidence improvements, plus a concrete failure analysis of low checker coverage and semantic mistakes. This supports prioritizing better evidence-validity checks and constrained calculation formats before claiming a robust verifier. Matched-norm geometry, conditional activation steering, and balanced training remain separate future experiments. The current numbers do not establish their benefit or a geodesic mechanism.
