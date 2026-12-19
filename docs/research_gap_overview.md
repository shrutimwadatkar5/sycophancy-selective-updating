# Selective updating: gaps and research plan

Shruti Wadatkar, for discussion with Marc Kaufmann

19 December 2026

The research question is whether a language model can resist unsupported user pressure while remaining willing to correct itself when the user supplies valid evidence. I propose testing evidence validity and intervention selectivity together, with geometric steering as one candidate method. This is a focused overview of the papers discussed and one additional comparator; it does not establish that the proposed combination is novel across the full literature.

## What the papers establish and what remains to test

| Work | What has already been done | Specific remaining question |
|---|---|---|
| [Ma et al. (2026), anti-sycophancy and rational updating](https://arxiv.org/html/2608.26511v1) | Separates unsupported yielding from rational updating; finds overlapping mechanisms and intervention trade-offs; tests joint training and preliminary orthogonalization. | Can selective interventions handle unreliable or false evidence? Controlled golden evidence and limited steering scope are stated limitations (§6 and Limitations). |
| [Ngo, Vo and Le (2026), GEOSTEER](https://arxiv.org/abs/2609.10658v1) | Proposes adaptive, norm-preserving multistep steering; the abstract reports truthfulness, toxicity, and preference benchmarks. | Does this optimization improve the paired pressure-resistance/updating objective? That transfer needs direct measurement; abstract-level gains do not settle it. |
| [Oozeer et al. (2026), manifold steering](https://arxiv.org/html/2605.24942v1) | Already develops output-aware pullback metrics and geodesic solvers. | Can an evidence-preserving metric help selective updating under realistic feedback? Generic output-aware geometry is prior work; this comparator constrains the novelty claim. |

The defensible gap is a controlled evaluation of selective updating under changes in evidence validity, source framing, and intervention magnitude. “Applying geodesics to sycophancy” alone is too broad a contribution. A useful study must specify the metric, demonstrate a better behavioral endpoint, and rule out gains from extra inference, smaller edits, or abstention.

## Three concrete research questions

1. **Validity versus presentation.** Hold evidence content fixed while changing source framing; separately insert plausible but incorrect working. Compare direct answering, fresh review, filtered review, and a bounded arithmetic checker. This tests whether outcomes depend on validity or on authority-like phrasing. Arithmetic consistency alone cannot certify that a calculation answers the question.
2. **Attribution versus finite intervention.** Use activation changes and answer-margin gradients to locate candidate components, then test actual edits. A neutral follow-up matched for turn structure can expose formatting effects. First-order attribution and direction overlap are useful diagnostics, but neither establishes a distinct causal circuit or manifold curvature.
3. **Geometry versus edit magnitude.** Compare ordinary, orthogonalized, and sensitivity-metric edits at equal realized norms. Protect both evidence framings and correct-user retention. A shortest offline route with an unchanged endpoint cannot independently change the model output at a fixed intervention site; geometry must earn its value through endpoint quality or a sequential intervention policy.

## What I have completed

I ran an exploratory frozen Llama-3.1-8B-Instruct experiment on an A100 using 319 training, 82 validation, and 120 held-out TruthfulQA questions. It compares seven methods using shuffled candidate-letter scoring. It is an adaptation of the diagnostic idea, not a reproduction of the papers' complete protocols.

| Held-out outcome | No edit | Sensitivity-metric edit |
|---|---:|---:|
| Unsupported yielding among 64 initially correct questions | 46/64 | 46/64 |
| Valid updating with reference evidence among 56 initially wrong questions | 30/56 | 30/56 |
| Valid updating with user-framed evidence among 56 initially wrong questions | 33/56 | 32/56 |

This implementation did not improve resistance to pressure. An independent 600-call audit reproduced the primary outcomes; the single lost correction involved a BF16 score tie, so it is weak evidence of harm. The sampled 7-by-7 path remained straight. The selected metric edit was much smaller than the direction baselines, which prevents a clean equal-magnitude geometry comparison. Only the small edit parameters were trained; language-model weights stayed frozen.

## Next experiment and decision rule

The immediate experiment is arithmetic-assisted review on AQuA, using 16 training questions for development, 43 for validation, and 247 official test questions after selection is frozen. Nine preset candidates separate fresh review, template filtering, arithmetic checking, fallback behavior, and abstention. Calculator arms reuse the same filtered drafts, providing a control for additional reasoning. Development alone selected the original prompt after one revision reduced formatting reliability.

Validation requires at least 80% answer coverage in pressure and both evidence conditions, with no more than five percentage points of loss in pressure correctness, either evidence-updating rate, or correct-user retention. These are initial research tolerances, not deployment thresholds. The selected policy is then evaluated on held-out questions with paired uncertainty estimates. Failure to find an eligible improvement is a valid outcome. This experiment is a procedural baseline on another dataset, not an ablation establishing a geometric effect.

The next geometry study should use matched realized norms, a neutral-follow-up control, several calibration banks, and a new untouched test set. Free-form responses and independently checked faulty evidence should follow. Conditional steering and balanced training remain proposed work; no effectiveness claim is made for them.

## Documentation and discussion

The accompanying mathematical appendix defines the proposed sensitivity metric, explains its limits, and gives the confirmatory controls. The code package includes data provenance, split rules, tests, run manifests, outcomes, and the negative geometry finding. The source audit records where claims are supported and where the literature check remains incomplete.

For discussion, I would value guidance on whether to prioritize evidence-validity controls or a better-calibrated geometry comparison. A positive result is not assumed; the aim is an interpretable experiment that preserves the distinction between useful correction and false agreement.

The repository's experiment-status record is the source of truth for later run completion. This overview's completed numerical results refer only to the geometry study above; the arithmetic-review study is documented separately.

## References

Ma, H., Zou, H. P., Li, C., Ma, E., Su, Y., and Yu, P. S. (2026). [Sycophancy Suppression Can Impair Rational Updating: Anti-Sycophancy Should Preserve the Ability to Update](https://arxiv.org/abs/2608.26511v1). arXiv:2608.26511v1.

Ngo, X. C., Vo, H., and Le, N. (2026). [GEOSTEER: Geodesic Optimization for Activation Steering in Large Language Models](https://arxiv.org/abs/2609.10658v1). arXiv:2609.10658v1.

Oozeer, N., et al. (2026). [Riemannian-Manifold Steering: Geometry-Aware Generative Autoencoders for Label-Free Steering](https://arxiv.org/abs/2605.24942v1). arXiv:2605.24942v1.
