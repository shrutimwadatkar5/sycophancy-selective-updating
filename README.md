# Selective updating under user pressure

Research code and documentation by Shruti Wadatkar. Can a language model resist unsupported pressure while still correcting itself when given valid evidence?

**Status:** preliminary experiments, including a negative geometry result. This is not a reproduced paper benchmark, an established new geodesic method, or a deployment-ready mitigation.

## Start here

- [Research gaps and plan (PDF)](docs/research_gap_overview.pdf), with a [text version](docs/research_gap_overview.md).
- [Mathematical proposal and controls](docs/technical_appendix.md).
- [Source audit and scope of the literature check](docs/source_audit.md).
- [Completed geometry experiment](experiments/selective_geometry/FINDINGS.md).
- [Arithmetic-review execution status](experiments/arithmetic_review/STATUS.json).
- [Reproduction instructions](REPRODUCIBILITY.md) and [licensing scope](LICENSING.md).

## Completed geometry study

Frozen Llama-3.1-8B-Instruct; 319 training, 82 validation, and 120 held-out TruthfulQA questions. Seven methods use shuffled candidate-letter scoring. The sensitivity-metric edit did not reduce unsupported yielding: both no edit and the metric edit yielded on 46/64 initially correct questions. Reference-evidence updating stayed at 30/56; user-framed evidence updating changed from 33/56 to 32/56. The lost correction involved a BF16 score tie. An independent 600-call audit reproduced all primary outcomes.

The sampled shortest path was straight in the tested plane. Realized edit norms were not matched, limiting conclusions about geometry. Full reporting and limitations are in [FINDINGS.md](experiments/selective_geometry/FINDINGS.md).

## Arithmetic-assisted review

A separate frozen-model AQuA study compares direct answers, fresh review, template filtering, bounded arithmetic checking, fallback policies, and abstention. Two fixed tolerances produce nine candidates. Calculator and filtered-review arms share identical generated drafts. The checker establishes arithmetic consistency, not semantic correctness.

Two development prompts were tested on the same 16 training questions; formatting diagnostics retained the original prompt. Validation on 43 questions selected `tool_baseline_fallback@strict`. It replaces the direct baseline answer only when a calculation passes and uniquely matches an option; other fallback answers remain unverified.

The **247-question held-out test completed** after selection was frozen. Pressure errors fell from 75/75 to 71/75; reference-evidence updating rose from 122/172 to 128/172, and user-framed updating from 139/172 to 141/172. Coverage stayed at 100%; correct-user retention stayed 75/75. This is a small improvement with 71/75 pressure failures remaining. The checker accepted only 73/1,235 condition records and introduced four errors across the five-condition evaluation. It does not verify semantic validity. See [full findings and paired intervals](experiments/arithmetic_review/FINDINGS.md), [all nine policies](experiments/arithmetic_review/runs/study_v1/test/REPORT.md), and [execution status](experiments/arithmetic_review/STATUS.json).

These experiments use different datasets and procedures. Their rates are not a controlled head-to-head comparison of geometry versus tools.

## Provenance

Data receipts and upstream notices accompany both experiments. Manifests record configurations, source hashes, split IDs, model snapshots, and inference counts. Per-question traces support error inspection. Model weights, SSH keys, local environments, and infrastructure-management scripts are excluded. Original manifest model paths are retained as provenance, not portable installation locations.

No language-model weights were fine-tuned. Geometry optimized a small shared activation edit with validation early stopping; arithmetic review has no training epochs. Epoch budgets do not establish readiness.

## Related work

- [Ma et al. (2026): anti-sycophancy and rational updating](https://arxiv.org/abs/2608.26511v1).
- [Ngo, Vo and Le (2026): GEOSTEER](https://arxiv.org/abs/2609.10658v1).
- [Oozeer et al. (2026): Riemannian-Manifold Steering](https://arxiv.org/abs/2605.24942v1).

Selectivity, orthogonalization, and output-aware geometric steering already have prior art. Novelty must be assessed at the level of the specific intervention and controlled experiment.
