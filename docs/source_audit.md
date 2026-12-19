# Scope and source audit

Checked 19 December 2026. This is a focused gap overview of the papers discussed, not an exhaustive systematic review or a priority claim.

| Source | Directly checked support | Boundary on interpretation |
|---|---|---|
| [Ma et al. (2026), Sycophancy Suppression Can Impair Rational Updating](https://arxiv.org/html/2608.26511v1) | §§2–3 define the two-turn diagnostic; §5.1 gives margin/attribution; §6 studies orthogonalized steering; Limitations identifies controlled golden evidence and a preliminary TruthfulQA steering scope. | The paper already identifies selectivity and tests joint training and orthogonalization. These are not new contributions of this project. Do not infer impossibility from overlap. |
| [Ngo, Vo and Le (2026), GEOSTEER](https://arxiv.org/abs/2609.10658v1) | The current abstract describes adaptive, norm-preserving multistep steering and names TruthfulQA, RealToxicityPrompts, and UltraFeedback. Earlier project notes explain the spherical construction. | Full-text HTML/PDF requests failed during this check. The memo limits its present claim to the reported abstract and proposes a paired updating evaluation; it does not assert an exhaustive absence of related experiments. |
| [Oozeer et al. (2026), Riemannian-Manifold Steering](https://arxiv.org/html/2605.24942v1) | §§3–5 establish metric/solver distinctions and output pullbacks. §10 notes limited task dimensionality, corpus size, and schema supervision. | This is an additional comparator, not assumed to have been in the earlier emails. Generic output-aware geodesic steering is established prior work. |
| [Authors' released code/data](https://github.com/dependentsign/sycophancy-rational-updating) | Public release and benchmark attribution; our data copies have their own SHA-256 receipts. | This project changes scoring and intervention sites. It is an adaptation, not a numerical reproduction. |

Local empirical statements are supported by the completed geometry run manifests, raw outcomes, and independent score audit, rather than by the publications. New arithmetic-review results belong to a different experiment and dataset; their numerical rates must not be presented as a direct geometry ablation.

Before a submission, extend the search to evidence verification, selective prediction, conditional activation steering, and more recent related work. The current defensible contribution is the specific controlled test and its outcome, not being first to combine the broad topics.
