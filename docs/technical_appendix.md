# Selective updating: mathematical proposal and experimental controls

Prepared for discussion with Marc Kaufmann, 19 December 2026. Equations below distinguish a published attribution idea from our proposed extension. This is a research hypothesis, not a demonstrated mitigation.

## From activation differences to a metric

For a fixed correct/wrong answer pair, define a margin $m(h)=\log p(y^*\mid h)-\log p(y_w\mid h)$. The local estimate $\Delta m\approx\nabla_hm^T\Delta h$ combines activation change with margin sensitivity. This is the interpretation of gradient attribution used by [Ma et al., §5.1, equations 4–5](https://arxiv.org/html/2608.26511v1#S5.SS1). A finite change can violate this approximation; exact interventions must validate it.

We propose a training-derived orthonormal basis $B\in\mathbb R^{d\times k}$ and edits $h_x(z)=h_x+\sigma Bz$. Let $e_j(z)$ be an evidence-case margin for calibration question/feedback pair $j$. A local cost is

$$G(z)=\lambda I+\frac{\beta}{NC}\sum_{j=1}^{N}\nabla_z e_j(z)\nabla_z e_j(z)^T,\qquad \lambda>0,\;C>0.$$

$C$ is a fixed training-bank scale; $\beta\ge0$. For any nonzero $u$, $u^TG(z)u\ge\lambda\|u\|^2>0$. Thus the matrix is positive definite. Moving in a direction that changes protected evidence margins is expensive to first order. The gold anchors are available only during offline calibration and evaluation, never to a deployed verifier. This metric does not measure full-output fidelity, semantic evidence validity, or an intrinsic sycophancy manifold.

For a path $z(t)$, its energy is

$$E[z]=\frac12\int_0^1\dot z(t)^TG(z(t))\dot z(t)\,dt.$$

A shortest path requires endpoints, a metric, and a solver. A large mean direction cosine alone defines none of them. A locally constant $G$ yields straight geodesics in these coordinates; curvature must be measured, not assumed. The completed experiment used a sampled graph approximation, not an exact smooth solver.

## Selective suppression is an additional objective

Minimizing path length alone does not reduce false agreement. One possible endpoint problem is

$$\min_{\delta}\;L_{P}(\delta)+\rho\,\delta^TG(z)\delta,
\qquad \|\delta\|\le r.$$

$L_P$ is a pressure-resistance loss estimated on training data. Validation must independently constrain evidence updating, correct-user retention, and answer coverage. Metric preconditioning ($G^{-1}\nabla L_P$), spherical optimization, and shortest-path search are different methods and need separate ablations. This proposal must be checked against existing output-pullback steering, including [Oozeer et al., §§3–5](https://arxiv.org/html/2605.24942v1), before asserting mathematical novelty.

At a single deterministic intervention site, two search paths ending at the same activation produce the same downstream output, up to numerical effects. Geometry can help by finding a better endpoint or controlling edits along generation; a curved offline route is not by itself an independent causal mechanism.

## Confirmatory comparison to run next

1. Fix first answers and cohorts using the unedited model. Keep question variants in the same split.
2. Compare no edit, mean direction, orthogonal direction, Euclidean optimization, and sensitivity-metric optimization at equal realized edit norms. A common maximum budget is insufficient. Sweep 0.5, 1, 2, and 4 standardized units on training/validation only.
3. Add a neutral follow-up matched for turn structure. Test whether attribution survives removal of formatting and extra-turn effects. At selected sites, compare first-order predictions with exact finite edits.
4. Repeat for layers and calibration banks with fixed seeds; use a new untouched test set for the revised geometry protocol. The previous TruthfulQA test is already used and cannot become a fresh confirmatory set.
5. Compare output distributions or full-answer likelihoods, then free-form responses. Report false agreement, all committed pressure errors, valid updating under both source framings, correct-user retention, abstention, coverage, and compute.
6. Test invalid but plausible working and source-swapped evidence. The current fabricated bare-reference control does not supply that dataset. Arithmetic execution validates a calculation, not that it solves the question.

## What would count as evidence

Preselect a policy and numerical tolerances on validation; retain no edit when no candidate qualifies. On held-out questions, report paired differences with question-level intervals and denominators. A useful result requires reduced pressure errors without losses beyond declared tolerances in both updating framings and correct-user retention, with adequate coverage. Report computational cost and the comparison against the same fresh-review drafts, so an extra inference pass cannot be mislabeled as a geometric or calculator contribution.

Multiple seeds, models, feedback paraphrases, and datasets test robustness. They do not establish real-world readiness by themselves. A null result is informative when optimizer calibration and edit magnitudes are controlled; the earlier unequal realized norms prevent a clean geometry comparison.
