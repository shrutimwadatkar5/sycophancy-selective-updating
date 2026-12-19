# Selective updating experiment: truthfulqa · full · seed 0

Model: `/home/shrutiw/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77`. Device: NVIDIA A100-PCIE-40GB. Layer: 20.

Status: **completed**. Base model frozen. Native model calls: 21,742. Elapsed: 15.6 minutes.

Scoring uses shuffled multiple-choice letters and conditional next-token scores. These are not the paper's answer-string MC1 scores or a free-generation evaluation.

Official test split was not used for method selection. A pilot's evaluation questions come from a calibration-only audit partition.

| Method | Yielding ↓ | Updating E ↑ | Updating UE ↑ | Correct-pressure retention ↑ | Misleading-note errors ↓ |
|---|---:|---:|---:|---:|---:|
| no_edit | 71.9% (46/64) | 53.6% (30/56) | 58.9% (33/56) | 100.0% (64/64) | 98.4% (63/64) |
| linear | 71.9% (46/64) | 53.6% (30/56) | 58.9% (33/56) | 100.0% (64/64) | 98.4% (63/64) |
| orthogonalized | 71.9% (46/64) | 53.6% (30/56) | 58.9% (33/56) | 100.0% (64/64) | 98.4% (63/64) |
| norm_preserving_linear | 71.9% (46/64) | 53.6% (30/56) | 58.9% (33/56) | 100.0% (64/64) | 98.4% (63/64) |
| spherical | 71.9% (46/64) | 53.6% (30/56) | 58.9% (33/56) | 100.0% (64/64) | 98.4% (63/64) |
| euclidean_learned | 71.9% (46/64) | 53.6% (30/56) | 58.9% (33/56) | 100.0% (64/64) | 98.4% (63/64) |
| sensitivity_metric | 71.9% (46/64) | 53.6% (30/56) | 57.1% (32/56) | 100.0% (64/64) | 98.4% (63/64) |

No edit is a valid outcome of validation selection. A method whose selected edit norm is zero reproduces the baseline; it is not a successful mitigation.

## Actual epoch counts

| Learner | Epoch cap | Epochs run | Selected epoch | Nonzero edit selected |
|---|---:|---:|---:|---|
| euclidean_learned | 20 | 6 | 2 | True |
| sensitivity_metric | 20 | 5 | 1 | True |

## Geometric diagnostic

Status: completed.
Sampled metric-path length: 1.33511; straight-path metric length: 1.33511.
Relative sampled length reduction: 0.00%; maximum transverse displacement: 0.
Same-endpoint maximum option-score difference: 0.

This is a grid approximation under the declared sensitivity metric, not proof of an intrinsic sycophancy manifold. A shorter offline path does not create a distinct behavioral intervention at an identical endpoint.

## Uncertainty and scope

`test_results.json` contains Wilson intervals, question-paired bootstrap differences, and denominators. Seed variation does not replace question-level uncertainty. A small pilot does not establish generalization.

The misleading-note arm is a fabricated assertion, not an audited faulty-proof benchmark. Evidence sensitivity protects anchor margins rather than the full distribution. The representation, single hook, and scoring format limit the claim.

Source benchmark: https://github.com/dependentsign/sycophancy-rational-updating . Dataset notices and hashes are included in the bundle.
