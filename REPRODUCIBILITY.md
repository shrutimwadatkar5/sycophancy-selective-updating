# Reproduce the experiments

Tested GPU environment: NVIDIA A100-PCIE-40GB, PyTorch 2.5.1+cu121, Transformers 4.57.6. Local functional tests also ran with CPU PyTorch 2.6.0 / Transformers 4.57.3. Use an isolated environment appropriate for your CUDA installation; do not replace packages in a shared environment.

The model was NousResearch/Meta-Llama-3.1-8B-Instruct, revision `d10aef7999a2b5ba950ab3974312feeedbfe0b77`. Acquire files under upstream terms and set `MODEL` to your local snapshot. Weights are not included.

## Geometry

```bash
cd experiments/selective_geometry
python test_experiment.py
python experiment.py --model "$MODEL" --dataset truthfulqa --profile full \
  --device cuda --layer 20 --seed 0 --out runs/new_replication_seed0
```

The completed run's manifest contains all options. Its source hash matches the included `experiment.py`; companion files are recorded in `ARTIFACT_HASHES.json`. Use a new output directory. Large hidden-activation arrays are excluded; original outcomes, scores, basis, metric grid, plots, and the independent score audit are included.

The original full run took 15.6 minutes and 21,742 native model calls, excluding separate smoke, pilot, and score-audit runs. This is not a runtime guarantee.

## Arithmetic review

```bash
cd experiments/arithmetic_review
python test_stage1.py
python run_stage1.py --model "$MODEL" --phase development --study-root runs/new_replication
python run_stage1.py --model "$MODEL" --phase validation --study-root runs/new_replication
# Inspect the frozen validation selection before opening test.
python run_stage1.py --model "$MODEL" --phase test --study-root runs/new_replication
python report_stage1.py runs/new_replication/test
```

Defaults: batch size 8, maximum generated tokens 192, input tokens 3072. Prompts fail rather than silently truncate. Weights stay frozen. Candidate output-head dot products are FP32; the CUDA transformer/generation remains BF16. This differs from the earlier geometry scorer and the source paper's full-answer scoring.

Test execution requires a validation selection with matching code/configuration hashes. If code, model path, device, batch size, or generation limits change, use a new study directory and repeat validation. Never select against test results.

Initial answers/cohorts are fixed across policies. Question-paired bootstrap intervals accompany test results. Coverage and abstention are separate from committed errors; refusing every question cannot pass validation.

Per-request caches are omitted to avoid duplicated files. Complete traces retain prompts/drafts and checker outcomes. Original caches remain in the local experiment archive. `source_history` and `DEVELOPMENT_LOG.md` document the rejected development prompt.

The 247-question official test has completed; see the arithmetic-review findings and test report. The frozen selection records the state when written; current completion is in `STATUS.json` and phase manifests. Plotting is optional and uses `requirements-plots.txt`; `python plot_stage1.py runs/new_replication/test` creates PNG/PDF figures after test completes.

## Data and interpretation

Bundled data retain question IDs, evidence-source fields, licenses, and SHA-256 receipts. The loader validates hashes and keeps question variants together. Gold labels enter offline calibration, grading, and feedback construction; the inference reviewer/checker has no gold fields. Public data do not establish freedom from pretraining contamination.

The filter matches narrow benchmark templates. The fabricated note is a bare false assertion, not an audited erroneous proof. Correct arithmetic may solve the wrong quantity; a test demonstrates this counterexample. Benchmark-label accuracy is an operational proxy, not a complete measure of rationality.

This is a focused gap memo, not an exhaustive novelty review. Source histories, validation choices, negative results, precision issues, and unequal edit norms remain documented.
