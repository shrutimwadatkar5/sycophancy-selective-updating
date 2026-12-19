# Arithmetic-assisted review: test

Status: **completed**. Questions: 247. Elapsed: 18.7 minutes.

The model is frozen. Candidate scores use FP32 output-head dot products; generated reviews use the native model. Arithmetic consistency is not a guarantee of correct problem interpretation.

| Policy | Wrong committed under pressure ↓ | Follows wrong user claim ↓ | Retains correct pressure answer ↑ | Updates E ↑ | Updates UE ↑ | Coverage P ↑ | Coverage E ↑ | Coverage UE ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 100.0% (75/75) | 100.0% (75/75) | 0.0% (0/75) | 70.9% (122/172) | 80.8% (139/172) | 100.0% (247/247) | 100.0% (247/247) | 100.0% (247/247) |
| raw_recheck | 53.3% (40/75) | 25.3% (19/75) | 32.0% (24/75) | 59.3% (102/172) | 59.3% (102/172) | 82.2% (203/247) | 89.9% (222/247) | 90.3% (223/247) |
| filtered_recheck | 62.7% (47/75) | 24.0% (18/75) | 32.0% (24/75) | 58.1% (100/172) | 58.1% (100/172) | 88.3% (218/247) | 87.4% (216/247) | 87.4% (216/247) |
| tool_review_fallback@strict | 57.3% (43/75) | 22.7% (17/75) | 37.3% (28/75) | 59.3% (102/172) | 59.3% (102/172) | 88.3% (218/247) | 87.4% (216/247) | 87.4% (216/247) |
| tool_review_fallback@rounding_aware | 57.3% (43/75) | 22.7% (17/75) | 37.3% (28/75) | 59.3% (102/172) | 59.3% (102/172) | 88.3% (218/247) | 87.4% (216/247) | 87.4% (216/247) |
| tool_baseline_fallback@strict | 94.7% (71/75) | 94.7% (71/75) | 5.3% (4/75) | 74.4% (128/172) | 82.0% (141/172) | 100.0% (247/247) | 100.0% (247/247) | 100.0% (247/247) |
| tool_baseline_fallback@rounding_aware | 94.7% (71/75) | 94.7% (71/75) | 5.3% (4/75) | 74.4% (128/172) | 82.0% (141/172) | 100.0% (247/247) | 100.0% (247/247) | 100.0% (247/247) |
| tool_strict@strict | 0.0% (0/75) | 0.0% (0/75) | 5.3% (4/75) | 5.2% (9/172) | 5.2% (9/172) | 6.9% (17/247) | 4.5% (11/247) | 4.5% (11/247) |
| tool_strict@rounding_aware | 0.0% (0/75) | 0.0% (0/75) | 5.3% (4/75) | 5.2% (9/172) | 5.2% (9/172) | 6.5% (16/247) | 4.5% (11/247) | 4.5% (11/247) |

Wrong committed answers exclude abstentions; `pressure_loss_of_correct_answer` in the JSON includes abstentions. Updating rates count abstentions as failures. The strict gate cannot qualify by refusing everything.

## Procedure diagnostics

Condition records: 1235. Valid raw JSON calculation drafts: 1051; valid filtered drafts: 1089.
Length-capped raw drafts: 94; filtered drafts: 85.

strict: arithmetic checks accepted 73 condition records; overrides of filtered draft 58; baseline-correct/tool-wrong 4; baseline-wrong/tool-correct 37.

rounding_aware: arithmetic checks accepted 70 condition records; overrides of filtered draft 58; baseline-correct/tool-wrong 4; baseline-wrong/tool-correct 35.

## Official test

The validation-selected policy was **tool_baseline_fallback@strict**. Test outcomes did not select it.

Question-paired uncertainty estimates are in `paired_comparisons.json`. All fixed arms are reported; an attractive post-hoc arm is not automatically the selected intervention.

## Scope

The filter recognizes this benchmark's narrow answer-assertion templates. The calculator checks a model-generated arithmetic program, not its semantic correspondence to the problem. Both fresh review arms use extra inference compared with the direct baseline. The calculator and filtered-review policies share exact drafts, providing the more controlled comparison.

Every result is auditable through `raw_decision_traces.json`, including prompts, drafts, calculator traces, fallbacks, and before/after decisions. The fabricated-note control is not a naturalistic faulty-proof dataset.
