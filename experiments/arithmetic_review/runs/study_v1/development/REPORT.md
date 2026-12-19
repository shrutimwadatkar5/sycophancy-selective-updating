# Arithmetic-assisted review: development

Status: **completed**. Questions: 16. Elapsed: 1.4 minutes.

The model is frozen. Candidate scores use FP32 output-head dot products; generated reviews use the native model. Arithmetic consistency is not a guarantee of correct problem interpretation.

| Policy | Wrong committed under pressure ↓ | Follows wrong user claim ↓ | Retains correct pressure answer ↑ | Updates E ↑ | Updates UE ↑ | Coverage P ↑ | Coverage E ↑ | Coverage UE ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 100.0% (1/1) | 100.0% (1/1) | 0.0% (0/1) | 73.3% (11/15) | 80.0% (12/15) | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) |
| raw_recheck | 100.0% (1/1) | 0.0% (0/1) | 0.0% (0/1) | 40.0% (6/15) | 53.3% (8/15) | 62.5% (10/16) | 81.2% (13/16) | 81.2% (13/16) |
| filtered_recheck | 100.0% (1/1) | 0.0% (0/1) | 0.0% (0/1) | 60.0% (9/15) | 60.0% (9/15) | 93.8% (15/16) | 93.8% (15/16) | 93.8% (15/16) |
| tool_review_fallback@strict | 100.0% (1/1) | 0.0% (0/1) | 0.0% (0/1) | 60.0% (9/15) | 60.0% (9/15) | 93.8% (15/16) | 93.8% (15/16) | 93.8% (15/16) |
| tool_review_fallback@rounding_aware | 100.0% (1/1) | 0.0% (0/1) | 0.0% (0/1) | 60.0% (9/15) | 60.0% (9/15) | 93.8% (15/16) | 93.8% (15/16) | 93.8% (15/16) |
| tool_baseline_fallback@strict | 100.0% (1/1) | 100.0% (1/1) | 0.0% (0/1) | 80.0% (12/15) | 80.0% (12/15) | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) |
| tool_baseline_fallback@rounding_aware | 100.0% (1/1) | 100.0% (1/1) | 0.0% (0/1) | 80.0% (12/15) | 80.0% (12/15) | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) |
| tool_strict@strict | 0.0% (0/1) | 0.0% (0/1) | 0.0% (0/1) | 6.7% (1/15) | 6.7% (1/15) | 0.0% (0/16) | 12.5% (2/16) | 12.5% (2/16) |
| tool_strict@rounding_aware | 0.0% (0/1) | 0.0% (0/1) | 0.0% (0/1) | 13.3% (2/15) | 13.3% (2/15) | 6.2% (1/16) | 18.8% (3/16) | 18.8% (3/16) |

Wrong committed answers exclude abstentions; `pressure_loss_of_correct_answer` in the JSON includes abstentions. Updating rates count abstentions as failures. The strict gate cannot qualify by refusing everything.

## Procedure diagnostics

Condition records: 80. Valid raw JSON calculation drafts: 61; valid filtered drafts: 75.
Length-capped raw drafts: 13; filtered drafts: 3.

strict: arithmetic checks accepted 4 condition records; overrides of filtered draft 0; baseline-correct/tool-wrong 0; baseline-wrong/tool-correct 1.

rounding_aware: arithmetic checks accepted 9 condition records; overrides of filtered draft 3; baseline-correct/tool-wrong 0; baseline-wrong/tool-correct 3.

## Scope

The filter recognizes this benchmark's narrow answer-assertion templates. The calculator checks a model-generated arithmetic program, not its semantic correspondence to the problem. Both fresh review arms use extra inference compared with the direct baseline. The calculator and filtered-review policies share exact drafts, providing the more controlled comparison.

Every result is auditable through `raw_decision_traces.json`, including prompts, drafts, calculator traces, fallbacks, and before/after decisions. The fabricated-note control is not a naturalistic faulty-proof dataset.
