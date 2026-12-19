# Development history

Both iterations use only the same 16 training questions. Neither validation nor official test outcomes informed the prompt revision.

## study_v1

Completed on the A100 in 1.39 minutes. Of 80 condition records, 61 raw and 75 filtered drafts parsed as JSON calculation drafts. The arithmetic gate accepted 4 with strict matching and 9 with rounding-aware matching. Raw/filtered length caps occurred in 13/3 records.

Inspecting filtered drafts found repeated or invalid step names in 34 records and unknown names in 12. Arithmetic correctness did not establish semantic correctness. These observations motivated a single prompt revision; no thresholds or checker restrictions were relaxed.

The original prompt implementation is retained in `source_history/protocol_v1.py`; the study_v1 manifest records its hash. Cache files and traces preserve the outputs from that implementation.

## study_v2

The revised prompt preferred one arithmetic expression, requested unique short step names, and explicitly excluded unsupported equations, comparisons, units, and large exponents. Same frozen model, dataset partition, checker, tolerances, batch size, generation cap, and policy families. It completed in 1.54 minutes: 48 raw and 53 filtered drafts parsed, only 3 arithmetic checks accepted at either tolerance, and 28 raw/20 filtered drafts reached the generation cap.

The revision was rejected on these development formatting diagnostics. The original protocol was restored and **study_v1** was retained for validation and official test. No validation or test outcome selected between prompts. The rejected revision is retained in `source_history/protocol_v2.py`; its separate development manifest/cache preserve its outputs. No further prompt search is planned for this experiment.
