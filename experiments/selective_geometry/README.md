# Attribution-guided sensitivity geometry

Read [FINDINGS.md](FINDINGS.md) for the negative result, limitations, actual epochs, and audit. See [reproduction instructions](../../REPRODUCIBILITY.md) and the [mathematical appendix](../../docs/technical_appendix.md).

`experiment.py`, `geometry.py`, and `prepare_data.py` are the source files used for the completed experiment. The run manifest records the source/configuration hashes and frozen model revision. Run `python test_experiment.py` from this directory for mathematical and random-transformer functional checks. These checks are not pretrained-model results.

The 120-question test has already been evaluated. Use new untouched data for a confirmatory revised protocol. A rerun on these same questions is replication, not new held-out evidence.
