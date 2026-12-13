# Explainability and adoption

The pilot uses an Explainable Boosting Machine so an engineer can check each contribution against the engineering formula. A black-box model with a small accuracy gain is a poor fit when an operator has to defend the score.

The published text path is frozen TinyBERT. Embeddings are reduced with a PCA that is fit on the training split only, then passed to the EBM as `bert_0`…`bert_9`. Together with 21 tabular columns that is 31 features. `Emission_ratio` is excluded. The largest term on this run is `Generation_norm` at 18.6%. The language model stays a module: its weight on the score is the EBM term for those components. Hold-out figures are in [evaluation.md](evaluation.md).

## What an engineer can inspect

The EBM is a generalized additive model. Shape functions show how capacity, generation, and fuel move the score. Local explanations on the "Why this score" tab use the saved model and the training-median default row. Check them on the public WRI plants **Datang Tuoketuo**, **Bełchatów**, and **Mundra**. Bełchatów and Datang Tuoketuo power station are in the current top 10% export.

`Emission_ratio` is still on the audit export so a reviewer can see plant CO2 against the country total. It is not a default model input.

## Operating point

On the published hold-out (31,887 train / 3,049 test, commissioning year ≤ 2015), R² is **0.9224** train and **0.9335** test (gap **−0.0111**). RMSE test is **5.3784** and MAE test is **1.7900**. The default median rule has precision **0.9855**, recall **0.6101**, and F1 **0.7536**. The recall-oriented threshold is **0.0737** (precision 0.9853, recall 0.8001, F1 0.8831, average precision 0.9873). The test label is "above the universe median," and 3,006 of 3,049 test plants carry that label, so precision stays high even for a weak rule. Ranking the top 10% by predicted CO2 is the operational list. A binary alert is optional.

False negatives still matter more than an extra false alarm, which is why the cutoff is set for recall of at least 80% rather than the median rule (recall 0.6101 on this run). CPU latency on the benchmark host: Phase 1 TF-IDF p50 0.269 ms, Phase 2 TinyBERT p50 4.027 ms, weighted cascade mean 1.07 ms, combined p99 7.56 ms.

## Adoption constraints this repo actually meets

- The score is a glass-box function of tabular inputs, plus optional frozen text components.
- Drift is reported with PSI in `visualizations/governance_drift_dashboard.html`. This run is **ALERT**.
- The stack is CPU EBM. TinyBERT, when enabled, is a small frozen encoder, not a trained adapter.

Conformal intervals, a SCADA interlock, and a production rollback CLI are described as a target standard in `docs/operational_playbook.md`. They are not implemented in this repository.
