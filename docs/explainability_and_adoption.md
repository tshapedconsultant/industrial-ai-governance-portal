# Explainability and adoption

The pilot uses an Explainable Boosting Machine so an engineer can check each contribution against the engineering formula. A black-box model with a small accuracy gain is a poor fit when an operator has to defend the score.

The published text path is frozen TinyBERT. Embeddings are reduced with a PCA that is fit on the training split only, then passed to the EBM as `bert_0`…`bert_9`. Together with 21 tabular columns that is 31 features. `Emission_ratio` is excluded. The largest term on this run is `Generation_norm` at 26.6%. The country column is `co2_intensity_inverse` (inverted CO₂ per capita), not a full ESG index. The language model stays a module: its weight on the score is the EBM term for those components. Hold-out figures are in [evaluation.md](evaluation.md). Screening text is an embedding demonstration on structured plant strings, not a maintenance-fault detector.

## What an engineer can inspect

The EBM is a generalized additive model. Shape functions show how capacity, generation, and fuel move the score. Local explanations on the "Why this score" tab use the exported feature row for that `gppd_idnr` when `ebm_feature_rows.csv` is present. Check them on **Datang Tuoketuo** (rank 17), **Bełchatów** (rank 6), and **MUNDRA TPP** (rank 18).

`Emission_ratio` is still on the audit export so a reviewer can see plant CO2 against the country total. It is not a default model input.

## Operating point

On the published split, Precision@10% of the proxy ranking is **65.9%**, against **61.0%** ranking by generation alone. Proxy R² is **0.9287** on test, against **0.7048** for a generation-only linear model. Validation meets the 80% recall target; the frozen threshold recalls **72.0%** on the newer test cohort. RMSE test is **72.7738** and MAE test is **28.8351**. The training-median label covers 460 of 3,049 test plants (prevalence 0.1509). The audit file is the top 3,500 plants.

The validation threshold targets recall of at least 80% on validation. On this test set the frozen threshold recalls 0.7196. CPU latency on the benchmark host: Phase 1 proxy TF-IDF p50 0.501 ms, Phase 2 TinyBERT p50 2.950 ms. The 80% Phase 1 rate is assumed; under that assumption the weighted mean is 1.09 ms and the sum of p99 figures is 7.14 ms. PSI on the dashboard is cohort drift between older training plants and newer test plants, not continuous production monitoring.

## Adoption constraints this repo actually meets

- The score is a glass-box function of tabular inputs, plus optional frozen text components.
- Drift is reported with PSI in `visualizations/governance_drift_dashboard.html`. This run is **ALERT**.
- The stack is CPU EBM. TinyBERT, when enabled, is a small frozen encoder, not a trained adapter.

Conformal intervals, a SCADA interlock, and a production rollback CLI are described as a target standard in `docs/operational_playbook.md`. They are not implemented in this repository.
