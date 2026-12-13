# Evaluation – EBM + TinyBERT emission-risk pilot

Metrics below are the published run:

`python run_pipeline.py`

That command fits frozen TinyBERT (`prajjwal1/bert-tiny`), reduces the CLS embedding with a PCA fit on the training rows only, and trains the EBM. Preprocessing statistics (medians, min-max, PCA) are fit on the training split. `Emission_ratio` is computed for the audit export and is **not** a model feature unless `--include-emission-ratio` is passed. The same command writes `visualizations/pipeline_metrics.json` (`with_bert: true`, `embeddings_mode: "with_bert"`). CPU latency in that file comes from a following `python benchmark_latency.py`.

The `tabular_only` block still stored in the JSON is an older reference row. It is not this run. Do not quote it as the current ablation.

## Model and features

| Item | Value |
| --- | --- |
| Train | 31,887 plants with `commissioning_year` ≤ 2015 |
| Test | 3,049 newer plants |
| Features | 31: `bert_0`…`bert_9` plus 21 tabular columns |
| Tabular columns | `Capacity_norm`, `Generation_norm`, `ESG_norm`, fuel indicators, `CO2_per_capita`, `Total_Emissions`, `commissioning_year` |
| Excluded by default | `Emission_ratio` (`CO2_est` / country total) |
| Largest term | `Generation_norm`, 18.6% of absolute term importance |

No single term exceeds 90% of importance.

## Hold-out metrics

| Metric | Train | Test |
| --- | --- | --- |
| R² | 0.9224 | 0.9335 |
| RMSE | 10.8084 | 5.3784 |
| MAE | 2.7853 | 1.7900 |
| Gap (train − test) | −0.0111 | — |
| Precision (predicted CO₂_est vs universe median) | — | 0.9855 |
| Recall (same rule) | — | 0.6101 |
| F1 | — | 0.7536 |
| ROC-AUC (median label) | — | 0.4891 |
| ROC-AUC (top 25% label) | — | 0.8017 |
| Average precision | — | 0.9873 |
| Governance status | — | ALERT |

`pipeline_metrics.json` records 3,006 of 3,049 test rows as high emitters (CO₂_est above the universe median). The default confusion matrix is 16 true negatives, 27 false positives, 1,172 false negatives, and 1,834 true positives. Precision stays high because almost every test plant is a positive under that label, not because the event is rare.

The default rule compares predicted CO₂_est with the universe median of CO₂_est. `pipeline_metrics.json` does not store a separate score cutoff of 0.50 for that rule.

Test R² above train R² is the temporal split, not a second copy of the target in the feature matrix. `CO2_est` is the engineering formula of generation, capacity, fuel, and age, and those inputs remain in the model.

## Operating point

Binary alerts are optional. The audit list is the top 10% by predicted `CO2_est` (`visualizations/risk_ranking_top10pct.csv`).

| Rule | Threshold | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| F1-optimal on the scaled score | 0.0000 | 0.9859 | 1.0000 | 0.9929 |
| Recall ≥ 80% | 0.0737 | 0.9853 | 0.8001 | 0.8831 |

The F1-optimal cutoff at 0.0000 flags essentially the whole test set, which matches a 98.6% positive rate. The recall-oriented cutoff used in the app is **0.0737** (precision 0.9853, recall 0.8001, F1 0.8831, average precision 0.9873). The operational confusion matrix is 7 true negatives, 36 false positives, 601 false negatives, and 2,405 true positives.

Governance status on this run is **ALERT** (PSI). That is a monitoring signal, not a conformity decision.

## Public WRI checks

Review the audit list and the local EBM feature-to-action text against these public WRI plants: **Datang Tuoketuo**, **Bełchatów**, and **Mundra**. In `visualizations/risk_ranking_top10pct.csv` from this run, Bełchatów is rank 6 and Datang Tuoketuo power station is rank 17. In `global_power_plant_database.csv`, the row named Mundra is the Wiki-Solar plant (9.3 MW, id WKS0066014), so it is not in that top decile. Select Bełchatów or Datang Tuoketuo on the Why this score tab to read the contributions. `risk_score` remains a unitless proxy.

## CPU latency

From `latency_benchmark` in `visualizations/pipeline_metrics.json` (`python benchmark_latency.py` after the pipeline):

| Stage | p50 | p95 | p99 |
| --- | --- | --- | --- |
| Phase 1 TF-IDF (1,000 iterations) | 0.269 ms | 0.801 ms | 1.635 ms |
| Phase 2 TinyBERT (50 iterations, 5 warmup) | 4.027 ms | 5.563 ms | 5.924 ms |

Weighted cascade mean, assuming 80% of cases stop at Phase 1: **1.07 ms**. Combined p99 (sum of the two p99 figures): **7.56 ms**.

## What the code does

1. Clean plant rows without fitting medians on the full extract.
2. Split on `commissioning_year` (random 80/20 only if either side is too small).
3. Impute capacity and generation with the training median. Scale them with the training min and max. Fit PCA only on training embeddings.
4. Train the EBM on that training matrix (31 features). Score the full universe with the same transforms.

`--include-emission-ratio` puts the target-derived ratio back into the model. That R² is not comparable to the table above. `--skip-embeddings` drops `bert_0`…`bert_9` and is not the published metric table.
