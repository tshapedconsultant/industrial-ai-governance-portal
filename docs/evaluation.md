# Evaluation – EBM + TinyBERT emission-risk pilot

Metrics below are the published run:

`python run_pipeline.py`

That command fits frozen TinyBERT (`prajjwal1/bert-tiny` at commit `6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837`, unless `TINYBERT_REVISION` is set), reduces the CLS embedding with a PCA fit on the training rows only, and trains the EBM. `model_config.load_tinybert()` is the only loader, and it rejects a run where the tokenizer and the model resolve to different commits. The dashboard also rejects a resolved commit that is not the one sealed with the PCA and the EBM. `visualizations/tinybert_revision.json` is written only after those files, the feature names, and the default row are saved, and it stores a SHA-256 of each. `TINYBERT_REVISION` can keep the tokenizer and the model in agreement and still be incompatible with the saved EBM. Preprocessing statistics (medians, min-max, PCA) are fit on the training split. `Emission_ratio` is computed for the audit export and is **not** a model feature unless `--include-emission-ratio` is passed. The same command writes `visualizations/pipeline_metrics.json` (`with_bert: true`, `embeddings_mode: "with_bert"`). CPU latency in that file comes from a following `python benchmark_latency.py`.

The `tabular_only` block still stored in the JSON is an older reference row from a different label definition. It is not a tabular EBM retrained on this split. Do not quote it as evidence that TinyBERT raises or lowers accuracy. A same-split tabular rerun has not been published.

## Model and features

| Item | Value |
| --- | --- |
| Train | 10,661 plants with `commissioning_year` ≤ 2010 |
| Validation | 3,737 plants with 2010 < `commissioning_year` ≤ 2015 (threshold only; not used to fit) |
| Test | 3,049 plants with `commissioning_year` > 2015 |
| Scored, unlabeled | 17,489 plants with no commissioning year (not in train, validation, or test) |
| Universe | 34,936 plants (`visualizations/run_metadata.json`) |
| Features | 31: `bert_0`…`bert_9` plus 21 tabular columns |
| Tabular columns | `Capacity_norm`, `Generation_norm`, `co2_intensity_inverse`, fuel indicators, `CO2_per_capita`, `Total_Emissions`, `commissioning_year` |
| Excluded by default | `Emission_ratio` (`CO2_est` / country total) |
| Largest term | `Generation_norm`, 26.6% of absolute term importance |

No single term exceeds 90% of importance.

`emission_proxy_score` is an industrial exposure index: generation × fuel factor × load factor × efficiency weight × age weight × (1 − CCS). `CO2_est` is the legacy alias of the same series. It is not a measured tCO₂ label and it is not a physical mass of CO₂. R² is how well the EBM reproduces that index. The same inputs (generation, capacity, fuel, age) are features, so a high R² is surrogate fit.

Annual generation already includes utilization. The extra load-factor multiplier is a deliberate second weight: plants that run harder score higher, and low-utilization plants are down-weighted again. The efficiency term is a fuel-class weight in the numerator. A physical estimate from fuel burned would put conversion efficiency in the denominator and needs fuel consumption, which this extract does not have.

## Engineering weights

These constants live in `run_pipeline.py`. They are fixed choices, not coefficients fitted to measured plant emissions. This version does not publish a sensitivity sweep. Changing a weight changes the index, so the R² below would no longer describe the model until the pipeline is trained again.

| Weight | Value | Provenance |
| --- | --- | --- |
| Fuel factor | Coal 1.0, Gas 0.5, Oil 0.8, Hydro/Solar/Wind/Nuclear 0.0, any other fuel 0.3 | Relative class weight. Not an IPCC or UNFCCC emission factor. |
| Efficiency weight | Coal/Oil 0.38, Gas 0.45, Nuclear 0.33, Hydro/Solar/Wind 1.0, any other fuel 0.4 | Numerator weight. An illustrative thermal-efficiency scale, not a measured heat rate. |
| Age weight | `1 + 0.008 ×` years since commissioning, years clipped at 50, reference year 2023. A missing year stays 1.0 | Extra weight for older plants. |
| CCS | 0 unless the row has `ccs_capture_rate` | This extract does not supply capture rates. |
| Load factor | `Generation_GWh × 1000 / (Capacity_MW × 8760)`, clipped to [0.05, 1]. Missing capacity uses 0.5 | Second utilization weight, on purpose. |

Generation is a multi-year mean: for each year the pipeline uses observed `generation_gwh_YYYY` when it is present and `estimated_generation_gwh_YYYY` only when that year's observed value is missing. Each plant also stores `generation_years_used`, `generation_year_first`, `generation_year_last`, `generation_estimated_years`, and `generation_source` (`observed`, `estimated`, `mixed`, or `missing`), so two means built on different windows stay visible. WRI annual figures may be a calendar, fiscal, or regulatory year; the mean does not re-align those definitions. `co2_intensity_inverse` is an inverted min-max of country CO₂ per capita, not a full ESG index. If `esg_country.csv` is present, the pipeline keeps the latest year per ISO-3 when a year or date column exists, and otherwise one row per ISO-3. The contract and the column sources are written to `run_metadata.json`. A missing commissioning year is left blank (it is not filled with 2000) and that plant is scored but not placed in a split.

## Hold-out metrics

| Metric | Train | Validation | Test |
| --- | --- | --- | --- |
| R² | 0.9208 | 0.9236 | 0.9287 |
| RMSE | 189.2289 | — | 72.7738 |
| MAE | 55.6618 | — | 28.8351 |
| Gap (train − test) | −0.0079 | — | — |
| Precision (prediction vs training-median CO₂_est) | — | — | 0.2730 |
| Recall (same rule) | — | — | 0.6196 |
| F1 | — | — | 0.3790 |
| ROC-AUC (training-median label) | — | — | 0.7133 |
| ROC-AUC (training top 25% label) | — | — | 0.9467 |
| Average precision | — | — | 0.5811 |
| Positive prevalence | — | — | 0.1509 |
| Precision@10% of the continuous proxy | — | — | 0.6590 |
| Same overlap, rank by `Generation_norm` | — | — | 0.6098 |
| R² of a generation-only linear baseline | — | — | 0.7048 |
| Governance status | — | — | ALERT |

The binary label is CO₂_est at or above the **training** median, not the universe median and not a stored score cutoff of 0.50. On this test set that label is positive for 460 of 3,049 plants (prevalence 0.1509). Average precision 0.5811 is above that base rate. Scores used for ROC, PR, and the operating threshold are min-max scaled with the **training** predictions only.

The default confusion matrix is 1,830 true negatives, 759 false positives, 175 false negatives, and 285 true positives.

## Operating point

Binary alerts are optional. The audit file is the top 3,500 plants by predicted proxy (`visualizations/risk_ranking_top10pct.csv`). Tiers use `universe_count` 34,936, so Critical is rank ≤ 350, High is rank ≤ 1,747, and Monitor in this file runs from rank 1,748 through 3,500.

Headline comparison on the test cohort: Precision@10% **0.6590** (65.9%) versus **0.6098** (61.0%) when ranking by `Generation_norm`. That is a 4.9 percentage-point gap against generation ranking, not against a tabular EBM on this split. Proxy R² **0.9287** versus **0.7048** for a generation-only linear model. The R² is surrogate fit of the exposure index. The recall target of 80% holds on validation; the frozen threshold recalls **0.7196** (72.0%) on test. That gap is the cohort shift between older training plants and newer test plants.

Thresholds are chosen on validation and frozen before test.

| Rule | Threshold | Test precision | Test recall | Test F1 |
| --- | --- | --- | --- | --- |
| F1-optimal on the scaled score | 0.1548 | 0.5670 | 0.4783 | 0.5189 |
| Recall ≥ 80% on validation | 0.1506 | 0.1973 | 0.7196 | 0.3096 |

The recall target is met on validation. On the newer test cohort the frozen threshold recalls **0.7196**, and test precision at that point is **0.1973**. That precision is the cost of the high-sensitivity cut: 1,347 of the positive calls on this cohort are false positives. The audit decision uses Precision@10% and the ranked export. The operational confusion matrix is 1,242 true negatives, 1,347 false positives, 129 false negatives, and 331 true positives. Labels for that cut are Lower Exposure and Higher Exposure. The binary label is a cut of the exposure index, not a physical emitter class.

Governance status on this run is **ALERT** (PSI). The PSI chart compares the older training cohort with the newer test cohort. It is not continuous production monitoring, and it is not a conformity decision.

## Public WRI checks

Review the audit list against **Datang Tuoketuo**, **Bełchatów**, and **Mundra**. In this 3,500-row export, Bełchatów is rank 6, Datang Tuoketuo power station is rank 17, MUNDRA TPP is rank 18, and MUNDRA UMPP is rank 30. The separate Wiki-Solar row named Mundra (9.3 MW, id WKS0066014) is outside those ranks. Why this score uses `ebm_feature_rows.csv` for that `gppd_idnr` when the file is present. `risk_score` is the surrogate ranking, not measured tonnes.

## CPU latency

From `latency_benchmark` in `visualizations/pipeline_metrics.json` (`python benchmark_latency.py` after the pipeline):

| Stage | p50 | p95 | p99 |
| --- | --- | --- | --- |
| Phase 1 proxy TF-IDF (1,000 iterations) | 0.501 ms | 1.499 ms | 2.140 ms |
| Phase 2 TinyBERT (50 iterations, 5 warmup) | 2.950 ms | 4.256 ms | 5.002 ms |

The trained pipeline is TinyBERT plus the EBM. Phase 1 in the benchmark is a proxy vectorizer, and the 80% Phase 1 resolution rate is assumed, not measured traffic. Weighted mean under that assumption: **1.09 ms**. Sum of the two p99 figures: **7.14 ms**. Screening free text is an embedding demonstration on structured plant strings, not a maintenance-fault detector.

## What the code does

1. Clean plant rows without fitting medians on the full extract. Leave unknown commissioning years blank.
2. Split: train ≤ 2010, validation (2010, 2015], test > 2015. Missing years stay unlabeled.
3. Impute capacity and generation with the training median. Scale them with the training min and max. Fit PCA only on training embeddings.
4. Train the EBM on the training matrix (31 features). Choose the recall threshold on validation. Score the full universe with the same transforms and write `run_metadata.json` plus `ebm_feature_rows.csv`.

`--include-emission-ratio` puts the target-derived ratio back into the model. That R² is not comparable to the table above. `--skip-embeddings` drops `bert_0`…`bert_9` and is not the published metric table.
