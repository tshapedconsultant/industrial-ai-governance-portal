# Industrial AI Governance Portal

Public-data pilot: WRI Global Power Plant Database plus country CO₂, scored with an Explainable Boosting Machine. Optional text features use frozen TinyBERT. This repository does not train LoRA adapters.

The reproducible entry point is `run_pipeline.py`. `notebooks/ebm_lora_pipeline.ipynb` is an earlier exploration. It still fits PCA on the full extract and still puts `Emission_ratio` in the model. Do not treat the notebook as the current pipeline.

Hold-out numbers for the published TinyBERT run (31 features, `Generation_norm` at 26.6%, R² test 0.9287, validation-chosen threshold 0.1506) are in [evaluation.md](evaluation.md). R² is surrogate fit of the engineering proxy, not measured plant emissions.

## Data

| Source | File | Use |
| --- | --- | --- |
| WRI Global Power Plant Database (CC BY 4.0; see `README.txt`) | `global_power_plant_database.csv` | Capacity, fuel, generation, commissioning year |
| Kaggle CO₂ by country | `Carbon_(CO2)_Emissions_by_Country.csv` | `Total_Emissions`, `CO2_per_capita`; join on ISO 3166-1 alpha-3 |

Both files sit in the project root, next to `run_pipeline.py`.

## Pipeline order

1. Load and clean. Capacity and generation are coerced to numeric. Medians are not fit yet.
2. Temporal split: train = `commissioning_year` ≤ 2010 (10,661), validation = 2011–2015 (3,737), test = newer (3,049). Plants with no year (17,489) are scored and kept out of those three sets.
3. Impute capacity and generation with the training median. Compute `emission_proxy_score` (legacy alias `CO2_est`) from the exposure index in `run_pipeline.py`.
4. Min-max scale capacity and generation with the training min and max.
5. Join country statistics on ISO alpha-3. `Emission_ratio` is stored for the export. It enters the EBM only with `--include-emission-ratio`.
6. If embeddings are enabled, frozen TinyBERT vectors are reduced with a PCA fit on training rows only (`bert_0`…`bert_9`).
7. Fit the EBM on the training matrix. Choose the recall threshold on validation and freeze it. Score every plant with those same transforms. Write `run_metadata.json` (`universe_count` 34,936) and the top 3,500 plants to `visualizations/risk_ranking_top10pct.csv`, so Critical, High, and Monitor all have rows. On this export, Bełchatów is rank 6, Datang Tuoketuo power station is rank 17, MUNDRA TPP is rank 18, and MUNDRA UMPP is rank 30. The Wiki-Solar row named Mundra is not in that file.

Drift status uses PSI warn 0.15 and alert 0.25 in `run_drift_and_governance`. `commissioning_year` is excluded from that status because the split forces it to move.

## Run

```bash
pip install -r requirements.txt
python run_pipeline.py
python benchmark_latency.py
streamlit run app.py
```

`python run_pipeline.py` is the published path: frozen TinyBERT, PCA fit on the training split only, then the EBM. `python run_pipeline.py --skip-embeddings` drops `bert_0`…`bert_9` and is not the metric table in [evaluation.md](evaluation.md). `sentencepiece` is required to load the bert-tiny tokenizer and is listed in `requirements.txt`.

`python generate_full_docx.py` writes `visualizations/Industrial_AI_Governance_Full_Documentation.docx`. `python generate_report_docx.py` writes `visualizations/EBM_TinyBERT_Pilot_Report.docx`. Both need `python-docx` from `requirements.txt`.
