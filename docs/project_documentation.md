# Industrial AI Governance Portal

Public-data pilot: WRI Global Power Plant Database plus country CO₂, scored with an Explainable Boosting Machine. Optional text features use frozen TinyBERT. This repository does not train LoRA adapters.

The reproducible entry point is `run_pipeline.py`. `notebooks/ebm_lora_pipeline.ipynb` is an earlier exploration. It still fits PCA on the full extract and still puts `Emission_ratio` in the model. Do not treat the notebook as the current pipeline.

Hold-out numbers for the published TinyBERT run (31 features, `Generation_norm` at 18.6%, R² test 0.9335, operational threshold 0.0737) are in [evaluation.md](evaluation.md).

## Data

| Source | File | Use |
| --- | --- | --- |
| WRI Global Power Plant Database (CC BY 4.0; see `README.txt`) | `global_power_plant_database.csv` | Capacity, fuel, generation, commissioning year |
| Kaggle CO₂ by country | `Carbon_(CO2)_Emissions_by_Country.csv` | `Total_Emissions`, `CO2_per_capita`; join on ISO 3166-1 alpha-3 |

Both files sit in the project root, next to `run_pipeline.py`.

## Pipeline order

1. Load and clean. Capacity and generation are coerced to numeric. Medians are not fit yet.
2. Temporal split: train = `commissioning_year` ≤ 2015, test = newer (31,887 / 3,049 on the current extract).
3. Impute capacity and generation with the training median. Compute `CO2_est` from the engineering formula in `run_pipeline.py`.
4. Min-max scale capacity and generation with the training min and max.
5. Join country statistics on ISO alpha-3. `Emission_ratio` is stored for the export. It enters the EBM only with `--include-emission-ratio`.
6. If embeddings are enabled, frozen TinyBERT vectors are reduced with a PCA fit on training rows only (`bert_0`…`bert_9`).
7. Fit the EBM on the training matrix. Score every plant with those same transforms. Write the top 10% to `visualizations/risk_ranking_top10pct.csv`. On this export, public WRI checks are Datang Tuoketuo power station (rank 17), Bełchatów (rank 6), and Mundra (the Wiki-Solar row in the source CSV, not in that top decile).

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
