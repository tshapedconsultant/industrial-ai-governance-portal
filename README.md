# EBM + Semantic Embeddings (TinyBERT) Pilot – Plant-level + ESG Country

**Industrial AI Governance Portal** — portfolio case study (public data)  
Pipeline: WRI Global Power Plant Database + ESG/country data → Explainable Boosting Machine → TinyBERT semantic embeddings → Streamlit dashboard. Glass-box method applicable to regulated industrial operators (energy, commodities, insurance).

**Data (public):** WRI plant-level CSV, World Bank / Kaggle country CO₂ — no proprietary operator data in this repo.

**Text path:** frozen TinyBERT (no fine-tuning). The published metrics are the full embeddings run (`python run_pipeline.py`, 31 features, `bert_0`…`bert_9`). See [docs/evaluation.md](docs/evaluation.md).

**Primary entry point:** `run_pipeline.py` (run from project root). `notebooks/ebm_lora_pipeline.ipynb` is an archived draft and does not match the current split or feature set.

**Current implementation:** Public-data industrial exposure ranking and explainable governance prototype. It scores WRI plants with an EBM that reproduces `emission_proxy_score`. TinyBERT embeds structured plant strings. This run has no maintenance logs, SCADA telemetry, or industrial fault records.

**Production architecture roadmap:** Deterministic screening, operational data integration, real-time monitoring, safety controls, and human-authorised interventions. `docs/operational_playbook.md` and `docs/architectural_tradeoff_nlp.md` describe that target. They are not a list of features this repository implements.

> *For the operator in regulated industrial operations, explainability is not an ML metric—it is a safety and compliance metric. I chose EBM because it allows an engineer to validate the physics of the model by looking at the behaviour curves, and even correct them manually if they contradict their experience. I prefer a model that a human can understand and control over a "black box" that is marginally more accurate but no one dares to use in safety-critical or cross-border deployments.*

> *The published text path is frozen TinyBERT on structured plant strings (name, fuel, capacity, country). A TF-IDF cascade that scans maintenance reports is a design target, not this version. `benchmark_latency.py` times a proxy vectorizer. The 80% Phase 1 resolution in that benchmark is a design assumption, not measured production traffic.*

---

## What the app does & why it matters for industrial operations

### Technical functionality

The Streamlit application is a **portfolio dashboard for the public-data prototype**. It ranks historical WRI plant records and explains the exposure index. It is not a real-time safety system and it does not ingest live operational text.

1. **Data shown:** The ranking uses plant fields from the WRI extract (capacity, fuel, generation, commissioning year, country). The Screening tab embeds a free-text string with the same TinyBERT that was fit on structured plant descriptions. It does not read maintenance reports.
2. **Risk processing:** v1 feeds TinyBERT principal components plus tabular features to an **Explainable Boosting Machine (EBM)**. There is no trained TF-IDF cascade in this version.
3. **Transparent decision support:** The app outputs **`emission_proxy_score`** (legacy alias `CO2_est`), an exposure index for ranking, not tonnes of CO₂, and **local EBM explanations**. Engineers can see *why* a plant ranks high (capacity, generation, fuel, and semantic PCs when embeddings were trained).

### Business value for the operator (case-study framing)

- **Safety first:** Precision@10% of the proxy ranking is **65.9%**, against **61.0%** when ranking by generation alone. R² of the proxy on test is **0.9287**, against **0.7048** for a generation-only linear model. The recall target of 80% is met on validation; the same frozen threshold recalls **72.0%** on the newer test cohort. The audit file holds the top **3,500** plants of 34,936: every Critical plant, every High plant, and Monitor through rank 3,500.
- **Engineer trust (glass-box AI):** Unlike black-box deep learning, the EBM provides **local feature importance** per prediction. Field engineers can validate the logic behind each alert.
- **Governance-ready & efficient:** PCA-compressed embeddings and CPU-friendly EBM keep the stack lightweight for edge or low-connectivity sites; map outputs to the operator's jurisdiction (AI Act, sector HSE, internal model risk). Measured CPU latency: Phase 1 proxy TF-IDF p50 **0.501 ms** (p95 1.499 ms, p99 2.140 ms); Phase 2 TinyBERT p50 **2.950 ms** (p95 4.256 ms, p99 5.002 ms). The 80% Phase 1 rate is assumed, not measured traffic; under that assumption the weighted mean is **1.09 ms** and the sum of p99 figures is **7.14 ms**.

*Hold-out figures and the feature list: [docs/evaluation.md](docs/evaluation.md).*

---

## Streamlit dashboard (`app.py`)

**Title:** Industrial AI Governance Portal · Glass-Box Exposure Ranking  
**Run:** `streamlit run app.py` → http://127.0.0.1:8501

Portfolio case study on **public WRI / World Bank / Kaggle data** — global ranking (CHN, IND, POL, etc.), sector-honest framing (not EU-only regulatory scope).

### Header & KPIs (four honest metrics)

| KPI | Meaning |
|-----|---------|
| **Plants in export** | Rows after the fuel filter. The file holds **3,500** plants from a universe of **34,936** (`run_metadata.json`) |
| **Critical Tier (Top 1%)** | `risk_rank` ≤ 350 (1% of 34,936) |
| **Exposure score (mean)** | Mean raw EBM `risk_score` on the filtered rows. Not scaled to 0–1 and not tonnes |
| **Governance Status** | Parsed from `governance_drift_dashboard.html` (OK / WARN / **ALERT**) |

### Audit tiers (table + sidebar filter)

Universe **N = 34,936** is read from `visualizations/run_metadata.json`. It is not `len(CSV) × 10`.

| Tier | Rule (global rank) | Rows in the 3,500-plant file |
|------|-------------------|------------------------------|
| 🔴 **Critical** | ≤ 1% of N (rank ≤ 350) | 350 |
| 🟠 **High** | ≤ 5% of N (rank ≤ 1,747) | 1,397 |
| 🟡 **Monitor** | rank 1,748–3,500 | 1,753 |

Column **`Tier`** is shown between `Plant_Name` and `country` (display only; CSV unchanged). Sidebar: fuel multiselect + tier multiselect + download `industrial_ai_risk_audit.csv`.

### Tabs

1. **Risk Ranking** — filtered table with `risk_score` gradient  
2. **Risk Distribution** — top 20 bar chart + caption (ordinal ranking checked against public WRI plants Datang Tuoketuo, Bełchatów, and Mundra; not calibrated tonnes)  
3. **Governance & Drift** — embedded PSI / prediction drift HTML  
4. **Why this score** — select a plant such as Datang Tuoketuo, Bełchatów, or MUNDRA TPP → `ebm.explain_local` on the exported feature row (`ebm_feature_rows.csv`) when that `gppd_idnr` is present. Bełchatów is rank 6, Datang Tuoketuo power station is rank 17, and MUNDRA TPP is rank 18 in the 3,500-row export.  
5. **Screening Scenario Simulation** — text → TinyBERT → PCA → EBM (unchanged pipeline artifacts)

### Sidebar: Known limitations

Collapsible **📋 Known limitations** documents: `Emission_ratio` stays out of the EBM unless `--include-emission-ratio` is set, unitless `risk_score`, frozen TinyBERT, public data sources — see expander in app for full text. Hold-out R² on the published run is **0.9208** train / **0.9236** validation / **0.9287** test (gap train−test **−0.0079**). That R² is surrogate fit of the engineering proxy. Largest term: `Generation_norm` at **26.6%**.

---

## Pipeline design (governance & credibility)

- **Exposure index:** `emission_proxy_score = generation × fuel factor × load factor × efficiency weight × age weight × (1 − CCS)`. `CO2_est` is the same series under the old name. Annual generation already includes utilization; the extra load-factor weight is intentional for this index and is not a second physical emission term. The efficiency weight sits in the numerator. A tonne estimate would need fuel consumed and would put efficiency in the denominator. This version does not report tonnes.
- **Target-derived column (`Emission_ratio`):** `emission_proxy_score / country total` is written on the audit export. It is **not** an EBM feature unless `python run_pipeline.py --include-emission-ratio` is used. The default R² in [docs/evaluation.md](docs/evaluation.md) is without that column.
- **Temporal split:** Train = commissioning year ≤ 2010 (10,661 plants). Validation = 2011–2015 (3,737 plants); the operating threshold **0.1506** is frozen here and is not refit on test. Test = year > 2015 (3,049 plants). The 17,489 plants with no commissioning year are scored for ranking only and stay out of train, validation, and test. A random 60/20/20 split is used only when the temporal cohorts are too small.
- **Screening Scenario Simulation:** Free text is embedded with the same TinyBERT loader as training (`model_config.load_tinybert()`). The default revision is commit `6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837`. `TINYBERT_REVISION` can change the training snapshot, and the tokenizer and the model must still resolve to the same commit. The dashboard then refuses that load when the resolved commit is not the one sealed in the PCA and EBM bundle (`visualizations/tinybert_revision.json`). That manifest is written only after the PCA, the EBM, the feature names, and the default row are all on disk, and it stores a SHA-256 of each file. An override can be internally consistent and still be incompatible with the saved EBM. A newer PCA left beside an older EBM fails the hash check even when both would name the same TinyBERT commit. The encoder saw structured plant strings, not maintenance reports. The tab is an embedding demonstration.

---

## Project structure

```
industrial-ai-governance-portal/
├── global_power_plant_database.csv   # WRI plant-level (or global_power_plant.csv)
├── Carbon_(CO2)_Emissions_by_Country.csv   # Kaggle CO2 by country (used if esg_country.csv missing)
├── esg_country.csv                    # Optional: country-level ESG (takes precedence if present)
├── run_pipeline.py                    # Primary entry point
├── benchmark_latency.py               # CPU latency of the proxy cascade
├── app.py                             # Streamlit: Industrial AI Governance Portal
├── notebooks/
│   └── ebm_lora_pipeline.ipynb        # Archived draft
├── tests/
├── .github/
│   └── workflows/
│       └── tests.yml
├── visualizations/                    # Outputs (e.g. Plotly HTML)
├── docs/                              # Evaluation, playbook, explainability, roadmap
├── requirements.txt
└── README.md
```

---

## Naming convention

| Level      | Variables |
|-----------|-----------|
| **Plant** | `country`, `primary_fuel` / `Fuel`, `capacity_mw` / `Capacity`, `generation_gwh` / `Generation`, `emission_proxy_score` (legacy alias `CO2_est`) |
| **Country** | `country`, `Total_Emissions`, `CO2_per_capita`, `co2_intensity_inverse` (inverted CO₂ per capita, not a full ESG index). Optional `esg_country.csv` is merged when it sits next to the Kaggle file. |
| **Merged** | `Emission_ratio` = emission_proxy_score / exogenous country total (Kaggle `Total_Emissions`; no sum of the plant index) |

`run_pipeline.py` normalizes common column-name variants (e.g. WRI lowercase vs World Bank).

---

## Data checklist (exact filenames for reproducibility)

| File | Source | Required by |
|------|--------|-------------|
| **`global_power_plant_database.csv`** | WRI Global Power Plant Database (see below) | `run_pipeline.py` |
| **`Carbon_(CO2)_Emissions_by_Country.csv`** | Kaggle – Carbon CO2 Emissions (see below) | `run_pipeline.py` (used when `esg_country.csv` is absent) |
| **`esg_country.csv`** | World Bank ESG export (optional) | Overrides Kaggle CO2 if present |

Place all files in the **project root** (same folder as `run_pipeline.py`). If WRI names the plant file differently, rename it to `global_power_plant_database.csv`.

---

## Datasets (official / demo)

### 1. Global Power Plant Database (WRI)

- **Owner:** World Resources Institute (WRI)  
- **Use:** Plant-level (engineering, operations)  
- **Link:** [https://datasets.wri.org/dataset/globalpowerplantdatabase](https://datasets.wri.org/dataset/globalpowerplantdatabase)  
- **Format:** CSV  
- **Key columns:** `country`, `primary_fuel`, `capacity_mw`, `generation_gwh`, `latitude`, `longitude`  
- **Save as:** **`global_power_plant_database.csv`** in the project root (required by `run_pipeline.py`).

### 2. ESG / emissions by country (World Bank)

- **Owner:** World Bank  
- **Use:** Country-level ESG / reporting  
- **Link:** [World Bank ESG Data](https://databank.worldbank.org/source/environment-social-and-governance-(esg)-data)  
- **Format:** Export to CSV (select indicators, then export).  
- **Suggested indicators:** `EN.ATM.CO2E.PC`, `EN.ATM.CO2E.KT`, `EG.USE.PCAP.KG.OE`, `CC.EST` (governance).  
- Ensure the export has a **country** (or **Country**) column. If it has several years, the pipeline keeps the **latest year per ISO-3**. If it has no year column, it keeps **one row per ISO-3** (the first row). The contract used is stored in `run_metadata.json` under `country_source`.  
- Save as: **`esg_country.csv`** in the project root.  
- If your export uses different names, add columns: `ESG_score` (0–100) and `Total_Emissions` (or equivalent CO2 total) so `run_pipeline.py` can merge and compute `Emission_ratio`.

### 3. Kaggle CO2 by country (integrated)

- **CO2 Emissions by Country:** [Kaggle – Carbon CO2 Emissions](https://www.kaggle.com/datasets/ravindrasinghrana/carbon-co2-emissions)  
- **Filename:** `Carbon_(CO2)_Emissions_by_Country.csv` in the project root.  
- **Columns used:** `Country`, `Date`, `Kilotons of Co2`, `Metric Tons Per Capita`, `Region`.  
- The pipeline joins **on ISO 3166-1 alpha-3** (WRI `country`): Kaggle country names are mapped to ISO via a built-in fallback dict and optional `pycountry` for robustness. Unmapped names fall back to matching WRI `country_long`. This improves WRI–Kaggle compatibility over name-only matching.

---

## Join (minimal viable)

- **Plant:** `country`  
- **ESG:** `country` (or `Country`) + optionally `year`  
- For the pilot: use **one year** (e.g. 2020–2022) or aggregate ESG by country (e.g. 3-year average).

---

## Setup and run

1. **Create environment and install dependencies**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   pip install -r requirements.txt
   ```

2. **Place data files** (see **Data checklist** above)

   Required: `global_power_plant_database.csv` and `Carbon_(CO2)_Emissions_by_Country.csv` in the project root. Optional: `esg_country.csv`.

3. **Run the pipeline** (recommended)

   From the project root:

   ```bash
   python run_pipeline.py
   ```

   This prints metrics for `docs/evaluation.md` and writes `visualizations/risk_ranking_top10pct.csv` and `visualizations/governance_drift_dashboard.html`.

   On Windows PowerShell, this script installs dependencies and runs the same pipeline (Python 3.12 from `%LOCALAPPDATA%\Programs\Python\Python312` if present):

   ```powershell
   .\install_and_run.ps1
   ```

4. **Notebook (archived draft)**

   `notebooks/ebm_lora_pipeline.ipynb` is an archived draft. It does not match the current split or feature set. Use `run_pipeline.py`.

5. **Outputs**

   - **Governance & drift dashboard:** cohort drift (PSI per feature) and prediction drift (train cohort vs test cohort); status OK/WARN/ALERT; saved as `visualizations/governance_drift_dashboard.html`.
   - **Risk ranking:** top 3,500 plants by `emission_proxy_score` (`visualizations/risk_ranking_top10pct.csv`). Universe size is `run_metadata.json` (`universe_count` 34,936), not `len(CSV) × 10`. Prefer this list over a binary label (see [docs/evaluation.md](docs/evaluation.md)).
   - Other Plotly plots and saved HTML in `visualizations/`.
   - **Evaluation:** hold-out metrics, the 0.1506 operating point, and CPU latency are in [docs/evaluation.md](docs/evaluation.md).

6. **Streamlit dashboard**

   ```bash
   pip install streamlit
   streamlit run app.py
   ```

   See [Streamlit dashboard](#streamlit-dashboard-apppy) above. Requires pipeline outputs in `visualizations/`.

7. **Full documentation .docx (optional)**

   ```bash
   python generate_full_docx.py
   ```

   Writes `visualizations/Enterprise_EBM_LoRA_Full_Documentation.docx` (all Markdown files plus a Streamlit guide).

8. **Pilot report .docx (optional)**

   ```bash
   python generate_report_docx.py
   ```

   Writes `visualizations/EBM_TinyBERT_Pilot_Report.docx`.

9. **Tests (optional)**

   ```bash
   python -m pytest tests/ -v
   ```

   Pipeline and app path/CSV tests (`pytest` is listed in `requirements.txt`).

---

## Recommended features (EBM-friendly)

These are inputs. `emission_proxy_score` (legacy alias `CO2_est`) is the target proxy, not an input feature.

- **Plant-level:** `Capacity_norm`, `Generation_norm`, `commissioning_year`, and one-hot `Fuel_*`.
- **Country-level:** `CO2_per_capita`, `Total_Emissions`, `co2_intensity_inverse` (inverted CO₂ per capita, not a full ESG index).
- **Text (when embeddings are on):** `bert_0`…`bert_9`.

All of these columns are tabular, explainable, and auditable. `Emission_ratio` is written on the export and is not a default input.

---

## Governance & drift monitoring

`run_pipeline.py` writes the governance dashboard. PSI and the Kolmogorov–Smirnov comparison are cohort drift: the older training plants versus the newer test plants. This is not a live production monitor.

- **Data drift:** Population Stability Index (PSI) per feature between the training cohort and the test cohort. `commissioning_year` is left out of the status, because that age gap is built into the split. Features at or above 0.25 are ALERT; features from 0.15 up to 0.25 are WARN.
- **Prediction drift:** Train-cohort versus test-cohort score distribution (Kolmogorov–Smirnov). A shift here means the score distribution moved between those two cohorts.
- **Status:** OK / WARN / ALERT.

Output: `visualizations/governance_drift_dashboard.html`. Thresholds `DRIFT_PSI_WARN` (0.15) and `DRIFT_PSI_ALERT` (0.25) are set in `run_pipeline.py`.

---

## Compliance note

Workflow is replicable with the operator's proprietary plant data. Tier-1 public sources (WRI + World Bank) support audit trails and governance documentation in this demo.
