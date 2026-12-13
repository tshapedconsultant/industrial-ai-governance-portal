# EBM + Semantic Embeddings (TinyBERT) Pilot – Plant-level + ESG Country

**Industrial AI Governance Portal** — portfolio case study (public data)  
Pipeline: WRI Global Power Plant Database + ESG/country data → Explainable Boosting Machine → TinyBERT semantic embeddings → Streamlit dashboard. Glass-box method applicable to regulated industrial operators (energy, commodities, insurance).

**Data (public):** WRI plant-level CSV, World Bank / Kaggle country CO₂ — no proprietary operator data in this repo.

**Text path:** frozen TinyBERT (no fine-tuning). The published metrics are the full embeddings run (`python run_pipeline.py`, 31 features, `bert_0`…`bert_9`). See [docs/evaluation.md](docs/evaluation.md).

**Primary entry point:** `run_pipeline.py` (run from project root). `notebooks/ebm_lora_pipeline.ipynb` is an earlier draft and does not match the current split or feature set.

> *For the operator in regulated industrial operations, explainability is not an ML metric—it is a safety and compliance metric. I chose EBM because it allows an engineer to validate the physics of the model by looking at the behaviour curves, and even correct them manually if they contradict their experience. I prefer a model that a human can understand and control over a "black box" that is marginally more accurate but no one dares to use in safety-critical or cross-border deployments.*

> *To optimize performance and operational sustainability, I designed a cascading inference architecture: First, a deterministic module (TF-IDF) scans reports for mandatory regulatory risk terms. This covers 80% of critical cases with near-zero computational cost and total explainability. Only if this module does not detect explicit risk do we activate the probabilistic module (TinyBERT) to semantically analyze the text and detect implicit or poorly worded risks. This ensures we never miss an obvious alert and reserve heavy computation only where it adds real marginal value.*

---

## What the app does & why it matters for industrial operations

### Technical functionality

The Streamlit application is a **real-time safety risk assessment dashboard**. It acts as a second opinion for plant operators by combining structured operational data with unstructured text.

1. **Hybrid data ingestion:** It takes **physical parameters** (Capacity, Fuel Type, country) and **unstructured text** (e.g. maintenance logs or synthetic plant descriptions).
2. **Risk processing:** Text is processed with a **hybrid NLP path** (TF-IDF for keywords in the roadmap; TinyBERT + PCA for semantic context in v1). Output is fed into an **Explainable Boosting Machine (EBM)**.
3. **Transparent decision support:** The app outputs a **unitless risk score** (model proxy for ranking, not calibrated tCO₂/year) and **local EBM explanations**. Engineers can see *why* a plant ranks high (capacity, generation, fuel, and semantic PCs when embeddings were trained).

### Business value for the operator (case-study framing)

- **Safety first:** Precision@10% of the proxy ranking is **65.9%**, against **61.0%** when ranking by generation alone. R² of the proxy on test is **0.9287**, against **0.7048** for a generation-only linear model. The recall target of 80% is met on validation; the same frozen threshold recalls **72.0%** on the newer test cohort. The audit file holds the top **3,500** plants of 34,936: every Critical plant, every High plant, and Monitor through rank 3,500.
- **Engineer trust (glass-box AI):** Unlike black-box deep learning, the EBM provides **local feature importance** per prediction. Field engineers can validate the logic behind each alert.
- **Governance-ready & efficient:** PCA-compressed embeddings and CPU-friendly EBM keep the stack lightweight for edge or low-connectivity sites; map outputs to the operator's jurisdiction (AI Act, sector HSE, internal model risk). Measured CPU latency: Phase 1 proxy TF-IDF p50 **0.501 ms** (p95 1.499 ms, p99 2.140 ms); Phase 2 TinyBERT p50 **2.950 ms** (p95 4.256 ms, p99 5.002 ms). The 80% Phase 1 rate is assumed, not measured traffic; under that assumption the weighted mean is **1.09 ms** and the sum of p99 figures is **7.14 ms**.

*Hold-out figures and the feature list: [docs/evaluation.md](docs/evaluation.md).*

---

## Streamlit dashboard (`app.py`)

**Title:** Industrial AI Governance Portal · Glass-Box Emission Risk Ranking  
**Run:** `streamlit run app.py` → http://127.0.0.1:8501

Portfolio case study on **public WRI / World Bank / Kaggle data** — global ranking (CHN, IND, POL, etc.), sector-honest framing (not EU-only regulatory scope).

### Header & KPIs (four honest metrics)

| KPI | Meaning |
|-----|---------|
| **Plants in Top 10% Risk Tier** | Rows in export after fuel filter (~500 = top decile of N≈5000 inferred) |
| **Critical Tier (Top 1%)** | `risk_rank` ≤ ceil(1% × N) (~50 plants) |
| **Risk Score (mean, normalized)** | Mean proxy score — **not tonnes/year** |
| **Governance Status** | Parsed from `governance_drift_dashboard.html` (OK / WARN / **ALERT**) |

### Audit tiers (table + sidebar filter)

Inferred universe **N ≈ len(CSV) × 10** (export is top 10% only):

| Tier | Rule (global rank) | Typical count |
|------|-------------------|---------------|
| 🔴 **Critical** | ≤ 1% of N | ~50 |
| 🟠 **High** | ≤ 5% of N | ~250 |
| 🟡 **Monitor** | remainder of top 10% | ~250 |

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

- **CO₂ model:** Engineering-credible formula: `CO2 = generation × emission_factor[fuel] × load_factor × efficiency(fuel) × age_degradation × (1 - ccs_capture_rate)`. All factors are configurable and documented in `run_pipeline.py` (no black box).
- **Target-derived column (`Emission_ratio`):** `CO2_est / country total` is written on the audit export. It is **not** an EBM feature unless `python run_pipeline.py --include-emission-ratio` is used. The default R² in [docs/evaluation.md](docs/evaluation.md) is without that column.
- **Temporal split:** Train = older assets (commission_year ≤ 2015), test = newer (simulates real deployment). Fallback to random split if commissioning_year is missing or sample sizes are too small.
- **Screening Scenario Simulation:** The app tab for text-based risk is named **Screening Scenario Simulation** (not "Live Prediction") and includes a disclaimer: partial inputs, early screening only, use risk ranking for operational decisions. Top EBM contributions are mapped to **suggested actions** (e.g. Fuel_Gas ↑ → Combustion tuning audit).

---

## Project structure

```
industrial-ai-governance-portfolio/
├── global_power_plant_database.csv   # WRI plant-level (or global_power_plant.csv)
├── Carbon_(CO2)_Emissions_by_Country.csv   # Kaggle CO2 by country (used if esg_country.csv missing)
├── esg_country.csv                    # Optional: country-level ESG (takes precedence if present)
├── notebooks/
│   └── ebm_lora_pipeline.ipynb
├── visualizations/          # Outputs (e.g. Plotly HTML)
├── docs/                    # Evaluation, playbook, explainability, roadmap
├── app.py                   # Streamlit: Industrial AI Governance Portal
├── requirements.txt
└── README.md
```

---

## Naming convention

| Level      | Variables |
|-----------|-----------|
| **Plant** | `country`, `primary_fuel` / `Fuel`, `capacity_mw` / `Capacity`, `generation_gwh` / `Generation`, `CO2_est` |
| **Country** | `country`, `Total_Emissions`, `CO2_per_capita`, `co2_intensity_inverse` (inverted CO₂ per capita, not a full ESG index). Optional `esg_country.csv` is merged when it sits next to the Kaggle file. |
| **Merged** | `Emission_ratio` = CO2_est / exogenous country total (Kaggle `Total_Emissions`; no sum of CO2_est) |

The notebook normalizes common column-name variants (e.g. WRI lowercase vs World Bank).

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
- Ensure the export has a **country** (or **Country**) column and a **year**; for the pilot, use one year or aggregate (e.g. 2020–2022).  
- Save as: **`esg_country.csv`** in the project root.  
- If your export uses different names, add columns: `ESG_score` (0–100) and `Total_Emissions` (or equivalent CO2 total) so the notebook can merge and compute `Emission_ratio`.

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
   Required: `global_power_plant_database.csv`, `Carbon_(CO2)_Emissions_by_Country.csv` in the project root. Optional: `esg_country.csv`.

3. **Run the pipeline** (recommended)  
   From the project root: `python run_pipeline.py` — prints metrics for `docs/evaluation.md` and writes `visualizations/risk_ranking_top10pct.csv` and `governance_drift_dashboard.html`.  
   Or: `.\install_and_run.ps1` (PowerShell) — installs deps and runs the pipeline (uses Python 3.12 from `%LOCALAPPDATA%\Programs\Python\Python312` if present).

4. **Run the notebook** (optional, same logic)  
   Open `notebooks/ebm_lora_pipeline.ipynb` in Cursor (or Jupyter) and run all cells. Run from project root or adjust `BASE` in the notebook if needed.

5. **Outputs**  
   - R² and EBM global explanation in the notebook.  
   - **Governance & drift dashboard:** data drift (PSI per feature) and prediction drift (train vs test); status OK/WARN/ALERT; saved as `visualizations/governance_drift_dashboard.html`.  
   - **Risk ranking (regression-based):** top 10% of plants by predicted CO2 (`risk_score`) for audit prioritization; saved as `visualizations/risk_ranking_top10pct.csv`. Prefer this over binary red/green labels (see [docs/evaluation.md](docs/evaluation.md)).  
   - Other Plotly plots and saved HTML in `visualizations/`.  
   - **Evaluation:** hold-out metrics, the 0.1506 operating point, and CPU latency are in [docs/evaluation.md](docs/evaluation.md) (not in the notebook).

6. **Streamlit dashboard**  
   ```bash
   pip install streamlit
   streamlit run app.py
   ```  
   See [Streamlit dashboard](#streamlit-dashboard-apppy) above. Requires pipeline outputs in `visualizations/`.

7. **Full documentation .docx (optional)**  
   `python generate_full_docx.py` → `visualizations/Enterprise_EBM_LoRA_Full_Documentation.docx` (all .md + Streamlit guide).

8. **Pilot report .docx (optional)**  
   `python generate_report_docx.py` → `visualizations/EBM_TinyBERT_Pilot_Report.docx`.

9. **Tests (optional)**  
   `python -m pytest tests/ -v` — pipeline + app path/CSV tests (`pytest` in `requirements.txt`).

---

## Recommended features (EBM-friendly)

- **Plant-level:** `capacity_mw` (normalized), `primary_fuel` (one-hot), `generation_gwh`, `co2_estimated` (from fuel).  
- **Country-level:** `co2_per_capita`, `total_co2`, `energy_use_per_capita`, `esg_proxy_score` (normalized).  
All tabular, explainable, and auditable.

---

## Governance & drift monitoring

The notebook includes a **governance dashboard** (Step 6) that monitors:

- **Data drift:** Population Stability Index (PSI) per feature between training and test (live proxy). Features above threshold are flagged (WARN/ALERT).
- **Prediction drift:** Train vs test prediction distribution (Kolmogorov–Smirnov test). Significant shift suggests model behaviour change.
- **Status:** OK / WARN / ALERT for proactive retraining or rollback.

Output: `visualizations/governance_drift_dashboard.html`. Thresholds (e.g. `DRIFT_PSI_WARN`, `DRIFT_PSI_ALERT`) can be tuned in the notebook.

---

## Compliance note

Workflow is replicable with the operator's proprietary plant data. Tier-1 public sources (WRI + World Bank) support audit trails and governance documentation in this demo.
