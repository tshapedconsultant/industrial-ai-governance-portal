"""
Run EBM + TinyBERT embeddings pipeline (same logic as notebook).
Entry point: python run_pipeline.py [--skip-embeddings] [--include-emission-ratio] [--out-dir DIR] [--temporal-cutoff YEAR]

For production: script is importable; execution only when run as __main__.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

# Project root: directory containing this script (used for data paths and output)
BASE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Data paths and loading
# ---------------------------------------------------------------------------

def get_paths(base=None):
    """Resolve base directory and file paths for plant and country CO2 data."""
    base = base or BASE
    # Prefer WRI standard filename; fallback to shortened name used in some exports
    plant_path = os.path.join(base, "global_power_plant_database.csv")
    if not os.path.isfile(plant_path):
        plant_path = os.path.join(base, "global_power_plant.csv")
    kaggle_co2_path = os.path.join(base, "Carbon_(CO2)_Emissions_by_Country.csv")
    return base, plant_path, kaggle_co2_path


def load_plant(plant_path):
    """Load WRI Global Power Plant CSV; normalize column names and derive a single Generation column."""
    df = pd.read_csv(plant_path, low_memory=False)
    # WRI often has year-specific generation columns; average them into one Generation column
    gen_cols = [c for c in df.columns if "generation_gwh" in c.lower() or "estimated_generation_gwh" in c.lower()]
    if gen_cols:
        df["Generation"] = df[gen_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    else:
        df["Generation"] = np.nan
    # Align with common names used later (Fuel, Capacity, Plant_Name)
    if "Fuel" not in df.columns and "primary_fuel" in df.columns:
        df = df.rename(columns={"primary_fuel": "Fuel"})
    if "Capacity" not in df.columns and "capacity_mw" in df.columns:
        df = df.rename(columns={"capacity_mw": "Capacity"})
    if "Plant_Name" not in df.columns and "name" in df.columns:
        df = df.rename(columns={"name": "Plant_Name"})
    return df


def _country_name_to_iso(name):
    """
    Map country name (e.g. Kaggle 'Country') to ISO 3166-1 alpha-3 (e.g. 'USA').
    WRI Global Power Plant uses 'country' = alpha-3. Uses pycountry if available; else fallback dict.
    Returns None if unmapped.
    """
    if not name or not isinstance(name, str):
        return None
    name = name.strip()
    # Fallback dict: Kaggle country name → ISO alpha-3 (WRI uses 3-letter)
    FALLBACK = {
        "United States": "USA", "United States of America": "USA", "USA": "USA",
        "United Kingdom": "GBR", "UK": "GBR", "Russian Federation": "RUS", "Russia": "RUS",
        "Iran": "IRN", "Iran, Islamic Rep.": "IRN", "South Korea": "KOR", "Korea, Rep.": "KOR",
        "North Korea": "PRK", "Korea, Dem. Rep.": "PRK",
        "Venezuela": "VEN", "Venezuela, RB": "VEN", "Venezuela (Bolivarian Republic of)": "VEN",
        "Bolivia": "BOL", "Plurinational State of Bolivia": "BOL", "Bolivia (Plurinational State of)": "BOL",
        "Tanzania": "TZA", "United Republic of Tanzania": "TZA", "Tanzania, United Rep. of": "TZA",
        "Viet Nam": "VNM", "Vietnam": "VNM",
        "Cabo Verde": "CPV", "Cape Verde": "CPV",
        "Antigua And Barbuda": "ATG", "Antigua and Barbuda": "ATG",
        "Bosnia": "BIH", "Bosnia and Herzegovina": "BIH", "Bosnia And Herzegovina": "BIH",
        "Syria": "SYR", "Syrian Arab Republic": "SYR",
        "Egypt": "EGY", "Egypt, Arab Rep.": "EGY",
        "Laos": "LAO", "Lao PDR": "LAO", "Lao People's Democratic Republic": "LAO",
        "Brunei": "BRN", "Brunei Darussalam": "BRN",
        "Trinidad And Tobago": "TTO", "Trinidad and Tobago": "TTO",
        "Saint Kitts And Nevis": "KNA", "Saint Lucia": "LCA", "Saint Vincent And The Grenadines": "VCT",
        "Taiwan": "TWN", "Hong Kong": "HKG", "Macau": "MAC", "Macao": "MAC",
        "Czech Republic": "CZE", "Czechia": "CZE",
        "Macedonia": "MKD", "North Macedonia": "MKD", "The former Yugoslav Republic of Macedonia": "MKD",
        "Turkey": "TUR", "Türkiye": "TUR",
        "Ivory Coast": "CIV", "Côte d'Ivoire": "CIV", "Cote d'Ivoire": "CIV",
        "Republic of the Congo": "COG", "Congo, Rep.": "COG",
        "Democratic Republic of the Congo": "COD", "Congo, Dem. Rep.": "COD",
        "Sao Tome and Principe": "STP", "Sao Tome And Principe": "STP",
        "Eswatini": "SWZ", "Swaziland": "SWZ",
    }
    if name in FALLBACK:
        return FALLBACK[name]
    try:
        import pycountry
        match = pycountry.countries.search_fuzzy(name)
        if match:
            return match[0].alpha_3
    except (ImportError, LookupError, AttributeError):
        pass
    return None


def load_country(kaggle_co2_path, plant_df):
    """
    Build country-level dataframe: Kaggle CO2 by country → Total_Emissions, CO2_per_capita, ESG_norm.
    Join key: ISO 3166-1 alpha-3 (WRI 'country' = Kaggle Country name mapped via _country_name_to_iso) for stable compatibility.
    If ISO mapping fails for a Kaggle country, fallback: merge on country_long (name) for that row only.
    ESG_norm: 0–1 proxy (higher = lower CO2 per capita). If Kaggle file is missing, returns minimal list with ESG_norm=0.5.
    """
    if os.path.exists(kaggle_co2_path):
        co2_df = pd.read_csv(kaggle_co2_path)
        co2_df["Kilotons of Co2"] = pd.to_numeric(co2_df["Kilotons of Co2"], errors="coerce")
        co2_df["Metric Tons Per Capita"] = pd.to_numeric(co2_df["Metric Tons Per Capita"], errors="coerce")
        co2_df = co2_df.dropna(subset=["Kilotons of Co2", "Metric Tons Per Capita"])
        co2_df = co2_df[(co2_df["Kilotons of Co2"] >= 0) & (co2_df["Metric Tons Per Capita"] >= 0)]
        date_parsed = pd.to_datetime(co2_df["Date"], format="%m-%d-%Y", errors="coerce")
        if date_parsed.isna().all():
            date_parsed = pd.to_datetime(co2_df["Date"].astype(str), dayfirst=False, errors="coerce")
        if date_parsed.isna().any():
            for fmt in ["%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d"]:
                mask = date_parsed.isna()
                if not mask.any():
                    break
                date_parsed = date_parsed.fillna(
                    pd.to_datetime(co2_df.loc[mask, "Date"].astype(str), format=fmt, errors="coerce")
                )
        co2_df["Year"] = date_parsed.dt.year
        recent = co2_df[co2_df["Year"] >= co2_df["Year"].max() - 4]
        kaggle_agg = recent.groupby("Country").agg(
            Total_Emissions=("Kilotons of Co2", "mean"),
            CO2_per_capita=("Metric Tons Per Capita", "mean"),
        ).reset_index()
        # Map Kaggle country name → ISO 3166-1 alpha-3 (WRI 'country' is a 3-letter code)
        kaggle_agg["country"] = kaggle_agg["Country"].map(_country_name_to_iso)
        # Use ISO where available; else fallback: match WRI country_long so we don't drop rows
        has_iso = kaggle_agg["country"].notna()
        country_df_iso = kaggle_agg.loc[has_iso].copy()
        country_df_iso = country_df_iso.drop(columns=["Country"], errors="ignore")
        if "country_long" in plant_df.columns:
            country_codes = plant_df[["country", "country_long"]].drop_duplicates()
            fallback = kaggle_agg.loc[~has_iso].merge(
                country_codes, left_on="Country", right_on="country_long", how="inner"
            )
            fallback = fallback.drop(columns=["country_long", "Country"], errors="ignore")
            if len(fallback) > 0:
                country_df_iso = pd.concat([country_df_iso, fallback], ignore_index=True)
        country_df = country_df_iso.drop_duplicates(subset=["country"], keep="first").copy()
        cap = country_df["CO2_per_capita"]
        country_df["ESG_norm"] = 1 - (cap - cap.min()) / (cap.max() - cap.min() + 1e-8)
    else:
        country_df = plant_df[["country"]].drop_duplicates().copy()
        country_df["ESG_norm"] = 0.5
    return country_df


# ---------------------------------------------------------------------------
# Plant cleaning and CO2 engineering formula
# ---------------------------------------------------------------------------

def clean_plant(plant_df, fuel_col="Fuel", cap_col="Capacity", gen_col="Generation", impute_median=True):
    """Drop duplicate plants by ID; coerce numeric columns; fill missing fuel with Other.

    Median imputation of capacity and generation is optional. The training pipeline
    passes impute_median=False and fills those columns with training-split medians
    after the temporal split, so test rows do not enter the imputer.
    """
    plant_df = plant_df.copy()
    if "gppd_idnr" in plant_df.columns and plant_df["gppd_idnr"].notna().any():
        plant_df = plant_df.drop_duplicates(subset=["gppd_idnr"], keep="first")
    plant_df[cap_col] = pd.to_numeric(plant_df[cap_col], errors="coerce")
    plant_df[gen_col] = pd.to_numeric(plant_df[gen_col], errors="coerce")
    if impute_median:
        plant_df[cap_col] = plant_df[cap_col].fillna(plant_df[cap_col].median())
        plant_df[gen_col] = plant_df[gen_col].fillna(plant_df[gen_col].median())
    plant_df[fuel_col] = plant_df[fuel_col].fillna("Other")
    return plant_df


# Engineering CO2 formula constants (configurable, transparent)
# Used for plant-level CO2_est: generation × emission_factor × load_factor × efficiency × age_degradation × (1 - CCS)
EMISSION_FACTOR = {"Coal": 1.0, "Gas": 0.5, "Oil": 0.8, "Hydro": 0.0, "Solar": 0.0, "Wind": 0.0, "Nuclear": 0.0}
EFFICIENCY_BY_FUEL = {"Coal": 0.38, "Gas": 0.45, "Oil": 0.38, "Hydro": 1.0, "Solar": 1.0, "Wind": 1.0, "Nuclear": 0.33}
CURRENT_YEAR_REF = 2023
CCS_CAPTURE_RATE_DEFAULT = 0.0  # Optional: set per plant if CCS data available


def add_commissioning_year(plant_df):
    """Ensure commissioning_year exists (from alternate column name if needed), then clip to [1950, CURRENT_YEAR_REF] and fill missing with 2000."""
    if "commissioning_year" not in plant_df.columns:
        year_col = [c for c in plant_df.columns if "year" in c.lower() and "commission" in c.lower()]
        if year_col:
            plant_df["commissioning_year"] = pd.to_numeric(plant_df[year_col[0]], errors="coerce")
        else:
            plant_df["commissioning_year"] = np.nan
    plant_df["commissioning_year"] = (
        pd.to_numeric(plant_df["commissioning_year"], errors="coerce").fillna(2000).clip(1950, CURRENT_YEAR_REF)
    )
    return plant_df


def co2_engineering(row, gen_col="Generation", cap_col="Capacity", fuel_col="Fuel"):
    """
    Engineering-credible CO2 estimate per plant (same formula as evaluation docs).
    Formula: generation × emission_factor × load_factor × efficiency × age_degradation × (1 - CCS).
    Load factor = utilization vs 8760 h/year; age_degradation increases estimate for older plants.
    """
    g, cap = row[gen_col], row[cap_col]
    fuel = str(row[fuel_col]).strip()
    ef = EMISSION_FACTOR.get(fuel, 0.3)
    load_factor = (g / (cap + 1e-8)) / 8760.0 if cap and cap > 0 else 0.5
    load_factor = np.clip(load_factor, 0.05, 1.0)
    eff = EFFICIENCY_BY_FUEL.get(fuel, 0.4)
    age = CURRENT_YEAR_REF - row["commissioning_year"]
    age_degradation = 1.0 + 0.008 * np.clip(age, 0, 50)
    ccs = row.get("ccs_capture_rate", CCS_CAPTURE_RATE_DEFAULT) if "ccs_capture_rate" in row.index else CCS_CAPTURE_RATE_DEFAULT
    ccs = np.clip(float(ccs), 0.0, 1.0) if isinstance(ccs, (int, float, np.floating)) else CCS_CAPTURE_RATE_DEFAULT
    return (g or 0) * ef * load_factor * eff * age_degradation * (1.0 - ccs)


# ---------------------------------------------------------------------------
# Text embeddings (TinyBERT) and PCA
# ---------------------------------------------------------------------------

def get_lightweight_embeddings(text_series, model_name="prajjwal1/bert-tiny", max_length=128, embed_dims=None):
    """
    Compute BERT-tiny CLS embeddings for a series of texts (CPU-friendly).
    Returns (n_samples, 128) when embed_dims is None (for PCA); otherwise first embed_dims dimensions.
    """
    try:
        from transformers import AutoModel, AutoTokenizer
        import torch
    except (ImportError, OSError) as e:
        # OSError on Windows: torch can fail loading c10.dll if VC++ Redistributable is missing
        if isinstance(e, OSError) and "c10" in str(e):
            print("  Skipping BERT: PyTorch failed to load (missing VC++ Redistributable on Windows?). Install: https://aka.ms/vs/17/release/vc_redist.x64.exe")
        return None
    print(f"  Loading nano model ({model_name}) for CPU...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    embeddings = []
    n = len(text_series)
    with torch.no_grad():
        for i, text in enumerate(text_series):
            if i > 0 and i % 1000 == 0:
                print(f"  Processed {i}/{n} texts...")
            inputs = tokenizer(str(text), return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            outputs = model(**inputs)
            # CLS token = first position in last hidden state (standard for sentence embedding)
            cls_embed = outputs.last_hidden_state[:, 0, :].numpy().flatten()
            embeddings.append(cls_embed)
    out = np.array(embeddings)
    if embed_dims is not None and out.shape[1] > embed_dims:
        return out[:, :embed_dims]
    return out


def build_text_column(merged_df):
    """Build a single text series for embedding: prefer esg_policy; else concatenate plant name, fuel, capacity, country."""
    if "esg_policy" in merged_df.columns:
        return merged_df["esg_policy"].fillna("No policy provided").astype(str)
    name_col = "Plant_Name" if "Plant_Name" in merged_df.columns else ("name" if "name" in merged_df.columns else None)
    parts = []
    if name_col:
        parts.append(merged_df[name_col].fillna("Plant").astype(str))
    if "Fuel" in merged_df.columns:
        parts.append(merged_df["Fuel"].fillna("").astype(str))
    if "Capacity" in merged_df.columns:
        parts.append(merged_df["Capacity"].apply(lambda x: f"{x:.0f} MW" if pd.notna(x) else ""))
    if "country" in merged_df.columns:
        parts.append(merged_df["country"].fillna("").astype(str))
    if len(parts) == 1:
        return parts[0]
    if parts:
        return parts[0].str.cat(parts[1:], sep=" ")
    return pd.Series(["No description"] * len(merged_df), index=merged_df.index)


def fit_transform_pca(matrix, train_mask, n_components=10):
    """Fit PCA on training rows only and transform every row (train, test, and full universe)."""
    from sklearn.decomposition import PCA
    mask = np.asarray(train_mask, dtype=bool)
    if mask.shape[0] != len(matrix):
        raise ValueError("train_mask length must match the embedding matrix")
    fit_X = matrix[mask]
    if len(fit_X) == 0:
        raise ValueError("PCA fit requires at least one training row")
    n_comp = int(min(n_components, fit_X.shape[0], fit_X.shape[1]))
    n_comp = max(n_comp, 1)
    pca = PCA(n_components=n_comp)
    pca.fit(fit_X)
    return pca, pca.transform(matrix)


def run_embeddings_and_pca(merged_df, base, skip_embeddings=False, train_mask=None):
    """
    Compute frozen BERT-tiny embeddings, then reduce to 10 PCs (bert_0..bert_9).

    TinyBERT weights are not fit on this data. PCA is fit on training rows only
    (train_mask) and applied to the full frame. If train_mask is omitted, PCA is
    fit on every row (callers that have not split yet).
    If --skip-embeddings or transformers/joblib/PCA missing, returns empty bert_cols
    (or a text_embed_0..4 fallback when embeddings exist but PCA cannot be saved).
    """
    text_col = build_text_column(merged_df)
    try:
        import joblib
        from sklearn.decomposition import PCA
    except ImportError:
        joblib = None
        PCA = None
    bert_cols = []
    if skip_embeddings:
        print("  Skipping text embeddings (--skip-embeddings).")
        return merged_df, bert_cols
    nano_embeddings_full = get_lightweight_embeddings(text_col, embed_dims=None)
    if nano_embeddings_full is not None and PCA is not None and joblib is not None:
        if train_mask is None:
            row_mask = np.ones(len(merged_df), dtype=bool)
        else:
            row_mask = np.asarray(train_mask, dtype=bool)
        pca, bert_pca = fit_transform_pca(nano_embeddings_full, row_mask, n_components=10)
        viz_dir = os.path.join(base, "visualizations")
        os.makedirs(viz_dir, exist_ok=True)
        joblib.dump(pca, os.path.join(viz_dir, "pca_adapter.joblib"))
        print("  PCA adapter saved to visualizations/pca_adapter.joblib (fit on training rows only).")
        n_comp = bert_pca.shape[1]
        for i in range(n_comp):
            merged_df[f"bert_{i}"] = bert_pca[:, i]
        print(f"  BERT embeddings reduced to {n_comp} PCs (bert_0..bert_{n_comp - 1}) via PCA fit on the training split.")
        bert_cols = [f"bert_{i}" for i in range(n_comp)]
    else:
        if nano_embeddings_full is None:
            print("  Skipping text embeddings (transformers/torch not available or PyTorch DLL failed on Windows).")
        else:
            # Fallback: use first 5 raw dimensions as text_embed_* when PCA/joblib unavailable
            for i in range(min(5, nano_embeddings_full.shape[1])):
                merged_df[f"text_embed_{i}"] = nano_embeddings_full[:, i]
            bert_cols = [c for c in merged_df.columns if c.startswith("text_embed_")]
            print("  Lightweight text embeddings integrated (text_embed_0..4, no PCA).")
    return merged_df, bert_cols


# ---------------------------------------------------------------------------
# Feature matrix, train/test split, EBM training, artifacts
# ---------------------------------------------------------------------------

def _is_model_column(series, name):
    """True for numeric model inputs, boolean fuel dummies, and embedding columns."""
    if name.startswith("bert_") or name.startswith("text_embed_"):
        return True
    if series.dtype == bool or str(series.dtype) == "boolean":
        return True
    return pd.api.types.is_numeric_dtype(series)


def minmax_from_train(series, train_mask):
    """Min-max scale a column using the training rows' min and max, then apply that scale to every row."""
    mask = train_mask if isinstance(train_mask, pd.Series) else pd.Series(np.asarray(train_mask, dtype=bool), index=series.index)
    mask = mask.reindex(series.index).fillna(False).astype(bool)
    train_vals = series.loc[mask]
    mn = train_vals.min()
    mx = train_vals.max()
    if pd.isna(mn) or pd.isna(mx):
        return pd.Series(0.0, index=series.index)
    return (series - mn) / (mx - mn + 1e-8)


def fillna_train_median(series, train_mask):
    """Fill NaNs with the training-row median. Test values do not enter the median."""
    mask = train_mask if isinstance(train_mask, pd.Series) else pd.Series(np.asarray(train_mask, dtype=bool), index=series.index)
    mask = mask.reindex(series.index).fillna(False).astype(bool)
    med = series.loc[mask].median()
    if pd.isna(med):
        med = 0.0
    return series.fillna(med)


def fillna_frame_train_median(frame, train_mask):
    """Fill each column with its training-row median, then fill any remaining NaN with 0."""
    mask = train_mask if isinstance(train_mask, pd.Series) else pd.Series(np.asarray(train_mask, dtype=bool), index=frame.index)
    mask = mask.reindex(frame.index).fillna(False).astype(bool)
    medians = frame.loc[mask].median(numeric_only=True)
    return frame.fillna(medians).fillna(0.0)


def resolve_train_index(df, cutoff_year=2015):
    """
    Training index labels using the same rule as temporal_split.

    Train = commissioning_year <= cutoff when both sides are large enough;
    otherwise a random 80/20 split (random_state=42) on this frame.
    """
    from sklearn.model_selection import train_test_split
    if "commissioning_year" in df.columns:
        idx_train = df.index[df["commissioning_year"] <= cutoff_year]
        idx_test = df.index[df["commissioning_year"] > cutoff_year]
        if len(idx_test) >= 50 and len(idx_train) >= 100:
            print(f"  Temporal split: train={len(idx_train)} (commission_year<={cutoff_year}), test={len(idx_test)} (newer).")
            return idx_train
        print("  Temporal split skipped (too few in train/test); using random split.")
    idx_train, _idx_test = train_test_split(df.index, test_size=0.2, random_state=42)
    return idx_train


def build_feature_matrix(merged_df, bert_cols, include_emission_ratio=False, impute=True):
    """
    Define the EBM feature set.

    Default base columns: Capacity_norm, Generation_norm, ESG_norm. Emission_ratio
    (CO2_est / country total) is target-derived and excluded unless
    include_emission_ratio is True. Fuel dummies, country features, optional
    commissioning_year, and bert_* / text_embed_* follow.

    When impute is True, NaNs are filled with this frame's own column medians
    (unit-test convenience). The training pipeline passes impute=False and fills
    with training medians after the split.
    """
    base_features = ["Capacity_norm", "Generation_norm", "ESG_norm"]
    if include_emission_ratio:
        base_features = ["Capacity_norm", "Generation_norm", "Emission_ratio", "ESG_norm"]
    fuel_dummies = [c for c in merged_df.columns if c.startswith("Fuel_")]
    country_features = [c for c in ["CO2_per_capita", "Total_Emissions"] if c in merged_df.columns]
    optional = ["commissioning_year"] if "commissioning_year" in merged_df.columns else []
    FEATURES_FOR_EBM = base_features + fuel_dummies + country_features + optional + list(bert_cols)
    FEATURES_FOR_EBM = [
        f for f in FEATURES_FOR_EBM
        if f in merged_df.columns and _is_model_column(merged_df[f], f)
    ]
    # Fallback: use raw Capacity/Generation if _norm columns missing
    for raw in ["Capacity", "Generation"]:
        if raw in merged_df.columns and _is_model_column(merged_df[raw], raw) and raw not in FEATURES_FOR_EBM:
            if not any(x == f"{raw}_norm" for x in FEATURES_FOR_EBM):
                FEATURES_FOR_EBM.append(raw)
    X = merged_df[FEATURES_FOR_EBM].copy()
    if impute:
        X = X.fillna(X.median(numeric_only=True))
    y = merged_df["CO2_est"]
    return X, y, FEATURES_FOR_EBM


def temporal_split(X, y, merged_df, cutoff_year=2015):
    """
    Train/test split by time: train = plants with commissioning_year <= cutoff_year, test = newer.
    Ensures no future leakage. Fallback to random 80/20 if commissioning_year missing or sample sizes too small.
    """
    from sklearn.model_selection import train_test_split
    if "commissioning_year" in merged_df.columns:
        idx_train = merged_df[merged_df["commissioning_year"] <= cutoff_year].index.intersection(X.index)
        idx_test = merged_df[merged_df["commissioning_year"] > cutoff_year].index.intersection(X.index)
        if len(idx_test) >= 50 and len(idx_train) >= 100:
            print(f"  Temporal split: train={len(idx_train)} (commission_year<={cutoff_year}), test={len(idx_test)} (newer).")
            return X.loc[idx_train], X.loc[idx_test], y.loc[idx_train], y.loc[idx_test]
        print("  Temporal split skipped (too few in train/test); using random split.")
    return train_test_split(X, y, test_size=0.2, random_state=42)


def train_ebm(X_train, y_train):
    """Fit Explainable Boosting Regressor (same hyperparameters as notebook) for interpretable additive model."""
    from interpret.glassbox import ExplainableBoostingRegressor
    ebm = ExplainableBoostingRegressor(max_bins=128, max_interaction_bins=32, outer_bags=2, inner_bags=2)
    ebm.fit(X_train, y_train)
    return ebm


def save_artifacts(ebm, FEATURES_FOR_EBM, X_train, viz_dir):
    """Save EBM model, feature names, and default row (train median) for Streamlit app inference."""
    import joblib as _joblib
    _joblib.dump(ebm, os.path.join(viz_dir, "ebm_model.joblib"))
    with open(os.path.join(viz_dir, "ebm_feature_names.json"), "w") as f:
        json.dump(FEATURES_FOR_EBM, f)
    default_row = X_train.median().to_dict()
    with open(os.path.join(viz_dir, "ebm_default_row.json"), "w") as f:
        json.dump(
            {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in default_row.items()}, f
        )
    print("  EBM model and feature names saved to visualizations/ (for app inference).")


# ---------------------------------------------------------------------------
# Metrics, drift (PSI), governance dashboard, risk ranking export
# ---------------------------------------------------------------------------

def compute_metrics(ebm, X_train, X_test, y_train, y_test, y):
    """
    Regression: R2, RMSE, MAE (train/test). Binary (high emitter = above median): precision, recall, F1, ROC-AUC.
    PR curve: F1-optimal threshold and Recall>=80% threshold; average precision. Also mask of false negatives.
    """
    from sklearn.metrics import (
        confusion_matrix,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        precision_recall_curve,
        average_precision_score,
    )
    r2_train = ebm.score(X_train, y_train)
    r2_test = ebm.score(X_test, y_test)
    y_train_pred = ebm.predict(X_train)
    y_test_pred = ebm.predict(X_test)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
    mae_train = mean_absolute_error(y_train, y_train_pred)
    mae_test = mean_absolute_error(y_test, y_test_pred)
    gap_r2 = r2_train - r2_test
    # Binary task: "high emitter" = above median CO2_est
    threshold_median = y.median()
    threshold_top25 = y.quantile(0.75)
    y_test_bin = (y_test >= threshold_median).astype(int)
    y_test_bin_top25 = (y_test >= threshold_top25).astype(int)
    # Continuous scores for ROC/PR (min-max scaled predictions)
    y_test_prob = (y_test_pred - y_test_pred.min()) / (y_test_pred.max() - y_test_pred.min() + 1e-8)
    y_test_pred_bin = (y_test_pred >= threshold_median).astype(int)
    precision_test = precision_score(y_test_bin, y_test_pred_bin, zero_division=0)
    recall_test = recall_score(y_test_bin, y_test_pred_bin, zero_division=0)
    f1_test = f1_score(y_test_bin, y_test_pred_bin, zero_division=0)
    roc_auc_test = roc_auc_score(y_test_bin, y_test_prob)
    roc_auc_test_top25 = roc_auc_score(y_test_bin_top25, y_test_prob)
    # Precision-Recall: F1-optimal and Recall>=80% thresholds
    precision_curve, recall_curve, thresholds_pr = precision_recall_curve(y_test_bin, y_test_prob)
    f1_curve = np.where(
        (precision_curve + recall_curve) > 0,
        2 * precision_curve * recall_curve / (precision_curve + recall_curve),
        0,
    )
    idx_f1_opt = np.argmax(f1_curve[:-1])
    thresh_f1_opt = thresholds_pr[idx_f1_opt]
    pred_bin_f1_opt = (y_test_prob >= thresh_f1_opt).astype(int)
    prec_f1_opt = precision_score(y_test_bin, pred_bin_f1_opt, zero_division=0)
    rec_f1_opt = recall_score(y_test_bin, pred_bin_f1_opt, zero_division=0)
    f1_opt = f1_score(y_test_bin, pred_bin_f1_opt, zero_division=0)
    idx_rec80 = np.where(recall_curve >= 0.80)[0]
    if len(idx_rec80) > 0:
        i = idx_rec80[-1]
        thresh_rec80 = thresholds_pr[min(i, len(thresholds_pr) - 1)]
        pred_bin_rec80 = (y_test_prob >= thresh_rec80).astype(int)
        rec_rec80 = recall_score(y_test_bin, pred_bin_rec80, zero_division=0)
        prec_rec80 = precision_score(y_test_bin, pred_bin_rec80, zero_division=0)
        f1_rec80 = f1_score(y_test_bin, pred_bin_rec80, zero_division=0)
    else:
        thresh_rec80 = np.nan
        rec_rec80 = prec_rec80 = f1_rec80 = np.nan
    ap_score = average_precision_score(y_test_bin, y_test_prob)
    fn_mask = (np.asarray(y_test_bin) == 1) & (np.asarray(y_test_pred_bin) == 0)
    cm_default = confusion_matrix(y_test_bin, y_test_pred_bin).tolist()
    if len(idx_rec80) > 0:
        pred_bin_rec80_cm = (y_test_prob >= thresh_rec80).astype(int)
        cm_operational = confusion_matrix(y_test_bin, pred_bin_rec80_cm).tolist()
    else:
        cm_operational = cm_default
    return {
        "r2_train": r2_train, "r2_test": r2_test, "rmse_train": rmse_train, "rmse_test": rmse_test,
        "mae_train": mae_train, "mae_test": mae_test, "gap_r2": gap_r2,
        "precision_test": precision_test, "recall_test": recall_test, "f1_test": f1_test,
        "roc_auc_test": roc_auc_test, "roc_auc_test_top25": roc_auc_test_top25,
        "thresh_f1_opt": thresh_f1_opt, "prec_f1_opt": prec_f1_opt, "rec_f1_opt": rec_f1_opt, "f1_opt": f1_opt,
        "thresh_rec80": thresh_rec80, "prec_rec80": prec_rec80, "rec_rec80": rec_rec80, "f1_rec80": f1_rec80,
        "ap_score": ap_score, "fn_mask": fn_mask, "X_test": X_test, "y_test_bin": y_test_bin,
        "y_test_prob": y_test_prob,
        "confusion_matrix_default": cm_default,
        "confusion_matrix_operational": cm_operational,
        "n_test": int(len(y_test_bin)),
        "n_test_positive": int(y_test_bin.sum()),
    }


# Reference ablation: EBM tabular-only vs EBM + frozen TinyBERT (same temporal split).
BERT_EBM_ABLATION_REFERENCE = {
    "tabular_only": {
        "label": "EBM only (tabular features)",
        "precision_default": 0.9829,
        "precision_operational_80": 0.9828,
        "average_precision": 0.9786,
        "r2_test": 0.9404,
        "note": "Reference values from a --skip-embeddings run (98.3% precision at 80% recall).",
    },
    "with_bert": {
        "label": "EBM + TinyBERT (bert_0..bert_9 via PCA)",
        "precision_default": 0.9972,
        "precision_operational_80": 0.9970,
        "average_precision": 0.9983,
        "r2_test": 0.9404,
        "note": "Full run with embeddings (evaluation.md / generate_report_docx).",
    },
}


def save_pipeline_metrics(metrics, governance_status, viz_dir, temporal_cutoff=2015, with_bert=True):
    """Export scalar metrics and confusion matrices for the Streamlit diagnosis tab."""
    thresh_rec80 = metrics["thresh_rec80"]
    mode_key = "with_bert" if with_bert else "tabular_only"
    ablation = {k: dict(v) for k, v in BERT_EBM_ABLATION_REFERENCE.items()}
    ablation[mode_key].update(
        {
            "precision_default": float(metrics["precision_test"]),
            "precision_operational_80": float(metrics["prec_rec80"])
            if not np.isnan(metrics["prec_rec80"])
            else None,
            "average_precision": float(metrics["ap_score"]),
            "r2_test": float(metrics["r2_test"]),
            "note": "Latest pipeline run (this execution).",
        }
    )
    payload = {
        "r2_train": float(metrics["r2_train"]),
        "r2_test": float(metrics["r2_test"]),
        "gap_r2": float(metrics["gap_r2"]),
        "rmse_test": float(metrics["rmse_test"]),
        "mae_test": float(metrics["mae_test"]),
        "precision_test_default": float(metrics["precision_test"]),
        "recall_test_default": float(metrics["recall_test"]),
        "f1_test": float(metrics["f1_test"]),
        "roc_auc_test": float(metrics["roc_auc_test"]),
        "roc_auc_test_top25": float(metrics["roc_auc_test_top25"]),
        "average_precision": float(metrics["ap_score"]),
        "threshold_operational": None if np.isnan(thresh_rec80) else float(thresh_rec80),
        "precision_operational": float(metrics["prec_rec80"]) if not np.isnan(metrics["prec_rec80"]) else None,
        "recall_operational": float(metrics["rec_rec80"]) if not np.isnan(metrics["rec_rec80"]) else None,
        "f1_operational": float(metrics["f1_rec80"]) if not np.isnan(metrics["f1_rec80"]) else None,
        "governance_status": governance_status,
        "temporal_cutoff": int(temporal_cutoff),
        "confusion_matrix_default": metrics["confusion_matrix_default"],
        "confusion_matrix_operational": metrics["confusion_matrix_operational"],
        "confusion_labels": ["Low Emitter", "High Emitter"],
        "n_test": metrics["n_test"],
        "n_test_positive": metrics["n_test_positive"],
        "binary_definition": "High emitter = CO2_est above universe median",
        "with_bert": bool(with_bert),
        "embeddings_mode": "with_bert" if with_bert else "tabular_only",
        "bert_ebm_ablation": ablation,
    }
    out_path = os.path.join(viz_dir, "pipeline_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def psi(st, sp, n_bins=10):
    """Population Stability Index between two series (train vs test): measures distribution shift. Higher = more drift."""
    bp = np.percentile(st.dropna(), np.linspace(0, 100, n_bins + 1))
    bp = np.unique(bp)
    if len(bp) < 2:
        return 0.0
    tp = np.histogram(st.dropna(), bp)[0] / (st.notna().sum() or 1)
    pp = np.histogram(sp.dropna(), bp)[0] / (sp.notna().sum() or 1)
    tp, pp = np.clip(tp, 1e-6, 1), np.clip(pp, 1e-6, 1)
    return np.sum((pp - tp) * np.log(pp / tp))


def run_drift_and_governance(ebm, X_train, X_test, merged_df, FEATURES_FOR_EBM, viz_dir):
    """Compute PSI per feature (train vs test), build governance status (OK/WARN/ALERT), and write Plotly HTML dashboard.
    commissioning_year is excluded from status: under temporal split (train ≤ cutoff, test > cutoff) its drift is expected.
    """
    DRIFT_PSI_WARN = 0.15
    DRIFT_PSI_ALERT = 0.25
    drifts = [psi(X_train[c], X_test[c]) for c in X_train.columns]
    drift_df = pd.DataFrame({"feature": X_train.columns.tolist(), "psi": drifts})
    # Exclude commissioning_year from governance count (expected to drift under temporal split)
    drift_for_status = drift_df[drift_df["feature"] != "commissioning_year"]
    n_alert = (drift_for_status["psi"] >= DRIFT_PSI_ALERT).sum()
    n_warn = ((drift_for_status["psi"] >= DRIFT_PSI_WARN) & (drift_for_status["psi"] < DRIFT_PSI_ALERT)).sum()
    governance_status = "ALERT" if n_alert > 0 else ("WARN" if n_warn > 0 else "OK")
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    drift_df = drift_df.sort_values("psi", ascending=False).reset_index(drop=True)
    pred_train = ebm.predict(X_train)
    pred_test = ebm.predict(X_test)
    fig_drift = make_subplots(
        rows=2, cols=1,
        subplot_titles=(
            "Data drift (PSI) by feature – train vs test (commissioning_year drift expected with temporal split)",
            "Prediction distribution: train vs test",
        ),
        vertical_spacing=0.12,
    )
    # Color bars: red/orange/green for normal features; gray for commissioning_year (expected drift)
    colors = []
    for i, (feat, psi_val) in enumerate(zip(drift_df["feature"], drift_df["psi"])):
        if feat == "commissioning_year":
            colors.append("#95a5a6")  # Gray: expected drift under temporal split
        elif psi_val >= DRIFT_PSI_ALERT:
            colors.append("#e74c3c")  # Red: ALERT
        elif psi_val >= DRIFT_PSI_WARN:
            colors.append("#f39c12")  # Orange: WARN
        else:
            colors.append("#27ae60")  # Green: OK
    fig_drift.add_trace(
        go.Bar(x=drift_df["feature"], y=drift_df["psi"], marker_color=colors, name="PSI",
               hovertemplate="<b>%{x}</b><br>PSI: %{y:.3f}<extra>%{text}</extra>",
               text=["(Expected drift - temporal split)" if f == "commissioning_year" else "" for f in drift_df["feature"]]),
        row=1, col=1,
    )
    fig_drift.add_hline(y=DRIFT_PSI_ALERT, line_dash="dash", line_color="red", row=1, col=1)
    fig_drift.add_hline(y=DRIFT_PSI_WARN, line_dash="dot", line_color="orange", row=1, col=1)
    fig_drift.add_trace(go.Histogram(x=pred_train, name="Train", opacity=0.6, nbinsx=40), row=2, col=1)
    fig_drift.add_trace(go.Histogram(x=pred_test, name="Test (live proxy)", opacity=0.6, nbinsx=40), row=2, col=1)
    fig_drift.update_layout(
        height=700,
        title_text=f"Governance & Drift Dashboard — Status: {governance_status} (commissioning_year excluded from status)",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        annotations=[
            dict(
                x=0.5, y=-0.15, xref="paper", yref="paper",
                text="Note: commissioning_year (gray bar) shows high drift but is EXCLUDED from status because temporal split (train ≤ 2015, test > 2015) makes this drift expected and acceptable.",
                showarrow=False, font=dict(size=10, color="#7f8c8d"), align="center"
            )
        ],
    )
    fig_drift.update_xaxes(tickangle=-45, row=1, col=1)
    fig_drift.write_html(os.path.join(viz_dir, "governance_drift_dashboard.html"))
    return governance_status


def export_risk_ranking(merged_df, ebm, FEATURES_FOR_EBM, viz_dir, X_full):
    """
    Score every plant with the EBM using the feature matrix already transformed
    with training medians, training min-max, and training PCA. Sort by risk_score
    (predicted CO2_est), take the top 10%, and export a CSV for audit.
    Add a Fuel label from Fuel_* dummies for dashboard filtering.
    """
    y_pred_full = ebm.predict(X_full.loc[:, FEATURES_FOR_EBM])
    merged_df = merged_df.copy()
    merged_df["risk_score"] = y_pred_full
    risk_ranking = merged_df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    risk_ranking["risk_rank"] = np.arange(1, len(risk_ranking) + 1)
    top10pct = int(np.ceil(0.10 * len(risk_ranking)))
    risk_top10 = risk_ranking.head(top10pct).copy()
    fuel_dummy_cols = [c for c in risk_top10.columns if c.startswith("Fuel_")]
    if fuel_dummy_cols:
        risk_top10["Fuel"] = risk_top10[fuel_dummy_cols].idxmax(axis=1).str.replace("Fuel_", "", regex=False)
    else:
        risk_top10["Fuel"] = "Other"
    cols_export = [c for c in ["Plant_Name", "name", "country", "Fuel", "risk_score", "risk_rank", "CO2_est", "Emission_ratio"] if c in risk_top10.columns]
    if not cols_export:
        cols_export = ["risk_rank", "risk_score"] + [c for c in risk_top10.columns if c not in ("risk_rank", "risk_score")][:5]
    risk_top10_export = risk_top10[cols_export].head(500)
    risk_top10_export.to_csv(os.path.join(viz_dir, "risk_ranking_top10pct.csv"), index=False)
    return risk_top10_export


# ---------------------------------------------------------------------------
# Main pipeline and CLI
# ---------------------------------------------------------------------------

def run_pipeline(skip_embeddings=False, out_dir=None, temporal_cutoff=2015, include_emission_ratio=False):
    """End-to-end pipeline.

    Order: load → clean (no median fill) → temporal split → train-only median
    imputation → CO2 formula → train-only min-max → merge → optional Emission_ratio
    → frozen embeddings with train-only PCA → EBM → metrics, drift, full-universe scoring.
    Emission_ratio stays out of the model unless include_emission_ratio is True.
    """
    base = out_dir or BASE
    os.chdir(base)
    base, plant_path, kaggle_co2_path = get_paths(base)

    plant_df = load_plant(plant_path)
    country_df = load_country(kaggle_co2_path, plant_df)
    plant_df = clean_plant(plant_df, impute_median=False)
    plant_df = add_commissioning_year(plant_df)

    # Split before any statistic is fit (medians, min-max, PCA).
    train_index = resolve_train_index(plant_df, cutoff_year=temporal_cutoff)
    plant_df = plant_df.copy()
    plant_df["_is_train"] = plant_df.index.isin(train_index)
    train_mask = plant_df["_is_train"]

    for col in ("Capacity", "Generation"):
        plant_df[col] = fillna_train_median(plant_df[col], train_mask)
    plant_df["CO2_est"] = plant_df.apply(co2_engineering, axis=1)

    # One-hot Fuel on the full vocabulary of this extract; scale Capacity/Generation with training min/max only.
    fuel_col = "Fuel"
    plant_encoded = pd.get_dummies(plant_df, columns=[fuel_col], prefix="Fuel")
    train_mask = plant_encoded["_is_train"].astype(bool)
    for c in ["Capacity", "Generation"]:
        plant_encoded[c + "_norm"] = minmax_from_train(plant_encoded[c], train_mask)
    merged_df = plant_encoded.merge(country_df, left_on="country", right_on="country", how="left")
    train_mask = merged_df["_is_train"].astype(bool)

    # Emission_ratio = plant CO2 / country total. The numerator is the target, so the
    # column is exported for audit context but is not a model feature unless requested.
    # Missing country totals are filled from the training CO2 maximum, not the full universe.
    train_co2_max = merged_df.loc[train_mask, "CO2_est"].max()
    train_co2_fill = float(train_co2_max) * 10 if pd.notna(train_co2_max) else 1.0
    if "Total_Emissions" in merged_df.columns:
        country_total_exogenous = merged_df["Total_Emissions"].replace(0, np.nan).fillna(train_co2_fill)
        merged_df["Emission_ratio"] = merged_df["CO2_est"] / (country_total_exogenous + 1e-8)
    else:
        denom = float(train_co2_max) if pd.notna(train_co2_max) else 1.0
        merged_df["Emission_ratio"] = merged_df["CO2_est"] / (denom + 1e-8)
    if include_emission_ratio:
        print("  Emission_ratio included (--include-emission-ratio). Target-derived; R² is not comparable to the default run.")
    else:
        print("  Emission_ratio excluded from EBM features (target-derived). Column is still exported for audit context.")

    merged_df, bert_cols = run_embeddings_and_pca(
        merged_df, base, skip_embeddings=skip_embeddings, train_mask=train_mask.to_numpy()
    )
    X, y, FEATURES_FOR_EBM = build_feature_matrix(
        merged_df, bert_cols, include_emission_ratio=include_emission_ratio, impute=False
    )
    train_mask = train_mask.reindex(X.index).fillna(False).astype(bool)
    X = fillna_frame_train_median(X, train_mask).astype(float)
    X_train, X_test = X.loc[train_mask], X.loc[~train_mask]
    y_train, y_test = y.loc[train_mask], y.loc[~train_mask]

    ebm = train_ebm(X_train, y_train)
    viz_dir = os.path.join(base, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)
    save_artifacts(ebm, FEATURES_FOR_EBM, X_train, viz_dir)

    # Global term importance (for R² / leakage sanity check: if one term >> 90%, investigate)
    try:
        term_imp = ebm.term_importances(importance_type="avg_weight")
        term_names = getattr(ebm, "term_names_", FEATURES_FOR_EBM)
        if hasattr(term_names, "__len__") and len(term_names) == len(term_imp):
            total = float(np.sum(np.abs(term_imp))) or 1e-8
            sorted_terms = sorted(zip(term_names, np.abs(term_imp)), key=lambda x: -x[1])
            print("--- Global term importance (avg_weight) ---")
            for name, imp in sorted_terms:
                pct = 100.0 * imp / total
                print(f"  {name}: {imp:.4f} ({pct:.1f}%)")
            if sorted_terms and total > 0 and (sorted_terms[0][1] / total) > 0.9:
                print("  [Check] One term >90% of importance → consider target leakage (e.g. Emission_ratio = CO2_est/denom).")
    except Exception:
        pass

    metrics = compute_metrics(ebm, X_train, X_test, y_train, y_test, y)
    governance_status = run_drift_and_governance(ebm, X_train, X_test, merged_df, FEATURES_FOR_EBM, viz_dir)
    save_pipeline_metrics(
        metrics, governance_status, viz_dir, temporal_cutoff=temporal_cutoff, with_bert=not skip_embeddings
    )
    risk_top10_export = export_risk_ranking(merged_df, ebm, FEATURES_FOR_EBM, viz_dir, X)

    fn_indices = metrics["X_test"].index[metrics["fn_mask"]]
    fn_df = merged_df.loc[fn_indices]
    fuel_cols = [c for c in merged_df.columns if c.startswith("Fuel_")]
    if fuel_cols and len(fn_df) > 0:
        fn_fuel_counts = fn_df[fuel_cols].idxmax(axis=1).str.replace("Fuel_", "").value_counts()
    else:
        fn_fuel_counts = pd.Series(dtype=int)

    print("=== METRICS FOR EVALUATION ===")
    print(f"R2_train={metrics['r2_train']:.4f}")
    print(f"R2_test={metrics['r2_test']:.4f}")
    print(f"RMSE_train={metrics['rmse_train']:.4f}")
    print(f"RMSE_test={metrics['rmse_test']:.4f}")
    print(f"MAE_train={metrics['mae_train']:.4f}")
    print(f"MAE_test={metrics['mae_test']:.4f}")
    print(f"gap_r2={metrics['gap_r2']:.4f}")
    print(f"precision_test={metrics['precision_test']:.4f}")
    print(f"recall_test={metrics['recall_test']:.4f}")
    print(f"f1_test={metrics['f1_test']:.4f}")
    print(f"roc_auc_test={metrics['roc_auc_test']:.4f}")
    print(f"roc_auc_test_top25={metrics['roc_auc_test_top25']:.4f}")
    print(f"governance_status={governance_status}")
    print("--- PR curve / threshold calibration ---")
    print(f"threshold_F1_optimal={metrics['thresh_f1_opt']:.4f} -> Precision={metrics['prec_f1_opt']:.4f} Recall={metrics['rec_f1_opt']:.4f} F1={metrics['f1_opt']:.4f}")
    tr = metrics['thresh_rec80']
    print(f"threshold_Recall80={'%.4f' % tr if not np.isnan(tr) else 'N/A'} -> Precision={metrics['prec_rec80']:.4f} Recall={metrics['rec_rec80']:.4f} F1={metrics['f1_rec80']:.4f}")
    print(f"average_precision_score={metrics['ap_score']:.4f}")
    print("--- False negatives by fuel ---")
    if len(fn_fuel_counts) > 0:
        for fuel, count in fn_fuel_counts.items():
            print(f"  {fuel}: {count}")
    else:
        print("  (none or no fuel cols)")
    print("--- Risk Ranking (regression-based, Strategy A) ---")
    print(f"  Top 10% of plants by predicted CO2 (risk_score) saved to visualizations/risk_ranking_top10pct.csv ({len(risk_top10_export)} rows). Use for audit prioritization.")
    print("=== END ===")
    return ebm, metrics, governance_status


def main():
    """Parse CLI and run pipeline. Script is importable; execution only when run as __main__."""
    parser = argparse.ArgumentParser(description="Run EBM + TinyBERT pipeline (train, metrics, drift, risk ranking).")
    parser.add_argument("--skip-embeddings", action="store_true", help="Skip BERT embeddings and PCA (faster run, no text features).")
    parser.add_argument(
        "--include-emission-ratio",
        action="store_true",
        help="Include target-derived Emission_ratio in the EBM feature set (comparison only; inflates R²).",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Output/base directory (default: script directory).")
    parser.add_argument("--temporal-cutoff", type=int, default=2015, help="Temporal split: train if commissioning_year <= this (default 2015).")
    args = parser.parse_args()
    run_pipeline(
        skip_embeddings=args.skip_embeddings,
        out_dir=args.out_dir,
        temporal_cutoff=args.temporal_cutoff,
        include_emission_ratio=args.include_emission_ratio,
    )


if __name__ == "__main__":
    main()
