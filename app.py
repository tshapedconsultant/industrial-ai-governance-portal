"""
Industrial AI Governance Portal
Streamlit dashboard for glass-box emission risk ranking, KPIs, governance drift, and screening.
Portfolio case study on public WRI / World Bank / Kaggle data. Run from project root: streamlit run app.py
"""
import json
import math
import os
import re

import model_config
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as html_components
from run_pipeline import lookup_exported_feature_row

# ---------------------------------------------------------------------------
# Paths (relative to project root where app.py lives)
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
RISK_CSV = os.path.join(BASE, "visualizations", "risk_ranking_top10pct.csv")
GOV_HTML = os.path.join(BASE, "visualizations", "governance_drift_dashboard.html")
VIZ_DIR = os.path.join(BASE, "visualizations")
PCA_PATH = os.path.join(VIZ_DIR, "pca_adapter.joblib")
EBM_PATH = os.path.join(VIZ_DIR, "ebm_model.joblib")
FEATURES_PATH = os.path.join(VIZ_DIR, "ebm_feature_names.json")
DEFAULT_ROW_PATH = os.path.join(VIZ_DIR, "ebm_default_row.json")
METRICS_JSON = os.path.join(VIZ_DIR, "pipeline_metrics.json")
RUN_METADATA = os.path.join(VIZ_DIR, "run_metadata.json")
FEATURE_ROWS_PATH = os.path.join(VIZ_DIR, "ebm_feature_rows.csv")

FEATURE_TO_ACTION = {
    "Fuel_Gas": "Combustion tuning audit",
    "Fuel_Coal": "Combustion tuning audit; ash handling review",
    "Fuel_Oil": "Combustion tuning audit; fuel quality check",
    "Emission_ratio": "Inspect flaring / outlier plant vs country",
    "Capacity_norm": "Review capacity utilization and load factor",
    "Generation_norm": "Maintenance reprioritization; stress check",
    "ESG_norm": "Country CO2-per-capita context (legacy name)",
    "co2_intensity_inverse": "Inverted country CO2 per capita; not a full ESG index",
    "commissioning_year": "Age-based degradation; retrofit review",
    "CO2_per_capita": "Review country-level emissions context",
    "Total_Emissions": "Compare plant vs national emissions baseline",
}

# ---------------------------------------------------------------------------
# Page config and header
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Industrial AI Governance Portal",
    page_icon="⚡",
    layout="wide",
)

TIER_CRITICAL = "🔴 Critical"
TIER_HIGH = "🟠 High"
TIER_MONITOR = "🟡 Monitor"
TIER_CHOICES = [TIER_CRITICAL, TIER_HIGH, TIER_MONITOR]


def _infer_n_total(ranking_df: pd.DataFrame) -> int:
    """Scored universe from run_metadata.json. The ranking CSV is truncated, so len×10 is only a fallback."""
    if os.path.isfile(RUN_METADATA):
        try:
            with open(RUN_METADATA, "r", encoding="utf-8") as handle:
                count = int(json.load(handle).get("universe_count") or 0)
            if count > 0:
                return count
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return int(len(ranking_df) * 10)


def _tier_thresholds(n_total: int) -> tuple[int, int]:
    critical_max = max(1, math.ceil(n_total * 0.01))
    high_max = max(critical_max, math.ceil(n_total * 0.05))
    return critical_max, high_max


def _assign_tier(rank: float, critical_max: int, high_max: int) -> str:
    r = int(rank)
    if r <= critical_max:
        return TIER_CRITICAL
    if r <= high_max:
        return TIER_HIGH
    return TIER_MONITOR


def _with_tier_column(dataframe: pd.DataFrame, critical_max: int, high_max: int) -> pd.DataFrame:
    out = dataframe.copy()
    if "risk_rank" in out.columns:
        out["Tier"] = out["risk_rank"].apply(lambda r: _assign_tier(r, critical_max, high_max))
    return out


def _tier_display_order(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Present Tier between Plant_Name and country (display only)."""
    if "Tier" not in dataframe.columns:
        return dataframe
    cols = list(dataframe.columns)
    front = [c for c in ("Plant_Name", "Tier", "country") if c in cols]
    rest = [c for c in cols if c not in front]
    return dataframe[front + rest]


def _file_mtime(path: str) -> float:
    """Modification time used as a Streamlit cache key so a new pipeline run is picked up."""
    return os.path.getmtime(path) if os.path.isfile(path) else 0.0


@st.cache_data
def _load_pipeline_metrics(json_path: str, mtime: float) -> dict | None:
    """Load pipeline_metrics.json (confusion matrix, R², thresholds) written by run_pipeline.py."""
    del mtime  # cache key only
    if not os.path.isfile(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _confusion_heatmap(cm: list, row_labels: list, col_labels: list, title: str):
    """Plotly annotated heatmap for a 2×2 sklearn confusion matrix."""
    z_text = [[str(int(v)) for v in row] for row in cm]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=col_labels,
            y=row_labels,
            text=z_text,
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicción",
        yaxis_title="Real",
        yaxis={"autorange": "reversed"},
        height=380,
        margin=dict(l=60, r=40, t=60, b=60),
    )
    return fig


# Ablation de referencia (misma partición temporal); se fusiona con la última corrida en pipeline_metrics.json.
_BERT_ABLATION_FALLBACK = {
    "tabular_only": {
        "label": "EBM solo (tabular)",
        "precision_default": 0.9829,
        "precision_operational_80": 0.9828,
        "average_precision": 0.9786,
        "r2_test": 0.9404,
    },
    "with_bert": {
        "label": "EBM + TinyBERT",
        "precision_default": 0.9972,
        "precision_operational_80": 0.9970,
        "average_precision": 0.9983,
        "r2_test": 0.9404,
    },
}


def _bert_ablation_bars(ablation: dict) -> go.Figure:
    """Grouped bar chart: precision / AP — tabular-only vs EBM+BERT."""
    tab = ablation.get("tabular_only", {})
    bert = ablation.get("with_bert", {})
    metrics = [
        ("Precisión (umbral mediana)", "precision_default"),
        ("Precisión (@ Recall 80%)", "precision_operational_80"),
        ("Average Precision", "average_precision"),
    ]
    fig = go.Figure()
    for label, key in metrics:
        v_tab = tab.get(key)
        v_bert = bert.get(key)
        if v_tab is None and v_bert is None:
            continue
        fig.add_trace(
            go.Bar(
                name=label,
                x=[tab.get("label", "Tabular"), bert.get("label", "+ BERT")],
                y=[v_tab or 0, v_bert or 0],
                text=[
                    f"{v_tab:.1%}" if v_tab is not None else "—",
                    f"{v_bert:.1%}" if v_bert is not None else "—",
                ],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        title="Precisión del EBM: tabular vs EBM + TinyBERT",
        yaxis=dict(tickformat=".0%", range=[0.94, 1.01]),
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=80, b=40),
    )
    return fig


@st.cache_data
def _load_governance_status(html_path: str, mtime: float) -> str:
    """Parse OK / WARN / ALERT from governance_drift_dashboard.html. Cache invalidates by mtime."""
    if not os.path.isfile(html_path):
        return "UNKNOWN"
    with open(html_path, "r", encoding="utf-8") as f:
        text = f.read()
    match = re.search(r"Status:\s*(OK|WARN|ALERT)", text)
    return match.group(1) if match else "UNKNOWN"


def _governance_metric_display(status: str) -> tuple[str, str]:
    if status == "OK":
        return "🟢 OK", "normal"
    if status == "WARN":
        return "🟡 WARN", "off"
    if status == "ALERT":
        return "🔴 ALERT", "inverse"
    return "⚪ N/A", "off"


@st.cache_resource
def _load_artifacts(artifact_mtime: float):
    """Load EBM, PCA adapter, feature names, and default row. Cache key is the newest artifact mtime.

    The bundle manifest and file hashes are checked before either joblib file is unpickled.
    """
    del artifact_mtime  # cache key only
    import json
    import joblib
    model_config.verify_artifact_bundle(VIZ_DIR)
    try:
        if not (
            os.path.isfile(PCA_PATH)
            and os.path.isfile(EBM_PATH)
            and os.path.isfile(FEATURES_PATH)
            and os.path.isfile(DEFAULT_ROW_PATH)
        ):
            return None, None, None, None
        ebm = joblib.load(EBM_PATH)
        pca = joblib.load(PCA_PATH)
        with open(FEATURES_PATH, "r", encoding="utf-8") as f:
            feature_names = json.load(f)
        with open(DEFAULT_ROW_PATH, "r", encoding="utf-8") as f:
            default_row = json.load(f)
        return ebm, pca, feature_names, default_row
    except Exception:
        return None, None, None, None


def _build_feature_row_from_ranking(
    plant_row: pd.Series, feature_names: list, default_row: dict
) -> dict:
    """Approximate EBM inputs: training medians + Emission_ratio (and Fuel dummies if in model)."""
    aligned = {k: float(default_row.get(k, 0.0)) for k in feature_names}
    if "Emission_ratio" in aligned and "Emission_ratio" in plant_row.index and pd.notna(plant_row["Emission_ratio"]):
        aligned["Emission_ratio"] = float(plant_row["Emission_ratio"])
    fuel = plant_row.get("Fuel") if "Fuel" in plant_row.index else None
    if fuel and pd.notna(fuel):
        fuel_key = f"Fuel_{fuel}"
        for fn in feature_names:
            if fn.startswith("Fuel_"):
                aligned[fn] = 1.0 if fn == fuel_key else 0.0
    return aligned


@st.cache_data
def _load_feature_rows(path: str, mtime: float) -> pd.DataFrame:
    table = pd.read_csv(path)
    if "gppd_idnr" in table.columns:
        table = table.drop_duplicates("gppd_idnr").set_index(table["gppd_idnr"].astype(str))
    return table


def _feature_row_for_plant(plant_row: pd.Series, feature_names: list, default_row: dict):
    """Use the exported EBM row for this gppd_idnr. Fall back to medians when that file is absent."""
    gid = plant_row.get("gppd_idnr") if hasattr(plant_row, "get") else None
    if gid is not None and pd.notna(gid) and os.path.isfile(FEATURE_ROWS_PATH):
        table = _load_feature_rows(FEATURE_ROWS_PATH, os.path.getmtime(FEATURE_ROWS_PATH))
        aligned, used_exact = lookup_exported_feature_row(table, gid, feature_names, default_row)
        if used_exact:
            return aligned, True
    return _build_feature_row_from_ranking(plant_row, feature_names, default_row), False


def _ebm_local_contributions(ebm, X_pred: pd.DataFrame, feature_names: list, risk: float):
    """Top local EBM contributions (same parsing logic as Screening tab)."""
    contrib = None
    try:
        ebm_local = ebm.explain_local(X_pred, pd.Series([risk]))
        local_data = ebm_local.data(0) if hasattr(ebm_local, "data") and callable(getattr(ebm_local, "data", None)) else None
        if local_data is not None and hasattr(local_data, "scores"):
            raw = local_data.scores
            if hasattr(raw, "__len__") and len(raw) > 0:
                if getattr(raw, "ndim", 0) == 2 and raw.shape[0] == 1:
                    scores = list(raw[0])
                elif isinstance(raw[0], (list, tuple)) or (
                    hasattr(raw[0], "__float__") and not isinstance(raw[0], str)
                ):
                    scores = list(raw[0]) if isinstance(raw[0], (list, tuple)) else list(raw)
                else:
                    scores = list(raw)
                names = getattr(local_data, "names", None) or getattr(local_data, "name", None) or feature_names
                names = list(names)[: len(scores)] if hasattr(names, "__len__") else feature_names[: len(scores)]
                if len(scores) and len(names) >= len(scores):
                    contrib = sorted(
                        zip(names[: len(scores)], scores),
                        key=lambda x: abs(float(x[1])),
                        reverse=True,
                    )[:8]
    except Exception:
        pass
    if contrib is None:
        try:
            term_scores = ebm.eval_terms(X_pred)
            if term_scores is not None and term_scores.size > 0:
                row0 = term_scores[0] if term_scores.ndim > 1 else term_scores
                names = getattr(ebm, "term_names_", None) or feature_names
                if hasattr(names, "__len__") and len(names) >= len(row0):
                    contrib = sorted(
                        zip(names[: len(row0)], row0),
                        key=lambda x: abs(float(x[1])),
                        reverse=True,
                    )[:8]
        except Exception:
            pass
    return contrib


st.title("⚡ Industrial AI Governance Portal · Glass-Box Exposure Ranking")
st.markdown("""
**System Status:** ✅ Operational | **Model:** EBM + TinyBERT | **Focus:** Industrial AI Governance · Glass-Box Risk Ranking for Emission Audits
""")
st.caption(
    "Portfolio case study · WRI public data · **Global plant universe** (e.g. CHN, IND, IDN, ZAF, POL) — "
    "sector-honest glass-box ranking, not EU-only regulatory scope. Map governance to the operator's "
    "jurisdiction when deploying. Risk scores are model proxies; calibrate before operational use."
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Sidebar: filters and download
# ---------------------------------------------------------------------------
st.sidebar.header("🎛️ Audit Filters")
_sidebar_metrics = _load_pipeline_metrics(METRICS_JSON, _file_mtime(METRICS_JSON))
_artifact_stamp = max(
    _file_mtime(PCA_PATH),
    _file_mtime(EBM_PATH),
    _file_mtime(FEATURES_PATH),
    _file_mtime(DEFAULT_ROW_PATH),
)
_op_thresh = (_sidebar_metrics or {}).get("threshold_operational")
_op_thresh_txt = f"{_op_thresh:.4f}" if isinstance(_op_thresh, (int, float)) else "—"
st.sidebar.caption(f"Pipeline v1.0 | Operational threshold {_op_thresh_txt} (chosen on validation for recall ≥80%)")
st.sidebar.warning(
    "Risk score is a **model-derived proxy** on an engineering scale (CO₂_est from capacity, fuel, "
    "generation). **Not measured tCO₂/year.** Calibrate against measured plant data before operational use."
)

# ---------------------------------------------------------------------------
# Load risk ranking CSV (cached so we don't re-read on every interaction)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load top-10% risk ranking CSV produced by run_pipeline.py."""
    df = pd.read_csv(RISK_CSV)
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error(r"⚠️ File 'risk_ranking_top10pct.csv' not found. Run the pipeline first: `python run_pipeline.py` or `.\install_and_run.ps1`")
    st.stop()

# Build fuel filter from data (so sidebar only shows fuels present in the ranking)
if "Fuel" in df.columns:
    fuel_options = sorted(df["Fuel"].dropna().unique().tolist())
    fuel_options = [x for x in fuel_options if str(x).strip()]
    if not fuel_options:
        fuel_options = ["All"]
    fuel_filter = st.sidebar.multiselect(
        "Fuel Type",
        options=fuel_options,
        default=fuel_options[: min(5, len(fuel_options))],
    )
    df_filtered = df[df["Fuel"].isin(fuel_filter)] if fuel_filter else df
else:
    fuel_options = []
    df_filtered = df
    st.sidebar.info("No 'Fuel' column in data. Re-run pipeline to export Fuel for filtering.")

n_total = _infer_n_total(df)
critical_max_rank, high_max_rank = _tier_thresholds(n_total)
df_filtered = _with_tier_column(df_filtered, critical_max_rank, high_max_rank)

tier_filter = st.sidebar.multiselect(
    "Risk tier",
    options=TIER_CHOICES,
    default=TIER_CHOICES,
    help=(
        f"Universe N={n_total} from run_metadata.json. "
        f"Critical: rank≤{critical_max_rank} (top 1%); High: rank≤{high_max_rank} (top 5%); "
        "Monitor: later ranks in this 3,500-plant export."
    ),
)
if tier_filter and "Tier" in df_filtered.columns:
    df_view = df_filtered[df_filtered["Tier"].isin(tier_filter)]
else:
    df_view = df_filtered

n_critical = (
    int((df_filtered["risk_rank"] <= critical_max_rank).sum())
    if "risk_rank" in df_filtered.columns
    else 0
)

_gov_mtime = os.path.getmtime(GOV_HTML) if os.path.isfile(GOV_HTML) else 0.0
_gov_status = _load_governance_status(GOV_HTML, _gov_mtime)
_gov_label, _gov_delta_color = _governance_metric_display(_gov_status)

# ---------------------------------------------------------------------------
# Main KPIs (top row) — four honest metrics
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        "Plants in export",
        f"{len(df_filtered)}",
        help=f"Rows after the fuel filter. The file holds 3,500 plants: all Critical, all High, and Monitor through that rank (universe {n_total}).",
    )
with col2:
    st.metric(
        "Critical Tier (Top 1%)",
        f"{n_critical}",
        help=f"risk_rank ≤ {critical_max_rank} (ceil(1% × N≈{n_total})).",
    )
with col3:
    avg_risk = df_view["risk_score"].mean() if "risk_score" in df_view.columns and len(df_view) else 0.0
    st.metric(
        "Exposure score (mean)",
        f"{avg_risk:.1f}",
        help="Mean raw EBM prediction on the filtered rows. Not scaled to 0–1 and not tonnes.",
    )
with col4:
    st.metric(
        "Governance Status",
        _gov_label,
        delta=f"Drift: {_gov_status}" if _gov_status != "UNKNOWN" else "Run pipeline",
        delta_color=_gov_delta_color,
    )

# Sidebar: download filtered risk list as CSV for audit
st.sidebar.markdown("---")
_export_df = df_view.drop(columns=["Tier"], errors="ignore")
st.sidebar.download_button(
    label="📥 Download Audit Report",
    data=_export_df.to_csv(index=False).encode("utf-8"),
    file_name="industrial_ai_risk_audit.csv",
    mime="text/csv",
)

with st.sidebar.expander("📋 Known limitations", expanded=False):
    st.markdown(
        """
- Emission_ratio no entra en el EBM salvo `python run_pipeline.py --include-emission-ratio`.
  El R², el umbral operativo y la matriz de confusión salen de pipeline_metrics.json.
- risk_score es la predicción cruda del EBM sobre el índice de exposición, no una escala 0–1
  ni toneladas. El ranking se contrasta con plantas públicas del WRI (Bełchatów, Datang Tuoketuo, Mundra).
- Pipeline v1 usa TinyBERT congelado (`prajjwal1/bert-tiny`, revisión `6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837`). Screening rechaza `TINYBERT_REVISION` si el commit cargado no es el de la PCA guardada. La PCA se ajustó solo
  en las filas de entrenamiento (128→10). No hay fine-tuning LoRA en este código.
- Datos: WRI Global Power Plant Database + World Bank ESG + Kaggle CO2 by country.
  Case study con datos públicos; no sustituye mediciones in situ del operador.
- Governance Status (PSI/drift) se lee de governance_drift_dashboard.html (OK/WARN/ALERT).
  ALERT implica revisar la pestaña Governance & Drift; no invalida el ranking ordinal por sí solo.
        """
    )

with st.sidebar.expander("⚖️ EU AI Act mapping", expanded=False):
    st.markdown(
        "How this pipeline maps to high-risk AI obligations under EU AI Act. "
        "Designed jurisdiction-agnostic; mapping is illustrative for European deployments."
    )
    st.markdown("---")
    st.markdown(
        """
        | Feature | EU AI Act | Implementation |
        |---|---|---|
        | Glass-Box EBM | Art. 13 (Transparency) | Native local + global explanations, no SHAP wrapper |
        | KS-test + PSI tiers | Art. 9 (RMS) | Continuous drift monitoring with documented thresholds |
        | Critical / High / Monitor tiers | Art. 14 (Human oversight) | Risk routes to human auditor, no autonomous action |
        | Known Limitations panel | Art. 13 + Annex IV | Model limitations declared in UI |
        | Shadow Monitor independent | Art. 15 (Robustness) | Independent re-audit, not vendor-trusted metrics |
        | Why this score per asset | Art. 13 (Transparency) | Per-prediction reasoning for operator |
        """
    )
    st.caption(
        "This mapping is illustrative. Production deployments under EU AI Act "
        "require formal conformity assessment per Article 43."
    )

# ---------------------------------------------------------------------------
# Tabs: Risk Ranking, Risk Distribution, Governance & Drift, Why this score, Screening
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "📊 Risk Ranking",
        "📊 Risk Distribution",
        "🛡️ Governance & Drift",
        "🔍 Why this score",
        "🔬 Screening Scenario Simulation",
        "📈 Diagnóstico del modelo",
    ]
)

# Tab 1: Ranked audit list with Tier column (display only)
with tab1:
    st.subheader("🚨 Glass-Box Risk Ranking — Audit Prioritization")
    _export_max = int(df["risk_rank"].max()) if "risk_rank" in df.columns and len(df) else 0
    st.info(
        f"Export of {_export_max:,} plants from a universe of {n_total:,}: "
        f"all Critical (rank ≤ {critical_max_rank}), all High (rank ≤ {high_max_rank}), "
        f"and Monitor through rank {_export_max:,}."
    )
    st.caption(
        f"🔴 Critical: rank≤{critical_max_rank} (1%) · "
        f"🟠 High: rank≤{high_max_rank} (5%) · 🟡 Monitor: rank {high_max_rank + 1}–{_export_max:,}. "
        "Ordinal ranking aligns with public WRI plants (Datang Tuoketuo, Bełchatów, MUNDRA TPP); scores are the engineering proxy, not calibrated tonnes."
    )
    display_df = _tier_display_order(df_view)
    if "risk_score" in display_df.columns:
        st.dataframe(
            display_df.style.background_gradient(subset=["risk_score"], cmap="Reds"),
            width="stretch",
        )
    else:
        st.dataframe(display_df, width="stretch")

# TAB 2: Risk distribution (bar chart; no lat/lon in CSV, so no map)
with tab2:
    st.subheader("Risk Distribution by Plant")
    if "risk_score" in df_view.columns and "Plant_Name" in df_view.columns:
        plot_df = df_view.head(20)
        fig = px.bar(
            plot_df,
            x="Plant_Name",
            y="risk_score",
            color="risk_score",
            color_continuous_scale="RdYlGn_r",
            title="Top 20 Assets by Predicted Exposure Score",
        )
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Y-axis is the raw EBM prediction of the exposure index, not a 0–1 scale. "
            "Ordinal ranking is checked against public WRI plants (e.g. Bełchatów, "
            "Datang Tuoketuo, Mundra); absolute values are not calibrated tonnes."
        )
    elif "risk_score" in df_view.columns and "name" in df_view.columns:
        plot_df = df_view.head(20).rename(columns={"name": "Plant_Name"})
        fig = px.bar(
            plot_df,
            x="Plant_Name",
            y="risk_score",
            color="risk_score",
            color_continuous_scale="RdYlGn_r",
            title="Top 20 Assets by Predicted Exposure Score",
        )
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Y-axis is the raw EBM prediction of the exposure index, not a 0–1 scale. "
            "Ordinal ranking is checked against public WRI plants (e.g. Bełchatów, "
            "Datang Tuoketuo, Mundra); absolute values are not calibrated tonnes."
        )
    else:
        st.warning("Missing columns needed for the chart (risk_score and Plant_Name or name).")

# Tab 3: Governance & Drift — embed HTML dashboard generated by run_pipeline (PSI + prediction histograms)
with tab3:
    st.subheader("🕵️ Cohort drift (PSI) — training plants vs newer test plants")
    st.caption("This compares the temporal cohorts used to fit and hold out the model. It is not continuous production monitoring.")
    if os.path.isfile(GOV_HTML):
        with open(GOV_HTML, "r", encoding="utf-8") as f:
            html_content = f.read()
        html_components.html(html_content, height=800, scrolling=True)
    else:
        st.warning("Governance dashboard HTML not found. Generate it by running the full notebook (Step 6) or ensure the pipeline exports `governance_drift_dashboard.html` to `visualizations/`.")

# Tab: local EBM explanation for a plant selected from the ranked list
with tab4:
    st.subheader("🔍 Why this score — Local EBM explanation")
    st.caption(
        "When `ebm_feature_rows.csv` contains this plant's `gppd_idnr`, the explanation uses that exact EBM row. "
        "Otherwise Fuel is taken from the ranking export and the remaining inputs fall back to training medians. "
        "Listed risk_score is the score from the full pipeline export."
    )
    try:
        artifacts_rank = _load_artifacts(_artifact_stamp)
    except RuntimeError as bundle_error:
        st.error(str(bundle_error))
        artifacts_rank = (None, None, None, None)
    if artifacts_rank[0] is None:
        st.warning("Load `visualizations/ebm_model.joblib` and related artifacts by running the pipeline first.")
    elif df_view.empty:
        st.info("No plants match the current fuel / tier filters.")
    else:
        ebm_rank, _, feature_names_rank, default_row_rank = artifacts_rank
        name_col = "Plant_Name" if "Plant_Name" in df_view.columns else ("name" if "name" in df_view.columns else None)
        if not name_col:
            st.warning("Plant name column not found in ranking CSV.")
        else:
            plant_labels = [
                f"#{int(r.risk_rank)} — {r[name_col]} ({r.get('country', '')})"
                for _, r in df_view.iterrows()
            ]
            plant_idx = st.selectbox("Plant to explain", range(len(plant_labels)), format_func=lambda i: plant_labels[i])
            plant_row = df_view.iloc[plant_idx]
            row_aligned, used_exact_row = _feature_row_for_plant(plant_row, feature_names_rank, default_row_rank)
            if used_exact_row:
                st.caption("Explanation row: exported feature vector for this gppd_idnr.")
            else:
                st.caption("Exact feature row not found. This explanation uses training medians plus Fuel, so it is not the full plant vector.")
            X_rank = pd.DataFrame([row_aligned])[feature_names_rank]
            risk_rank = float(ebm_rank.predict(X_rank)[0])
            listed_score = float(plant_row["risk_score"]) if "risk_score" in plant_row.index else None

            c1, c2 = st.columns(2)
            with c1:
                st.metric("Re-scored risk (unitless)", f"{risk_rank:.1f}")
            with c2:
                if listed_score is not None:
                    st.metric("Listed risk_score (export)", f"{listed_score:.1f}")

            st.markdown(f"**{plant_row[name_col]}** · {plant_row.get('country', '')} · {plant_row.get('Fuel', '')} · {plant_row.get('Tier', '')}")
            contrib_rank = _ebm_local_contributions(ebm_rank, X_rank, feature_names_rank, risk_rank)
            if contrib_rank:
                st.markdown("**Top contributions (EBM local explanation):**")
                for name, val in contrib_rank:
                    action = FEATURE_TO_ACTION.get(name, "Review in global EBM explanation (pipeline output)")
                    st.caption(f"  • **{name}** {float(val):+.3f} → *{action}*")
            else:
                st.caption("Could not parse local explanation; run pipeline and ensure interpret EBM is available.")

# ---------------------------------------------------------------------------
# Tab 4: Screening Scenario Simulation — same PCA + EBM as training; partial input (text + median tabular)
# ---------------------------------------------------------------------------
@st.cache_resource
def _load_bert(artifact_revision: str, requested_revision: str):
    """Load TinyBERT. Both arguments are cache keys.

    artifact_revision is the commit sealed with the PCA and EBM.
    requested_revision is TINYBERT_REVISION, or the default pin, at call time.
    A change to either value must not reuse the model loaded for the previous value.
    """
    tokenizer, model = model_config.load_tinybert(revision=requested_revision)
    model_config.require_artifact_revision(model_config.LAST_RESOLVED_REVISION, artifact_revision)
    return tokenizer, model

with tab5:
    st.subheader("🔬 Screening Scenario Simulation")
    st.caption("Uses the same PCA transform as training: raw BERT embeddings → 10 PCs (bert_0..bert_9) → EBM.")
    st.info(
        "**Embedding demonstration.** TinyBERT was trained on structured plant strings "
        "(name, fuel, capacity, country), not on maintenance reports. Free text here shows how an embedding moves the surrogate score. "
        "It is not a detector of operational faults. Tabular inputs other than the text embedding stay at training medians."
    )
    bundle_error = None
    try:
        artifacts = _load_artifacts(_artifact_stamp)
    except RuntimeError as revision_error:
        bundle_error = str(revision_error)
        artifacts = (None, None, None, None)
    if bundle_error:
        st.error(bundle_error)
    elif artifacts[0] is None:
        st.warning(
            "**Screening requires pipeline artifacts.** Run the pipeline **with** BERT (do not use `--skip-embeddings`) and with `transformers` and `torch` installed. That run produces in `visualizations/`: "
            "`pca_adapter.joblib`, `ebm_model.joblib`, `ebm_feature_names.json`, `ebm_default_row.json`. "
            "If you ran `python run_pipeline.py --skip-embeddings` or without torch/transformers, `pca_adapter.joblib` will be missing and this tab cannot run."
        )
    else:
        ebm, pca, feature_names, default_row = artifacts
        bundle = None
        revision_conflict = False
        try:
            bundle = model_config.verify_artifact_bundle(VIZ_DIR)
        except RuntimeError as revision_error:
            revision_conflict = True
            st.error(str(revision_error))
        artifact_revision = bundle.get("tinybert_revision_resolved") if bundle else None
        if artifact_revision is None and not revision_conflict:
            st.error(
                "Screening is blocked. The saved PCA and EBM do not record the TinyBERT commit they were fit with."
            )
        elif artifact_revision:
            st.caption(
                f"PCA and EBM are bundle `{bundle['artifact_bundle_id'][:12]}`, "
                f"fit with TinyBERT commit `{artifact_revision}`. "
                "A different TINYBERT_REVISION is refused. A file that does not match this bundle is refused."
            )
        text_input = st.text_area("Enter text (e.g. plant description or report snippet):", value="Gas plant 500 MW United States", height=100)
        if artifact_revision and st.button("Run screening scenario"):
            try:
                import numpy as np
                tokenizer, model = _load_bert(artifact_revision, model_config.model_revision())
                import torch
                # Step 1: BERT-tiny CLS embedding (raw 128-dim), same as pipeline
                with torch.no_grad():
                    inputs = tokenizer(str(text_input), return_tensors="pt", padding=True, truncation=True, max_length=128)
                    outputs = model(**inputs)
                    embeddings_raw = outputs.last_hidden_state[:, 0, :].numpy()
                # Step 2: Apply same PCA as training → 10 PCs (bert_0..bert_9)
                embeddings_pca = pca.transform(embeddings_raw)
                row = default_row.copy()
                for i in range(10):
                    row[f"bert_{i}"] = float(embeddings_pca[0][i])
                # Step 3: Align row to EBM feature order; missing keys filled with 0 (no extra columns)
                row_aligned = {k: row.get(k, 0.0) for k in feature_names}
                X_pred = pd.DataFrame([row_aligned])[feature_names]
                risk = ebm.predict(X_pred)[0]
                st.metric("Predicted Exposure Score", f"{risk:.1f}", help="Raw EBM prediction of the exposure index. Not a 0–1 scale and not measured tonnes.")
                st.success("Prediction uses PCA-transformed BERT (bert_0..bert_9), not raw dimensions.")
                # Live explanation: interpret's explain_local() return shape varies; we try .data(0).scores/.names first
                contrib = None
                try:
                    ebm_local = ebm.explain_local(X_pred, pd.Series([risk]))
                    local_data = ebm_local.data(0) if hasattr(ebm_local, "data") and callable(getattr(ebm_local, "data", None)) else None
                    if local_data is not None and hasattr(local_data, "scores"):
                        raw = local_data.scores
                        if hasattr(raw, "__len__") and len(raw) > 0:
                            # interpret can return (n_terms,) or (1, n_terms)
                            if getattr(raw, "ndim", 0) == 2 and raw.shape[0] == 1:
                                scores = list(raw[0])
                            elif isinstance(raw[0], (list, tuple)) or (hasattr(raw[0], "__float__") and not isinstance(raw[0], str)):
                                scores = list(raw[0]) if isinstance(raw[0], (list, tuple)) else list(raw)
                            else:
                                scores = list(raw)
                            names = getattr(local_data, "names", None) or getattr(local_data, "name", None) or feature_names
                            names = list(names)[: len(scores)] if hasattr(names, "__len__") else feature_names[: len(scores)]
                            if len(scores) and len(names) >= len(scores):
                                contrib = sorted(zip(names[: len(scores)], scores), key=lambda x: abs(float(x[1])), reverse=True)[:8]
                except Exception:
                    pass
                # Fallback: use EBM eval_terms (per-term scores) + term_names_ when explain_local shape is unexpected
                if contrib is None:
                    try:
                        term_scores = ebm.eval_terms(X_pred)
                        if term_scores is not None and term_scores.size > 0:
                            row0 = term_scores[0] if term_scores.ndim > 1 else term_scores
                            names = getattr(ebm, "term_names_", None) or feature_names
                            if hasattr(names, "__len__") and len(names) >= len(row0):
                                contrib = sorted(zip(names[: len(row0)], row0), key=lambda x: abs(float(x[1])), reverse=True)[:8]
                    except Exception:
                        pass
                if contrib:
                    st.markdown("**Why this score (top contributions):**")
                    for name, val in contrib:
                        action = FEATURE_TO_ACTION.get(name, "Review feature in EBM global explanation")
                        st.caption(f"  • **{name}** {float(val):+.3f} → *{action}*")
                else:
                    st.caption("Local explanation (EBM shape contributions) available in pipeline; run `ebm.explain_local(X, y)` for details.")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# Tab 6: Model diagnosis — confusion matrix, R² context, temporal-split drift (2015)
with tab6:
    st.subheader("📈 Diagnóstico del modelo — Matriz de confusión, R² y drift temporal")
    metrics_data = _load_pipeline_metrics(METRICS_JSON, _file_mtime(METRICS_JSON))
    if metrics_data is None:
        st.warning(
            "No se encontró `visualizations/pipeline_metrics.json`. "
            "Ejecuta `python run_pipeline.py` para generar métricas y matrices de confusión."
        )
    else:
        row_labels = ["Menor exposición (real)", "Mayor exposición (real)"]
        col_labels = ["Menor exposición (pred)", "Mayor exposición (pred)"]
        st.caption(
            f"Conjunto de test: **n={metrics_data.get('n_test', '—')}** · "
            f"{metrics_data.get('binary_definition', '')} · "
            f"Partición: train ≤ 2010, validación hasta **{metrics_data.get('temporal_cutoff', 2015)}**, test más nuevo."
        )

        cm_col1, cm_col2 = st.columns(2)
        with cm_col1:
            st.markdown("**Umbral por defecto (mediana del índice de exposición)**")
            st.plotly_chart(
                _confusion_heatmap(
                    metrics_data["confusion_matrix_default"],
                    row_labels,
                    col_labels,
                    "Matriz de confusión — umbral mediana",
                ),
                width="stretch",
            )
            st.metric("Precisión", f"{metrics_data['precision_test_default']:.1%}")
            st.metric("Recall", f"{metrics_data['recall_test_default']:.1%}")
            st.metric("F1", f"{metrics_data['f1_test']:.3f}")
        with cm_col2:
            op_thresh = metrics_data.get("threshold_operational")
            st.markdown(
                f"**Umbral operativo (Recall ≥ 80%)** — score ≥ `{op_thresh:.4f}`"
                if op_thresh is not None
                else "**Umbral operativo (Recall ≥ 80%)**"
            )
            st.plotly_chart(
                _confusion_heatmap(
                    metrics_data["confusion_matrix_operational"],
                    row_labels,
                    col_labels,
                    "Matriz de confusión — umbral operativo",
                ),
                width="stretch",
            )
            if metrics_data.get("precision_operational") is not None:
                st.metric("Precisión (operativo)", f"{metrics_data['precision_operational']:.1%}")
                st.metric("Recall (operativo)", f"{metrics_data['recall_operational']:.1%}")
                st.metric("F1 (operativo)", f"{metrics_data['f1_operational']:.3f}")

        st.markdown("**Lectura rápida de la matriz**")
        st.markdown(
            """
- **Celda superior izquierda (TN):** menor exposición real, predicha menor — acierto en el corte binario.
- **Inferior derecha (TP):** mayor exposición real, predicha mayor — acierto en alertas.
- **FN (inferior izquierda):** mayor exposición real clasificada como menor — **riesgo de no auditar** una planta del grupo alto.
- **FP (superior derecha):** falso positivo — revisión extra aceptable en operaciones críticas.

Para decisiones de auditoría se recomienda el **ranking por regresión** (pestaña Risk Ranking), no solo la etiqueta binaria.
            """
        )

        st.markdown("---")
        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1:
            st.metric("R² train", f"{metrics_data['r2_train']:.4f}")
        with r2c2:
            st.metric("R² test", f"{metrics_data['r2_test']:.4f}")
        with r2c3:
            st.metric("Gap train−test", f"{metrics_data['gap_r2']:.4f}")

    _r2_heading = "¿Por qué el R² es alto? (interpretación honesta)"
    if metrics_data and isinstance(metrics_data.get("r2_test"), (int, float)):
        _r2_heading = (
            f"¿Por qué R² test = {metrics_data['r2_test']:.4f}? (interpretación honesta)"
        )
    with st.expander(_r2_heading, expanded=True):
        if not metrics_data:
            st.markdown(
                "Ejecuta `python run_pipeline.py` para publicar el R² de la corrida actual."
            )
        else:
            _thr = metrics_data.get("threshold_operational")
            _thr_txt = f"{_thr:.4f}" if isinstance(_thr, (int, float)) else "—"
            st.markdown(
                f"""
**Qué mide el R²:** ajuste del EBM al proxy de ingeniería (generación, combustible, carga, eficiencia y edad). En test es **{metrics_data["r2_test"]:.4f}**, frente a **{metrics_data.get("r2_generation_baseline", float("nan")):.4f}** de un modelo lineal solo con generación.

**Precision@10%:** **{metrics_data.get("precision_at_10", float("nan")):.1%}** del ranking del proxy, frente a **{metrics_data.get("baseline_generation_precision_at_10", float("nan")):.1%}** ordenando solo por generación.

**Cohorte:** el umbral **{_thr_txt}** se elige para recall ≥ 80 % en validación. En el test más nuevo ese mismo umbral recuerda **{metrics_data.get("recall_operational", float("nan")):.1%}**. Esa caída es la deriva entre cohortes.

**Uso:** la lista de auditoría es el export de 3.500 plantas (Critical, High y Monitor). Prevalencia positiva en test: **{metrics_data.get("positive_prevalence", float("nan")):.1%}**.
                """
            )

    ablation = (metrics_data or {}).get("bert_ebm_ablation") or _BERT_ABLATION_FALLBACK
    if not metrics_data or "bert_ebm_ablation" not in metrics_data:
        st.info(
            "Mostrando ablación de **referencia** (docs/evaluation.md). Ejecuta "
            "`python run_pipeline.py` para los valores de la corrida actual."
        )
    tab_ref = ablation.get("tabular_only", {})
    bert_ref = ablation.get("with_bert", {})
    prec_def_delta = (bert_ref.get("precision_default") or 0) - (tab_ref.get("precision_default") or 0)
    prec_op_delta = (bert_ref.get("precision_operational_80") or 0) - (tab_ref.get("precision_operational_80") or 0)
    ap_delta = (bert_ref.get("average_precision") or 0) - (tab_ref.get("average_precision") or 0)
    mode_label = "con BERT" if (metrics_data or {}).get("with_bert") else "solo tabular"
    if metrics_data and not metrics_data.get("with_bert"):
        mode_label = "solo tabular (última corrida)"

    with st.expander("Referencia tabular histórica (no es esta corrida)", expanded=False):
        using_ablation_reference = not metrics_data or "bert_ebm_ablation" not in metrics_data
        if using_ablation_reference:
            st.info(
                "Narrativa con valores de **referencia** (_BERT_ABLATION_FALLBACK / docs/evaluation.md). "
                "Ejecuta `python run_pipeline.py` para alinear con la corrida actual."
            )
        _tab_prec = tab_ref.get("precision_default") or 0.0
        _bert_prec = bert_ref.get("precision_default") or 0.0
        _tab_ap = tab_ref.get("average_precision") or 0.0
        _bert_ap = bert_ref.get("average_precision") or 0.0
        _thresh_op = (metrics_data or {}).get("threshold_operational")
        _prec_op_bert = bert_ref.get("precision_operational_80") or (metrics_data or {}).get(
            "precision_operational"
        )
        _thresh_op_txt = f"{_thresh_op:.4f}" if _thresh_op is not None else "—"
        _prec_op_txt = f"{_prec_op_bert:.1%}" if _prec_op_bert is not None else "—"
        _tab_r2 = tab_ref.get("r2_test")
        _bert_r2 = bert_ref.get("r2_test")
        _live_r2 = (metrics_data or {}).get("r2_test")
        _tab_r2_txt = f"{_tab_r2:.4f}" if isinstance(_tab_r2, (int, float)) else "—"
        _bert_r2_txt = f"{_bert_r2:.4f}" if isinstance(_bert_r2, (int, float)) else "—"
        _live_r2_txt = f"{_live_r2:.4f}" if isinstance(_live_r2, (int, float)) else "—"
        _tab_note = tab_ref.get("note") or "referencia guardada en el JSON"
        _bert_note = bert_ref.get("note") or "corrida with_bert"
        st.markdown(
            f"""
**Arquitectura:** el EBM sigue siendo la caja de cristal (GAM explicable). TinyBERT aporta **10 componentes PCA** (`bert_0`…`bert_9`) a partir del texto de cada planta
(nombre + combustible + capacidad + país). El EBM aprende **interacciones aditivas** entre esas señales semánticas y las variables tabulares (`Fuel_*`, `Capacity_norm`, etc.).

**Cifras de `pipeline_metrics.json`:**

1. **Desambiguación semántica:** dos plantas con capacidad y país similares pero distinto combustible o perfil operativo en el nombre quedan separadas también por los componentes `bert_*`.
2. **Auditable:** en la importancia global del EBM se ve el peso de cada `bert_i`.
3. **R² de esta ejecución:** test **{_live_r2_txt}**. La fila with_bert («{_bert_note}», R² test {_bert_r2_txt}) es esta corrida. La fila tabular («{_tab_note}», R² test {_tab_r2_txt}) es una referencia anterior, con otra definición de etiqueta. No restes una de la otra: no hay una ablación tabular repetida sobre este mismo split.

**Umbral operativo de esta corrida** (Recall ≥ 80 %): **{_thresh_op_txt}**, precisión **{_prec_op_txt}**.
            """
        )
        if not using_ablation_reference:
            st.caption(f"with_bert: {_bert_note} tabular_only: {_tab_note}")
        st.caption(
            "La comparación publicada de ranking es Precision@10% frente a ordenar por generación, "
            "no frente a esta fila tabular."
        )

        comp_rows = []
        for key, row in (("tabular_only", tab_ref), ("with_bert", bert_ref)):
            comp_rows.append(
                {
                    "Configuración": row.get("label", key),
                    "Precisión (mediana)": f"{row.get('precision_default', 0):.2%}"
                    if row.get("precision_default") is not None
                    else "—",
                    "Precisión (Recall≥80%)": f"{row.get('precision_operational_80', 0):.2%}"
                    if row.get("precision_operational_80") is not None
                    else "—",
                    "Average Precision": f"{row.get('average_precision', 0):.4f}"
                    if row.get("average_precision") is not None
                    else "—",
                    "R² test": f"{row.get('r2_test', 0):.4f}" if row.get("r2_test") is not None else "—",
                    "Nota": row.get("note") or "—",
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        st.caption(
            f"Última corrida del pipeline: **{mode_label}**. "
            "Solo la fila cuya nota es «Latest pipeline run (this execution).» es esta ejecución. "
            "La otra fila se actualiza al lanzar el modo que falta "
            "(`python run_pipeline.py` o `python run_pipeline.py --skip-embeddings`)."
        )

        latency = (metrics_data or {}).get("latency_benchmark")
        if latency and "phase1_tfidf" in latency:
            p1 = latency["phase1_tfidf"]
            p2 = latency.get("phase2_tinybert", {})
            weighted = latency.get("cascading_weighted_mean_ms")
            worst = latency.get("sum_of_p99_components_ms")
            hw = latency.get("hardware", "CPU")

            st.markdown("---")
            st.markdown("**Latencia medida del pipeline (CPU benchmark)**")

            lcol1, lcol2, lcol3, lcol4 = st.columns(4)
            with lcol1:
                st.metric("Phase 1 (TF-IDF) p50", f"{p1['p50_ms']:.2f} ms")
            with lcol2:
                if "p50_ms" in p2:
                    st.metric("Phase 2 (TinyBERT) p50", f"{p2['p50_ms']:.2f} ms")
                else:
                    st.metric("Phase 2 (TinyBERT) p50", "N/A")
            with lcol3:
                if weighted is not None:
                    flag_rate = latency.get("phase1_flag_rate_assumed", 0.80)
                    st.metric(
                        f"Cascading mean (assumed {flag_rate:.0%} P1)",
                        f"{weighted:.2f} ms",
                    )
                else:
                    st.metric("Cascading mean", "N/A")
            with lcol4:
                if worst is not None:
                    st.metric("Sum of p99 (upper bound)", f"{worst:.2f} ms")
                else:
                    st.metric("Sum of p99 (upper bound)", "N/A")

            st.caption(
                f"Hardware: `{hw}` · Phase 1: {p1.get('iterations', '?')} iter · "
                f"Phase 2: {p2.get('iterations', '?')} iter + {p2.get('warmup_iterations', 0)} warmup. "
                f"Re-run `python benchmark_latency.py` to refresh.\n\n"
                f"Phase 1 mide un vectorizer TF-IDF proxy representativo del módulo "
                f"planificado (Architectural Trade-off doc, v1.5). Phase 2 es TinyBERT "
                f"real del pipeline actual."
            )
        else:
            st.caption(
                "Latencia: corre `python benchmark_latency.py` para medir el pipeline "
                "en tu hardware y poblar `pipeline_metrics.json`."
            )

    with st.expander("Drift elevado y partición temporal", expanded=True):
        gov_st = metrics_data.get("governance_status", _gov_status) if metrics_data else _gov_status
        st.markdown(
            f"""
**Partición temporal:**  
- **Train:** `commissioning_year` **≤ 2010**.  
- **Validación:** 2011–2015, solo para congelar el umbral.  
- **Test:** año **> 2015**. Las plantas sin año se puntúan y no entran en esos tres grupos.

**Por qué `commissioning_year` muestra PSI alto (barra gris en el dashboard):**  
Train y test son cohortes de edad distinta, así que el PSI de esa variable es el diseño del corte, no monitorización continua de producción. El pipeline **excluye `commissioning_year` del estado de gobernanza**.

**Estado actual de gobernanza (otras features):** **{gov_st}**  
Si aparece **ALERT**, revisa en *Governance & Drift* qué variables superan PSI (WARN ≥ 0,15, ALERT ≥ 0,25).

**Mensaje para auditoría:** el PSI alto del año de puesta en marcha es la deriva de cohorte del corte temporal. En producción haría falta otra comparación, sobre features operativas, no este corte de entrenamiento.
            """
        )

    if metrics_data:
        st.caption(
            f"Métricas cargadas desde `{os.path.basename(METRICS_JSON)}` · "
            f"Governance: {metrics_data.get('governance_status', '—')} · "
            f"ROC-AUC mediana: {metrics_data.get('roc_auc_test', 0):.3f} · "
            f"ROC-AUC top 25%: {metrics_data.get('roc_auc_test_top25', 0):.3f} · "
            f"Average Precision: {metrics_data.get('average_precision', 0):.4f}"
        )
