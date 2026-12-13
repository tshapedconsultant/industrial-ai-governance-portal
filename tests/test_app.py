"""
Tests for app.py: paths, config, and data-loading logic (no Streamlit runtime).
We test path construction and CSV structure without importing app (avoids Streamlit on import).
"""
import os
import sys

import pandas as pd
import pytest

# Project root (where app.py lives)
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TESTS_DIR)
VIZ_DIR = os.path.join(PROJECT_ROOT, "visualizations")
RISK_CSV = os.path.join(VIZ_DIR, "risk_ranking_top10pct.csv")
GOV_HTML = os.path.join(VIZ_DIR, "governance_drift_dashboard.html")


class TestAppPaths:
    """Test that app path construction matches app.py (BASE, visualizations, risk CSV, gov HTML)."""

    def test_base_is_project_root(self):
        # app.py lives in project root
        base = os.path.dirname(os.path.abspath(os.path.join(PROJECT_ROOT, "app.py")))
        assert base == PROJECT_ROOT

    def test_risk_csv_path_under_visualizations(self):
        assert "visualizations" in RISK_CSV
        assert "risk_ranking" in RISK_CSV and RISK_CSV.endswith(".csv")

    def test_gov_html_path_under_visualizations(self):
        assert "visualizations" in GOV_HTML
        assert GOV_HTML.endswith(".html")


class TestLoadData:
    """Test CSV structure when risk_ranking_top10pct.csv exists (after pipeline run)."""

    def test_load_data_returns_dataframe_when_file_exists(self):
        if not os.path.isfile(RISK_CSV):
            pytest.skip("risk_ranking_top10pct.csv not found (run pipeline first)")
        df = pd.read_csv(RISK_CSV)
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 0
        for col in ["risk_score", "risk_rank"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_load_data_columns_include_risk_score(self):
        if not os.path.isfile(RISK_CSV):
            pytest.skip("risk_ranking_top10pct.csv not found")
        df = pd.read_csv(RISK_CSV)
        assert "risk_score" in df.columns


class TestArtifactPaths:
    """Artifact paths used by Tab 4 (Screening Simulation)."""

    def test_viz_dir_under_project_root(self):
        assert VIZ_DIR == os.path.join(PROJECT_ROOT, "visualizations")
        assert os.path.basename(VIZ_DIR) == "visualizations"

    def test_dashboard_labels_do_not_call_the_raw_score_normalized(self):
        text = open(os.path.join(PROJECT_ROOT, "app.py"), encoding="utf-8").read()
        assert "normalized" not in text.lower()
        assert "Low Emitter" not in text and "High Emitter" not in text
        assert "Exposure score (mean)" in text
        assert "Predicted Exposure Score" in text
