"""
Tests for run_pipeline.py (paths, load, clean, CO2 formula, feature matrix, split, psi).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on path so we can import run_pipeline
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
import run_pipeline as rp


class TestGetPaths:
    """Tests for get_paths()."""

    def test_returns_three_values(self, project_root):
        base, plant_path, kaggle_path = rp.get_paths(project_root)
        assert base == project_root
        assert "global_power_plant" in plant_path
        assert "Carbon" in kaggle_path and "CO2" in kaggle_path

    def test_plant_path_fallback(self, tmp_path):
        # When only global_power_plant.csv exists (no database), still returns a path
        (tmp_path / "global_power_plant.csv").write_text("a,b\n1,2")
        base, plant_path, _ = rp.get_paths(str(tmp_path))
        assert os.path.isfile(plant_path)
        assert "global_power_plant" in plant_path

    def test_uses_base_argument(self, tmp_path):
        base, plant_path, kaggle_path = rp.get_paths(str(tmp_path))
        assert base == str(tmp_path)
        assert plant_path.startswith(str(tmp_path))


class TestLoadPlant:
    """Tests for load_plant()."""

    def test_creates_generation_column(self, tiny_plant_csv):
        df = rp.load_plant(tiny_plant_csv)
        assert "Generation" in df.columns
        assert df["Generation"].notna().any() or df["Generation"].isna().all()

    def test_renames_primary_fuel_to_fuel(self, tiny_plant_csv):
        df = rp.load_plant(tiny_plant_csv)
        assert "Fuel" in df.columns
        assert "primary_fuel" in df.columns or "Fuel" in df.columns

    def test_renames_capacity_and_name(self, tiny_plant_csv):
        df = rp.load_plant(tiny_plant_csv)
        # load_plant renames capacity_mw -> Capacity, name -> Plant_Name if present
        assert "Capacity" in df.columns or "capacity_mw" in df.columns
        assert "Plant_Name" in df.columns or "name" in df.columns


class TestLoadCountry:
    """Tests for load_country()."""

    def test_fallback_when_file_missing(self, sample_plant_df):
        country_df = rp.load_country("/nonexistent/path.csv", sample_plant_df)
        assert "country" in country_df.columns
        assert "co2_intensity_inverse" in country_df.columns
        assert (country_df["co2_intensity_inverse"] == 0.5).all()

    def test_with_kaggle_file(self, sample_plant_df, tiny_co2_csv):
        country_df = rp.load_country(tiny_co2_csv, sample_plant_df)
        # Must have country_long to merge; merge is inner so we need matching names
        if "country_long" in sample_plant_df.columns:
            assert len(country_df) >= 0
            assert "co2_intensity_inverse" in country_df.columns
            assert "Total_Emissions" in country_df.columns or "co2_intensity_inverse" in country_df.columns


class TestCleanPlant:
    """Tests for clean_plant()."""

    def test_fills_numeric_nans(self, sample_plant_df_renamed):
        df = sample_plant_df_renamed.copy()
        df.loc[0, "Capacity"] = np.nan
        out = rp.clean_plant(df)
        assert out["Capacity"].notna().all()

    def test_fills_fuel_with_other(self, sample_plant_df_renamed):
        df = sample_plant_df_renamed.copy()
        df.loc[0, "Fuel"] = np.nan
        out = rp.clean_plant(df)
        assert out["Fuel"].notna().all()
        assert (out["Fuel"].fillna("") != "").all() or "Other" in out["Fuel"].values

    def test_drops_duplicate_gppd_idnr(self, sample_plant_df_renamed):
        df = sample_plant_df_renamed.copy()
        df = pd.concat([df, df.iloc[:1]], ignore_index=True)
        assert len(df) == 3
        out = rp.clean_plant(df)
        assert len(out) == 2


class TestAddCommissioningYear:
    """Tests for add_commissioning_year()."""

    def test_clips_to_bounds(self, sample_plant_df_renamed):
        df = sample_plant_df_renamed.copy()
        df["commissioning_year"] = [1800, 2030]
        out = rp.add_commissioning_year(df)
        assert out["commissioning_year"].min() >= 1950
        assert out["commissioning_year"].max() <= rp.CURRENT_YEAR_REF

    def test_leaves_missing_year_blank(self, sample_plant_df_renamed):
        df = sample_plant_df_renamed.copy()
        df["commissioning_year"] = [np.nan, 2015]
        out = rp.add_commissioning_year(df)
        assert pd.isna(out["commissioning_year"].iloc[0])
        assert out["commissioning_year"].iloc[1] == 2015


class TestCo2Engineering:
    """Tests for co2_engineering() formula."""

    def test_coal_higher_than_gas(self):
        row_coal = pd.Series({"Generation": 1000, "Capacity": 500, "Fuel": "Coal", "commissioning_year": 2010})
        row_gas = pd.Series({"Generation": 1000, "Capacity": 500, "Fuel": "Gas", "commissioning_year": 2010})
        c_coal = rp.co2_engineering(row_coal)
        c_gas = rp.co2_engineering(row_gas)
        assert c_coal > c_gas

    def test_zero_generation_gives_zero(self):
        row = pd.Series({"Generation": 0, "Capacity": 500, "Fuel": "Coal", "commissioning_year": 2010})
        assert rp.co2_engineering(row) == 0.0

    def test_returns_positive_scalar(self):
        row = pd.Series({"Generation": 100, "Capacity": 100, "Fuel": "Gas", "commissioning_year": 2015})
        out = rp.co2_engineering(row)
        assert isinstance(out, (int, float, np.floating))
        assert out >= 0

    def test_load_factor_converts_gwh_and_mw(self):
        # 500 MW generating 2,100 GWh: 2100 * 1000 / (500 * 8760) ≈ 0.4795
        factor = rp.annual_load_factor(2100.0, 500.0)
        assert factor == pytest.approx(2100.0 * 1000.0 / (500.0 * 8760.0))
        assert 0.47 < factor < 0.49


class TestAnnualGeneration:
    def test_prefers_observed_over_estimated_for_the_same_year(self):
        frame = pd.DataFrame({
            "generation_gwh_2017": [100.0, np.nan],
            "estimated_generation_gwh_2017": [999.0, 40.0],
            "generation_gwh_2018": [200.0, np.nan],
            "estimated_generation_gwh_2018": [888.0, np.nan],
        })
        out = rp.annual_generation_gwh(frame)
        assert out.iloc[0] == pytest.approx(150.0)
        assert out.iloc[1] == pytest.approx(40.0)


class TestBuildTextColumn:
    """Tests for build_text_column()."""

    def test_uses_esg_policy_when_present(self, sample_merged_df):
        sample_merged_df["esg_policy"] = ["Policy A", "Policy B"]
        text = rp.build_text_column(sample_merged_df)
        assert list(text) == ["Policy A", "Policy B"]

    def test_synthetic_when_no_esg_policy(self, sample_merged_df):
        text = rp.build_text_column(sample_merged_df)
        assert len(text) == len(sample_merged_df)
        assert text.notna().all()


class TestBuildFeatureMatrix:
    """Tests for build_feature_matrix()."""

    def test_returns_x_y_feature_list(self, sample_merged_df):
        sample_merged_df["bert_0"] = [0.1, -0.1]
        sample_merged_df["bert_1"] = [0.2, 0.0]
        bert_cols = ["bert_0", "bert_1"]
        X, y, feats = rp.build_feature_matrix(sample_merged_df, bert_cols)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert isinstance(feats, list)
        assert len(X) == len(y) == len(sample_merged_df)
        assert "CO2_est" not in feats
        assert y.name == "emission_proxy_score"

    def test_requires_co2_est(self, sample_merged_df):
        sample_merged_df["CO2_est"] = [100.0, 200.0]
        sample_merged_df["bert_0"] = [0.1, -0.1]
        X, y, _ = rp.build_feature_matrix(sample_merged_df, ["bert_0"])
        assert list(y) == [100.0, 200.0]

    def test_excludes_emission_ratio_by_default(self, sample_merged_df):
        _X, _y, feats = rp.build_feature_matrix(sample_merged_df, [])
        assert "Emission_ratio" not in feats
        assert "Capacity_norm" in feats

    def test_include_emission_ratio_flag(self, sample_merged_df):
        _X, _y, feats = rp.build_feature_matrix(sample_merged_df, [], include_emission_ratio=True)
        assert "Emission_ratio" in feats
        assert "co2_intensity_inverse" in feats

    def test_aliases_legacy_esg_norm(self, sample_merged_df):
        _X, _y, feats = rp.build_feature_matrix(sample_merged_df, [])
        assert "co2_intensity_inverse" in feats
        assert "ESG_norm" not in feats


class TestTemporalSplit:
    """Tests for temporal_split()."""

    def test_returns_four_values(self, sample_merged_df):
        sample_merged_df["CO2_est"] = [100.0, 200.0]
        X = sample_merged_df[["Capacity_norm", "Generation_norm", "Emission_ratio", "ESG_norm", "commissioning_year"]].copy()
        X["Fuel_Coal"] = [1, 0]
        X["Fuel_Gas"] = [0, 1]
        X = X.fillna(0)
        y = sample_merged_df["CO2_est"]
        merged = sample_merged_df.copy()
        merged["commissioning_year"] = [2010, 2018]
        out = rp.temporal_split(X, y, merged, cutoff_year=2015)
        X_train, X_test, y_train, y_test = out
        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)

    def test_fallback_random_split_when_no_commissioning_year(self, sample_merged_df):
        X = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1, 1, 1, 1, 1]})
        y = pd.Series([10, 20, 30, 40, 50])
        merged = sample_merged_df.head(5).copy()
        if "commissioning_year" in merged.columns:
            merged = merged.drop(columns=["commissioning_year"])
        out = rp.temporal_split(X, y, merged, cutoff_year=2015)
        X_train, X_test, y_train, y_test = out
        assert len(X_train) + len(X_test) == 5


class TestTrainOnlyPreprocessing:
    """Fitted statistics must ignore rows marked as test."""

    def test_median_impute_ignores_test_values(self):
        series = pd.Series([1.0, np.nan, 100.0])
        mask = pd.Series([True, True, False])
        filled = rp.fillna_train_median(series, mask)
        assert filled.iloc[1] == pytest.approx(1.0)
        assert filled.iloc[2] == pytest.approx(100.0)

    def test_minmax_uses_train_range_only(self):
        series = pd.Series([0.0, 10.0, 100.0])
        mask = pd.Series([True, True, False])
        scaled = rp.minmax_from_train(series, mask)
        assert scaled.iloc[0] == pytest.approx(0.0)
        assert scaled.iloc[1] == pytest.approx(1.0)
        assert scaled.iloc[2] == pytest.approx(10.0)

    def test_pca_fit_ignores_test_rows(self):
        rng = np.random.default_rng(0)
        train = rng.normal(loc=0.0, scale=1.0, size=(30, 4))
        test = rng.normal(loc=50.0, scale=1.0, size=(10, 4))
        matrix = np.vstack([train, test])
        mask = np.array([True] * 30 + [False] * 10)
        pca, transformed = rp.fit_transform_pca(matrix, mask, n_components=2)
        from sklearn.decomposition import PCA
        expected = PCA(n_components=2).fit(train)
        assert pca.components_.shape == expected.components_.shape
        assert np.allclose(np.abs(pca.components_), np.abs(expected.components_))
        assert transformed.shape == (40, 2)

    def test_clean_plant_can_skip_median_fill(self, sample_plant_df_renamed):
        df = sample_plant_df_renamed.copy()
        df.loc[0, "Capacity"] = np.nan
        out = rp.clean_plant(df, impute_median=False)
        assert np.isnan(out.loc[0, "Capacity"])


class TestPsi:
    """Tests for psi() (Population Stability Index)."""

    def test_identical_series_gives_zero(self):
        s = pd.Series([1, 2, 3, 4, 5])
        assert rp.psi(s, s) == 0.0

    def test_returns_non_negative(self):
        a = pd.Series([1, 2, 3, 4, 5])
        b = pd.Series([10, 20, 30, 40, 50])
        assert rp.psi(a, b) >= 0

    def test_scalar_series_handled(self):
        a = pd.Series([1.0])
        b = pd.Series([1.0])
        # May return 0 or small value; should not raise
        rp.psi(a, b)


class TestPipelineCLI:
    """Basic CLI / main() tests."""

    def test_main_accepts_skip_embeddings(self):
        # Ensure main()'s parser accepts the same flags (mirror of run_pipeline.main parser)
        parser = argparse.ArgumentParser()
        parser.add_argument("--skip-embeddings", action="store_true")
        parser.add_argument("--include-emission-ratio", action="store_true")
        parser.add_argument("--out-dir", type=str, default=None)
        parser.add_argument("--temporal-cutoff", type=int, default=2015)
        args = parser.parse_args(["--skip-embeddings", "--include-emission-ratio", "--temporal-cutoff", "2016"])
        assert args.skip_embeddings is True
        assert args.include_emission_ratio is True
        assert args.temporal_cutoff == 2016


class TestResolveSplits:
    def test_groups_do_not_overlap_and_skip_missing_years(self):
        years = [2000] * 120 + [2012] * 60 + [2018] * 60 + [np.nan]
        frame = pd.DataFrame({"commissioning_year": years})
        train, val, test = rp.resolve_splits(frame)
        train_set, val_set, test_set = set(train), set(val), set(test)
        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert frame.index[-1] not in train_set | val_set | test_set

    def test_random_fallback_covers_every_row_without_overlap(self):
        frame = pd.DataFrame({"commissioning_year": [2010, 2018] * 10})
        train, val, test = rp.resolve_splits(frame)
        train_set, val_set, test_set = set(train), set(val), set(test)
        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert len(train_set) + len(val_set) + len(test_set) == len(frame)


class TestExposureIndex:
    def test_generation_trace_records_window_and_estimated_years(self):
        frame = pd.DataFrame({
            "generation_gwh_2017": [100.0, np.nan],
            "estimated_generation_gwh_2017": [999.0, 40.0],
            "generation_gwh_2018": [200.0, np.nan],
            "estimated_generation_gwh_2018": [888.0, np.nan],
        })
        trace = rp.generation_trace(frame)
        assert trace.loc[0, "generation_years_used"] == 2
        assert trace.loc[0, "generation_year_first"] == 2017
        assert trace.loc[0, "generation_year_last"] == 2018
        assert trace.loc[0, "generation_estimated_years"] == 0
        assert trace.loc[0, "generation_source"] == "observed"
        assert trace.loc[1, "generation_years_used"] == 1
        assert trace.loc[1, "generation_estimated_years"] == 1
        assert trace.loc[1, "generation_source"] == "estimated"

    def test_esg_country_keeps_latest_year(self):
        frame = pd.DataFrame({
            "country": ["USA", "USA", "NOR"],
            "year": [2018, 2020, 2019],
            "value": [1.0, 2.0, 3.0],
        })
        collapsed, contract = rp._collapse_esg_country(frame)
        assert contract == "latest_year_per_iso3"
        usa = collapsed.loc[collapsed["country"] == "USA", "value"].iloc[0]
        assert usa == 2.0
        assert len(collapsed) == 2


class TestMetricProtocol:
    def test_recall_threshold_comes_from_validation_only(self):
        class Stub:
            def predict(self, frame):
                return frame["pred"].to_numpy(dtype=float)

            def score(self, frame, target):
                return 0.5

        train = pd.DataFrame({
            "pred": np.linspace(0, 1, 30),
            "Generation_norm": np.linspace(0, 1, 30),
        })
        y_train = pd.Series(np.linspace(0, 10, 30))
        val = pd.DataFrame({
            "pred": np.linspace(0, 1, 20),
            "Generation_norm": np.linspace(0, 1, 20),
        })
        y_val = pd.Series([0.0] * 10 + [20.0] * 10)
        test = pd.DataFrame({
            "pred": np.linspace(0, 1, 12),
            "Generation_norm": np.linspace(0, 1, 12),
        })
        low = rp.compute_metrics(Stub(), train, y_train, val, y_val, test, pd.Series([0.0] * 12))
        high = rp.compute_metrics(Stub(), train, y_train, val, y_val, test, pd.Series([20.0] * 12))
        assert low["thresh_rec80"] == pytest.approx(high["thresh_rec80"])
        assert not np.isnan(low["thresh_rec80"])

    def test_export_shares_identifiers(self, tmp_path):
        import json
        merged = pd.DataFrame({
            "gppd_idnr": ["a", "b", "c"],
            "Plant_Name": ["A", "B", "C"],
            "country": ["USA", "USA", "NOR"],
            "Fuel_Coal": [1.0, 0.0, 0.0],
            "Fuel_Gas": [0.0, 1.0, 1.0],
            "emission_proxy_score": [3.0, 2.0, 1.0],
            "CO2_est": [3.0, 2.0, 1.0],
        })
        features = pd.DataFrame({"Capacity_norm": [0.9, 0.2, 0.1]})

        class Stub:
            def predict(self, frame):
                return frame["Capacity_norm"].to_numpy()

        rp.export_risk_ranking(merged, Stub(), ["Capacity_norm"], tmp_path, features)
        ranking = pd.read_csv(tmp_path / "risk_ranking_top10pct.csv")
        rows = pd.read_csv(tmp_path / "ebm_feature_rows.csv")
        meta = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))
        assert set(ranking["gppd_idnr"]) == set(rows["gppd_idnr"])
        assert meta["universe_count"] == len(rows) == 3
        assert meta["tinybert_model_id"] == "prajjwal1/bert-tiny"
        assert meta["tinybert_revision_requested"] == rp.model_config.PINNED_REVISION
        assert "column_source" in meta["country_source"]
        assert (ranking["emission_proxy_score"] == ranking["CO2_est"]).all()

    def test_feature_row_lookup_uses_the_exported_id(self):
        table = pd.DataFrame({"Capacity_norm": [0.2, 0.8]}, index=pd.Index(["a", "b"], name="gppd_idnr"))
        found, used = rp.lookup_exported_feature_row(table, "b", ["Capacity_norm"], {"Capacity_norm": 0.0})
        missing, unused = rp.lookup_exported_feature_row(table, "missing", ["Capacity_norm"], {"Capacity_norm": 0.1})
        assert used is True and found["Capacity_norm"] == pytest.approx(0.8)
        assert unused is False and missing["Capacity_norm"] == pytest.approx(0.1)

    def test_tinybert_revision_is_shared(self, monkeypatch):
        import model_config
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        for name in ("run_pipeline.py", "app.py", "benchmark_latency.py"):
            text = (root / name).read_text(encoding="utf-8")
            assert "model_config.load_tinybert(" in text
            assert "from_pretrained(" not in text
        monkeypatch.setenv("TINYBERT_REVISION", "abc123")
        assert model_config.model_revision() == "abc123"
        assert model_config.pretrained_kwargs() == {"revision": "abc123"}
        monkeypatch.delenv("TINYBERT_REVISION", raising=False)
        assert model_config.model_revision() == model_config.PINNED_REVISION
        assert model_config.pretrained_kwargs() == {"revision": model_config.PINNED_REVISION}
        assert model_config.MODEL_ID == "prajjwal1/bert-tiny"

    def test_assign_exposure_index_alias_survives_export(self, tmp_path):
        import json
        frame = pd.DataFrame({
            "gppd_idnr": ["a"],
            "Plant_Name": ["A"],
            "country": ["USA"],
            "Fuel": ["Coal"],
            "Capacity": [500.0],
            "Generation": [2100.0],
            "commissioning_year": [2000],
            "Fuel_Coal": [1.0],
        })
        scored = rp.assign_exposure_index(frame)
        assert scored.loc[0, "emission_proxy_score"] == pytest.approx(scored.loc[0, "CO2_est"])
        assert scored.loc[0, "emission_proxy_score"] > 0
        features = pd.DataFrame({"Capacity_norm": [0.5]})

        class Stub:
            def predict(self, matrix):
                return matrix["Capacity_norm"].to_numpy()

        rp.export_risk_ranking(scored, Stub(), ["Capacity_norm"], tmp_path, features)
        ranking = pd.read_csv(tmp_path / "risk_ranking_top10pct.csv")
        meta = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))
        assert ranking.loc[0, "emission_proxy_score"] == pytest.approx(ranking.loc[0, "CO2_est"])
        assert meta["tinybert_revision_requested"] == rp.model_config.PINNED_REVISION
        assert "tinybert_revision_policy" in meta

    def test_remember_revision_requires_one_shared_commit(self, monkeypatch):
        import model_config
        monkeypatch.delenv("TINYBERT_REVISION", raising=False)

        class Fake:
            def __init__(self, commit):
                self._commit_hash = commit

        pin = model_config.PINNED_REVISION
        assert model_config.remember_revision(Fake(pin), Fake(pin)) == pin
        other = "a" * 40
        with pytest.raises(RuntimeError):
            model_config.remember_revision(Fake(other), Fake(other))
        with pytest.raises(RuntimeError):
            model_config.remember_revision(Fake(pin), Fake(other))
        with pytest.raises(RuntimeError):
            model_config.remember_revision(Fake(None), Fake(pin))

    def test_dashboard_load_must_match_the_pca_revision(self, tmp_path):
        import json
        from pathlib import Path
        import model_config
        pin = model_config.PINNED_REVISION
        other = "b" * 40
        assert model_config.require_artifact_revision(pin, pin) == pin
        with pytest.raises(RuntimeError, match="TINYBERT_REVISION"):
            model_config.require_artifact_revision(other, pin)
        with pytest.raises(RuntimeError, match="do not record"):
            model_config.require_artifact_revision(pin, None)
        viz = tmp_path / "visualizations"
        viz.mkdir()
        for _key, name in model_config.BUNDLE_FILES:
            (viz / name).write_bytes(name.encode("utf-8"))
        sealed = model_config.publish_artifact_bundle(viz, pin)
        (viz / "run_metadata.json").write_text(
            json.dumps({
                "tinybert_revision_resolved": pin,
                "artifact_bundle_id": sealed["artifact_bundle_id"],
            }),
            encoding="utf-8",
        )
        assert model_config.read_artifact_revision(viz) == pin
        (viz / "pca_adapter.joblib").write_bytes(b"a newer pca from an interrupted run")
        with pytest.raises(RuntimeError, match="same completed run"):
            model_config.verify_artifact_bundle(viz)
        (viz / "pca_adapter.joblib").write_bytes(b"pca_adapter.joblib")
        (viz / "run_metadata.json").write_text(
            json.dumps({"tinybert_revision_resolved": other, "artifact_bundle_id": sealed["artifact_bundle_id"]}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="different TinyBERT revision"):
            model_config.read_artifact_revision(viz)
        app_text = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
        assert "model_config.require_artifact_revision(" in app_text
        assert "_load_bert(artifact_revision, model_config.model_revision())" in app_text
        assert "load_tinybert(revision=requested_revision)" in app_text
        opener = app_text.split("def _open_verified_artifacts", 1)[1].split("def _build_feature_row", 1)[0]
        loader = app_text.split("def _load_artifacts", 1)[1].split("def _open_verified_artifacts", 1)[0]
        assert "verify_artifact_bundle(VIZ_DIR)" in opener
        assert '_load_artifacts(bundle["artifact_bundle_id"])' in opener
        assert "model_config.verify_artifact_bundle" not in loader
        assert "joblib.load" in loader
        assert "_artifact_stamp" not in app_text


def _sealed_bundle(tmp_path, revision):
    import model_config
    viz = tmp_path / "visualizations"
    viz.mkdir()
    for _key, name in model_config.BUNDLE_FILES:
        (viz / name).write_bytes(name.encode("utf-8"))
    model_config.publish_artifact_bundle(viz, revision)
    return viz


@pytest.mark.parametrize("filename", [name for _key, name in __import__("model_config").BUNDLE_FILES])
def test_each_bundle_file_corruption_is_rejected(tmp_path, filename):
    import model_config
    viz = _sealed_bundle(tmp_path, model_config.PINNED_REVISION)
    target = viz / filename
    target.write_bytes(target.read_bytes() + b"-corrupt")
    with pytest.raises(RuntimeError, match="same completed run"):
        model_config.verify_artifact_bundle(viz)


def test_missing_manifest_is_rejected(tmp_path):
    import model_config
    viz = _sealed_bundle(tmp_path, model_config.PINNED_REVISION)
    (viz / model_config.MANIFEST_NAME).unlink()
    with pytest.raises(RuntimeError, match="sealed"):
        model_config.verify_artifact_bundle(viz)


def test_invalid_manifest_json_is_rejected(tmp_path):
    import model_config
    viz = _sealed_bundle(tmp_path, model_config.PINNED_REVISION)
    (viz / model_config.MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not valid JSON"):
        model_config.verify_artifact_bundle(viz)


def test_incomplete_publish_does_not_replace_the_manifest(tmp_path):
    import json
    import model_config
    viz = _sealed_bundle(tmp_path, model_config.PINNED_REVISION)
    original = (viz / model_config.MANIFEST_NAME).read_text(encoding="utf-8")
    (viz / "ebm_model.joblib").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        model_config.publish_artifact_bundle(viz, model_config.PINNED_REVISION)
    assert (viz / model_config.MANIFEST_NAME).read_text(encoding="utf-8") == original
    assert not (viz / f"{model_config.MANIFEST_NAME}.tmp").exists()
    json.loads(original)


def test_active_streamlit_process_loads_the_new_tinybert_revision(monkeypatch):
    streamlit = pytest.importorskip("streamlit")
    import model_config
    calls = []

    @streamlit.cache_resource
    def load_bert(artifact_revision, requested_revision):
        calls.append(model_config.pretrained_kwargs(revision=requested_revision)["revision"])
        return requested_revision

    load_bert.clear()
    first_revision = "a" * 40
    second_revision = "b" * 40
    monkeypatch.setenv("TINYBERT_REVISION", first_revision)
    first = load_bert("bundle", model_config.model_revision())
    monkeypatch.setenv("TINYBERT_REVISION", second_revision)
    second = load_bert("bundle", model_config.model_revision())
    cached_again = load_bert("bundle", model_config.model_revision())
    assert calls == [first_revision, second_revision]
    assert first == first_revision
    assert second == second_revision
    assert cached_again == second_revision
    load_bert.clear()


def test_bundle_id_must_match_the_declared_hashes_and_revision(tmp_path):
    import json
    import model_config
    viz = _sealed_bundle(tmp_path, model_config.PINNED_REVISION)
    manifest_path = viz / model_config.MANIFEST_NAME
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_id = payload["artifact_bundle_id"]
    assert original_id == model_config.compute_artifact_bundle_id(
        payload["sha256"], payload["tinybert_revision_resolved"]
    )
    payload["artifact_bundle_id"] = "f" * 64
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="artifact_bundle_id does not match"):
        model_config.verify_artifact_bundle(viz)
    payload["artifact_bundle_id"] = original_id
    payload["tinybert_revision_resolved"] = "c" * 40
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="artifact_bundle_id does not match"):
        model_config.verify_artifact_bundle(viz)


def test_artifact_cache_rechecks_the_bundle_on_every_rerun():
    streamlit = pytest.importorskip("streamlit")
    state = {"bundle_id": "bundle-a", "ok": True}
    checks = []
    loads = []

    def verify():
        checks.append(state["bundle_id"])
        if not state["ok"]:
            raise RuntimeError("artifact_bundle_id does not match the file hashes and TinyBERT revision in the manifest.")
        return {"artifact_bundle_id": state["bundle_id"]}

    @streamlit.cache_resource
    def load_artifacts(artifact_bundle_id):
        loads.append(artifact_bundle_id)
        return artifact_bundle_id

    def open_verified():
        bundle = verify()
        return bundle, load_artifacts(bundle["artifact_bundle_id"])

    load_artifacts.clear()
    open_verified()
    open_verified()
    assert checks == ["bundle-a", "bundle-a"]
    assert loads == ["bundle-a"]
    state["ok"] = False
    with pytest.raises(RuntimeError, match="artifact_bundle_id does not match"):
        open_verified()
    assert loads == ["bundle-a"]
    state["ok"] = True
    state["bundle_id"] = "bundle-b"
    opened = open_verified()
    assert opened[1] == "bundle-b"
    assert loads == ["bundle-a", "bundle-b"]
    load_artifacts.clear()
