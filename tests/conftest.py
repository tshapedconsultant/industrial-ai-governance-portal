"""
Pytest fixtures for Enterprise EBM + LoRA tests.
"""
import os

import numpy as np
import pandas as pd
import pytest

# Project root (parent of tests/)
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TESTS_DIR)


@pytest.fixture
def project_root():
    """Project root directory."""
    return PROJECT_ROOT


@pytest.fixture
def sample_plant_df():
    """Minimal plant DataFrame with WRI-like columns (primary_fuel, capacity_mw, etc.)."""
    return pd.DataFrame({
        "gppd_idnr": ["id1", "id2", "id3"],
        "country": ["USA", "USA", "NOR"],
        "country_long": ["United States", "United States", "Norway"],
        "primary_fuel": ["Coal", "Gas", "Hydro"],
        "capacity_mw": [500.0, 300.0, 100.0],
        "name": ["Plant A", "Plant B", "Plant C"],
        "generation_gwh_2017": [2000.0, 1500.0, 400.0],
        "generation_gwh_2018": [2100.0, 1600.0, 450.0],
    })


@pytest.fixture
def sample_plant_df_renamed():
    """Plant DataFrame after load_plant (Fuel, Capacity, Plant_Name, Generation)."""
    return pd.DataFrame({
        "gppd_idnr": ["id1", "id2"],
        "country": ["USA", "NOR"],
        "country_long": ["United States", "Norway"],
        "Fuel": ["Coal", "Gas"],
        "Capacity": [500.0, 300.0],
        "Plant_Name": ["Plant A", "Plant B"],
        "Generation": [2000.0, 1500.0],
        "commissioning_year": [2010, 2018],
    })


@pytest.fixture
def sample_country_df():
    """Minimal country DataFrame (from Kaggle or fallback)."""
    return pd.DataFrame({
        "country": ["USA", "NOR"],
        "Country": ["USA", "NOR"],
        "Total_Emissions": [5e6, 1e6],
        "CO2_per_capita": [15.0, 8.0],
        "ESG_norm": [0.3, 0.8],
    })


@pytest.fixture
def sample_merged_df(sample_plant_df_renamed, sample_country_df):
    """Merged plant + country with Fuel dummies, _norm, Emission_ratio, optional bert columns."""
    plant = sample_plant_df_renamed.copy()
    plant["Fuel_Coal"] = [1, 0]
    plant["Fuel_Gas"] = [0, 1]
    plant["Capacity_norm"] = [1.0, 0.0]
    plant["Generation_norm"] = [1.0, 0.5]
    plant["Emission_ratio"] = [0.0004, 0.0015]
    plant["commissioning_year"] = [2010, 2018]
    # Do not add ESG_norm to plant; merge brings single ESG_norm from country
    merged = plant.merge(
        sample_country_df[["country", "Total_Emissions", "ESG_norm", "CO2_per_capita"]],
        on="country",
        how="left",
    )
    merged["CO2_est"] = [500.0, 200.0]  # Required for build_feature_matrix / y
    return merged


@pytest.fixture
def tiny_plant_csv(tmp_path, sample_plant_df):
    """Write a minimal plant CSV to a temp path and return the path."""
    path = tmp_path / "global_power_plant_database.csv"
    sample_plant_df.to_csv(path, index=False)
    return path


@pytest.fixture
def tiny_co2_csv(tmp_path):
    """Minimal Kaggle CO2-by-country CSV for load_country tests."""
    df = pd.DataFrame({
        "Country": ["United States", "Norway"],
        "Date": ["01-01-2020", "01-01-2020"],
        "Kilotons of Co2": [5000000.0, 50000.0],
        "Metric Tons Per Capita": [15.0, 8.0],
    })
    path = tmp_path / "Carbon_(CO2)_Emissions_by_Country.csv"
    df.to_csv(path, index=False)
    return path
