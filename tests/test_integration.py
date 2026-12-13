"""Loads that need torch, transformers, or the saved EBM. The light CI job skips this marker."""
import json
import os

import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TESTS_DIR)
VIZ = os.path.join(PROJECT_ROOT, "visualizations")


@pytest.mark.integration
def test_tinybert_tokenizer_and_model_resolve_the_pinned_commit():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import model_config

    tokenizer, model = model_config.load_tinybert()
    tokenizer_commit = model_config._commit_hash(tokenizer)
    model_commit = model_config._commit_hash(model)
    assert tokenizer_commit == model_commit
    assert str(tokenizer_commit).lower() == model_config.PINNED_REVISION
    assert model_config.LAST_RESOLVED_REVISION.lower() == model_config.PINNED_REVISION


@pytest.mark.integration
def test_exported_ebm_scores_one_feature_row():
    pytest.importorskip("interpret")
    joblib = pytest.importorskip("joblib")
    import pandas as pd

    model_path = os.path.join(VIZ, "ebm_model.joblib")
    names_path = os.path.join(VIZ, "ebm_feature_names.json")
    rows_path = os.path.join(VIZ, "ebm_feature_rows.csv")
    if not (os.path.isfile(model_path) and os.path.isfile(names_path) and os.path.isfile(rows_path)):
        pytest.skip("exported EBM artifacts are not in this checkout")
    feature_names = json.loads(open(names_path, encoding="utf-8").read())
    row = pd.read_csv(rows_path, nrows=1)
    missing = [name for name in feature_names if name not in row.columns]
    assert missing == []
    ebm = joblib.load(model_path)
    score = float(ebm.predict(row.loc[:, feature_names])[0])
    assert score == score and abs(score) != float("inf")
