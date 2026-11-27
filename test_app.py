"""Run with: pytest"""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import model as ml

HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def data():
    return ml.prepare_training_data(pd.read_csv(HERE / "insurance.csv"))[0]


@pytest.fixture(scope="module")
def results(data):
    return ml.train_models(data)


def test_best_model_is_accurate(results):
    assert results["metrics"].loc[results["best"], "Test R²"] > 0.8


def test_smoking_raises_estimate(results):
    people = pd.DataFrame([
        {"age": 40, "sex": "male", "bmi": 32, "children": 1, "smoker": s, "region": "southeast"}
        for s in ("no", "yes")])
    for fitted in results["models"].values():
        non_smoker, smoker = ml.predict(fitted, people)
        assert smoker > non_smoker


def test_missing_column_is_rejected(data):
    with pytest.raises(ValueError, match="smoker"):
        ml.prepare_training_data(data.drop(columns="smoker"))


def test_batch_skips_bad_rows(data, results):
    batch = data[ml.FEATURES].head(5).astype(object)
    batch.loc[0, "age"] = "abc"
    batch.loc[1, "smoker"] = "maybe"
    batch.loc[2, "region"] = "mars"
    batch.loc[3, "sex"] = None
    scored, skipped = ml.predict_batch(
        results["models"][results["best"]], batch, data["region"].unique())
    assert skipped == 4
    assert scored["predicted_charges"].notna().tolist() == [False, False, False, False, True]


def test_app_runs_and_handles_empty_filter():
    app = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
    assert not app.exception
    app.sidebar.multiselect[0].set_value([]).run()
    assert not app.exception
    assert any("No rows" in w.value for w in app.warning)
