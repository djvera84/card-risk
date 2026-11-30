import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from card_risk.config import UnderwritingConfig
from card_risk.underwriting import (
    UW_NUM_FEATURES,
    build_underwriting_features,
    convert_pd_to_underwriting_score,
    simulate_applicant_population,
)
from card_risk.underwriting.features import UW_MONOTONE_CONSTRAINTS
from card_risk.underwriting.model import LogisticRegressionModel, RandomForestModel, UnderwritingModel
from card_risk.underwriting.simulate import GROUND_TRUTH_COLUMNS, compute_observable_default_log_odds

SMALL = UnderwritingConfig(n_applicants=5000, n_vintages=6, seed=3)


def test_simulation_is_reproducible():
    pd.testing.assert_frame_equal(simulate_applicant_population(SMALL), simulate_applicant_population(SMALL))


def test_outcomes_observed_only_for_booked_applicants():
    df = simulate_applicant_population(SMALL)
    assert df.loc[df["is_booked"] == 0, "defaulted_12m"].isna().all()
    assert df.loc[df["is_booked"] == 1, "defaulted_12m"].notna().all()
    assert 0 < df["true_pd_12m"].min() and df["true_pd_12m"].max() < 1


def test_risk_rises_as_fico_falls():
    df = simulate_applicant_population(SMALL)
    by_fico = df.groupby(pd.qcut(df["fico_score"], 5), observed=True)["true_pd_12m"].mean()
    assert by_fico.is_monotonic_decreasing


def test_model_features_exclude_ground_truth():
    features = build_underwriting_features(simulate_applicant_population(SMALL))
    assert not set(GROUND_TRUTH_COLUMNS) & set(features.columns)
    assert set(UW_NUM_FEATURES) <= set(features.columns)
    assert {"housing_status_RENT", "application_channel_DIGITAL"} <= set(features.columns)


def test_underwriting_score_is_probability_of_no_default():
    pd_12m = np.array([0.01, 0.10, 0.50])
    assert np.allclose(convert_pd_to_underwriting_score(pd_12m), [0.99, 0.90, 0.50])


##### Data-Generating Process #####


def test_linear_dgp_reproduces_the_original_process():
    # Reference numbers from the original simulate.py (commit 3fa1e05), same seeds.
    small = simulate_applicant_population(dataclasses.replace(SMALL, dgp="linear"))
    assert small["true_pd_12m"].sum() == pytest.approx(576.4552979256885, rel=1e-12)
    assert small["defaulted_12m"].sum() == 168
    assert small["is_booked"].sum() == 3464

    full = simulate_applicant_population(UnderwritingConfig(dgp="linear"))
    booked = full["is_booked"] == 1
    assert booked.mean() == 0.691145
    assert full.loc[booked, "defaulted_12m"].mean() == pytest.approx(0.055986804505566846, rel=1e-12)
    assert full["true_pd_12m"].mean() == pytest.approx(0.11568133948064976, rel=1e-12)


# Range of each monotone-constrained input to sweep in the property test.
CONSTRAINED_FEATURE_RANGES = {
    "fico_score": (300, 850),
    "debt_to_income": (0.0, 0.9),
    "revolving_utilization": (0.0, 1.2),
    "num_credit_inquiries_6m": (0, 15),
    "num_delinquencies_24m": (0, 10),
    "months_since_oldest_tradeline": (0, 600),
    "annual_income": (12_000, 750_000),
}


def test_property_test_covers_every_monotone_constraint():
    assert set(CONSTRAINED_FEATURE_RANGES) == set(UW_MONOTONE_CONSTRAINTS)


@pytest.mark.parametrize("dgp", ["linear", "nonlinear"])
@pytest.mark.parametrize("feature", list(UW_MONOTONE_CONSTRAINTS))
def test_true_risk_is_monotone_in_the_constrained_direction(dgp, feature):
    # Property: for any applicant, moving one constrained input across its whole range with
    # everything else fixed moves the true log-odds only in the constrained direction.
    population = simulate_applicant_population(dataclasses.replace(SMALL, dgp=dgp))
    applicants = population.sample(400, random_state=1)
    low, high = CONSTRAINED_FEATURE_RANGES[feature]
    grid = np.linspace(low, high, 121)
    if feature.startswith("num_"):
        grid = np.arange(low, high + 1)
    log_odds = np.stack(
        [compute_observable_default_log_odds(applicants.assign(**{feature: v}), dgp).to_numpy() for v in grid]
    )
    steps = UW_MONOTONE_CONSTRAINTS[feature] * np.diff(log_odds, axis=0)
    assert (steps >= -1e-12).all()


def test_nonlinear_dgp_keeps_the_booked_default_rate_and_approval_rate():
    config = UnderwritingConfig(n_applicants=60_000, n_vintages=6, seed=5)
    linear = simulate_applicant_population(dataclasses.replace(config, dgp="linear"))
    nonlinear = simulate_applicant_population(dataclasses.replace(config, dgp="nonlinear"))
    # The historical rule does not look at PD, so the same applicants are booked.
    assert (linear["is_booked"] == nonlinear["is_booked"]).all()
    booked = linear["is_booked"] == 1
    assert nonlinear.loc[booked, "true_pd_12m"].mean() == pytest.approx(
        linear.loc[booked, "true_pd_12m"].mean(), abs=0.002
    )
    assert nonlinear.loc[booked, "defaulted_12m"].mean() == pytest.approx(
        linear.loc[booked, "defaulted_12m"].mean(), abs=0.005
    )
    # ...but the nonlinear process is a different ranking of risk.
    assert not np.allclose(nonlinear["true_pd_12m"], linear["true_pd_12m"], atol=0.01)


def test_unknown_dgp_is_rejected():
    with pytest.raises(ValueError):
        UnderwritingConfig(dgp="quadratic")


##### Logistic Regression and Random Forest #####


@pytest.fixture(scope="module")
def booked_applicants():
    df = simulate_applicant_population(UnderwritingConfig(n_applicants=40_000, n_vintages=6, seed=11))
    booked = df[df["is_booked"] == 1]
    return booked[booked["vintage"] <= 5], booked[booked["vintage"] == 6]


def test_models_rank_risk(booked_applicants):
    train, valid = booked_applicants
    y = train["defaulted_12m"]
    models = [
        LogisticRegressionModel().fit(train, y),
        RandomForestModel(n_estimators=50).fit(train, y),
    ]
    for model in models:
        pd_12m = model.predict_pd(valid)
        assert ((0 <= pd_12m) & (pd_12m <= 1)).all()
        assert roc_auc_score(valid["defaulted_12m"], pd_12m) > 0.7, type(model).__name__


@pytest.fixture(scope="module")
def tree_models(booked_applicants):
    train, valid = booked_applicants
    X_train, X_valid = build_underwriting_features(train), build_underwriting_features(valid)
    classifier = UnderwritingModel.make_classifier({}, 200, 20, list(X_train.columns))
    eval_set = [(X_valid, valid["defaulted_12m"])]
    classifier.fit(X_train, train["defaulted_12m"], eval_set=eval_set, verbose=False)
    return {
        "xgboost": UnderwritingModel(classifier),
        "random_forest": RandomForestModel(n_estimators=50).fit(train, train["defaulted_12m"]),
    }


@pytest.mark.parametrize("model_name", ["xgboost", "random_forest"])
def test_tree_models_are_monotone_in_the_raw_attributes(tree_models, booked_applicants, model_name):
    # Moving one raw attribute (which also moves every input derived from it) must move the
    # predicted PD only in the constrained direction, for every applicant.
    model = tree_models[model_name]
    applicants = booked_applicants[1].head(100)
    for feature, direction in UW_MONOTONE_CONSTRAINTS.items():
        low, high = CONSTRAINED_FEATURE_RANGES[feature]
        grid = np.arange(low, high + 1) if feature.startswith("num_") else np.linspace(low, high, 40)
        pd_12m = np.stack([model.predict_pd(applicants.assign(**{feature: v})) for v in grid])
        assert (direction * np.diff(pd_12m, axis=0) >= -1e-6).all(), feature
