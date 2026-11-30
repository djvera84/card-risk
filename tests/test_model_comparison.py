import numpy as np
import pandas as pd
import pytest

from card_risk.simulator import CardEconomics, CreditPolicy
from card_risk.simulator.model_comparison import (
    convert_pd_to_rank_score,
    simulate_models_on_common_economies,
    summarize_across_portfolios,
    summarize_by_portfolio,
    summarize_by_scenario,
)

POLICY = CreditPolicy(0.0, [500, 1000, 2000, 4000, 8000], [0.29, 0.27, 0.25, 0.23, 0.20])
METRICS = ["roc_auc", "gini", "ks", "brier", "calibration_error_by_decile"]


@pytest.fixture
def population(rng):
    n = 2000
    true_pd = np.clip(rng.beta(1.2, 12, n), 0.002, 0.9)
    return pd.DataFrame(
        {
            "true_pd_12m": true_pd,
            "pd_good": np.clip(true_pd * rng.lognormal(0, 0.2, n), 0.001, 0.99),
            "pd_noisy": np.clip(true_pd * rng.lognormal(0, 1.0, n), 0.001, 0.99),
            "revolving_balance_demand": rng.lognormal(np.log(3000), 0.6, n),
            "monthly_spend_demand": rng.lognormal(np.log(500), 0.5, n),
        }
    )


def run(population, pd_columns, seed=5, n_paths=12):
    return simulate_models_on_common_economies(
        population, pd_columns, CardEconomics(), POLICY, 0.6, n_paths, 12, seed
    )


def test_same_model_same_seed_same_npv(population):
    df = run(population, {"a": "pd_good", "b": "pd_good", "noisy": "pd_noisy"})
    npv = df.pivot(index="path_id", columns="model", values="npv")
    # Two copies of one model face the same economies, so their NPV is identical on every path.
    assert (npv["a"] == npv["b"]).all()
    # Rerunning with the same seed reproduces every number.
    pd.testing.assert_frame_equal(df, run(population, {"a": "pd_good", "b": "pd_good", "noisy": "pd_noisy"}))


def test_models_share_each_path_and_match_approval_rates(population):
    df = run(population, {"good": "pd_good", "noisy": "pd_noisy", "true_pd": "true_pd_12m"})
    assert (df.groupby("path_id")["scenario"].nunique() == 1).all()
    assert df["approval_rate"].nunique() == 1
    assert df["approval_rate"].iloc[0] == pytest.approx(0.6, abs=1e-3)
    # A different seed draws different economies.
    other_seed = run(population, {"good": "pd_good"}, seed=6)
    assert not other_seed["npv"].equals(run(population, {"good": "pd_good"})["npv"])


def test_rank_score_approves_the_same_count_despite_ties():
    pd_12m = np.array([0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.05, 0.3, 0.3, 0.01])
    score = convert_pd_to_rank_score(pd_12m)
    assert (score >= 1 - 0.6).sum() == 6
    # A strictly safer applicant always gets a higher score.
    safer = pd_12m[:, None] < pd_12m[None, :]
    assert (score[:, None] > score[None, :])[safer].all()


def test_summaries_across_portfolios(population):
    models = {"reference": "pd_noisy", "better": "pd_good", "true_pd": "true_pd_12m"}
    paths, metrics = [], []
    for portfolio in [1, 2, 3]:
        df = run(population, models, seed=portfolio, n_paths=20)
        df.insert(0, "portfolio", portfolio)
        df.insert(0, "dgp", "nonlinear")
        paths.append(df)
        keys = {"dgp": "nonlinear", "portfolio": portfolio}
        metrics += [keys | {"model": m} | dict.fromkeys(METRICS, 0.5) for m in models]
    df_paths = pd.concat(paths, ignore_index=True)

    by_portfolio = summarize_by_portfolio(pd.DataFrame(metrics), df_paths, "reference")
    assert len(by_portfolio) == 9
    # The reference is compared with itself, and a better ranking earns more on the same economies.
    assert (by_portfolio.xs("reference", level="model")["npv_vs_reference"] == 0).all()
    assert (by_portfolio.xs("true_pd", level="model")["npv_vs_reference"] > 0).all()

    summary = summarize_across_portfolios(by_portfolio)
    row = summary.loc[("nonlinear", "true_pd")]
    assert row["portfolios"] == 3 and row["portfolios_won"] == 3
    assert row["npv_vs_reference_min"] <= row["npv_vs_reference_mean"] <= row["npv_vs_reference_max"]
    assert summary.loc[("nonlinear", "reference"), "portfolios_won"] == 0

    by_scenario = summarize_by_scenario(df_paths, "reference")
    assert set(by_scenario.columns) <= {"boom", "benign", "minor_recession", "recession"}
    assert (by_scenario.loc[("nonlinear", "reference")].dropna() == 0).all()
