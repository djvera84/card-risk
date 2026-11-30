import numpy as np
import pandas as pd
import pytest

from card_risk.simulator import ECONOMIC_SCENARIOS, CardEconomics, CreditPolicy, CreditPolicySimulator
from card_risk.simulator.explorer import (
    APR_RANGE,
    THRESHOLD_RANGE,
    compute_weighted_quantile,
    evaluate_policy_across_scenarios,
    evaluate_policy_on_expected_path,
    make_scenario_paths,
    plot_policy_across_scenarios,
    plot_policy_among_random_policies,
    simulate_random_policies,
    summarize_policy,
    summarize_policy_by_scenario,
)

N_QUARTERS = 12
POLICY = CreditPolicy(0.9, [500, 1000, 2000, 4000, 8000], [0.29, 0.27, 0.25, 0.23, 0.20])


@pytest.fixture
def simulator(rng):
    n = 3000
    true_pd = np.clip(rng.beta(1.2, 12, n), 0.002, 0.9)
    population = pd.DataFrame(
        {
            "true_pd_12m": true_pd,
            "underwriting_score": 1 - np.clip(true_pd * rng.lognormal(0, 0.3, n), 0.001, 0.99),
            "revolving_balance_demand": rng.lognormal(np.log(3000), 0.6, n),
            "monthly_spend_demand": rng.lognormal(np.log(500), 0.5, n),
        }
    )
    return CreditPolicySimulator(population, CardEconomics())


@pytest.fixture
def df_paths(simulator):
    return evaluate_policy_across_scenarios(simulator, POLICY, make_scenario_paths(6, N_QUARTERS, seed=3))


def test_scenario_paths_are_fixed_by_the_seed():
    first, again = make_scenario_paths(3, N_QUARTERS, seed=3), make_scenario_paths(3, N_QUARTERS, seed=3)
    assert list(first) == list(ECONOMIC_SCENARIOS)
    for scenario in first:
        assert len(first[scenario]) == 3
        pd.testing.assert_frame_equal(first[scenario][0], again[scenario][0])


def test_policy_is_evaluated_on_every_path_with_probability_weights(df_paths):
    assert len(df_paths) == 6 * len(ECONOMIC_SCENARIOS)
    assert df_paths["weight"].sum() == pytest.approx(1.0)
    by_scenario = summarize_policy_by_scenario(df_paths)
    assert list(by_scenario.index) == list(ECONOMIC_SCENARIOS)
    assert by_scenario.loc["recession", "npv_mean"] < by_scenario.loc["benign", "npv_mean"]
    assert (by_scenario["npv_worst"] <= by_scenario["npv_best"]).all()


def test_summary_weights_scenarios_by_probability(df_paths):
    summary = summarize_policy(df_paths)
    scenario_means = df_paths.groupby("scenario")["npv"].mean()
    expected = sum(ECONOMIC_SCENARIOS[s].probability * scenario_means[s] for s in ECONOMIC_SCENARIOS)
    assert summary["expected_npv"] == pytest.approx(expected)
    assert summary["npv_p5"] <= summary["expected_npv"]
    assert 0 <= summary["prob_npv_negative"] <= 1
    assert summary["net_charge_off_rate_recession"] > summary["net_charge_off_rate_benign"]


def test_weighted_quantile():
    values, weights = np.array([10.0, 20.0, 30.0, 40.0]), np.array([0.7, 0.1, 0.1, 0.1])
    assert compute_weighted_quantile(values, weights, 0.5) == 10.0
    assert compute_weighted_quantile(values, weights, 0.75) == 20.0
    # Equal weights give the ordinary quantile; the order of the inputs does not matter.
    assert compute_weighted_quantile(values[::-1], np.ones(4), 0.5) == 20.0


def test_random_policies_come_from_the_ranges_a_user_can_choose(simulator):
    df_policies = simulate_random_policies(simulator, "benign", 20, POLICY.n_bands, N_QUARTERS, seed=1)
    assert len(df_policies) == 20
    assert df_policies["approve_threshold"].between(*THRESHOLD_RANGE).all()
    assert all(APR_RANGE[0] <= apr <= APR_RANGE[1] for aprs in df_policies["apr_by_band"] for apr in aprs)
    # Same seed, same policies.
    again = simulate_random_policies(simulator, "benign", 20, POLICY.n_bands, N_QUARTERS, seed=1)
    assert df_policies["npv"].equals(again["npv"])


def test_charts_render(simulator, df_paths):
    df_policies = simulate_random_policies(simulator, "recession", 20, POLICY.n_bands, N_QUARTERS, seed=1)
    policy_npv = evaluate_policy_on_expected_path(simulator, POLICY, "recession", N_QUARTERS)["npv"]
    density = plot_policy_among_random_policies(df_policies, policy_npv, "recession")
    assert "your policy beats" in density.axes[0].get_title(loc="left")
    boxes = plot_policy_across_scenarios(df_paths)
    assert len(boxes.axes[0].get_xticklabels()) == len(ECONOMIC_SCENARIOS)


def test_bundled_dashboard_population_has_what_the_dashboard_needs():
    from pathlib import Path

    from card_risk.simulator.explorer import DASHBOARD_COLUMNS

    bundled = pd.read_parquet(Path(__file__).parent.parent / "app_assets" / "scored_applications.parquet")
    assert list(bundled.columns) == DASHBOARD_COLUMNS
    assert len(bundled) > 10_000 and not bundled.isna().any().any()
    assert bundled[[c for c in DASHBOARD_COLUMNS if c.startswith("pd_")]].stack().between(0, 1).all()


def test_charts_render_the_same_when_many_threads_draw_at_once(simulator, df_paths):
    # A dashboard server draws for several visitors in different threads. Every render of the
    # same chart must come out identical, whatever else is being drawn at the same moment.
    from concurrent.futures import ThreadPoolExecutor

    import matplotlib.pyplot as plt

    from card_risk.simulator.explorer import render_chart_png

    df_policies = simulate_random_policies(simulator, "benign", 20, POLICY.n_bands, N_QUARTERS, seed=1)
    jobs = [
        (plot_policy_among_random_policies, df_policies, 1e6, "benign"),
        (plot_policy_across_scenarios, df_paths),
    ]
    expected = [render_chart_png(*job, dpi=60) for job in jobs]

    with ThreadPoolExecutor(max_workers=8) as pool:
        rendered = list(pool.map(lambda i: render_chart_png(*jobs[i % 2], dpi=60), range(24)))
    assert all(png == expected[i % 2] for i, png in enumerate(rendered))
    assert expected[0][:8] == b"\x89PNG\r\n\x1a\n"
    assert not plt.get_fignums()  # nothing is left open in pyplot
