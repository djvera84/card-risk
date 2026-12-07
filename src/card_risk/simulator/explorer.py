'''
Logic and charts behind the credit policy dashboard (app.py).

A user sets a credit policy (credit line and APR for each score decile, plus an approve
threshold) and sees two things:
    1. where the policy lands among random policies in one economic scenario, and
    2. how the policy does across the economic scenarios.
'''

import io
import threading

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.figure import Figure

from card_risk.simulator.cashflows import CardEconomics
from card_risk.simulator.economy import ECONOMIC_SCENARIOS, simulate_macro_path
from card_risk.simulator.monte_carlo import (
    CREDIT_LINE_GRID,
    sample_random_credit_policies,
    simulate_policies_in_fixed_economy,
)
from card_risk.simulator.policy import SCORE, CreditPolicy, CreditPolicySimulator

SCENARIO_ORDER = list(ECONOMIC_SCENARIOS)
SCENARIO_LABELS = {
    "boom": "Boom",
    "benign": "Benign",
    "minor_recession": "Minor recession",
    "recession": "Recession",
}
# Chart style matching danieljvera.com: dark ink on white, thin rules, one muted blue accent.
INK, MUTED, RULE, ACCENT = "#1c2127", "#59626e", "#e2e5e9", "#2b5a87"
SCENARIO_COLORS = {
    "boom": "#4f8a6b",
    "benign": ACCENT,
    "minor_recession": "#c08a3e",
    "recession": "#a8473f",
}
# Typefaces for the charts, in order of preference. The dashboard registers Source Sans 3; the
# last one ships with matplotlib, so it is always there.
CHART_FONTS = ["Source Sans 3", "Helvetica Neue", "Arial", "DejaVu Sans"]
CHART_STYLE = {
    "font.size": 11,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": RULE,
    "axes.labelcolor": MUTED,
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": RULE,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
}


def get_chart_style() -> dict:
    '''
    CHART_STYLE plus the chart typefaces that are installed on this machine.
    Families are named one by one, not as the generic "sans-serif": a generic name is resolved
    when the figure is drawn, after this style has been restored, and would fall back to the
    default font. Naming only installed families also keeps matplotlib from logging a
    "font not found" warning for every piece of text on a server that lacks some of them.
    :return: rcParams dict for plt.rc_context
    '''
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return {**CHART_STYLE, "font.family": [name for name in CHART_FONTS if name in installed]}


# What a user may choose. The random policies are drawn from the same space, so "all
# policies" in the dashboard means all policies the user could have entered.
THRESHOLD_RANGE = (0.70, 0.97)
APR_RANGE = (0.17, 0.32)
CREDIT_LINE_RANGE = (int(CREDIT_LINE_GRID.min()), int(CREDIT_LINE_GRID.max()))


# The columns the dashboard needs: the truth that drives outcomes, each applicant's demand
# for balance and spend, and every model's predicted PD.
DASHBOARD_COLUMNS = [
    "true_pd_12m",
    "revolving_balance_demand",
    "monthly_spend_demand",
    "pd_logistic_regression",
    "pd_random_forest",
    "pd_xgboost",
]


def load_or_build_scored_population(config, bundled_path=None) -> pd.DataFrame:
    '''
    The scored through-the-door population, from the first of these that exists:
        1. the pipeline's own output (after `make underwriting`),
        2. the copy bundled with the dashboard, so a hosted app starts without training,
        3. a fresh run of the underwriting stage (simulate, train, score), which is saved.
    :param config: pipeline Config
    :param bundled_path: optional path to a bundled copy
    :return: scored applicants
    '''
    path = config.paths.scored_applications_parquet
    if path.exists():
        return pd.read_parquet(path)
    if bundled_path is not None and bundled_path.exists():
        return pd.read_parquet(bundled_path)

    from card_risk.underwriting.simulate import simulate_applicant_population
    from card_risk.underwriting.train import train_evaluate_and_score

    applications = simulate_applicant_population(config.underwriting)
    scored = train_evaluate_and_score(applications, config.underwriting)["scored"]
    path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(path, index=False)
    return scored


def save_dashboard_population(config, bundled_path) -> pd.DataFrame:
    '''
    Writes the copy of the scored population that ships with the dashboard (only the
    columns it needs). Run after the underwriting models change: `make dashboard-data`.
    :param config: pipeline Config
    :param bundled_path: where to write it
    :return: the bundled DataFrame
    '''
    bundled = pd.read_parquet(config.paths.scored_applications_parquet).loc[:, DASHBOARD_COLUMNS]
    bundled_path.parent.mkdir(parents=True, exist_ok=True)
    bundled.to_parquet(bundled_path, index=False)
    return bundled


def make_simulator_for_model(
    population: pd.DataFrame, economics: CardEconomics, pd_column: str
) -> CreditPolicySimulator:
    '''
    A simulator whose underwriting score, P(no default in 12 months), comes from one
    model's predicted PD.
    :param population: scored through-the-door population
    :param economics: CardEconomics
    :param pd_column: column holding that model's predicted 12-month PD
    :return: CreditPolicySimulator
    '''
    return CreditPolicySimulator(population.assign(**{SCORE: 1 - population[pd_column]}), economics)


def make_scenario_paths(n_paths_per_scenario: int, n_quarters: int, seed: int) -> dict:
    '''
    A fixed set of noisy macro paths for every scenario. Reusing the same paths for every
    policy means a change in the results comes from the policy, not from the draw.
    :param n_paths_per_scenario: paths per scenario
    :param n_quarters: projection quarters
    :param seed: random seed
    :return: dict of scenario name to list of macro path DataFrames
    '''
    rng = np.random.default_rng(seed)
    return {
        scenario: [simulate_macro_path(scenario, n_quarters, rng) for _ in range(n_paths_per_scenario)]
        for scenario in SCENARIO_ORDER
    }


def evaluate_policy_across_scenarios(
    simulator: CreditPolicySimulator, policy: CreditPolicy, scenario_paths: dict
) -> pd.DataFrame:
    '''
    The policy's metrics on every path of every scenario.
    :param simulator: CreditPolicySimulator
    :param policy: CreditPolicy
    :param scenario_paths: output of make_scenario_paths
    :return: one row per (scenario, path) with the policy metrics and the path's weight,
             scenario probability / paths in the scenario, so weights sum to 1
    '''
    rows = []
    for scenario, paths in scenario_paths.items():
        weight = ECONOMIC_SCENARIOS[scenario].probability / len(paths)
        for path_id, macro_path in enumerate(paths):
            metrics = simulator.evaluate(policy, macro_path)
            rows.append({"scenario": scenario, "path_id": path_id, "weight": weight, **metrics})
    return pd.DataFrame(rows)


def compute_weighted_quantile(values, weights, quantile: float) -> float:
    '''
    :param values: array of values
    :param weights: non-negative weight per value
    :param quantile: in [0, 1]
    :return: the smallest value whose cumulative weight share reaches the quantile
    '''
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    cumulative = np.cumsum(weights) / weights.sum()
    return float(values[np.searchsorted(cumulative, quantile)])


def summarize_policy(df_paths: pd.DataFrame) -> dict:
    '''
    Headline numbers for a policy, weighting each scenario by its probability.
    :param df_paths: output of evaluate_policy_across_scenarios
    :return: dict of headline metrics
    '''
    weights = df_paths["weight"]
    by_scenario = df_paths.groupby("scenario")["net_charge_off_rate"].mean()
    return {
        "expected_npv": float(np.average(df_paths["npv"], weights=weights)),
        "npv_p5": compute_weighted_quantile(df_paths["npv"], weights, 0.05),
        "prob_npv_negative": float(weights[df_paths["npv"] < 0].sum() / weights.sum()),
        "approval_rate": float(df_paths["approval_rate"].iloc[0]),
        "accounts_booked": int(df_paths["accounts_booked"].iloc[0]),
        "net_charge_off_rate_benign": float(by_scenario["benign"]),
        "net_charge_off_rate_recession": float(by_scenario["recession"]),
    }


def summarize_policy_by_scenario(df_paths: pd.DataFrame) -> pd.DataFrame:
    '''
    :param df_paths: output of evaluate_policy_across_scenarios
    :return: one row per scenario: NPV mean and range, charge-off rate, breakeven quarter
    '''
    table = df_paths.groupby("scenario").agg(
        npv_mean=("npv", "mean"),
        npv_worst=("npv", "min"),
        npv_best=("npv", "max"),
        net_charge_off_rate=("net_charge_off_rate", "mean"),
        return_on_assets=("return_on_assets", "mean"),
        breakeven_quarter=("breakeven_quarter", "median"),
    )
    table.insert(0, "probability", [ECONOMIC_SCENARIOS[s].probability for s in table.index])
    return table.reindex(SCENARIO_ORDER)


def simulate_random_policies(
    simulator: CreditPolicySimulator, scenario: str, n_policies: int, n_bands: int, n_quarters: int, seed: int
) -> pd.DataFrame:
    '''
    Random policies from the space a user can choose from, evaluated on the scenario's
    expected path.
    :param simulator: CreditPolicySimulator
    :param scenario: key of ECONOMIC_SCENARIOS
    :param n_policies: number of random policies
    :param n_bands: score bands per policy
    :param n_quarters: projection quarters
    :param seed: random seed for the policies
    :return: one row per policy with its parameters and metrics
    '''
    policies = sample_random_credit_policies(
        n_policies, n_bands, np.random.default_rng(seed), THRESHOLD_RANGE, APR_RANGE
    )
    return simulate_policies_in_fixed_economy(simulator, policies, scenario, n_quarters)


def evaluate_policy_on_expected_path(
    simulator: CreditPolicySimulator, policy: CreditPolicy, scenario: str, n_quarters: int
) -> dict:
    '''
    :return: the policy's metrics on the scenario's expected path (the path the random
             policies are evaluated on)
    '''
    return simulator.evaluate(policy, simulate_macro_path(scenario, n_quarters, with_noise=False))


# matplotlib's style settings are shared by the whole process, while a dashboard server draws
# for several visitors at once in different threads. One lock around drawing and rendering
# keeps one visitor's chart from being drawn with another's half-applied style. The charts
# are plain Figure objects, not pyplot figures, so nothing is left open on a long-running server.
CHART_LOCK = threading.RLock()


def render_chart_png(plot_function, *args, dpi: int = 200) -> bytes:
    '''
    Draws a chart and returns it as a PNG image, safely when several threads draw at once.
    :param plot_function: one of the plot_* functions in this module
    :param args: its arguments
    :param dpi: image resolution
    :return: PNG bytes
    '''
    buffer = io.BytesIO()
    with CHART_LOCK:
        fig = plot_function(*args)
        with plt.rc_context(get_chart_style()):
            fig.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


def plot_policy_among_random_policies(df_policies: pd.DataFrame, policy_npv: float, scenario: str):
    '''
    Density of NPV across random policies in one scenario, with the user's policy marked.
    :param df_policies: output of simulate_random_policies
    :param policy_npv: the user's policy NPV on the same path
    :param scenario: key of ECONOMIC_SCENARIOS
    :return: matplotlib Figure
    '''
    percentile = 100 * (df_policies["npv"] < policy_npv).mean()
    color = SCENARIO_COLORS[scenario]
    with plt.rc_context(get_chart_style()):
        fig = Figure(figsize=(7, 4.5))
        ax = fig.subplots()
        sns.kdeplot(df_policies["npv"] / 1e6, fill=True, color=color, alpha=0.22, linewidth=1.6, ax=ax)
        ax.axvline(policy_npv / 1e6, color=INK, linewidth=2)
        ax.axvline(0, color=MUTED, linestyle=":", linewidth=1)
        # Leave headroom above the curve for the label, on whichever side of the line has room.
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        on_right = percentile < 75
        ax.annotate(
            f"Your policy: ${policy_npv / 1e6:,.1f}M",
            xy=(policy_npv / 1e6, 0.96),
            xycoords=("data", "axes fraction"),
            xytext=(8 if on_right else -8, 0),
            textcoords="offset points",
            ha="left" if on_right else "right",
            va="top",
            fontweight="semibold",
        )
        ax.set_xlabel("Portfolio NPV ($M)")
        ax.set_ylabel(f"Density of {len(df_policies):,} random policies")
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{SCENARIO_LABELS[scenario]}: your policy beats {percentile:.0f}% of policies")
        fig.tight_layout()
    return fig


def plot_policy_across_scenarios(df_paths: pd.DataFrame):
    '''
    One box per economic scenario: the spread of the policy's NPV across that scenario's
    macro paths, with every path shown as a dot.
    :param df_paths: output of evaluate_policy_across_scenarios
    :return: matplotlib Figure
    '''
    data = df_paths.assign(npv_millions=df_paths["npv"] / 1e6)
    with plt.rc_context(get_chart_style()):
        fig = Figure(figsize=(7, 4.5))
        ax = fig.subplots()
        sns.boxplot(
            data=data,
            x="scenario",
            y="npv_millions",
            hue="scenario",
            order=SCENARIO_ORDER,
            palette=SCENARIO_COLORS,
            legend=False,
            showfliers=False,
            width=0.55,
            linewidth=1.1,
            boxprops={"alpha": 0.3},
            ax=ax,
        )
        # One dot per macro path, spread sideways by a fixed amount so the same policy always
        # draws the same picture (seaborn's stripplot would use the global random state).
        jitter = np.random.default_rng(0)
        for position, scenario in enumerate(SCENARIO_ORDER):
            npv = data.loc[data["scenario"] == scenario, "npv_millions"]
            ax.scatter(
                position + jitter.uniform(-0.12, 0.12, len(npv)),
                npv,
                s=14,
                color=SCENARIO_COLORS[scenario],
                alpha=0.75,
                linewidths=0,
                zorder=3,
            )
        ax.axhline(0, color=MUTED, linestyle=":", linewidth=1)
        labels = [
            f"{SCENARIO_LABELS[s]}\n{ECONOMIC_SCENARIOS[s].probability:.0%} likely" for s in SCENARIO_ORDER
        ]
        ax.set_xticks(range(len(SCENARIO_ORDER)), labels)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("")
        ax.set_ylabel("Portfolio NPV ($M)")
        ax.set_title("Your policy across economic scenarios")
        fig.tight_layout()
    return fig
