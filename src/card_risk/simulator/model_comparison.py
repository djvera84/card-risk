'''
What is a better underwriting model worth in NPV?

Each underwriting model's score drives the same credit policy (lines and APRs by score
decile) at the same approval rate, on the same economic paths (common random numbers), so
NPV differences come from the models. The whole experiment is repeated on several
independent simulated portfolios (new applicants, retrained models), with linear and with
nonlinear true risk, so the result does not rest on one lucky draw.

    underwriting-model-comparison [--config configs/default.yaml] [--n-portfolios 5]
                                  [--n-paths 200]

Writes artifacts/reports/model_comparison/.
'''

import argparse
import dataclasses
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from card_risk.config import load_config
from card_risk.evaluation.plots import save_fig
from card_risk.logging_utils import get_logger
from card_risk.simulator.cashflows import CardEconomics
from card_risk.simulator.economy import ECONOMIC_SCENARIOS, draw_economic_scenario, simulate_macro_path
from card_risk.simulator.policy import SCORE, CreditPolicy, CreditPolicySimulator
from card_risk.underwriting.simulate import simulate_applicant_population
from card_risk.underwriting.train import (
    MODEL_LABELS,
    MODEL_NAMES,
    PD_COLUMNS,
    TRUE_PD,
    train_evaluate_and_score,
)

logger = get_logger(__name__)

COMPARED_MODELS = [*MODEL_NAMES, TRUE_PD]
RISK_VERSIONS = ["linear", "nonlinear"]
SCENARIO_ORDER = list(ECONOMIC_SCENARIOS)
DISCRIMINATION_METRICS = ["roc_auc", "gini", "ks", "brier", "calibration_error_by_decile"]


def convert_pd_to_rank_score(pd_12m: np.ndarray) -> np.ndarray:
    '''
    Mid-point percentile rank of P(no default), ties broken by position, so every model's
    score is uniform on (0, 1) and a threshold of 1 - a approves the same number of
    applicants (a share a, to within one) for every model.
    :param pd_12m: predicted 12-month PD
    :return: rank score in (0, 1), higher is safer
    '''
    ranks = pd.Series(-np.asarray(pd_12m, dtype=float)).rank(method="first").to_numpy()
    return (ranks - 0.5) / len(ranks)


def make_matched_approval_policy(policy: CreditPolicy, approval_rate: float) -> CreditPolicy:
    '''
    The same lines and APRs by band, with the threshold that approves approval_rate of
    applicants on a rank score.
    :param policy: CreditPolicy (its threshold is replaced)
    :param approval_rate: share of applicants to approve
    :return: CreditPolicy on the rank score
    '''
    return CreditPolicy(1 - approval_rate, list(policy.credit_lines_by_band), list(policy.apr_by_band))


def simulate_models_on_common_economies(
    population: pd.DataFrame,
    pd_columns: dict,
    economics: CardEconomics,
    policy: CreditPolicy,
    approval_rate: float,
    n_paths: int,
    n_quarters: int,
    seed: int,
) -> pd.DataFrame:
    '''
    Evaluates the policy driven by each model's score on the same economic paths: on each
    path one scenario and one macro path are drawn, and every model faces exactly that
    economy (common random numbers).
    :param population: scored through-the-door population (true_pd_12m, demands, PD columns)
    :param pd_columns: dict of model name to the column holding its predicted PD
    :param economics: CardEconomics
    :param policy: lines and APRs by band (threshold ignored)
    :param approval_rate: approval rate imposed on every model
    :param n_paths: number of economic paths
    :param n_quarters: projection quarters
    :param seed: random seed for the economies
    :return: one row per (path, model) with scenario and the policy metrics
    '''
    rng = np.random.default_rng(seed)
    population = population.reset_index(drop=True)
    matched_policy = make_matched_approval_policy(policy, approval_rate)
    simulators = {
        model: CreditPolicySimulator(
            population.assign(**{SCORE: convert_pd_to_rank_score(population[column])}), economics
        )
        for model, column in pd_columns.items()
    }
    rows = []
    for path_id in range(n_paths):
        scenario = draw_economic_scenario(rng)
        macro_path = simulate_macro_path(scenario, n_quarters, rng)
        for model, simulator in simulators.items():
            metrics = simulator.evaluate(matched_policy, macro_path)
            rows.append({"path_id": path_id, "scenario": scenario, "model": model, **metrics})
    return pd.DataFrame(rows)


def compute_npv_difference(df_paths: pd.DataFrame, reference: str) -> pd.DataFrame:
    '''
    NPV of each model minus the reference model's NPV on the same economic path.
    :param df_paths: rows per (dgp, portfolio, path_id, model) with scenario and npv
    :param reference: model to compare against
    :return: df_paths plus npv_vs_reference
    '''
    keys = ["dgp", "portfolio", "path_id"]
    reference_npv = df_paths.loc[df_paths["model"] == reference].set_index(keys)["npv"]
    df = df_paths.join(reference_npv.rename("reference_npv"), on=keys)
    df["npv_vs_reference"] = df["npv"] - df["reference_npv"]
    return df.drop(columns="reference_npv")


def summarize_by_portfolio(df_metrics: pd.DataFrame, df_paths: pd.DataFrame, reference: str) -> pd.DataFrame:
    '''
    One row per (dgp, portfolio, model): out-of-time discrimination, mean NPV and mean NPV
    difference vs the reference model across that portfolio's economic paths.
    :param df_metrics: rows per (dgp, portfolio, model) with DISCRIMINATION_METRICS
    :param df_paths: rows per (dgp, portfolio, path_id, model) with npv
    :param reference: model to compare against
    :return: DataFrame indexed by dgp, portfolio, model
    '''
    keys = ["dgp", "portfolio", "model"]
    df = compute_npv_difference(df_paths, reference)
    npv = df.groupby(keys, sort=False)[["npv", "npv_vs_reference"]].mean()
    return df_metrics.set_index(keys).join(npv.rename(columns={"npv": "npv_mean"}))


def summarize_across_portfolios(by_portfolio: pd.DataFrame) -> pd.DataFrame:
    '''
    One row per (dgp, model): averages across portfolios, plus the range of the NPV
    difference vs the reference and in how many portfolios the model beat it.
    :param by_portfolio: output of summarize_by_portfolio
    :return: DataFrame indexed by dgp, model
    '''
    grouped = by_portfolio.groupby(["dgp", "model"], sort=False)
    summary = grouped[[*DISCRIMINATION_METRICS, "npv_mean"]].mean()
    gain = grouped["npv_vs_reference"]
    summary["npv_vs_reference_mean"] = gain.mean()
    summary["npv_vs_reference_min"] = gain.min()
    summary["npv_vs_reference_max"] = gain.max()
    summary["portfolios_won"] = gain.apply(lambda g: int((g > 0).sum()))
    summary["portfolios"] = gain.size()
    return summary


def summarize_by_scenario(df_paths: pd.DataFrame, reference: str) -> pd.DataFrame:
    '''
    Mean NPV difference vs the reference by economic scenario, over all portfolios' paths.
    :param df_paths: rows per (dgp, portfolio, path_id, model) with scenario and npv
    :param reference: model to compare against
    :return: DataFrame indexed by dgp, model with one column per scenario
    '''
    df = compute_npv_difference(df_paths, reference)
    by_scenario = df.groupby(["dgp", "model", "scenario"], sort=False)["npv_vs_reference"].mean()
    table = by_scenario.unstack("scenario")
    return table.loc[:, [s for s in SCENARIO_ORDER if s in table.columns]]


def load_card_economics(config) -> CardEconomics:
    '''
    Card economics from the config, with fraud losses net of the fraud model when its
    metrics are available (as in the credit simulator).
    '''
    fraud_metrics_path = config.paths.reports_dir / "fraud" / "metrics.json"
    fraud_metrics = json.loads(fraud_metrics_path.read_text()) if fraud_metrics_path.exists() else None
    return CardEconomics.from_config(config.simulator, fraud_metrics)


def run_one_portfolio(config, dgp: str, portfolio: int, n_paths: int) -> tuple[list, pd.DataFrame]:
    '''
    One independent replication: simulate a new applicant population, train and evaluate
    the models on it, and run each model's score through the same economic paths.
    :param config: pipeline Config
    :param dgp: "linear" or "nonlinear"
    :param portfolio: replication number, 1-indexed (portfolio 1 uses the config's own seed)
    :param n_paths: economic paths
    :return: (metric rows per model, paths DataFrame)
    '''
    comparison = config.model_comparison
    uw = dataclasses.replace(config.underwriting, dgp=dgp, seed=config.underwriting.seed + portfolio - 1)

    ##### Underwriting Models #####
    result = train_evaluate_and_score(simulate_applicant_population(uw), uw)
    metric_rows = [
        {"dgp": dgp, "portfolio": portfolio, "model": model}
        | {name: result["metrics"][model][name] for name in DISCRIMINATION_METRICS}
        for model in COMPARED_MODELS
    ]

    ##### Credit Policy NPV on Common Economies #####
    df_paths = simulate_models_on_common_economies(
        result["scored"],
        {model: PD_COLUMNS[model] for model in COMPARED_MODELS},
        load_card_economics(config),
        CreditPolicy.from_config(config.simulator),
        comparison.approval_rate,
        n_paths,
        config.simulator.n_quarters,
        comparison.seed + portfolio - 1,
    )
    df_paths.insert(0, "portfolio", portfolio)
    df_paths.insert(0, "dgp", dgp)
    return metric_rows, df_paths


def plot_npv_gain_by_portfolio(by_portfolio: pd.DataFrame, reference: str):
    '''
    One dot per independent portfolio: mean NPV of each model minus the reference model's,
    with linear and with nonlinear risk. The bar is the average across portfolios.
    :param by_portfolio: output of summarize_by_portfolio
    :param reference: reference model name
    '''
    models = [m for m in MODEL_NAMES if m != reference]
    versions = [v for v in RISK_VERSIONS if v in by_portfolio.index.get_level_values("dgp")]
    fig, axes = plt.subplots(1, len(versions), figsize=(6 * len(versions), 5), sharey=True, squeeze=False)
    for ax, dgp in zip(axes[0], versions, strict=True):
        for x, model in enumerate(models):
            gain = by_portfolio.xs((dgp, model), level=("dgp", "model"))["npv_vs_reference"] / 1e3
            ax.scatter(np.full(len(gain), x), gain, s=70, alpha=0.7, zorder=3)
            ax.hlines(gain.mean(), x - 0.25, x + 0.25, color="k", linewidth=2, zorder=4)
        ax.axhline(0, color="k", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models])
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_title(f"{dgp.capitalize()} risk")
    axes[0][0].set_ylabel(f"NPV vs {MODEL_LABELS[reference].lower()} ($k)")
    fig.suptitle("One dot per simulated portfolio; bar = average")


def run_model_comparison(config, n_portfolios: int, n_paths: int) -> dict:
    '''
    Runs every portfolio with linear and with nonlinear risk and writes the reports.
    :param config: pipeline Config
    :param n_portfolios: independent replications per risk version
    :param n_paths: economic paths per portfolio
    :return: dict of DataFrames: "summary", "by_portfolio", "by_scenario"
    '''
    reference = config.model_comparison.reference_model
    metric_rows, paths = [], []
    for dgp in RISK_VERSIONS:
        for portfolio in range(1, n_portfolios + 1):
            logger.info("%s risk, portfolio %d of %d", dgp, portfolio, n_portfolios)
            rows, df_paths = run_one_portfolio(config, dgp, portfolio, n_paths)
            metric_rows += rows
            paths.append(df_paths)
    df_paths = pd.concat(paths, ignore_index=True)

    by_portfolio = summarize_by_portfolio(pd.DataFrame(metric_rows), df_paths, reference)
    tables = {
        "summary": summarize_across_portfolios(by_portfolio),
        "by_portfolio": by_portfolio,
        "by_scenario": summarize_by_scenario(df_paths, reference),
    }
    out_dir = config.paths.reports_dir / "model_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv")
        logger.info("%s:\n%s", name, table.round(4).to_string())
    plot_npv_gain_by_portfolio(by_portfolio, reference)
    save_fig(out_dir / "npv_gain_by_portfolio.png")
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-portfolios", type=int, default=None)
    parser.add_argument("--n-paths", type=int, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    run_model_comparison(
        config,
        args.n_portfolios or config.model_comparison.n_portfolios,
        args.n_paths or config.model_comparison.n_economic_paths,
    )


if __name__ == "__main__":
    main()
