'''
Credit policy dashboard.

    make dashboard        (or: streamlit run app.py)

Set a credit line and APR for each score decile and an approve threshold, then see where
the policy lands among random policies in one economic scenario and how it does across
all of them. The logic and charts live in card_risk.simulator.explorer.
'''

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import font_manager

# Always run the card_risk package from this checkout. A hosted server installs the package once,
# keeps its process alive across redeploys, and only reinstalls when requirements.txt changes.
# Without this a new app.py could be paired with an old copy of the package: put src/ first on
# the path, and forget any copy of the package already loaded from somewhere else.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
loaded = sys.modules.get("card_risk")
if loaded is not None and SRC_DIR not in Path(loaded.__file__).resolve().parents:
    for name in [name for name in sys.modules if name == "card_risk" or name.startswith("card_risk.")]:
        del sys.modules[name]

from card_risk.config import load_config
from card_risk.simulator.explorer import (
    APR_RANGE,
    CREDIT_LINE_RANGE,
    SCENARIO_LABELS,
    SCENARIO_ORDER,
    THRESHOLD_RANGE,
    evaluate_policy_across_scenarios,
    evaluate_policy_on_expected_path,
    load_or_build_scored_population,
    make_scenario_paths,
    make_simulator_for_model,
    plot_policy_across_scenarios,
    plot_policy_among_random_policies,
    render_chart_png,
    simulate_random_policies,
    summarize_policy,
    summarize_policy_by_scenario,
)
from card_risk.simulator.model_comparison import load_card_economics
from card_risk.simulator.policy import CreditPolicy
from card_risk.underwriting.train import MODEL_LABELS, MODEL_NAMES, PD_COLUMNS

BUILD_MESSAGE = "Loading the simulated applicants..."
PATHS_PER_SCENARIO = 25
RANDOM_POLICIES = 300
SEED = 11

SITE_URL = "https://danieljvera.com"
ASSETS_DIR = Path(__file__).parent / "app_assets"

# Page chrome in the style of danieljvera.com (colours and fonts are set in .streamlit/config.toml):
# a slim header with the site name, a readable page width, serif numbers, thin rules, and a
# sidebar wide enough to show all three columns of the policy table. The wider sidebar only applies
# when it is open on a wide screen, so that it still slides fully out of view on a phone.
PAGE_STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600&display=swap');
.block-container {max-width: 78rem; padding-top: 2.25rem;}
section[data-testid='stSidebar'] {border-right: 1px solid #e2e5e9;}
@media (min-width: 768px) {
    section[data-testid='stSidebar'][data-collapsed='false'] {width: 400px !important;
        min-width: 400px !important;}
}
.site-header {display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 1px solid #e2e5e9; padding-bottom: 0.9rem; margin-bottom: 2.25rem;}
.site-header a {text-decoration: none;}
.site-header .name {font-family: "Source Serif 4", Georgia, "Times New Roman", serif;
    font-weight: 600; font-size: 1.2rem; color: #1c2127;}
.site-header .back {color: #59626e; font-size: 1rem;}
.lede {color: #59626e; font-size: 1.15rem; line-height: 1.6; max-width: 46rem; margin-bottom: 1.5rem;}
[data-testid='stMetricLabel'] {color: #59626e;}
[data-testid='stMetricLabel'] * {white-space: normal !important; overflow: visible !important;}
.site-footer {border-top: 1px solid #e2e5e9; margin-top: 2.5rem; padding-top: 1rem; color: #59626e;
    font-size: 0.95rem;}
</style>
"""

# The browser-tab icon is the same "DJV" monogram file that danieljvera.com uses.
st.set_page_config(
    page_title="Credit policy simulator | Daniel Joseph Vera",
    page_icon=str(ASSETS_DIR / "icon.png"),
    layout="wide",
)
st.markdown(PAGE_STYLE, unsafe_allow_html=True)
# Charts use the same typeface as the page; it is bundled so they look the same on any machine.
for font_path in sorted((ASSETS_DIR / "fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(str(font_path))


@st.cache_resource(show_spinner=BUILD_MESSAGE)
def load_inputs():
    config = load_config()
    population = load_or_build_scored_population(config, ASSETS_DIR / "scored_applications.parquet")
    return config, population, load_card_economics(config)


@st.cache_resource(show_spinner=False)
def load_simulator(model: str):
    _, population, economics = load_inputs()
    return make_simulator_for_model(population, economics, PD_COLUMNS[model])


@st.cache_resource(show_spinner=False)
def load_scenario_paths(n_quarters: int):
    return make_scenario_paths(PATHS_PER_SCENARIO, n_quarters, SEED)


@st.cache_data(show_spinner="Simulating random policies for this model and scenario...")
def load_random_policies(model: str, scenario: str, n_bands: int, n_quarters: int) -> pd.DataFrame:
    simulator = load_simulator(model)
    return simulate_random_policies(simulator, scenario, RANDOM_POLICIES, n_bands, n_quarters, SEED)


@st.cache_data(show_spinner="Projecting your policy across economies...")
def run_policy(
    model: str, threshold: float, credit_lines: tuple, aprs: tuple, n_quarters: int
) -> pd.DataFrame:
    policy = CreditPolicy(threshold, list(credit_lines), list(aprs))
    return evaluate_policy_across_scenarios(load_simulator(model), policy, load_scenario_paths(n_quarters))


config, _, _ = load_inputs()
default_policy = CreditPolicy.from_config(config.simulator)
n_bands, n_quarters = default_policy.n_bands, config.simulator.n_quarters

##### Inputs: the Credit Policy #####
with st.sidebar.form("policy", border=False):
    st.header("Your credit policy")
    model = st.selectbox(
        "Underwriting model that scores the applicants",
        MODEL_NAMES,
        index=MODEL_NAMES.index("xgboost"),
        format_func=MODEL_LABELS.get,
    )
    st.caption(
        "The same threshold approves a different share of applicants under each model, so compare "
        "models at a similar approval rate."
    )
    threshold = st.slider(
        "Approve applicants whose P(no default in 12 months) is at least",
        min_value=THRESHOLD_RANGE[0],
        max_value=THRESHOLD_RANGE[1],
        value=float(default_policy.approve_threshold),
        step=0.005,
        format="%.3f",
    )
    st.caption("Credit line and APR for each score decile. Decile 1 is the riskiest, 10 the safest.")
    policy_table = st.data_editor(
        pd.DataFrame(
            {
                "Decile": range(1, n_bands + 1),
                "Line ($)": default_policy.credit_lines_by_band,
                "APR (%)": [round(100 * apr, 1) for apr in default_policy.apr_by_band],
            }
        ),
        column_config={
            "Decile": st.column_config.NumberColumn(width=60),
            "Line ($)": st.column_config.NumberColumn(
                min_value=CREDIT_LINE_RANGE[0],
                max_value=CREDIT_LINE_RANGE[1],
                step=250,
                format="localized",
                width=100,
            ),
            "APR (%)": st.column_config.NumberColumn(
                min_value=100 * APR_RANGE[0], max_value=100 * APR_RANGE[1], step=0.1, format="%.1f", width=80
            ),
        },
        disabled=["Decile"],
        hide_index=True,
    )
    st.caption(
        f"Lines from ${CREDIT_LINE_RANGE[0]:,} to ${CREDIT_LINE_RANGE[1]:,}; "
        f"APRs from {APR_RANGE[0]:.0%} to {APR_RANGE[1]:.0%}."
    )
    st.form_submit_button("Run policy", type="primary")
    st.caption(
        "This is a demo, not a production system. Results are computed on the fly, so a new policy, "
        "model or scenario can take several seconds."
    )

credit_lines = tuple(float(line) for line in policy_table["Line ($)"])
aprs = tuple(float(apr) / 100 for apr in policy_table["APR (%)"])
policy = CreditPolicy(threshold, list(credit_lines), list(aprs))
simulator = load_simulator(model)

##### Results #####
st.markdown(
    f'<div class="site-header"><a class="name" href="{SITE_URL}">Daniel Joseph Vera</a>'
    f'<a class="back" href="{SITE_URL}">danieljvera.com</a></div>',
    unsafe_allow_html=True,
)
st.title("Credit policy simulator")
st.markdown(
    '<p class="lede">A credit policy is a credit line and APR for each decile of the underwriting score, '
    f"plus an approve threshold. Here it is booked on {len(simulator.population):,} simulated applicants, "
    f"scored by the {MODEL_LABELS[model].replace('Monotone ', '')} model, and projected for {n_quarters} "
    "quarters under random economies.</p>",
    unsafe_allow_html=True,
)

df_paths = run_policy(model, threshold, credit_lines, aprs, n_quarters)
summary = summarize_policy(df_paths)

# Short labels and a wider last column, so nothing is cut off on a laptop screen.
columns = st.columns([1, 1, 1, 1, 1.4], vertical_alignment="bottom")
columns[0].metric("Expected NPV", f"${summary['expected_npv'] / 1e6:,.1f}M")
columns[1].metric("5th percentile NPV", f"${summary['npv_p5'] / 1e6:,.1f}M")
columns[2].metric("Chance of losing money", f"{summary['prob_npv_negative']:.0%}")
columns[3].metric("Approval rate", f"{summary['approval_rate']:.0%}")
columns[4].metric(
    "Charge-off rate",
    f"{summary['net_charge_off_rate_benign']:.1%} to {summary['net_charge_off_rate_recession']:.1%}",
)
st.caption(
    f"{summary['accounts_booked']:,} accounts approved. The charge-off rate is the yearly net rate, "
    "from the benign scenario to the recession scenario."
)

left, right = st.columns(2)
left.subheader("Against other policies")
right.subheader("Across the economy")

left, right = st.columns(2, vertical_alignment="bottom")
with left:
    scenario = st.selectbox(
        "Economic scenario",
        SCENARIO_ORDER,
        index=SCENARIO_ORDER.index("benign"),
        format_func=SCENARIO_LABELS.get,
    )
    policy_npv = evaluate_policy_on_expected_path(simulator, policy, scenario, n_quarters)["npv"]
    random_policies = load_random_policies(model, scenario, n_bands, n_quarters)
    st.image(render_chart_png(plot_policy_among_random_policies, random_policies, policy_npv, scenario))
with right:
    st.image(render_chart_png(plot_policy_across_scenarios, df_paths))

left, right = st.columns(2)
left.caption(
    f"{RANDOM_POLICIES} random policies from the same ranges you can choose from, each on the scenario's "
    "expected path. Random policies always give safer deciles at least as large a line and at most as "
    "high an APR."
)
right.caption(
    f"Each dot is one of {PATHS_PER_SCENARIO} random paths of unemployment, GDP, inflation and home prices "
    "within that scenario. The same paths are reused for every policy, so a change here comes from the "
    "policy."
)

with st.expander("Results by scenario"):
    by_scenario = summarize_policy_by_scenario(df_paths)
    st.dataframe(
        pd.DataFrame(
            {
                "Probability": by_scenario["probability"].map("{:.0%}".format),
                "Mean NPV": (by_scenario["npv_mean"] / 1e6).map("${:,.1f}M".format),
                "Worst path": (by_scenario["npv_worst"] / 1e6).map("${:,.1f}M".format),
                "Best path": (by_scenario["npv_best"] / 1e6).map("${:,.1f}M".format),
                "Net charge-off rate": by_scenario["net_charge_off_rate"].map("{:.1%}".format),
                "Return on assets": by_scenario["return_on_assets"].map("{:.1%}".format),
                "Breakeven quarter": by_scenario["breakeven_quarter"].map("{:.0f}".format),
            }
        ).rename(index=SCENARIO_LABELS)
    )

with st.expander("Score deciles and your policy"):
    bands = simulator.get_band_score_ranges(n_bands)
    approved = pd.Series(simulator.scores >= threshold)
    approved_share = approved.groupby(simulator.get_score_bands(n_bands)).mean()
    score_ranges = zip(bands["min_score"], bands["max_score"], strict=True)
    st.dataframe(
        pd.DataFrame(
            {
                "Score range": [f"{low:.3f} to {high:.3f}" for low, high in score_ranges],
                "True default rate": bands["true_pd_12m"].map("{:.1%}".format),
                "Share approved": np.asarray(approved_share.map("{:.0%}".format)),
                "Credit line": [f"${line:,.0f}" for line in credit_lines],
                "APR": [f"{apr:.1%}" for apr in aprs],
            },
            index=pd.Index(range(1, n_bands + 1), name="Decile"),
        )
    )
    st.caption(
        "The true default rate is known only because the applicants are simulated; a real lender would "
        "see the model's score, not the truth."
    )

st.markdown(
    '<div class="site-footer">All data is simulated. A demo of a credit policy simulator, not a production '
    f'system. <a href="{SITE_URL}">Daniel Joseph Vera</a></div>',
    unsafe_allow_html=True,
)
