# card-risk

Credit card risk modeling, end to end: a **transaction fraud model** on 786k real-format card transactions, an **underwriting model** on a simulated applicant population, and a **Monte Carlo credit policy simulator** that turns a credit policy into NPV and loss metrics under random economic scenarios.

Everything is a tested Python package with a command line pipeline; the notebooks are the exploration and the narrative.

**Live demo:** [try the credit policy simulator](https://simulator.danieljvera.com) in your browser.

> **About this project.** This is a personal project, not a production system: a simplified example of how I would approach these problems and design such a system. I built it after leaving Capital One, using Claude Code. At Capital One I led the development of a production portfolio simulator for the bank's credit managers, which was adopted into its Credit College curriculum. This project is a separate, independent version and contains no Capital One code, models, internal data or other proprietary information. The applicant population, loss model and economic scenarios are synthetic, with illustrative parameters chosen to fall in typical public ranges. The only outside data is a public dataset: the transaction file Capital One released publicly for its recruiting challenge, freely available on GitHub.

| | Data | Model | Out-of-time result |
|---|---|---|---|
| Fraud | 786,363 card transactions (2016), 1.6% fraud | XGBoost on ~100 leak-free history, velocity and account features | ROC AUC **0.84**, PR AUC 0.22; catches **76%** of fraud transactions and **85%** of fraud dollars at the threshold chosen on validation |
| Underwriting | 200,000 simulated applications over 24 monthly vintages | Logistic regression vs random forest vs monotone-constrained XGBoost, compared in AUC and in NPV on 5 simulated portfolios | With nonlinear risk XGBoost wins: AUC **0.821** vs 0.815, worth **+$205k** NPV (2%) over the logistic in 5 of 5 portfolios. With linear risk the logistic wins |
| Credit policy | 50,000 through-the-door applicants, 12 quarters | Loss forecasting + NPV model, Monte Carlo over economies and over policies | Default policy: NPV **$10.3M** benign, **$8.5M** minor recession, **$3.1M** recession on average; a **1.8%** chance of losing money, all of it in deep recessions |

## How it fits together

![Architecture](docs/architecture.svg)

## Credit policy simulator

A credit policy is an **initial credit line and APR for each band** of the underwriting score (deciles of P(no default in 12 months)) plus an **approve/decline threshold** on that score. The simulator books the policy and projects it quarter by quarter:

- **Economy.** Quarter 1 is today. After it, one scenario is drawn (boom 15%, benign 50%, minor recession 25%, recession 10%) that drives unemployment, real GDP growth, CPI and the Case-Shiller home price index, with autocorrelated noise around each path. No two downturns are alike, so how far each scenario goes and when it peaks also vary from draw to draw.
- **Loss forecasting model.** Quarterly PD (probability of default) = the account's baseline PD × a seasoning curve, shifted in log-odds by *lagged* macro drivers: unemployment (lagged one quarter), its 4-quarter change, year-over-year growth of the 2-quarter average Case-Shiller index, 2-quarter average GDP growth and lagged CPI. LGD and revolving balances rise with unemployment.
- **NPV / lifetime value model.** Interest on revolving balances, interchange, fees, rewards, fraud losses net of the fraud model's catch rate, cost of funds, servicing, charge-offs and attrition, discounted, minus acquisition cost.
- **Metric suite.** NPV, NPV per account, approval rate, accounts booked, average line, committed exposure, average receivables, revenue, charge-offs, cumulative unit default rate, annualized net charge-off rate, risk-adjusted margin, ROA and breakeven quarter.

Decisions use the model's score; outcomes come from the true simulated PD, so model error costs money in the simulation the way it does in real life. The funding rate is held at today's level in every scenario: card APRs mostly move with funding costs, so the margin is protected and losses are what separate a good economy from a bad one.

Monte Carlo is used two ways:

**1. Fixed policy, random economies:** where does this policy land across economic outcomes?

![Mode 1](docs/images/mode1_npv_distribution.png)

**2. Fixed economy, random policies:** given a scenario, what NPVs are possible, and where does this policy rank? (★ = the default policy; 2,000 random policies per scenario.)

![Mode 2](docs/images/mode2_policy_npv_by_scenario.png)

The best policies depend on the economy. In a benign economy they approve more and give the top bands larger lines; in a recession they tighten the threshold and cut lines at the bottom. That is the trade-off the simulator is built to show.

### Try a policy yourself

The simulator runs as a [live demo](https://simulator.danieljvera.com) on a small always-on server ([how it is hosted](hosting/aws/README.md)), and `make dashboard` opens the same thing locally. Pick the underwriting model that scores the applicants, set a credit line and APR for each score decile and an approve threshold, and it shows where your policy lands among 300 random policies in a chosen scenario, and how it does across all four scenarios. It is a demo, not a production system: results are computed on the fly, so each change takes a few seconds.

![Credit policy dashboard](docs/images/dashboard.png)

<details>
<summary>Economic scenarios and the policy's quarterly projection</summary>

![Macro paths](docs/images/macro_scenario_paths.png)
![Quarterly projection](docs/images/policy_quarterly_projection.png)
</details>

## Fraud model

Built on the public [Capital One Recruiting data science challenge](https://github.com/CapitalOneRecruiting/DS) transactions (downloaded by the pipeline, not stored here). `notebooks/01_transactions_fraud_eda.ipynb` answers the challenge's four questions; the highlights:

- **Duplicates:** 20,303 reversals ($2.82M) and 7,679 multi-swipes ($1.10M, same customer, merchant and amount within 3 minutes, first swipe excluded). Neither is much more likely to be fraud.
- **Features** (`card_risk.features`): expanding-window history of each customer's previous amounts and inter-transaction times, rolling 2/3/5/25 transaction stats and their ratio to history, 1h and 24h velocity, first-time-at-merchant, CVV match, utilization, days since address change, foreign merchant. Every history feature uses only earlier transactions, and a unit test checks that changing a later transaction never changes earlier features.
- **Model:** XGBoost, compared with time-series cross validation against logistic regression (CV AUC 0.77) and random forest (0.76); XGBoost reached 0.81. Early stopping, hyperparameter choice and the decision threshold all use a validation month, so the test month is touched once. Lighter regularization lifted validation AUC from 0.78 to 0.85 over the heavily regularized settings of the first pass.

<img src="docs/images/fraud_roc_curve.png" width="70%" alt="ROC curve of the fraud model on the out-of-time test month">

*ROC curve on the out-of-time test month (AUC 0.84). The dashed line is a model with no skill.*

<img src="docs/images/fraud_shap_summary.png" width="60%" alt="SHAP summary of the fraud model's 20 most important features">

*SHAP summary of the 20 most important features. Each dot is one transaction: its position shows how far that feature moved the fraud score, and its colour shows the feature's value. Larger amounts raise the score; chip (POS entry mode 05), card-present, fuel, mobile app and subscription transactions lower it.*

## Underwriting model

The transaction data has no application data or default outcomes, so `card_risk.underwriting.simulate` generates an applicant population with a known true default risk: bureau and application attributes (FICO, income, DTI, utilization, inquiries, delinquencies, credit age, housing, channel) driven by a latent creditworthiness factor, a hidden random component, and a mild economic drift across vintages. A historical underwriting rule decides who was booked, and **only booked applicants have outcomes**, so the model faces the same selection bias as a real one.

Three models are trained on the booked accounts and tested out of time (train on vintages 1-16, early stopping on 17-18, test on 19-24): **logistic regression**, a **random forest** and **XGBoost**. Both tree models carry monotone constraints, so predicted risk can only rise with DTI, utilization, inquiries and delinquencies and only fall with FICO, income and credit age. The constraints cover the inputs derived from those attributes too, and a test sweeps every attribute to confirm the score never moves the wrong way.

### Is a nonlinear model worth it?

It depends on whether the risk is nonlinear, so the simulation comes in two versions. With **linear** risk, each attribute adds its own separate effect. With **nonlinear** risk (the default), risk rises sharply above 80% utilization, DTI hurts much more at low income, recent inquiries compound recent delinquencies, and a thin credit file amplifies the other risk factors. The booked default rate (5.6%) is the same in both.

`make compare` answers in dollars. Each model's score drives the same credit policy at the same 68% approval rate on the same 200 economic paths, so NPV differences come from the models. The experiment is repeated on 5 independent simulated portfolios (new applicants, retrained models), so the answer does not rest on one draw.

| Model | Linear risk: AUC | Linear risk: NPV vs logistic | Nonlinear risk: AUC | Nonlinear risk: NPV vs logistic |
|---|---|---|---|---|
| Logistic regression | **0.758** | | 0.815 | |
| Random forest | 0.745 | -$290k (wins 0 of 5) | 0.806 | -$73k (wins 1 of 5) |
| XGBoost | 0.754 | -$135k (wins 0 of 5) | **0.821** | **+$205k** (wins 5 of 5) |
| True PD (best possible) | 0.780 | +$718k | 0.837 | +$608k |

*Averages over 5 portfolios of about 50,000 applicants (six months of applications). The logistic's mean NPV is $5.6M with linear risk and $9.3M with nonlinear risk. "True PD" scores applicants by their true probability of default, which is only known because the data is simulated; it is a ceiling, not a model.*

![NPV gain by portfolio](docs/images/npv_gain_by_portfolio.png)

- **XGBoost is worth it only when risk is nonlinear.** It then adds about $200k (2% of NPV), a third of what a perfect score would add, and the gain grows from $123k in a boom to $418k in a recession, because ranking mistakes cost more when losses spike.
- **With linear risk the logistic wins,** and it is the simpler model to explain, so it is the right production choice there.
- **The random forest never earns its place.**
- **One run would have misled.** The gain runs from $99k to $370k across portfolios; the direction is stable, the size is not.

The data is synthetic, so the size of the gain depends on how much nonlinearity was built in. Neither tree model was tuned, and every model shares one policy rather than one tuned to its own score.

<img src="docs/images/underwriting_calibration.png" width="45%">

*Calibration of the XGBoost score by decile on the out-of-time vintages.*

## Project layout

```
src/card_risk/
  config.py              typed config, loaded from configs/default.yaml
  data_utils/            download-if-missing, parse, clean, duplicate detection, out-of-time split
  features/              transaction features (time, customer history, velocity, account, categorical encoder)
  fraud/                 baselines, tuning, training (FraudModel = encoder + XGBoost + threshold), evaluation
  underwriting/          applicant simulation (linear or nonlinear risk), features, logistic regression,
                         random forest, monotone XGBoost, scoring
  simulator/             economy, loss model, cash flows, metrics, credit policy, Monte Carlo,
                         model comparison on common economic paths, dashboard logic, CLI
  evaluation/            metrics (AUC, Gini, KS, Brier, deciles) and plots shared by all models
app.py                   Streamlit dashboard on top of the simulator (make dashboard)
app_assets/              scored applicants, fonts and the browser-tab icon bundled with the dashboard, so it runs
                         without the pipeline
hosting/aws/             the always-on server behind the live demo at simulator.danieljvera.com: Terraform, its
                         first-boot setup, and the script that updates it (make deploy)
hosting/cloudflare/      how Cloudflare connects that address to the server, and a fallback page
tests/                   pytest suite (leakage, split ordering, duplicates, simulator sanity checks)
notebooks/               01 fraud exploration and model, 02 underwriting and credit simulator
configs/default.yaml     all paths, model parameters, card economics and the default credit policy
docs/                    figures, and make_architecture.py, which draws the diagram above
```

## Running it

```bash
make install        # venv + package + dev tools (macOS: brew install libomp for XGBoost)
make test lint

make fraud          # download data, build features, baselines, train, evaluate  (~10 min)
make simulator      # simulate applicants, train underwriting models, run both Monte Carlo modes
make compare        # underwriting models in AUC and NPV on 5 simulated portfolios  (~5 min)
make notebooks      # execute both notebooks

make dashboard      # interactive credit policy dashboard in the browser (works straight after make install)
make deploy         # run the latest pushed commit on the live demo's server (see hosting/aws/README.md)
```

Each stage is also a command: `fraud-prepare-data`, `fraud-build-features`, `fraud-baselines`, `fraud-tune`, `fraud-train`, `fraud-evaluate`, `underwriting-simulate`, `underwriting-train`, `credit-simulator`, `underwriting-model-comparison`. Outputs go to `data/` and `artifacts/` (models, metrics JSON, figures). To try a different credit policy, edit `simulator:` in a copy of `configs/default.yaml` and run `credit-simulator --config your.yaml`, or use `CreditPolicySimulator` directly as in notebook 02.

## Caveats and next steps

- The underwriting population and the loss model's macro sensitivities are simulated and set by hand, calibrated so losses roughly double in a severe recession as they have in past US downturns. Next: estimate them from public charge-off and macro series.
- Lines and APRs are fixed at booking; credit line increases, balance build by vintage and repricing are natural extensions.
- Model comparison: tune the tree models, and tune the policy to each model's score instead of sharing one.
- Reject inference for the underwriting model, and direct policy optimization (maximize expected NPV subject to a 5th percentile NPV floor) instead of random search.
- Fraud: merchant-level risk features computed out of time, and a threshold set on dollars and customer friction with the fraud operations team rather than a recall target.
