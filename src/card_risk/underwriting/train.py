'''
Train and evaluate the underwriting models, then score the out-of-time through-the-door
population for the credit simulator.

    underwriting-train [--config configs/default.yaml]

Split by vintage: the first train_vintages months train the models, the next
valid_vintages months are for early stopping, and the remaining months are the
out-of-time test set. Models are fit on booked applicants only (the only ones with
outcomes); the simulator then scores everyone, including applicants the historical
rule declined.

Three models are compared on the same out-of-time vintages, plus the true PD itself (the best
score possible, only known because the data is simulated):
    logistic_regression   logistic regression on the standardized features
    random_forest        random forest with the same monotone constraints as XGBoost
    xgboost              monotone-constrained XGBoost
'''

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_curve

from card_risk.config import load_config
from card_risk.evaluation.metrics import (
    compute_binary_classification_metrics,
    compute_decile_calibration_error,
    summarize_score_deciles,
)
from card_risk.evaluation.plots import plot_calibration, plot_shap_summary, save_fig
from card_risk.logging_utils import get_logger
from card_risk.underwriting.features import build_underwriting_features
from card_risk.underwriting.model import (
    LogisticRegressionModel,
    RandomForestModel,
    UnderwritingModel,
    convert_pd_to_underwriting_score,
)

logger = get_logger(__name__)

LABEL = "defaulted_12m"
MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost"]
TRUE_PD = "true_pd"
# Column holding each model's predicted 12-month PD in the scored population.
PD_COLUMNS = {
    "logistic_regression": "pd_logistic_regression",
    "random_forest": "pd_random_forest",
    "xgboost": "pd_xgboost",
    TRUE_PD: "true_pd_12m",
}
MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "Monotone XGBoost",
    TRUE_PD: "True PD (best possible)",
}
SCORED_COLUMNS = [
    "application_id",
    "application_date",
    "vintage",
    "fico_score",
    "annual_income",
    "requested_credit_limit",
    "is_booked",
    "true_pd_12m",
    "revolving_balance_demand",
    "monthly_spend_demand",
]


def split_applications_by_vintage(df: pd.DataFrame, train_vintages: int, valid_vintages: int) -> dict:
    '''
    Out-of-time split of the applications by vintage.
    :param df: simulated applications
    :param train_vintages: number of initial vintages to train on
    :param valid_vintages: number of following vintages for early stopping
    :return: dict of "train", "valid", "test" DataFrames (all applicants)
    '''
    return {
        "train": df[df["vintage"] <= train_vintages],
        "valid": df[(df["vintage"] > train_vintages) & (df["vintage"] <= train_vintages + valid_vintages)],
        "test": df[df["vintage"] > train_vintages + valid_vintages],
    }


def booked_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["is_booked"] == 1]


def fit_underwriting_models(df: pd.DataFrame, uw) -> dict:
    '''
    Fits the three underwriting models on booked applicants of the training vintages
    (XGBoost early-stops on the validation vintages).
    :param df: simulated applications
    :param uw: UnderwritingConfig
    :return: dict of model name to fitted model, each with predict_pd(df)
    '''
    splits = split_applications_by_vintage(df, uw.train_vintages, uw.valid_vintages)
    train, valid = booked_only(splits["train"]), booked_only(splits["valid"])
    X_train, X_valid = build_underwriting_features(train), build_underwriting_features(valid)
    logger.info("Booked applicants: train %d, valid %d", len(train), len(valid))

    ##### Monotone-Constrained XGBoost #####
    classifier = UnderwritingModel.make_classifier(
        uw.params, uw.n_estimators, uw.early_stopping_rounds, list(X_train.columns)
    )
    classifier.fit(X_train, train[LABEL], eval_set=[(X_valid, valid[LABEL])], verbose=False)

    ##### Logistic Regression and Random Forest #####
    logistic = LogisticRegressionModel().fit(train, train[LABEL])
    forest = RandomForestModel().fit(train, train[LABEL])

    return {
        "logistic_regression": logistic,
        "random_forest": forest,
        "xgboost": UnderwritingModel(classifier, {"feature_names": list(X_train.columns)}),
    }


def predict_pd_by_model(models: dict, df: pd.DataFrame) -> dict:
    '''
    :param models: output of fit_underwriting_models
    :param df: applications
    :return: dict of model name (plus the true PD) to predicted 12-month PD
    '''
    predictions = {name: model.predict_pd(df) for name, model in models.items()}
    predictions[TRUE_PD] = df["true_pd_12m"].to_numpy()
    return predictions


def evaluate_underwriting_models(models: dict, test: pd.DataFrame) -> tuple[dict, dict]:
    '''
    Discrimination and calibration of every model on the booked out-of-time applicants.
    :param models: output of fit_underwriting_models
    :param test: booked applicants of the test vintages
    :return: (metrics dict by model, decile table by model)
    '''
    y_test = test[LABEL]
    metrics, deciles = {}, {}
    for name, pd_12m in predict_pd_by_model(models, test).items():
        metrics[name] = compute_binary_classification_metrics(y_test, pd_12m)
        metrics[name]["calibration_error_by_decile"] = compute_decile_calibration_error(y_test, pd_12m)
        deciles[name] = summarize_score_deciles(y_test, pd_12m)
    return metrics, deciles


def score_population(models: dict, population: pd.DataFrame) -> pd.DataFrame:
    '''
    Scores applicants with every model. The XGBoost model's score is the default
    underwriting_score used by the credit simulator.
    :param models: output of fit_underwriting_models
    :param population: applications to score
    :return: SCORED_COLUMNS plus one PD column per model and underwriting_score
    '''
    scored = population.loc[:, SCORED_COLUMNS].copy()
    for name, pd_12m in predict_pd_by_model(models, population).items():
        if name != TRUE_PD:
            scored[PD_COLUMNS[name]] = pd_12m
    scored["predicted_pd_12m"] = scored[PD_COLUMNS["xgboost"]]
    scored["underwriting_score"] = convert_pd_to_underwriting_score(scored["predicted_pd_12m"])
    return scored


def train_evaluate_and_score(df: pd.DataFrame, uw) -> dict:
    '''
    The whole underwriting stage on an in-memory population: fit the models, evaluate
    them out of time and score the out-of-time through-the-door population.
    :param df: simulated applications
    :param uw: UnderwritingConfig
    :return: dict with "models", "metrics", "deciles", "test" (booked) and "scored" (all applicants)
    '''
    models = fit_underwriting_models(df, uw)
    test_population = split_applications_by_vintage(df, uw.train_vintages, uw.valid_vintages)["test"]
    test = booked_only(test_population)
    metrics, deciles = evaluate_underwriting_models(models, test)
    metrics["best_iteration"] = models["xgboost"].classifier.best_iteration
    metrics["test_vintages"] = [int(test["vintage"].min()), int(test["vintage"].max())]
    metrics["dgp"] = uw.dgp
    return {
        "models": models,
        "metrics": metrics,
        "deciles": deciles,
        "test": test,
        "scored": score_population(models, test_population),
    }


def plot_roc_curves_by_model(test: pd.DataFrame, models: dict, metrics: dict, title: str):
    plt.figure(figsize=(8, 6))
    for name, pd_12m in predict_pd_by_model(models, test).items():
        fpr, tpr, _ = roc_curve(test[LABEL], pd_12m)
        linestyle = ":" if name == TRUE_PD else "-"
        plt.plot(fpr, tpr, linestyle, label=f"{MODEL_LABELS[name]} AUC = {metrics[name]['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.axis([0, 1, 0, 1])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")


def write_underwriting_reports(result: dict, reports_dir) -> None:
    '''
    Metrics JSON, decile tables and figures for one train_evaluate_and_score result.
    :param result: output of train_evaluate_and_score
    :param reports_dir: output directory
    '''
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics, deciles, test, models = result["metrics"], result["deciles"], result["test"], result["models"]
    with open(reports_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    deciles["xgboost"].to_csv(reports_dir / "score_deciles.csv")
    pd.concat(deciles, names=["model"]).to_csv(reports_dir / "score_deciles_by_model.csv")

    plot_roc_curves_by_model(test, models, metrics, "Underwriting models ROC (out-of-time vintages)")
    save_fig(reports_dir / "roc_curve.png")
    plot_calibration(deciles["xgboost"], "Underwriting model calibration by decile (out-of-time)")
    save_fig(reports_dir / "calibration.png")

    X_test = build_underwriting_features(test)
    booster = models["xgboost"].classifier.get_booster()
    contributions = booster.predict(xgb.DMatrix(X_test), pred_contribs=True)
    plt.figure()
    plot_shap_summary(contributions, X_test, "Underwriting model SHAP summary")
    save_fig(reports_dir / "shap_summary.png")


def train_and_evaluate_underwriting_model(config) -> tuple[dict, dict]:
    '''
    Trains the three models on booked applicants, compares them on the out-of-time test
    vintages and writes reports.
    :param config: pipeline Config
    :return: (dict of fitted models, metrics dict)
    '''
    df = pd.read_parquet(config.paths.applications_parquet)
    result = train_evaluate_and_score(df, config.underwriting)
    write_underwriting_reports(result, config.paths.reports_dir / "underwriting")
    logger.info("Out-of-time metrics:\n%s", json.dumps(result["metrics"], indent=2))

    scored = result["scored"]
    scored.to_parquet(config.paths.scored_applications_parquet, index=False)
    logger.info(
        "Scored %d through-the-door applicants; mean predicted PD %.3f vs true %.3f",
        len(scored),
        scored["predicted_pd_12m"].mean(),
        np.mean(scored["true_pd_12m"]),
    )
    return result["models"], result["metrics"]


def save_underwriting_models(models: dict, model_dir) -> None:
    models["xgboost"].save(model_dir)
    for name in ["logistic_regression", "random_forest"]:
        models[name].save(model_dir / f"{name}.joblib")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    models, metrics = train_and_evaluate_underwriting_model(config)
    models["xgboost"].metadata["metrics"] = metrics
    save_underwriting_models(models, config.paths.underwriting_model_dir)


if __name__ == "__main__":
    main()
