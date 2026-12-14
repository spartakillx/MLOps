"""Train, compare, and save the model.

Run from the repo root:
    python -m src.train              # download data, compare models, save the best one
    python -m src.train --snapshot   # also refresh the local data snapshot used as a fallback

Writes models/model.joblib, models/model_card.json and models/model_comparison.csv.
If MLflow is installed, every candidate is also logged as an MLflow run and the final model is
registered as "nba-game-predictor" (view with: mlflow ui --backend-store-uri sqlite:///mlflow.db).
"""
import argparse
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (CURRENT_SEASON, FEATURES, FINAL_TRAIN_SEASONS, MODELS_DIR, TEST_SEASON, TRAIN_SEASONS)
from src.data import load_team_box, save_snapshot
from src.features import game_features, team_game_log

CANDIDATES = {
    "logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "random_forest": lambda: RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=20,
                                                    random_state=42, n_jobs=-1),
}


def scores(y, p):
    return {"accuracy": accuracy_score(y, p >= 0.5), "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p)}


def reference(values: pd.Series) -> dict:
    """Training distribution of one feature: decile edges + the share of games in each bucket."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
    inner = edges[1:-1]
    shares = np.bincount(np.searchsorted(inner, values, side="right"), minlength=len(inner) + 1) / len(values)
    return {"mean": float(values.mean()), "std": float(values.std()), "inner_edges": inner.tolist(),
            "shares": shares.round(6).tolist()}


def build_games(seasons, online=True):
    box = pd.concat([load_team_box(s, online) for s in seasons], ignore_index=True)
    return game_features(team_game_log(box))


def main(refresh_snapshot=False):
    if refresh_snapshot:
        save_snapshot(FINAL_TRAIN_SEASONS + [CURRENT_SEASON], CURRENT_SEASON)

    games = build_games(FINAL_TRAIN_SEASONS)
    train = games[games["season"].isin(TRAIN_SEASONS)]
    test = games[games["season"] == TEST_SEASON]
    print(f"Train games: {len(train)} | Test games ({TEST_SEASON}): {len(test)}")

    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("nba-game-predictor")
    except ImportError:
        mlflow = None

    rows = []
    # simple baselines the models must beat
    rows.append({"model": "baseline_home_team_wins", **scores(test["home_win"], np.full(len(test), train["home_win"].mean()))})
    rows.append({"model": "baseline_better_last10_record",
                 **scores(test["home_win"], np.where(test["diff_win_pct_last10"] > 0, 0.65,
                                                     np.where(test["diff_win_pct_last10"] < 0, 0.35, 0.5)))})
    for name, make in CANDIDATES.items():
        model = make().fit(train[FEATURES], train["home_win"])
        m = scores(test["home_win"], model.predict_proba(test[FEATURES])[:, 1])
        rows.append({"model": name, **m})
        if mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, "train_seasons": str(TRAIN_SEASONS), "test_season": TEST_SEASON})
                mlflow.log_metrics(m)

    comparison = pd.DataFrame(rows).set_index("model").round(4)
    print(comparison)
    # keep the simpler logistic regression unless the forest is clearly better (log loss lower by > 0.005)
    ll = comparison["log_loss"]
    best = "random_forest" if ll["random_forest"] < ll["logistic_regression"] - 0.005 else "logistic_regression"
    print("Chosen model:", best)

    # refit the winner on all finished seasons and save it
    final = CANDIDATES[best]().fit(games[FEATURES], games["home_win"])
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODELS_DIR / "model.joblib")
    comparison.to_csv(MODELS_DIR / "model_comparison.csv")

    old = json.loads((MODELS_DIR / "model_card.json").read_text()) if (MODELS_DIR / "model_card.json").exists() else {}
    card = {
        "version": old.get("version", 0) + 1,
        "trained_on": str(date.today()),
        "model": best,
        "features": FEATURES,
        "train_seasons": FINAL_TRAIN_SEASONS,
        "n_train_games": int(len(games)),
        "test_season": TEST_SEASON,
        "test_metrics": comparison.loc[best].to_dict(),
        "home_win_rate_train": round(float(games["home_win"].mean()), 4),
        # reference distribution of each feature, used by the monitoring page to detect drift
        "feature_reference": {f: reference(games[f]) for f in FEATURES},
    }
    (MODELS_DIR / "model_card.json").write_text(json.dumps(card, indent=2))
    if mlflow:
        with mlflow.start_run(run_name=f"final-{best}-v{card['version']}"):
            mlflow.log_params({"model": best, "train_seasons": str(FINAL_TRAIN_SEASONS)})
            mlflow.log_metrics({f"test_{k}": v for k, v in card["test_metrics"].items()})
            mlflow.sklearn.log_model(final, name="model", registered_model_name="nba-game-predictor")
    print(f"Saved model v{card['version']} to {MODELS_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true", help="refresh data/snapshot from the online source")
    main(ap.parse_args().snapshot)
