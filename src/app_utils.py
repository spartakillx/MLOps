"""Shared loaders for the Streamlit pages (cached so data downloads at most every few hours)."""
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import CURRENT_SEASON, FEATURES, MODELS_DIR, SNAPSHOT_DIR, TEST_SEASON
from src.data import load_schedule, load_team_box, TEAM_BOX_URL
from src.features import current_form, game_features, team_game_log


@st.cache_resource
def load_model():
    model = joblib.load(MODELS_DIR / "model.joblib")
    card = json.loads((MODELS_DIR / "model_card.json").read_text())
    comparison = pd.read_csv(MODELS_DIR / "model_comparison.csv", index_col=0)
    return model, card, comparison


@st.cache_data(ttl=6 * 3600, show_spinner="Getting the latest NBA results...")
def load_data():
    """Last season (from the local snapshot) + this season (live from the online source)."""
    prior = load_team_box(TEST_SEASON, online=False)
    try:
        current = pd.read_csv(TEAM_BOX_URL.format(season=CURRENT_SEASON), nrows=1)  # quick reachability check
        current = load_team_box(CURRENT_SEASON, online=True)
        source = "online (SportsDataverse / ESPN, refreshed every 6 hours)"
    except Exception:
        current = load_team_box(CURRENT_SEASON, online=False)
        source = "local snapshot (online source unavailable)"
    log = team_game_log(pd.concat([prior, current], ignore_index=True))
    schedule = load_schedule(CURRENT_SEASON, online=source.startswith("online"))
    return log, schedule, source


def season_games():
    """Completed games of the current season with pre-game features + model predictions."""
    model, card, _ = load_model()
    log, _, _ = load_data()
    games = game_features(log)
    games = games[games["season"] == CURRENT_SEASON].copy()
    games["p_home"] = model.predict_proba(games[FEATURES])[:, 1]
    games["pred_home_win"] = (games["p_home"] >= 0.5).astype(int)
    games["correct"] = (games["pred_home_win"] == games["home_win"]).astype(int)
    return games


def form_table():
    log, _, _ = load_data()
    return current_form(log, CURRENT_SEASON)


def psi(values, inner_edges, expected_shares) -> float:
    """Population stability index: this season's values vs. the training distribution (decile buckets)."""
    counts = np.bincount(np.searchsorted(np.array(inner_edges), values, side="right"), minlength=len(expected_shares))
    actual = np.clip(counts / max(len(values), 1), 1e-4, None)
    expected = np.clip(np.array(expected_shares), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))
