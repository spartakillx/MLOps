"""Plain-language explanation of the project: process, data, model and its comparison."""
import pandas as pd
import streamlit as st

from src.app_utils import load_model
from src.config import ROOT, TRAIN_SEASONS

model, card, comparison = load_model()

st.title("ℹ️ How it works")
st.markdown("""
**What it does:** estimates the chance that each team wins an upcoming NBA game.

**Data:** every game's final score, downloaded from ESPN NBA data published daily by the SportsDataverse
project on GitHub. The app refreshes it every 6 hours and falls back to a saved copy if the source is down.

**What the model looks at** (all measured *before* the game):
- each team's win % and average point margin over its last 10 games
- points scored and allowed over the last 10 games
- season win % so far
- days of rest since each team's last game

The model uses the **difference** between the home and away team on each of these, so home-court advantage
is built in.
""")

st.subheader("Process map")
st.image(str(ROOT / "docs" / "process_map.png"), width=620)

st.subheader("Models compared")
st.write(f"Trained on the {' and '.join(str(s) for s in TRAIN_SEASONS)} seasons and tested on the "
         f"{card['test_season']} season (games the models never saw). Lower log loss and Brier score are better.")
nice = comparison.rename(index=lambda s: s.replace("_", " ").capitalize())
st.dataframe(nice.style.format({"accuracy": "{:.1%}", "log_loss": "{:.3f}", "brier": "{:.3f}", "auc": "{:.3f}"}),
             width="stretch")
st.write(f"**Chosen model: {card['model'].replace('_', ' ')}.** The random forest scored about the same, so the "
         f"simpler, more explainable model was kept. It was then refit on {card['n_train_games']:,} games from "
         f"the {card['train_seasons'][0]}–{card['train_seasons'][-1]} seasons (model version {card['version']}, "
         f"trained {card['trained_on']}).")
