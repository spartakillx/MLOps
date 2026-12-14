"""NBA Game Outcome Predictor - main page (predictions)."""
from datetime import timedelta

import pandas as pd
import streamlit as st

from src.app_utils import form_table, load_data, load_model
from src.config import FEATURES
from src.features import matchup_features

model, card, _ = load_model()
log, schedule, source = load_data()
form = form_table()

st.title("🏀 NBA Game Outcome Predictor")
st.caption(f"Data: {source} · latest result: {log['game_date'].max():%b %d, %Y} · "
           f"model v{card['version']} ({card['model'].replace('_', ' ')})")
st.write("Win chances for upcoming NBA games, based on each team's recent form, season record and rest. "
         "Pick a game below or build your own matchup.")


def win_prob(home, away, day):
    x = pd.DataFrame([matchup_features(form, home, away, day)])[FEATURES]
    return float(model.predict_proba(x)[0, 1])


# ---------- upcoming games ----------
st.subheader("Upcoming games")
days = st.slider("Show games in the next ... days", 1, 14, 7)
today = pd.Timestamp.today().normalize()
upcoming = schedule[(~schedule["status_type_completed"]) & (schedule["game_date"] >= log["game_date"].max())
                    & (schedule["game_date"] <= today + timedelta(days=days))]
upcoming = upcoming[upcoming["home_abbreviation"].isin(form.index) & upcoming["away_abbreviation"].isin(form.index)]

if upcoming.empty:
    st.info("No scheduled games in this window. Try a longer window or use the matchup builder below.")
else:
    rows = []
    for g in upcoming.sort_values(["game_date", "start_date"]).itertuples():
        p = win_prob(g.home_abbreviation, g.away_abbreviation, g.game_date)
        fav = g.home_display_name if p >= 0.5 else g.away_display_name
        rows.append({"Date": g.game_date.strftime("%a %b %d"),
                     "Matchup": f"{g.away_display_name} @ {g.home_display_name}",
                     "Home win chance": round(100 * p), "Away win chance": round(100 * (1 - p)),
                     "Predicted winner": fav, "Confidence": "High" if abs(p - 0.5) >= 0.2
                     else "Medium" if abs(p - 0.5) >= 0.1 else "Toss-up"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100)
                                for c in ["Home win chance", "Away win chance"]})

# ---------- custom matchup ----------
st.subheader("Build a matchup")
names = form["team_name"].to_dict()
teams = sorted(form.index, key=lambda t: names[t])
c1, c2, c3 = st.columns(3)
away = c1.selectbox("Away team", teams, format_func=names.get, index=0)
home = c2.selectbox("Home team", teams, format_func=names.get, index=1)
day = c3.date_input("Game date", today + timedelta(days=1))

if home == away:
    st.warning("Pick two different teams.")
else:
    p = win_prob(home, away, day)
    m1, m2 = st.columns(2)
    m1.metric(f"{names[home]} (home)", f"{p:.0%}")
    m2.metric(f"{names[away]} (away)", f"{1 - p:.0%}")
    st.progress(p, text=f"{names[home] if p >= 0.5 else names[away]} is favored")
    comp = form.loc[[home, away], ["record", "season_win_pct", "win_pct_last10", "pt_diff_last10",
                                   "pts_for_last10", "pts_against_last10"]].copy()
    comp.index = [f"{names[home]} (home)", f"{names[away]} (away)"]
    comp.columns = ["Record", "Season win %", "Win % (last 10)", "Avg margin (last 10)",
                    "Points scored (last 10)", "Points allowed (last 10)"]
    st.dataframe(comp.style.format({"Season win %": "{:.0%}", "Win % (last 10)": "{:.0%}",
                                    "Avg margin (last 10)": "{:+.1f}", "Points scored (last 10)": "{:.1f}",
                                    "Points allowed (last 10)": "{:.1f}"}), width="stretch")

st.caption("Predictions are probabilities, not guarantees. See *Model Monitoring* for how accurate the model "
           "has been this season.")
