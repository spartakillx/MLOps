"""Model monitoring dashboard: accuracy on this season's completed games + data drift."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.app_utils import load_model, psi, season_games
from src.config import FEATURES

model, card, _ = load_model()
games = season_games()
bench = card["test_metrics"]
BLUE, GRAY = "#257de0", "#8a8a8a"

st.title("📈 Model Monitoring")
st.write(f"How the model has done on **{len(games)} completed games this season**. None of these games were "
         f"used for training, so this is a true out-of-sample check. The benchmark is the model's score on the "
         f"{card['test_season']} hold-out season.")

if games.empty:
    st.info("No completed games yet this season.")
    st.stop()

y, p = games["home_win"], games["p_home"].clip(1e-6, 1 - 1e-6)
acc = games["correct"].mean()
brier = float(np.mean((p - y) ** 2))
ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{acc:.1%}", f"{acc - bench['accuracy']:+.1%} vs benchmark")
c2.metric("Brier score (lower is better)", f"{brier:.3f}", f"{brier - bench['brier']:+.3f}", delta_color="inverse")
c3.metric("Log loss (lower is better)", f"{ll:.3f}", f"{ll - bench['log_loss']:+.3f}", delta_color="inverse")
c4.metric("Home win rate", f"{y.mean():.1%}", f"{y.mean() - card['home_win_rate_train']:+.1%} vs training")

ALERT = bench["accuracy"] - 0.05
if acc < ALERT:
    st.error(f"⚠️ Accuracy is more than 5 points below the benchmark ({bench['accuracy']:.1%}). Consider retraining.")
else:
    st.success(f"✅ Accuracy is within 5 points of the benchmark ({bench['accuracy']:.1%}).")

# ---------- accuracy over time ----------
st.subheader("Accuracy by week")
weekly = (games.set_index("game_date").resample("W")["correct"].agg(["mean", "count"]).reset_index()
          .rename(columns={"game_date": "Week", "mean": "Accuracy", "count": "Games"}))
weekly = weekly[weekly["Games"] > 0]
line = alt.Chart(weekly).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), color=BLUE, strokeWidth=2).encode(
    x=alt.X("Week:T", title="Week ending", axis=alt.Axis(format="%b %d")),
    y=alt.Y("Accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0.3, 1]), axis=alt.Axis(format="%")),
    tooltip=[alt.Tooltip("Week:T", title="Week of"), alt.Tooltip("Accuracy:Q", format=".1%"), "Games:Q"])
rule = alt.Chart(pd.DataFrame({"y": [bench["accuracy"]]})).mark_rule(color=GRAY, strokeDash=[5, 4]).encode(
    y=alt.Y("y:Q", title="Accuracy"))
label = alt.Chart(pd.DataFrame({"y": [bench["accuracy"]], "t": [f"benchmark {bench['accuracy']:.0%}"]})).mark_text(
    align="left", dx=4, dy=-6, color=GRAY).encode(y=alt.Y("y:Q", title="Accuracy"), text="t:N", x=alt.value(0))
st.altair_chart(line + rule + label, width="stretch")

# ---------- calibration ----------
st.subheader("Are the probabilities honest?")
st.write("Games are grouped by the home win chance the model gave. If the model is well calibrated, the dots sit "
         "on the dashed line (e.g. teams given 70% win about 70% of the time).")
bins = pd.cut(games["p_home"], np.linspace(0, 1, 11))
calib = games.groupby(bins, observed=True).agg(predicted=("p_home", "mean"), actual=("home_win", "mean"),
                                               games=("home_win", "size")).reset_index(drop=True)
dots = alt.Chart(calib).mark_circle(color=BLUE, opacity=0.9).encode(
    x=alt.X("predicted:Q", title="Predicted home win chance", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
    y=alt.Y("actual:Q", title="Actual home win rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
    size=alt.Size("games:Q", title="Games", scale=alt.Scale(range=[60, 600])),
    tooltip=[alt.Tooltip("predicted:Q", format=".0%"), alt.Tooltip("actual:Q", format=".0%"), "games:Q"])
diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=GRAY, strokeDash=[5, 4]).encode(
    x=alt.X("x:Q", title="Predicted home win chance"), y=alt.Y("y:Q", title="Actual home win rate"))
st.altair_chart(diag + dots, width="stretch")

# ---------- drift ----------
st.subheader("Data drift")
st.write("Population Stability Index (PSI) compares each input's distribution this season with the training data. "
         "Below 0.10 = stable, 0.10–0.25 = watch, above 0.25 = drift (retrain).")
nice = {"diff_win_pct_last10": "Win % last 10 (home − away)", "diff_pt_diff_last10": "Avg margin last 10 (home − away)",
        "diff_pts_for_last10": "Points scored last 10 (home − away)",
        "diff_pts_against_last10": "Points allowed last 10 (home − away)",
        "diff_season_win_pct": "Season win % (home − away)", "home_rest_days": "Home rest days",
        "away_rest_days": "Away rest days"}
drift = []
for f in FEATURES:
    ref = card["feature_reference"][f]
    score = psi(games[f].values, ref["inner_edges"], ref["shares"])
    drift.append({"Input": nice[f], "Training mean": ref["mean"], "This season mean": games[f].mean(), "PSI": score,
                  "Status": "🟢 Stable" if score < 0.10 else "🟡 Watch" if score < 0.25 else "🔴 Drift"})
st.dataframe(pd.DataFrame(drift).style.format({"Training mean": "{:.2f}", "This season mean": "{:.2f}", "PSI": "{:.3f}"}),
             hide_index=True, width="stretch")

# ---------- recent games ----------
st.subheader("Most recent predictions")
recent = games.sort_values("game_date", ascending=False).head(20)
st.dataframe(pd.DataFrame({
    "Date": recent["game_date"].dt.strftime("%b %d"),
    "Matchup": recent["away_team_display_name"] + " @ " + recent["home_team_display_name"],
    "Home win chance": (100 * recent["p_home"]).round().astype(int),
    "Score": recent["away_team_score"].astype(int).astype(str) + "–" + recent["home_team_score"].astype(int).astype(str),
    "Prediction": np.where(recent["correct"] == 1, "✅ Correct", "❌ Wrong")}),
    hide_index=True, width="stretch",
    column_config={"Home win chance": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)})
