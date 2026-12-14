"""Feature engineering: each team's form BEFORE a game (no information from the game itself)."""
import numpy as np
import pandas as pd

from src.config import WINDOW


def team_game_log(box: pd.DataFrame) -> pd.DataFrame:
    """Add pre-game form features to every team-game row, using only earlier games."""
    df = box.sort_values(["team_abbreviation", "game_date", "game_id"]).copy()
    df["win"] = df["team_winner"].astype(int)
    df["pt_diff"] = df["team_score"] - df["opponent_team_score"]
    g = df.groupby("team_abbreviation", group_keys=False)

    # rolling form over the previous WINDOW games (can reach back into last season)
    for col, name in [("win", "win_pct_last10"), ("pt_diff", "pt_diff_last10"),
                      ("team_score", "pts_for_last10"), ("opponent_team_score", "pts_against_last10")]:
        df[name] = g[col].transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean())

    # season-to-date win % before the game (0.5 before a team's first game of the season)
    gs = df.groupby(["team_abbreviation", "season"], group_keys=False)
    prior_wins = gs["win"].transform(lambda s: s.shift(1).cumsum())
    prior_games = gs["win"].transform(lambda s: s.shift(1).expanding().count())
    df["season_win_pct"] = (prior_wins / prior_games).fillna(0.5)

    # rest days since the team's previous game (capped at 7)
    df["rest_days"] = g["game_date"].transform(lambda s: s.diff().dt.days).fillna(7).clip(0, 7)
    return df


FORM = ["win_pct_last10", "pt_diff_last10", "pts_for_last10", "pts_against_last10", "season_win_pct"]


def game_features(log: pd.DataFrame) -> pd.DataFrame:
    """One row per game from the home team's view: home form minus away form, plus rest, plus the result."""
    keep = ["game_id", "season", "game_date", "team_abbreviation", "team_display_name", "team_score", "win",
            "rest_days"] + FORM
    home = log[log["team_home_away"] == "home"][keep].add_prefix("home_")
    away = log[log["team_home_away"] == "away"][keep].add_prefix("away_")
    games = home.merge(away, left_on="home_game_id", right_on="away_game_id")
    games = games.rename(columns={"home_game_id": "game_id", "home_season": "season", "home_game_date": "game_date",
                                  "home_win": "home_win"})
    for f in FORM:
        games[f"diff_{f}"] = games[f"home_{f}"] - games[f"away_{f}"]
    games = games.dropna(subset=[f"diff_{f}" for f in FORM])
    return games.sort_values("game_date").reset_index(drop=True)


def current_form(log: pd.DataFrame, season: int) -> pd.DataFrame:
    """Each team's form as of now (after its latest game) -> used to score upcoming games."""
    df = log.sort_values(["team_abbreviation", "game_date", "game_id"])
    rows = []
    for team, t in df.groupby("team_abbreviation"):
        last = t.tail(WINDOW)
        this_season = t[t["season"] == season]
        rows.append({
            "team": team,
            "team_name": t["team_display_name"].iloc[-1],
            "win_pct_last10": last["win"].mean(),
            "pt_diff_last10": last["pt_diff"].mean(),
            "pts_for_last10": last["team_score"].mean(),
            "pts_against_last10": last["opponent_team_score"].mean(),
            "season_win_pct": this_season["win"].mean() if len(this_season) else 0.5,
            "record": f"{int(this_season['win'].sum())}-{int(len(this_season) - this_season['win'].sum())}",
            "last_game": t["game_date"].iloc[-1],
        })
    return pd.DataFrame(rows).set_index("team")


def matchup_features(form: pd.DataFrame, home: str, away: str, game_date) -> dict:
    """Feature row for any home/away matchup on a given date."""
    h, a = form.loc[home], form.loc[away]
    game_date = pd.Timestamp(game_date)
    row = {f"diff_{f}": h[f] - a[f] for f in FORM}
    row["home_rest_days"] = float(np.clip((game_date - h["last_game"]).days, 0, 7))
    row["away_rest_days"] = float(np.clip((game_date - a["last_game"]).days, 0, 7))
    return row
