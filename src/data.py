"""Data ingestion: download team box scores and schedules from the online source."""
import pandas as pd

from src.config import TEAM_BOX_URL, SCHEDULE_URL, SNAPSHOT_DIR, SEASON_TYPES

BOX_COLS = ["game_id", "season", "season_type", "game_date", "team_abbreviation",
            "team_display_name", "team_home_away", "team_score", "opponent_team_abbreviation",
            "opponent_team_score", "team_winner"]
SCHED_COLS = ["game_id", "season", "season_type", "game_date", "start_date", "status_type_completed",
              "home_abbreviation", "home_display_name", "away_abbreviation", "away_display_name"]


def _clean_box(df: pd.DataFrame) -> pd.DataFrame:
    df = df[BOX_COLS].copy()
    df = df[df["season_type"].isin(SEASON_TYPES)]
    df = df.dropna(subset=["team_score", "opponent_team_score"])
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["team_winner"] = df["team_winner"].astype(str).str.lower().eq("true")
    return df


def load_team_box(season: int, online: bool = True) -> pd.DataFrame:
    """One row per team per completed game. Tries the online source, then the local snapshot."""
    if online:
        try:
            return _clean_box(pd.read_csv(TEAM_BOX_URL.format(season=season), usecols=BOX_COLS))
        except Exception:
            pass
    return _clean_box(pd.read_csv(SNAPSHOT_DIR / f"team_box_{season}.csv"))


def load_schedule(season: int, online: bool = True) -> pd.DataFrame:
    """Full season schedule, including games not played yet."""
    if online:
        try:
            df = pd.read_csv(SCHEDULE_URL.format(season=season), usecols=SCHED_COLS)
        except Exception:
            df = pd.read_csv(SNAPSHOT_DIR / f"schedule_{season}.csv")
    else:
        df = pd.read_csv(SNAPSHOT_DIR / f"schedule_{season}.csv")
    df = df[df["season_type"].isin(SEASON_TYPES)].copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["status_type_completed"] = df["status_type_completed"].astype(str).str.lower().eq("true")
    return df


def save_snapshot(seasons, schedule_season) -> None:
    """Save a trimmed local copy so the app still works if the online source is down."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for s in seasons:
        pd.read_csv(TEAM_BOX_URL.format(season=s), usecols=BOX_COLS).to_csv(SNAPSHOT_DIR / f"team_box_{s}.csv", index=False)
    pd.read_csv(SCHEDULE_URL.format(season=schedule_season), usecols=SCHED_COLS).to_csv(
        SNAPSHOT_DIR / f"schedule_{schedule_season}.csv", index=False)
