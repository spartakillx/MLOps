"""Project settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SNAPSHOT_DIR = ROOT / "data" / "snapshot"

# Online source: ESPN NBA data published by the SportsDataverse project on GitHub (updated daily)
BASE_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
TEAM_BOX_URL = BASE_URL + "/espn_nba_team_boxscores/team_box_{season}.csv"
SCHEDULE_URL = BASE_URL + "/espn_nba_schedules/nba_schedule_{season}.csv"

# Seasons are named by the year they end (2027 = the 2026-27 season)
TRAIN_SEASONS = [2024, 2025]        # used to compare candidate models
TEST_SEASON = 2026                  # hold-out season for model comparison
FINAL_TRAIN_SEASONS = [2024, 2025, 2026]  # final model is refit on all three
CURRENT_SEASON = 2027               # live season: predictions + monitoring

SEASON_TYPES = [2, 3]               # 2 = regular season, 3 = playoffs
WINDOW = 10                         # games in the "recent form" window

FEATURES = [
    "diff_win_pct_last10",
    "diff_pt_diff_last10",
    "diff_pts_for_last10",
    "diff_pts_against_last10",
    "diff_season_win_pct",
    "home_rest_days",
    "away_rest_days",
]
