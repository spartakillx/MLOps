# 🏀 NBA Game Outcome Predictor

A Streamlit app that predicts the probability that each team wins an upcoming NBA game. It's built for basketball fans with no technical background: open the app, see this week's games, or build any matchup.

**Team member:** Aditya Sudarsan Anand

## App pages
| Page | What it shows |
|---|---|
| **Predictions** | Win chances for every game in the next 1–14 days, plus a matchup builder for any two teams |
| **Model Monitoring** | Accuracy, Brier score and log loss on this season's completed games vs. the benchmark; accuracy by week; calibration; data drift (PSI) per input; recent predictions |
| **How It Works** | Plain-language explanation, the process map, and the model comparison |

## Project structure
```
app.py                  entry point (streamlit run app.py)
views/                  the three app pages
src/config.py           settings: data URLs, seasons, features
src/data.py             data ingestion from the online source (+ local fallback)
src/features.py         pre-game features for every game
src/train.py            trains and compares models, saves the chosen one
src/app_utils.py        cached loaders and drift calculation used by the app
models/                 model repository: model.joblib, model_card.json, model_comparison.csv
data/snapshot/          trimmed copy of the data, used if the online source is down
notebooks/eda.ipynb     exploratory data analysis
docs/process_map.png    process diagram (source: docs/process_map.dot)
Dockerfile              container for the app
.github/workflows/      weekly job that refreshes the data snapshot
```

## 1. Process map
![Process map](docs/process_map.png)

## 2. Data source
ESPN NBA team box scores and schedules, published daily as CSV files by the [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data) project on GitHub. The app downloads the current season directly from this source and caches it for 6 hours. `src/train.py` downloads past seasons for training.

## 3. EDA (`notebooks/eda.ipynb`)
- The home team wins about 55% of games (2024–2026), so the classes are fairly balanced.
- Recent form matters: when the home team's last-10 win % is more than 40 points better than the away team's, it wins 81% of the time; when it is 40 points worse, it wins 28%.
- The inputs most correlated with a home win are average point margin over the last 10 games (r = 0.34), season win % (0.33) and last-10 win % (0.30). Rest days matter only a little.

## 4. Model
**Inputs** (home team minus away team, all measured before the game): win % and average margin over the last 10 games, points scored and allowed over the last 10 games, and season win %. Also each team's rest days.

**Target:** home team wins (1) or loses (0).

**Comparison:** trained on 2024 and 2025, tested on the 2026 season (1,318 games the models never saw).

| Model | Accuracy | Log loss | Brier | AUC |
|---|---|---|---|---|
| Baseline: home team always wins | 55.5% | 0.687 | 0.247 | 0.500 |
| Baseline: better last-10 record wins | 64.0% | 0.652 | 0.230 | 0.653 |
| **Logistic regression (chosen)** | **66.7%** | **0.609** | **0.210** | **0.726** |
| Random forest | 66.5% | 0.606 | 0.210 | 0.726 |

Both models beat the baselines. The random forest was no better than logistic regression, so the simpler, more explainable model was kept. The final model was refit on all 2024–2026 games (3,932).

**Model repository:** each trained model is saved in `models/` with a model card (version, date, training seasons, test metrics, feature distributions), and every version is tracked in git. With MLflow installed, `src/train.py` also logs every candidate as an MLflow run and registers the final model as `nba-game-predictor`.

## 5. Production
**Run locally**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Deploy on Streamlit Community Cloud**
1. Push this folder to a GitHub repository.
2. Go to share.streamlit.io, choose **Create app**, and pick the repository, branch `main`, and main file `app.py`.
3. Click **Deploy**. You get a public link to share with users.

**Docker**
```bash
docker build -t nba-predictor .
docker run -p 8501:8501 nba-predictor
```
Then open http://localhost:8501.

**Retrain the model** (for example, in the off-season or when monitoring raises an alert)
```bash
pip install -r requirements-dev.txt
python -m src.train --snapshot   # downloads data, compares models, saves the new version
mlflow ui --backend-store-uri sqlite:///mlflow.db   # optional: view the runs
```
To start a new season, update `CURRENT_SEASON` and the season lists in `src/config.py`.

## 6. Model monitoring
The **Model Monitoring** page scores every completed game this season. None of these games were used in training, so it is a true out-of-sample check.
- **Performance:** accuracy, Brier score and log loss vs. the 2026 benchmark, with an alert if accuracy falls more than 5 points below it.
- **Accuracy by week:** a trend chart against the benchmark line.
- **Calibration:** whether a 70% prediction really wins about 70% of the time.
- **Data drift:** a population stability index for each input. Below 0.10 is stable, 0.10–0.25 means watch, and above 0.25 means drift, so retrain.

When this was built (December 14, 2026), the model was 64.9% accurate on 370 games of the 2026–27 season, within 2 points of the benchmark.
