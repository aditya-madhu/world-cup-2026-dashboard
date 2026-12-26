# World Cup 2026 · Football Analytics

Explore how 48 national teams performed across 104 matches and 308 goals. Rank teams by tournament totals or by output per 90 minutes, then compare the numbers behind their ratings.

[Open the live dashboard](https://worldcup2026.streamlit.app/)

![World Cup dashboard showing tournament totals, the ranking controls, and the overall leaderboard](docs/dashboard.jpg)

## Try a comparison

Open **Compare Teams** and choose **Spain** and **England**. England scored more credited goals (20 to 13), while Spain kept seven clean sheets to England’s two. Their overall ratings finished at **85.3** and **63.1**. The radar chart shows where the teams differ, and **Key Metric Deltas** gives the size of each difference.

| Page | What you can explore |
| --- | --- |
| Home | Rank every team across seven categories. Per-90 rankings use actual minutes played, including extra time. |
| Team Explorer | Inspect one team’s scores, tournament averages and underlying statistics. |
| Compare Teams | Compare two teams with radar charts, score bars and metric differences. |
| Analytics | Explore correlations, distributions, model feature importance and four playing-style clusters. |
| ML Predictor | Adjust team statistics and see the estimated probability of reaching 1.5 points per game. |

## Run locally

Use Python 3.12. From an activated virtual environment in the project folder, run

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open [the dashboard](http://localhost:8501). The repository includes the featured dataset and trained model, so the dashboard starts without a notebook run, API key or separate backend.

## Data and scoring

The [source CSV](data/teams.csv) has one row per team. The build checks the distribution of games played and reconciles credited goals plus own goals with the tournament total. Goalkeeper penalty save percentages stay blank when the rate is undefined. Data source: [FIFA World Cup 2026 Team Data on Kaggle](https://www.kaggle.com/datasets/swaptr/fifa-wc-2026-teams).

The overall rating weights attack **30%**, defense **25%**, goalkeeping **20%**, discipline **15%** and passing **10%**. Each component is scaled across the 48 teams. Clean sheets and goals conceded contribute to both defense and goalkeeping. The passing score combines possession and shot accuracy. [Scoring implementation](src/features.py)

The bundled random forest classifies teams using their completed tournament statistics. It achieved **0.844 weighted F1** in five-fold stratified cross-validation on 48 teams. This measures retrospective classification within one tournament.

## Rebuild and test

Install the extra dependencies to regenerate the cleaned and featured tables, figures, clusters and model, or to run the optional FastAPI backend.

```sh
python -m pip install -r requirements-dev.txt
python -m src.build
python -m unittest discover -s tests -v
python -m uvicorn src.api:app --port 8000
```

Explore the [interactive API documentation](http://localhost:8000/docs) or request [per-90 rankings](http://localhost:8000/rankings?basis=per90). The [notebooks](notebooks/) walk through the same pipeline in four stages.

### Compare the same teams through the API

Keep Uvicorn running and open [Spain vs England](http://localhost:8000/compare?team1=Spain&team2=England) to inspect the comparison as JSON. Get other team names from [the teams endpoint](http://localhost:8000/teams). In a second terminal, let curl encode spaces in the names for you.

```sh
curl -G "http://localhost:8000/compare" --data-urlencode "team1=Spain" --data-urlencode "team2=England"
```

In Windows PowerShell, use `curl.exe`. The API runs on port 8000 independently of the Streamlit dashboard on port 8501.

## Streamlit Community Cloud

Deploy branch `main` with `streamlit_app.py` as the entrypoint and Python 3.12. The root requirements file installs the dashboard dependencies. Training and API dependencies are optional. [Deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

