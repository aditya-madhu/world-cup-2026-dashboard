"""
api.py
======
FastAPI backend for the Football Analytics project.

Run from the football-analytics/ directory:
    uvicorn src.api:app --reload --port 8000

API documentation is auto-generated at:
    http://localhost:8000/docs   (Swagger UI)
    http://localhost:8000/redoc  (ReDoc)
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .features import RANKING_METRICS, ranking_column

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Paths (relative to src/ directory) ───────────────────────────────────────
_HERE       = Path(__file__).parent
DATA_FILE   = _HERE / ".." / "data" / "featured_teams.csv"
MODEL_FILE  = _HERE / ".." / "models" / "best_model.pkl"
FL_FILE     = _HERE / ".." / "models" / "feature_list.pkl"


# ── App initialisation ────────────────────────────────────────────────────────
app = FastAPI(
    title="Football Analytics API",
    description=(
        "REST API providing team statistics, rankings, comparisons, "
        "and ML predictions for the international tournament dataset."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup: load data & model ────────────────────────────────────────────────
_df: pd.DataFrame | None = None
_model: Any = None
_feature_list: List[str] = []


@app.on_event("startup")
async def startup_event() -> None:
    """Load the dataset and the trained model on server start."""
    global _df, _model, _feature_list

    if DATA_FILE.exists():
        _df = pd.read_csv(DATA_FILE)
        logger.info("Dataset loaded: %d rows × %d cols", *_df.shape)
    else:
        logger.warning("Dataset not found at %s — endpoints will return 503.", DATA_FILE)

    if MODEL_FILE.exists():
        _model = joblib.load(MODEL_FILE)
        logger.info("Model loaded: %s", type(_model).__name__)
    else:
        logger.warning("Model not found at %s.", MODEL_FILE)

    if FL_FILE.exists():
        _feature_list = joblib.load(FL_FILE)
        logger.info("Feature list loaded: %s", _feature_list)


def _require_data() -> pd.DataFrame:
    """Return the global DataFrame or raise 503 if not loaded."""
    if _df is None:
        raise HTTPException(status_code=503, detail="Dataset not available.")
    return _df


def _team_row(df: pd.DataFrame, team_name: str) -> pd.Series:
    """Return the row for *team_name* or raise 404."""
    mask = df["team"].str.lower() == team_name.strip().lower()
    if not mask.any():
        raise HTTPException(
            status_code=404,
            detail=f"Team '{team_name}' not found. "
                   f"Available teams: {sorted(df['team'].tolist())}",
        )
    return df[mask].iloc[0]


def _to_dict(row: pd.Series) -> Dict[str, Any]:
    """Convert a DataFrame row to a JSON-serialisable dict."""
    return {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}


# ════════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════════════════════════

@app.get("/", tags=["Root"])
async def root() -> Dict[str, str]:
    """Health check endpoint."""
    return {
        "status": "ok",
        "message": "Football Analytics API is running.",
        "docs": "/docs",
    }


@app.get("/teams", tags=["Teams"], summary="List all teams")
async def get_teams() -> List[Dict[str, Any]]:
    """Return a summary record for every team in the dataset."""
    df = _require_data()
    key_cols = [
        "team", "country", "games", "goals", "assists", "possession",
        "gk_save_pct", "cards_yellow", "points_per_game",
        "overall_rating", "cluster_label",
    ]
    key_cols = [c for c in key_cols if c in df.columns]
    return df[key_cols].fillna(0).to_dict(orient="records")


@app.get("/team/{team_name}", tags=["Teams"], summary="Full stats for one team")
async def get_team(team_name: str) -> Dict[str, Any]:
    """Return all statistics for a single team (case-insensitive name match)."""
    df = _require_data()
    return _to_dict(_team_row(df, team_name))


@app.get("/rankings", tags=["Rankings"], summary="All ranking tables")
async def get_rankings(basis: Literal["total", "per90"] = "total") -> Dict[str, List[Dict[str, Any]]]:
    """Return the top-10 rankings for every scoring dimension."""
    df = _require_data()

    def _rank(col: str, n: int = 10) -> List[Dict]:
        return (
            df[["team", col]]
            .sort_values([col, "team"], ascending=[False, True])
            .head(n)
            .assign(rank=lambda rows: range(1, len(rows) + 1))
            .fillna(0)
            .to_dict(orient="records")
        )

    return {name: _rank(ranking_column(name, basis)) for name in RANKING_METRICS}


@app.get("/attack", tags=["Rankings"], summary="Top 10 attack teams")
async def get_attack() -> List[Dict[str, Any]]:
    """Return top 10 teams by attack score."""
    df = _require_data()
    cols = ["team", "goals", "assists", "shots", "attack_score"]
    cols = [c for c in cols if c in df.columns]
    return (
        df[cols].sort_values("attack_score", ascending=False)
        .head(10).fillna(0).to_dict(orient="records")
    )


@app.get("/defense", tags=["Rankings"], summary="Top 10 defensive teams")
async def get_defense() -> List[Dict[str, Any]]:
    """Return top 10 teams by defense score."""
    df = _require_data()
    cols = ["team", "goals_against", "interceptions", "tackles_won", "defense_score"]
    cols = [c for c in cols if c in df.columns]
    return (
        df[cols].sort_values("defense_score", ascending=False)
        .head(10).fillna(0).to_dict(orient="records")
    )


@app.get("/goalkeeper", tags=["Rankings"], summary="Top 10 GK teams")
async def get_goalkeeper() -> List[Dict[str, Any]]:
    """Return top 10 teams by goalkeeper score."""
    df = _require_data()
    cols = ["team", "gk_save_pct", "gk_clean_sheets", "gk_goals_against", "gk_score"]
    cols = [c for c in cols if c in df.columns]
    return (
        df[cols].sort_values("gk_score", ascending=False)
        .head(10).fillna(0).to_dict(orient="records")
    )


@app.get("/compare", tags=["Analysis"], summary="Compare two teams")
async def compare_teams(
    team1: str = Query(..., description="First team name"),
    team2: str = Query(..., description="Second team name"),
) -> Dict[str, Any]:
    """Compare two teams side-by-side on all key metrics."""
    df = _require_data()
    row1 = _team_row(df, team1)
    row2 = _team_row(df, team2)

    compare_metrics = [
        "goals", "assists", "possession", "shots_on_target_pct",
        "gk_save_pct", "gk_clean_sheets", "cards_yellow", "fouls",
        "overall_rating", "attack_score", "defense_score", "gk_score",
        "discipline_score", "passing_score",
    ]
    compare_metrics = [m for m in compare_metrics if m in df.columns]

    comparison: Dict[str, Any] = {}
    for metric in compare_metrics:
        v1 = float(row1.get(metric, 0))
        v2 = float(row2.get(metric, 0))
        comparison[metric] = {
            team1: round(v1, 4),
            team2: round(v2, 4),
            "diff": round(v1 - v2, 4),
            "winner": team1 if v1 > v2 else (team2 if v2 > v1 else "tie"),
        }

    overall1 = float(row1.get("overall_rating", 0))
    overall2 = float(row2.get("overall_rating", 0))

    return {
        "team1": team1,
        "team2": team2,
        "comparison": comparison,
        "overall_winner": team1 if overall1 > overall2 else (team2 if overall2 > overall1 else "tie"),
        "team1_cluster": row1.get("cluster_label", "N/A"),
        "team2_cluster": row2.get("cluster_label", "N/A"),
    }


@app.get("/predict", tags=["ML"], summary="Predict high-performer probability")
async def predict(
    team_name: str = Query(..., description="Team name to run prediction for"),
) -> Dict[str, Any]:
    """Run the trained ML classifier on a team's features.

    Returns the binary prediction (0/1), probability, and label.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="ML model not loaded.")

    df = _require_data()
    row = _team_row(df, team_name)

    features = _feature_list or [
        "attack_norm", "defense_norm", "gk_norm", "discipline_norm", "passing_norm",
        "possession", "shots_on_target_pct", "goals_per90", "assists_per90",
        "gk_save_pct", "fouls", "interceptions",
    ]
    X = df.loc[[row.name], features]

    pred = int(_model.predict(X)[0])
    prob = (
        float(_model.predict_proba(X)[0, 1])
        if hasattr(_model, "predict_proba") else float(pred)
    )

    return {
        "team": team_name,
        "prediction":  pred,
        "probability": round(prob, 4),
        "label":       "High Performer" if pred == 1 else "Low Performer",
        "points_per_game": float(row.get("points_per_game", 0)),
        "actual_label": (
            "High Performer" if float(row.get("points_per_game", 0)) >= 1.5
            else "Low Performer"
        ),
    }


@app.get("/clusters", tags=["Analysis"], summary="Cluster assignments")
async def get_clusters() -> List[Dict[str, Any]]:
    """Return cluster assignments for all teams."""
    df = _require_data()
    cols = ["team", "cluster", "cluster_label", "overall_rating",
            "attack_norm", "defense_norm", "gk_norm", "possession"]
    cols = [c for c in cols if c in df.columns]
    return df[cols].fillna(0).sort_values("cluster_label").to_dict(orient="records")
