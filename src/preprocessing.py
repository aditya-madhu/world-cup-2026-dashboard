"""
preprocessing.py
================
Data loading and cleaning utilities for the Football Analytics project.

All functions are pure (no side-effects on module import) and fully
documented with type hints and docstrings.
"""

import logging
from pathlib import Path
from typing import Dict, Any

import pandas as pd

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
USELESS_COLS = [
    "pens_won", "pens_conceded", "pens_won_against", "pens_conceded_against",
    "cards_yellow_red", "cards_yellow_red_against",
    "minutes_per_game", "minutes_pct",
    "minutes_per_game_against", "minutes_pct_against",
]

GK_PEN_COLS = ["gk_pens_save_pct", "gk_pens_save_pct_against"]


# ── Public API ─────────────────────────────────────────────────────────────────

def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw teams CSV from *path* and return as a DataFrame.

    Parameters
    ----------
    path : str
        Filesystem path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame with all original columns.

    Raises
    ------
    FileNotFoundError
        If the CSV does not exist at *path*.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(p)
    logger.info("Loaded raw data: %s rows × %s cols from '%s'", *df.shape, path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps and return a fresh cleaned DataFrame.

    Constant or empty optional fields are omitted. Undefined goalkeeper
    penalty save rates stay missing in both raw and normalized measures.
    """
    df = df.rename(columns={"team_country": "country"}).copy()
    if df[["team", "country"]].isna().any().any() or df["team"].duplicated().any():
        raise ValueError("Team records require distinct names and country identifiers.")

    # Keep the identifier used by existing dashboard links and API clients.
    df["team"] = df["team"].replace({"Bosnia–Herz": "Bosnia & Herz."})
    df = df.drop(columns=[
        col for col in USELESS_COLS if col in df and df[col].nunique(dropna=False) <= 1
    ])
    numeric = df.drop(columns=["team", "country"]).apply(pd.to_numeric, errors="raise")
    required = numeric.drop(columns=GK_PEN_COLS, errors="ignore")
    missing = required.columns[required.isna().any()]
    if len(missing):
        raise ValueError(f"Missing team statistics: {', '.join(missing)}")
    span = numeric.max() - numeric.min()
    normalized = (numeric - numeric.min()).div(span.mask(span.eq(0), 1)).mul(100)
    df = pd.concat([df[["team", "country"]], numeric, normalized.round(4).add_suffix("_norm")], axis=1)
    logger.info("Cleaning complete. Shape: %s rows × %s cols", *df.shape)
    return df


def detect_outliers(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Detect outlier rows for a single numeric column using the IQR method.

    A value is flagged as an outlier if it lies outside
    ``[Q1 − 1.5·IQR, Q3 + 1.5·IQR]``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the column.
    col : str
        Column name to analyse.

    Returns
    -------
    dict with keys:
        * ``col``    – column name
        * ``lower``  – lower fence
        * ``upper``  – upper fence
        * ``count``  – number of outlier rows
        * ``teams``  – list of team names that are outliers
        * ``values`` – corresponding raw values

    Raises
    ------
    KeyError
        If *col* is not in *df*.
    ValueError
        If *col* is not numeric.
    """
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in DataFrame.")
    if not pd.api.types.is_numeric_dtype(df[col]):
        raise ValueError(f"Column '{col}' is not numeric.")

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    mask = (df[col] < lower) | (df[col] > upper)

    teams_col = "team" if "team" in df.columns else df.index
    return {
        "col": col,
        "lower": round(float(lower), 4),
        "upper": round(float(upper), 4),
        "count": int(mask.sum()),
        "teams": df.loc[mask, "team"].tolist() if "team" in df.columns else [],
        "values": df.loc[mask, col].tolist(),
    }


def validate_tournament(raw: pd.DataFrame) -> None:
    """Check team appearances and goal totals for the final 2026 tournament."""
    expected_games = {3: 16, 4: 16, 5: 8, 6: 4, 8: 4}
    if raw.team.nunique() != 48 or raw.games.value_counts().to_dict() != expected_games:
        raise ValueError('Expected all 48 teams and all 104 World Cup matches.')
    if raw.on_goals_for.sum() != raw.on_goals_against.sum():
        raise ValueError('Tournament goals for and goals against must balance.')
    if raw.on_goals_for.sum() != raw.goals.sum() + raw.own_goals.sum():
        raise ValueError('Credited goals and own goals must reconcile to the scorelines.')
