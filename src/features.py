"""
features.py
===========
Feature engineering pipeline for the Football Analytics project.

All scores are computed from raw statistics already present in the cleaned
DataFrame.  Each function adds one or more new columns and returns the
modified DataFrame **without** overwriting existing columns.

Score Formulas
--------------
Attack Score    = goals + 0.5*assists + 0.2*shots + 2*goals_per_shot_on_target
Defense Score   = interceptions + tackles_won + gk_clean_sheets*3 - goals_against
GK Score        = gk_save_pct*0.4 + gk_clean_sheets*10 - gk_goals_against*2
Discipline Score= 100 - (cards_yellow*3 + cards_red*10 + fouls*0.5)
Passing Score   = shots_on_target_pct + possession
Overall Rating  = 0.30*attack_norm + 0.25*defense_norm + 0.20*gk_norm
                  + 0.15*discipline_norm + 0.10*passing_norm
  (component _norm values are first scaled 0–100 via Min-Max)
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


RANKING_METRICS = {
    "overall": "overall_rating", "attack": "attack_score", "defense": "defense_score",
    "goalkeeper": "gk_score", "possession": "possession", "passing": "passing_score",
    "discipline": "discipline_score",
}


def ranking_column(dimension: str, basis: str) -> str:
    column = RANKING_METRICS[dimension]
    if basis == "per90" and dimension not in {"passing", "possession"}:
        return f"{column}_per90"
    return column


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    """Return *col* from *df* or a zero series if absent."""
    return df[col] if col in df.columns else pd.Series(
        [default] * len(df), index=df.index, dtype=float
    )


def normalize_0_100(s: pd.Series) -> pd.Series:
    """Min-Max normalise *s* to the 0–100 range."""
    mn, mx = s.min(), s.max()
    if mx > mn:
        return ((s - mn) / (mx - mn) * 100).round(4)
    return pd.Series([50.0] * len(s), index=s.index)


# ── Score Functions ────────────────────────────────────────────────────────────

def compute_attack_score(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``attack_score`` column.

    Formula::

        attack_score = goals + 0.5*assists + 0.2*shots
                       + 2*goals_per_shot_on_target

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned football DataFrame.

    Returns
    -------
    pd.DataFrame
        Same DataFrame with ``attack_score`` column appended.
    """
    df = df.copy()
    df["attack_score"] = (
        _get(df, "goals")
        + 0.5 * _get(df, "assists")
        + 0.2 * _get(df, "shots")
        + 2.0 * _get(df, "goals_per_shot_on_target")
    ).round(4)
    logger.debug("attack_score computed.")
    return df


def compute_defense_score(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``defense_score`` column.

    Formula::

        defense_score = interceptions + tackles_won
                        + gk_clean_sheets*3 - goals_against

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df["defense_score"] = (
        _get(df, "interceptions")
        + _get(df, "tackles_won")
        + _get(df, "gk_clean_sheets") * 3
        - _get(df, "goals_against")
    ).round(4)
    logger.debug("defense_score computed.")
    return df


def compute_gk_score(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``gk_score`` column.

    Formula::

        gk_score = gk_save_pct*0.4 + gk_clean_sheets*10
                   - gk_goals_against*2

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df["gk_score"] = (
        _get(df, "gk_save_pct") * 0.4
        + _get(df, "gk_clean_sheets") * 10
        - _get(df, "gk_goals_against") * 2
    ).round(4)
    logger.debug("gk_score computed.")
    return df


def compute_discipline_score(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``discipline_score`` column.

    Formula::

        discipline_score = 100 - (cards_yellow*3 + cards_red*10 + fouls*0.5)

    A higher score means *more* disciplined.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df["discipline_score"] = (
        100
        - (_get(df, "cards_yellow") * 3
           + _get(df, "cards_red") * 10
           + _get(df, "fouls") * 0.5)
    ).round(4)
    logger.debug("discipline_score computed.")
    return df


def compute_passing_score(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``passing_score`` column.

    Formula::

        passing_score = shots_on_target_pct + possession

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df["passing_score"] = (
        _get(df, "shots_on_target_pct")
        + _get(df, "possession")
    ).round(4)
    logger.debug("passing_score computed.")
    return df


def compute_overall_rating(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalised component columns and ``overall_rating``.

    Requires that the raw score columns (``attack_score``, ``defense_score``,
    ``gk_score``, ``discipline_score``, ``passing_score``) already exist.
    Call :func:`add_all_features` to ensure correct ordering.

    Formula::

        overall_rating = 0.30*attack_norm + 0.25*defense_norm
                         + 0.20*gk_norm   + 0.15*discipline_norm
                         + 0.10*passing_norm

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    for raw_col, norm_col in [
        ("attack_score",     "attack_norm"),
        ("defense_score",    "defense_norm"),
        ("gk_score",         "gk_norm"),
        ("discipline_score", "discipline_norm"),
        ("passing_score",    "passing_norm"),
    ]:
        if raw_col in df.columns:
            df[norm_col] = normalize_0_100(df[raw_col])
        else:
            df[norm_col] = 50.0

    df["overall_rating"] = (
        0.30 * df["attack_norm"]
        + 0.25 * df["defense_norm"]
        + 0.20 * df["gk_norm"]
        + 0.15 * df["discipline_norm"]
        + 0.10 * df["passing_norm"]
    ).round(4)
    logger.debug("overall_rating computed.")
    return df


def _score_components(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature engineering pipeline.

    Applies (in order):
    1. :func:`compute_attack_score`
    2. :func:`compute_defense_score`
    3. :func:`compute_gk_score`
    4. :func:`compute_discipline_score`
    5. :func:`compute_passing_score`
    6. :func:`compute_overall_rating`

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned football DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with all engineered feature columns appended.
    """
    df = compute_attack_score(df)
    df = compute_defense_score(df)
    df = compute_gk_score(df)
    df = compute_discipline_score(df)
    df = compute_passing_score(df)
    df = compute_overall_rating(df)
    return df


def add_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Score tournament totals and, when minutes are available, per-90 output."""
    scored = _score_components(df)
    if "minutes" not in df:
        return scored
    if df["minutes"].isna().any() or (df["minutes"] <= 0).any():
        raise ValueError("Per-90 scores require positive minutes for every team.")
    counts = ["goals", "assists", "shots", "interceptions", "tackles_won",
              "gk_clean_sheets", "goals_against", "gk_goals_against",
              "cards_yellow", "cards_red", "fouls"]
    rates = df.copy()
    available = df.columns.intersection(counts)
    rates[available] = df[available].div(df["minutes"] / 90, axis=0)
    per90 = _score_components(rates)
    for col in ["attack_score", "defense_score", "gk_score", "discipline_score",
                "overall_rating"]:
        scored[f"{col}_per90"] = per90[col]
    return scored
