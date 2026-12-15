"""
utils.py
========
General-purpose helper utilities for the Football Analytics project.
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Threshold to classify a metric as a "strength" or "weakness"
STRENGTH_THRESHOLD  = 0.65  # 65th percentile and above
WEAKNESS_THRESHOLD  = 0.35  # 35th percentile and below

# Readable display names for score columns
SCORE_DISPLAY = {
    "attack_norm":     "Attack",
    "defense_norm":    "Defense",
    "gk_norm":         "Goalkeeper",
    "discipline_norm": "Discipline",
    "passing_norm":    "Passing",
    "overall_rating":  "Overall Rating",
}


# ── Public API ─────────────────────────────────────────────────────────────────

def normalize_series(s: pd.Series) -> pd.Series:
    """Min-Max normalise *s* to the range 0–100.

    Parameters
    ----------
    s : pd.Series
        Numeric series to normalise.

    Returns
    -------
    pd.Series
        Normalised series with values in [0, 100], rounded to 4 decimal places.
        Returns a constant-50 series if the range is zero.
    """
    mn, mx = s.min(), s.max()
    if mx > mn:
        return ((s - mn) / (mx - mn) * 100).round(4)
    return pd.Series([50.0] * len(s), index=s.index)


def get_strengths_weaknesses(
    team_row: pd.Series,
    df: pd.DataFrame,
    metrics: List[str] | None = None,
) -> Tuple[List[str], List[str]]:
    """Identify a team's strengths and weaknesses relative to the full dataset.

    A metric is a **strength** if the team's normalised value is at or above
    the 65th percentile of all teams; a **weakness** if at or below the 35th.

    Parameters
    ----------
    team_row : pd.Series
        Single row (team) from the featured DataFrame.
    df : pd.DataFrame
        Full featured DataFrame used to compute percentile ranks.
    metrics : list of str, optional
        Columns to evaluate. Defaults to the five normalised score columns.

    Returns
    -------
    strengths : list of str
        Human-readable strength labels, e.g. ``"Attack (92.3)"``
    weaknesses : list of str
        Human-readable weakness labels.
    """
    metrics = metrics or list(SCORE_DISPLAY.keys())
    metrics = [m for m in metrics if m in df.columns and m in team_row.index]

    strengths:  List[str] = []
    weaknesses: List[str] = []

    for col in metrics:
        val = team_row[col]
        pct = (df[col] <= val).mean()          # fraction of teams at or below
        label = SCORE_DISPLAY.get(col, col.replace("_", " ").title())

        if pct >= STRENGTH_THRESHOLD:
            strengths.append(f"{label} ({val:.1f})")
        elif pct <= WEAKNESS_THRESHOLD:
            weaknesses.append(f"{label} ({val:.1f})")

    return strengths, weaknesses


def format_rankings_table(df: pd.DataFrame, col: str, n: int = 10) -> pd.DataFrame:
    """Return a ranked, styled DataFrame slice.

    Parameters
    ----------
    df : pd.DataFrame
        Featured DataFrame.
    col : str
        Column to rank by (descending).
    n : int
        Number of rows to return.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``["Rank", "Team", col]`` and integer rank column.
    """
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not in DataFrame.")

    out = (
        df[["team", col]]
        .sort_values(col, ascending=False)
        .head(n)
        .copy()
        .reset_index(drop=True)
    )
    out.insert(0, "Rank", range(1, len(out) + 1))
    out.rename(columns={"team": "Team", col: col.replace("_", " ").title()}, inplace=True)
    return out


def team_summary_text(team_row: pd.Series, df: pd.DataFrame) -> str:
    """Generate a short written summary paragraph for a team.

    Parameters
    ----------
    team_row : pd.Series
        Single row from the featured DataFrame.
    df : pd.DataFrame
        Full DataFrame (used for percentile comparisons).

    Returns
    -------
    str
        2–4 sentence human-readable summary.
    """
    name = team_row.get("team", "This team")
    country = team_row.get("country", "")
    goals = int(team_row.get("goals", 0))
    goals_against = int(team_row.get("goals_against", 0))
    possession = float(team_row.get("possession", 0))
    rating = float(team_row.get("overall_rating", 0))
    cluster = team_row.get("cluster_label", "N/A")

    # Percentile rank in overall rating
    pct_rating = (df["overall_rating"] <= rating).mean() * 100 if "overall_rating" in df.columns else 50

    strengths, weaknesses = get_strengths_weaknesses(team_row, df)

    summary = (
        f"**{name}** ({country}) ranks in the top **{100 - pct_rating:.0f}%** of teams "
        f"with an overall rating of **{rating:.1f}/100**. "
        f"They scored **{goals}** goals and conceded **{goals_against}**, "
        f"with an average possession of **{possession:.1f}%**. "
        f"Their playing style is classified as *{cluster}*."
    )

    if strengths:
        summary += f"  \n**Key strengths:** {', '.join(strengths)}."
    if weaknesses:
        summary += f"  \n**Areas to improve:** {', '.join(weaknesses)}."

    return summary
