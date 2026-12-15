"""
visualization.py
================
Reusable Plotly figure factories for the Football Analytics dashboard.

All functions return ``plotly.graph_objects.Figure`` objects ready to be
rendered with ``st.plotly_chart()`` or exported as HTML/image.
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

logger = logging.getLogger(__name__)

# ── Theme constants ────────────────────────────────────────────────────────────
BG_DARK   = "#0e1117"
PAPER_BG  = "#161b22"
FONT_COL  = "#e6edf3"
GRID_COL  = "#21262d"
ACCENT    = "#00d4aa"

_layout_defaults = dict(
    paper_bgcolor=PAPER_BG,
    plot_bgcolor=BG_DARK,
    font=dict(color=FONT_COL, family="Inter, sans-serif"),
    margin=dict(l=40, r=40, t=60, b=40),
)

# Radar categories (display labels)
RADAR_CATS = ["Attack", "Defense", "Goalkeeper", "Discipline", "Passing"]
RADAR_COLS = ["attack_norm", "defense_norm", "gk_norm", "discipline_norm", "passing_norm"]


# ── Public API ─────────────────────────────────────────────────────────────────

def radar_chart(team_data: pd.Series, title: str) -> go.Figure:
    """Create a filled radar / spider chart for a single team.

    Parameters
    ----------
    team_data : pd.Series
        Row from the featured DataFrame (must contain the five ``*_norm`` cols).
    title : str
        Chart title (typically the team name).

    Returns
    -------
    go.Figure
    """
    values = [float(team_data.get(c, 50)) for c in RADAR_COLS]
    values_closed = values + [values[0]]
    cats_closed   = RADAR_CATS + [RADAR_CATS[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=cats_closed,
        fill="toself",
        name=title,
        line=dict(color=ACCENT, width=2),
        fillcolor=f"rgba(0,212,170,0.25)",
    ))
    fig.update_layout(
        **_layout_defaults,
        polar=dict(
            bgcolor=BG_DARK,
            radialaxis=dict(
                visible=True, range=[0, 100],
                gridcolor=GRID_COL, linecolor=GRID_COL,
                tickfont=dict(color=FONT_COL, size=9),
            ),
            angularaxis=dict(
                gridcolor=GRID_COL, linecolor=GRID_COL,
                tickfont=dict(color=FONT_COL, size=11),
            ),
        ),
        title=dict(text=title, x=0.5, font=dict(size=16, color=FONT_COL)),
        showlegend=False,
    )
    return fig


def comparison_radar(
    team1_data: pd.Series,
    team2_data: pd.Series,
    t1_name: str,
    t2_name: str,
) -> go.Figure:
    """Overlay radar chart comparing two teams.

    Parameters
    ----------
    team1_data, team2_data : pd.Series
        Rows from the featured DataFrame.
    t1_name, t2_name : str
        Team names used in the legend.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    for data, name, color, fill_color in [
        (team1_data, t1_name, "#00d4aa", "rgba(0,212,170,0.20)"),
        (team2_data, t2_name, "#ff6b6b", "rgba(255,107,107,0.20)"),
    ]:
        vals = [float(data.get(c, 50)) for c in RADAR_COLS] 
        vals_c = vals + [vals[0]]
        cats_c = RADAR_CATS + [RADAR_CATS[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals_c, theta=cats_c,
            fill="toself", name=name,
            line=dict(color=color, width=2),
            fillcolor=fill_color,
        ))

    fig.update_layout(
        **_layout_defaults,
        polar=dict(
            bgcolor=BG_DARK,
            radialaxis=dict(
                visible=True, range=[0, 100],
                gridcolor=GRID_COL, linecolor=GRID_COL,
                tickfont=dict(color=FONT_COL, size=9),
            ),
            angularaxis=dict(
                gridcolor=GRID_COL, linecolor=GRID_COL,
                tickfont=dict(color=FONT_COL, size=11),
            ),
        ),
        title=dict(text=f"{t1_name}  vs  {t2_name}", x=0.5,
                   font=dict(size=15, color=FONT_COL)),
        legend=dict(
            bgcolor=PAPER_BG, bordercolor=GRID_COL, borderwidth=1,
            font=dict(color=FONT_COL),
        ),
    )
    return fig


def bar_comparison(
    team1_data: pd.Series,
    team2_data: pd.Series,
    metrics: List[str],
    t1_name: str,
    t2_name: str,
) -> go.Figure:
    """Side-by-side grouped bar chart for two teams across *metrics*.

    Parameters
    ----------
    team1_data, team2_data : pd.Series
    metrics : list of str
        Column names to compare.
    t1_name, t2_name : str
        Team display names.

    Returns
    -------
    go.Figure
    """
    labels = [m.replace("_", " ").title() for m in metrics]
    v1 = [float(team1_data.get(m, 0)) for m in metrics]
    v2 = [float(team2_data.get(m, 0)) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Bar(name=t1_name, x=labels, y=v1,
                         marker_color="#00d4aa", opacity=0.85))
    fig.add_trace(go.Bar(name=t2_name, x=labels, y=v2,
                         marker_color="#ff6b6b", opacity=0.85))

    fig.update_layout(
        **_layout_defaults,
        barmode="group",
        title=dict(text=f"Metric Comparison: {t1_name} vs {t2_name}",
                   x=0.5, font=dict(size=15, color=FONT_COL)),
        xaxis=dict(gridcolor=GRID_COL, tickfont=dict(color=FONT_COL)),
        yaxis=dict(gridcolor=GRID_COL, tickfont=dict(color=FONT_COL)),
        legend=dict(bgcolor=PAPER_BG, bordercolor=GRID_COL, borderwidth=1,
                    font=dict(color=FONT_COL)),
    )
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Interactive Plotly correlation heatmap for key offensive/defensive features.

    Parameters
    ----------
    df : pd.DataFrame
        Featured DataFrame.

    Returns
    -------
    go.Figure
    """
    key_features = [
        "goals", "assists", "shots", "shots_on_target_pct", "possession",
        "goals_against", "gk_save_pct", "gk_clean_sheets", "cards_yellow",
        "fouls", "interceptions", "tackles_won", "goals_per90",
        "assists_per90", "points_per_game", "overall_rating",
    ]
    cols = [c for c in key_features if c in df.columns]
    corr = df[cols].corr().round(2)

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdYlGn",
        zmid=0,
        text=corr.values,
        texttemplate="%{text:.2f}",
        textfont=dict(size=9, color="white"),
        showscale=True,
        colorbar=dict(tickfont=dict(color=FONT_COL)),
    ))
    fig.update_layout(
        **_layout_defaults,
        title=dict(text="Correlation Heatmap — Key Features",
                   x=0.5, font=dict(size=15, color=FONT_COL)),
        xaxis=dict(tickangle=-45, tickfont=dict(color=FONT_COL, size=10)),
        yaxis=dict(tickfont=dict(color=FONT_COL, size=10)),
        height=550,
    )
    return fig


def cluster_scatter(df: pd.DataFrame) -> go.Figure:
    """PCA-based cluster scatter plot (uses pre-computed ``cluster_label``).

    If PCA coordinates are not stored in the DataFrame we recompute them on
    the fly from the normalised score columns.

    Parameters
    ----------
    df : pd.DataFrame
        Featured DataFrame with ``cluster_label`` column.

    Returns
    -------
    go.Figure
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    cluster_features = [
        "attack_norm", "defense_norm", "gk_norm", "discipline_norm",
        "passing_norm", "possession", "goals_against", "shots_on_target_pct",
    ]
    available = [c for c in cluster_features if c in df.columns]
    X = df[available].fillna(0).values

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_s)

    plot_df = pd.DataFrame({
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Team": df["team"].tolist(),
        "Cluster": df["cluster_label"].fillna("Unknown").tolist(),
        "Rating": df["overall_rating"].tolist() if "overall_rating" in df.columns else [0]*len(df),
    })

    color_map = {
        "Possession Teams": "#00d4aa",
        "Attack Teams":     "#ff6b6b",
        "Defensive Teams":  "#4ecdc4",
        "Balanced Teams":   "#ffd700",
        "Unknown":          "#888",
    }

    fig = go.Figure()
    for cluster, color in color_map.items():
        sub = plot_df[plot_df["Cluster"] == cluster]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["PC1"], y=sub["PC2"],
            mode="markers+text",
            text=sub["Team"],
            textposition="top center",
            textfont=dict(size=8, color=FONT_COL),
            name=cluster,
            marker=dict(color=color, size=10, opacity=0.85,
                        line=dict(color="#333", width=0.8)),
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"Cluster: {cluster}<br>"
                "PC1: %{x:.2f}<br>PC2: %{y:.2f}<extra></extra>"
            ),
        ))

    var1 = pca.explained_variance_ratio_[0] * 100
    var2 = pca.explained_variance_ratio_[1] * 100
    fig.update_layout(
        **_layout_defaults,
        title=dict(text="Team Clusters — PCA Projection", x=0.5,
                   font=dict(size=15, color=FONT_COL)),
        xaxis=dict(title=f"PC1 ({var1:.1f}% var)", gridcolor=GRID_COL,
                   tickfont=dict(color=FONT_COL)),
        yaxis=dict(title=f"PC2 ({var2:.1f}% var)", gridcolor=GRID_COL,
                   tickfont=dict(color=FONT_COL)),
        legend=dict(bgcolor=PAPER_BG, bordercolor=GRID_COL, borderwidth=1,
                    font=dict(color=FONT_COL)),
        height=550,
    )
    return fig
