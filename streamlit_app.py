"""
streamlit_app.py
================
Football Analytics interactive dashboard.

Run from the football-analytics/ directory:
    streamlit run streamlit_app.py
"""

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib

from src.features import RANKING_METRICS, ranking_column
from src.visualization import (
    radar_chart, comparison_radar, bar_comparison,
    correlation_heatmap, cluster_scatter,
)
from src.utils import (
    get_strengths_weaknesses, team_summary_text,
    SCORE_DISPLAY,
)

# ── Config ────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚽ Football Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Data loading ──────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
DATA_FILE  = os.path.join(DATA_DIR, "featured_teams.csv")
MODEL_FILE = os.path.join(MODEL_DIR, "best_model.pkl")
FL_FILE    = os.path.join(MODEL_DIR, "feature_list.pkl")


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load the featured teams CSV with caching."""
    df = pd.read_csv(DATA_FILE)
    return df


@st.cache_resource
def load_model():
    """Load the trained ML model with caching."""
    if not os.path.exists(MODEL_FILE):
        return None, None
    model = joblib.load(MODEL_FILE)
    features = joblib.load(FL_FILE) if os.path.exists(FL_FILE) else []
    return model, features


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚽ Football Analytics")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "🔍 Team Explorer", "⚔️ Compare Teams", "📊 Analytics", "🤖 ML Predictor"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("FIFA World Cup 2026 · 48 Teams · 104 Matches")


# ── Load data ─────────────────────────────────────────────────────────────────
df = load_data()
model, feature_list = load_model()
all_teams = sorted(df["team"].tolist())


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ════════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("World Cup 2026")

    # KPI row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Teams",      f"{len(df)}")
    total_goals = int(df['on_goals_for'].sum())
    matches = df['games'].sum() / 2
    col2.metric("Avg Goals/Game", f"{total_goals / matches:.2f}")
    col3.metric("Avg Possession",   f"{df['possession'].mean():.1f}%")
    col4.metric("Avg GK Save %",    f"{df['gk_save_pct'].mean():.1f}%")
    col5.metric("Total Goals",      f"{total_goals}")

    st.markdown("---")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Team rankings")
        basis = st.radio("Ranking basis", ["Tournament totals", "Per 90 minutes"], horizontal=True)
        dimension = st.selectbox("Rank teams by", list(RANKING_METRICS), format_func=str.title)
        metric = ranking_column(dimension, "per90" if basis == "Per 90 minutes" else "total")
        ranked = df.sort_values([metric, "team"], ascending=[False, True])
        top10 = ranked.head(10)
        fig_top = go.Figure(go.Bar(
            x=top10[metric],
            y=top10["team"],
            orientation="h",
            marker=dict(
                color=top10[metric],
                colorscale="viridis",
                showscale=False,
            ),
            text=[f"{v:.1f}" for v in top10[metric]],
            textposition="outside",
            textfont=dict(color="white"),
        ))
        fig_top.update_layout(
            paper_bgcolor="#161b22", plot_bgcolor="#0e1117",
            font=dict(color="white"), height=380,
            xaxis=dict(gridcolor="#21262d", tickfont=dict(color="white")),
            yaxis=dict(tickfont=dict(color="white"), categoryorder="total ascending"),
            margin=dict(l=10, r=60, t=20, b=20),
        )
        st.plotly_chart(fig_top, width="stretch")

    with col_right:
        st.subheader("All teams")
        table = ranked[["team", "games", "minutes", metric]].reset_index(drop=True)
        table.columns = ["Team", "Games", "Minutes", dimension.title()]
        table.index += 1
        table.index.name = "Rank"
        st.dataframe(table, width="stretch", height=280)

        st.subheader("⚽ Playing Styles")
        if "cluster_label" in df.columns:
            cluster_counts = df["cluster_label"].value_counts()
            fig_pie = px.pie(
                names=cluster_counts.index,
                values=cluster_counts.values,
                color_discrete_sequence=["#00d4aa", "#ff6b6b", "#4ecdc4", "#ffd700"],
                hole=0.4,
            )
            fig_pie.update_layout(
                paper_bgcolor="#161b22", font=dict(color="white"),
                margin=dict(l=0, r=0, t=20, b=0), height=220,
                showlegend=True, legend=dict(font=dict(color="white"), bgcolor="#161b22"),
            )
            fig_pie.update_traces(textfont=dict(color="white"))
            st.plotly_chart(fig_pie, width="stretch")

    # Goals vs Conceded scatter
    st.markdown("---")
    st.subheader("⚡ Goals Scored vs Conceded")
    fig_scatter = px.scatter(
        df, x="goals", y="goals_against",
        color="points_per_game", size="overall_rating",
        hover_name="team",
        color_continuous_scale="RdYlGn",
        labels={"goals": "Goals Scored", "goals_against": "Goals Conceded",
                "points_per_game": "Points/Game"},
        size_max=25,
    )
    fig_scatter.update_layout(
        paper_bgcolor="#161b22", plot_bgcolor="#0e1117",
        font=dict(color="white"), height=420,
        xaxis=dict(gridcolor="#21262d", tickfont=dict(color="white")),
        yaxis=dict(gridcolor="#21262d", tickfont=dict(color="white")),
        coloraxis_colorbar=dict(tickfont=dict(color="white")),
    )
    st.plotly_chart(fig_scatter, width="stretch")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: TEAM EXPLORER
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Team Explorer":
    st.title("🔍 Team Explorer")

    selected_team = st.selectbox("Select a Team", all_teams)
    team_row = df[df["team"] == selected_team].iloc[0]

    st.markdown(f"### {selected_team}  —  *{team_row.get('country', '')}*")
    if "cluster_label" in df.columns:
        style = team_row.get("cluster_label", "Unknown")
        colour = {"Possession Teams": "🟢", "Attack Teams": "🔴",
                  "Defensive Teams": "🔵", "Balanced Teams": "🟡"}.get(style, "⚪")
        st.markdown(f"**Playing Style:** {colour} {style}")

    st.markdown("---")

    # KPI metrics
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Goals",          int(team_row.get("goals", 0)))
    c2.metric("Assists",        int(team_row.get("assists", 0)))
    c3.metric("Possession",     f"{team_row.get('possession', 0):.1f}%")
    c4.metric("GK Save %",      f"{team_row.get('gk_save_pct', 0):.1f}%")
    c5.metric("Yellow Cards",   int(team_row.get("cards_yellow", 0)))
    c6.metric("Overall Rating", f"{team_row.get('overall_rating', 0):.1f}")

    st.markdown("---")

    col_r, col_b = st.columns(2)

    with col_r:
        st.subheader("📡 Radar Chart")
        fig_radar = radar_chart(team_row, selected_team)
        st.plotly_chart(fig_radar, width="stretch")

    with col_b:
        st.subheader("📊 Score Components vs League Average")
        avg_row = df[list(SCORE_DISPLAY.keys())].mean()
        score_cols = ["attack_norm", "defense_norm", "gk_norm", "discipline_norm", "passing_norm"]
        score_cols = [c for c in score_cols if c in df.columns]
        team_vals  = [float(team_row.get(c, 0)) for c in score_cols]
        avg_vals   = [float(avg_row.get(c, 0)) for c in score_cols]
        labels     = [SCORE_DISPLAY.get(c, c) for c in score_cols]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(name=selected_team, x=labels, y=team_vals,
                                  marker_color="#00d4aa", opacity=0.9))
        fig_bar.add_trace(go.Bar(name="League Average", x=labels, y=avg_vals,
                                  marker_color="#555", opacity=0.7))
        fig_bar.update_layout(
            paper_bgcolor="#161b22", plot_bgcolor="#0e1117",
            font=dict(color="white"), barmode="group", height=380,
            xaxis=dict(tickfont=dict(color="white")),
            yaxis=dict(gridcolor="#21262d", tickfont=dict(color="white"), range=[0, 105]),
            legend=dict(font=dict(color="white"), bgcolor="#161b22"),
        )
        st.plotly_chart(fig_bar, width="stretch")

    # Strengths / Weaknesses
    st.markdown("---")
    strengths, weaknesses = get_strengths_weaknesses(team_row, df)
    c_s, c_w = st.columns(2)
    with c_s:
        st.subheader("💪 Strengths")
        if strengths:
            for s in strengths:
                st.markdown(f"✅ {s}")
        else:
            st.markdown("*No standout strengths identified.*")
    with c_w:
        st.subheader("⚠️ Areas to Improve")
        if weaknesses:
            for w in weaknesses:
                st.markdown(f"❌ {w}")
        else:
            st.markdown("*No significant weaknesses identified.*")

    # Written summary
    st.markdown("---")
    st.subheader("📝 Team Summary")
    st.markdown(team_summary_text(team_row, df))

    # Full stats expander
    with st.expander("📋 Full Statistics Table"):
        num_cols = df.select_dtypes(include=[float, int]).columns.tolist()
        display_df = team_row[num_cols].reset_index()
        display_df.columns = ["Metric", "Value"]
        display_df["Value"] = display_df["Value"].apply(
            lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
        )
        st.dataframe(display_df, width="stretch", hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: COMPARE TEAMS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "⚔️ Compare Teams":
    st.title("⚔️ Team Comparison")

    default_a = all_teams.index("France") if "France" in all_teams else 0
    default_b = all_teams.index("Germany") if "Germany" in all_teams else 1

    col_a, col_b = st.columns(2)
    with col_a:
        team_a = st.selectbox("Team A", all_teams, index=default_a, key="cmp_a")
    with col_b:
        team_b = st.selectbox("Team B", all_teams, index=default_b, key="cmp_b")

    if team_a == team_b:
        st.warning("Please select two different teams.")
        st.stop()

    row_a = df[df["team"] == team_a].iloc[0]
    row_b = df[df["team"] == team_b].iloc[0]

    st.markdown("---")

    # Radar overlay
    col_r, col_m = st.columns([1, 1])
    with col_r:
        st.subheader("📡 Radar Comparison")
        st.plotly_chart(comparison_radar(row_a, row_b, team_a, team_b), width="stretch")

    with col_m:
        st.subheader("📊 Score Bars")
        key_metrics = ["attack_norm", "defense_norm", "gk_norm", "discipline_norm", "passing_norm"]
        key_metrics = [m for m in key_metrics if m in df.columns]
        st.plotly_chart(bar_comparison(row_a, row_b, key_metrics, team_a, team_b),
                        width="stretch")

    # Metric deltas
    st.markdown("---")
    st.subheader("📈 Key Metric Deltas")
    compare_cols = ["goals", "assists", "possession", "shots_on_target_pct",
                    "gk_save_pct", "gk_clean_sheets", "cards_yellow",
                    "fouls", "overall_rating"]
    compare_cols = [c for c in compare_cols if c in df.columns]

    c_cols = st.columns(len(compare_cols))
    for col, metric in zip(c_cols, compare_cols):
        va = float(row_a.get(metric, 0))
        vb = float(row_b.get(metric, 0))
        label = metric.replace("_", " ").title()
        col.metric(label, f"{va:.1f}", f"{va - vb:+.1f} vs {team_b}")

    # Written comparison
    st.markdown("---")
    st.subheader("📝 Comparison Summary")
    a_leads, b_leads = [], []
    for metric in compare_cols:
        va = float(row_a.get(metric, 0))
        vb = float(row_b.get(metric, 0))
        # Lower is better for goals conceded, cards, fouls
        lower_better = metric in ["goals_against", "cards_yellow", "fouls"]
        if lower_better:
            if va < vb:   a_leads.append(metric.replace("_", " "))
            elif vb < va: b_leads.append(metric.replace("_", " "))
        else:
            if va > vb:   a_leads.append(metric.replace("_", " "))
            elif vb > va: b_leads.append(metric.replace("_", " "))

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown(f"**{team_a} is better in:**")
        for m in a_leads:
            st.markdown(f"✅ {m.title()}")
    with col_s2:
        st.markdown(f"**{team_b} is better in:**")
        for m in b_leads:
            st.markdown(f"✅ {m.title()}")

    winner = (
        team_a if float(row_a.get("overall_rating", 0)) > float(row_b.get("overall_rating", 0))
        else team_b
    )
    st.success(f"🏆 Based on Overall Rating, **{winner}** has the edge in this matchup.")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics":
    st.title("📊 Analytics")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔥 Correlation", "⚙️ Feature Importance", "🗂 Clusters", "📈 Distributions"]
    )

    with tab1:
        st.subheader("Correlation Heatmap")
        st.plotly_chart(correlation_heatmap(df), width="stretch")
        st.caption(
            "Positive correlations (green) indicate metrics that tend to rise together. "
            "Goals strongly correlate with points per game, as expected."
        )

    with tab2:
        st.subheader("Random Forest — Feature Importance")
        if model is not None and hasattr(model, "feature_importances_"):
            fi = pd.Series(model.feature_importances_, index=feature_list).sort_values()
            fig_fi = go.Figure(go.Bar(
                x=fi.values, y=fi.index, orientation="h",
                marker=dict(color=fi.values, colorscale="viridis", showscale=False),
                text=[f"{v:.3f}" for v in fi.values], textposition="outside",
                textfont=dict(color="white"),
            ))
            fig_fi.update_layout(
                paper_bgcolor="#161b22", plot_bgcolor="#0e1117",
                font=dict(color="white"), height=420,
                xaxis=dict(gridcolor="#21262d", tickfont=dict(color="white")),
                yaxis=dict(tickfont=dict(color="white")),
                margin=dict(l=10, r=70, t=30, b=30),
            )
            st.plotly_chart(fig_fi, width="stretch")
        else:
            # Show static image fallback
            img_path = os.path.join(DATA_DIR, "eda_plots", "ml_feature_importance.png")
            if os.path.exists(img_path):
                st.image(img_path, width="stretch")
            else:
                st.info("Model not loaded — feature importance unavailable.")

    with tab3:
        st.subheader("Team Clusters (KMeans k=4, PCA 2D)")
        if "cluster_label" in df.columns:
            st.plotly_chart(cluster_scatter(df), width="stretch")
            # Cluster table
            if st.checkbox("Show cluster assignments"):
                cluster_tbl = df[["team", "cluster_label", "overall_rating",
                                   "attack_norm", "defense_norm"]].sort_values("cluster_label")
                st.dataframe(cluster_tbl, width="stretch", hide_index=True)
        else:
            st.info("Cluster data not found in the dataset.")

    with tab4:
        st.subheader("Distribution Plots")
        dist_col = st.selectbox(
            "Select metric",
            ["goals", "possession", "shots", "gk_save_pct",
             "cards_yellow", "overall_rating", "attack_score", "defense_score"],
        )
        if dist_col in df.columns:
            fig_dist = px.histogram(
                df, x=dist_col, nbins=15, color_discrete_sequence=["#00d4aa"],
                title=f"Distribution of {dist_col.replace('_', ' ').title()}",
            )
            fig_dist.update_layout(
                paper_bgcolor="#161b22", plot_bgcolor="#0e1117",
                font=dict(color="white"), height=380,
                xaxis=dict(gridcolor="#21262d", tickfont=dict(color="white")),
                yaxis=dict(gridcolor="#21262d", tickfont=dict(color="white")),
            )
            st.plotly_chart(fig_dist, width="stretch")

            # Stats
            stats = df[dist_col].describe().round(3)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean",   f"{stats['mean']:.2f}")
            c2.metric("Median", f"{df[dist_col].median():.2f}")
            c3.metric("Std",    f"{stats['std']:.2f}")
            c4.metric("Max",    f"{stats['max']:.2f}")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: ML PREDICTOR
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Predictor":
    st.title("🤖 High Performer Predictor")
    st.markdown(
        "Adjust the sliders below to set a team's statistics and predict "
        "whether it would be classified as a **High Performer** "
        "(≥ 1.5 points per game)."
    )

    if model is None:
        st.error("Model not found. Please run the ML notebook first.")
        st.stop()

    features_used = feature_list or [
        "attack_norm", "defense_norm", "gk_norm", "discipline_norm", "passing_norm",
        "possession", "shots_on_target_pct", "goals_per90", "assists_per90",
        "gk_save_pct", "fouls", "interceptions",
    ]

    # Optional: pre-fill from a real team
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔄 Pre-fill from Team")
    prefill_team = st.sidebar.selectbox("Team", ["(Manual)"] + all_teams, key="prefill")
    if prefill_team != "(Manual)":
        prefill_row = df[df["team"] == prefill_team].iloc[0]
    else:
        prefill_row = None

    # Build sliders
    slider_cfg = {
        "attack_norm":        ("Attack Score (0-100)",       0.0, 100.0, 50.0),
        "defense_norm":       ("Defense Score (0-100)",      0.0, 100.0, 50.0),
        "gk_norm":            ("GK Score (0-100)",           0.0, 100.0, 50.0),
        "discipline_norm":    ("Discipline Score (0-100)",   0.0, 100.0, 50.0),
        "passing_norm":       ("Passing Score (0-100)",      0.0, 100.0, 50.0),
        "possession":         ("Possession (%)",            20.0,  80.0, 50.0),
        "shots_on_target_pct":("Shot Accuracy (%)",          0.0, 100.0, 40.0),
        "goals_per90":        ("Goals per 90 min",           0.0,   5.0,  1.5),
        "assists_per90":      ("Assists per 90 min",         0.0,   3.0,  0.8),
        "gk_save_pct":        ("GK Save %",                  0.0, 100.0, 70.0),
        "fouls":              ("Fouls Committed",            0.0,  60.0, 20.0),
        "interceptions":      ("Interceptions",              0.0,  60.0, 20.0),
    }

    col1, col2, col3 = st.columns(3)
    cols_cycle = [col1, col2, col3]
    input_values: dict = {}

    for i, feat in enumerate(features_used):
        if feat not in slider_cfg:
            continue
        label, mn, mx, dflt = slider_cfg[feat]
        default_val = float(prefill_row[feat]) if prefill_row is not None and feat in prefill_row.index else dflt
        mn = min(mn, float(df[feat].min()))
        mx = max(mx, float(df[feat].max()))
        with cols_cycle[i % 3]:
            input_values[feat] = st.slider(label, min_value=mn, max_value=mx,
                                           value=default_val, step=0.5, key=f"sl_{feat}")

    st.markdown("---")

    if st.button("🔮 Predict", type="primary", width="stretch"):
        X_input = pd.DataFrame([input_values], columns=features_used)
        pred = int(model.predict(X_input)[0])
        prob = (
            float(model.predict_proba(X_input)[0, 1])
            if hasattr(model, "predict_proba") else float(pred)
        )

        col_pred, col_prob = st.columns(2)
        with col_pred:
            if pred == 1:
                st.success(f"### 🏆 High Performer\n\nProbability: **{prob*100:.1f}%**")
            else:
                st.warning(f"### 📉 Low Performer\n\nProbability: **{(1-prob)*100:.1f}%**")

        with col_prob:
            # Gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "High Performer Probability", "font": {"color": "white"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "white"},
                    "bar":  {"color": "#00d4aa" if pred == 1 else "#ff6b6b"},
                    "bgcolor": "#161b22",
                    "steps": [
                        {"range": [0,   50], "color": "#2d0e0e"},
                        {"range": [50, 100], "color": "#0e2d1f"},
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 3},
                        "thickness": 0.75, "value": 50,
                    },
                },
                number={"suffix": "%", "font": {"color": "white"}},
            ))
            fig_gauge.update_layout(
                paper_bgcolor="#161b22", font=dict(color="white"), height=280,
                margin=dict(l=30, r=30, t=40, b=20),
            )
            st.plotly_chart(fig_gauge, width="stretch")
