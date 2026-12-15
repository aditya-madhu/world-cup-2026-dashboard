"""Generate tournament figures and team playing-style clusters."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def plot_eda(df: pd.DataFrame, plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    # ── Colour palette ─────────────────────────────────────────────────────────────
    PALETTE = 'viridis'
    BG      = '#0e1117'
    ACCENT  = '#00d4aa'
    plt.rcParams.update({
        'figure.facecolor': BG, 'axes.facecolor': BG,
        'axes.edgecolor': '#444', 'axes.labelcolor': 'white',
        'xtick.color': 'white', 'ytick.color': 'white',
        'text.color': 'white', 'grid.color': '#333',
        'figure.dpi': 150
    })

    # ─── 1. Top 10 Teams by Goals ─────────────────────────────────────────────────
    top10_goals = df.nlargest(10, 'goals')[['team', 'goals']].sort_values('goals')
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, 10))
    bars = ax.barh(top10_goals['team'], top10_goals['goals'], color=colors, edgecolor='#222')
    ax.set_xlabel('Goals Scored', fontsize=12)
    ax.set_title('Top 10 Teams by Goals Scored', fontsize=14, fontweight='bold', pad=15)
    for bar, val in zip(bars, top10_goals['goals']):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                f'{val:.0f}', va='center', fontsize=9, color='white')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/01_top10_goals.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 1 saved")

    # ─── 2. Goals Scored vs Goals Conceded Scatter ───────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 8))
    sc = ax.scatter(df['goals'], df['goals_against'], c=df['points_per_game'],
                    cmap='RdYlGn', s=80, alpha=0.85, edgecolors='#555', linewidths=0.5)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('Points per Game', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
    ax.set_xlabel('Goals Scored', fontsize=12)
    ax.set_ylabel('Goals Conceded', fontsize=12)
    ax.set_title('Goals Scored vs Goals Conceded\n(colour = points per game)', fontsize=14, fontweight='bold', pad=15)
    for _, row in df.iterrows():
        ax.annotate(row['team'], (row['goals'], row['goals_against']),
                    fontsize=6, color='#ccc', alpha=0.8, ha='center', va='bottom')
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/02_goals_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 2 saved")

    # ─── 3. Possession Distribution Histogram ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df['possession'], bins=16, color=ACCENT, edgecolor='#222', alpha=0.85)
    ax.axvline(df['possession'].mean(), color='#ff6b6b', linestyle='--', lw=2, label=f"Mean: {df['possession'].mean():.1f}%")
    ax.axvline(df['possession'].median(), color='#ffd700', linestyle=':', lw=2, label=f"Median: {df['possession'].median():.1f}%")
    ax.set_xlabel('Possession %', fontsize=12)
    ax.set_ylabel('Number of Teams', fontsize=12)
    ax.set_title('Possession Distribution Across Teams', fontsize=14, fontweight='bold', pad=15)
    ax.legend(facecolor='#1a1a2e', edgecolor='#444', fontsize=10)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/03_possession_hist.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 3 saved")

    # ─── 4. Shot Accuracy Top 10 ──────────────────────────────────────────────────
    top10_acc = df.nlargest(10, 'shots_on_target_pct')[['team', 'shots_on_target_pct']].sort_values('shots_on_target_pct')
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.plasma(np.linspace(0.3, 0.9, 10))
    bars = ax.barh(top10_acc['team'], top10_acc['shots_on_target_pct'], color=colors, edgecolor='#222')
    ax.set_xlabel('Shot Accuracy (%)', fontsize=12)
    ax.set_title('Top 10 Teams by Shot Accuracy', fontsize=14, fontweight='bold', pad=15)
    for bar, val in zip(bars, top10_acc['shots_on_target_pct']):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=9, color='white')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/04_shot_accuracy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 4 saved")

    # ─── 5. Yellow Cards Distribution ────────────────────────────────────────────
    card_df = df[['team', 'cards_yellow']].sort_values('cards_yellow', ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(12, 6))
    colors_c = ['#ff4444' if v > card_df['cards_yellow'].mean() else ACCENT for v in card_df['cards_yellow']]
    ax.bar(card_df['team'], card_df['cards_yellow'], color=colors_c, edgecolor='#222')
    ax.axhline(df['cards_yellow'].mean(), color='#ffd700', linestyle='--', lw=1.5, label=f"Avg: {df['cards_yellow'].mean():.1f}")
    ax.set_xlabel('Team', fontsize=12)
    ax.set_ylabel('Yellow Cards', fontsize=12)
    ax.set_title('Yellow Cards Distribution (Top 20 Teams)', fontsize=14, fontweight='bold', pad=15)
    ax.legend(facecolor='#1a1a2e', edgecolor='#444')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/05_yellow_cards.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 5 saved")

    # ─── 6. GK Save % Comparison ─────────────────────────────────────────────────
    gk_df = df[df['gk_save_pct'] > 0][['team', 'gk_save_pct']].sort_values('gk_save_pct', ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors_g = plt.cm.cool(np.linspace(0.2, 0.9, len(gk_df)))
    bars = ax.barh(gk_df['team'][::-1], gk_df['gk_save_pct'][::-1], color=colors_g, edgecolor='#222')
    ax.set_xlabel('GK Save %', fontsize=12)
    ax.set_title('Top 15 GK Save Percentages', fontsize=14, fontweight='bold', pad=15)
    for bar, val in zip(bars, gk_df['gk_save_pct'][::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=9, color='white')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/06_gk_save_pct.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 6 saved")

    # ─── 7. Correlation Heatmap ───────────────────────────────────────────────────
    key_features = ['goals', 'assists', 'shots', 'shots_on_target_pct', 'possession',
                    'goals_against', 'gk_save_pct', 'gk_clean_sheets', 'cards_yellow',
                    'fouls', 'interceptions', 'tackles_won', 'goals_per90', 'assists_per90',
                    'shots_per90', 'goals_per_shot_on_target', 'points_per_game',
                    'crosses', 'offsides', 'fouled']
    key_features = [f for f in key_features if f in df.columns]
    corr = df[key_features].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask)] = True
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, square=True, linewidths=0.5,
                annot_kws={'size': 7}, ax=ax,
                cbar_kws={'shrink': 0.8})
    ax.set_title('Correlation Heatmap — Key Features', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/07_correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 7 saved")

    # ─── 8. Goals vs Assists Scatter ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 8))
    sc = ax.scatter(df['goals'], df['assists'], c=df['points_per_game'],
                    cmap='YlOrRd', s=100, alpha=0.85, edgecolors='#555', linewidths=0.5)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('Points per Game', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
    ax.set_xlabel('Goals', fontsize=12)
    ax.set_ylabel('Assists', fontsize=12)
    ax.set_title('Goals vs Assists (colour = points per game)', fontsize=14, fontweight='bold', pad=15)
    for _, row in df.iterrows():
        ax.annotate(row['team'], (row['goals'], row['assists']),
                    fontsize=6.5, color='#ddd', alpha=0.9, ha='center', va='bottom')
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/08_goals_vs_assists.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 8 saved")

    # ─── 9. Distribution Plots for Goals, Shots, Possession ──────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col, title, color in zip(axes,
            ['goals', 'shots', 'possession'],
            ['Goals Scored', 'Total Shots', 'Possession %'],
            [ACCENT, '#ff6b6b', '#ffd700']):
        ax.hist(df[col], bins=12, color=color, edgecolor='#222', alpha=0.85)
        ax.axvline(df[col].mean(), color='white', linestyle='--', lw=1.5, label=f'Mean: {df[col].mean():.1f}')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel(title, fontsize=10)
        ax.set_ylabel('Teams', fontsize=10)
        ax.legend(facecolor='#1a1a2e', edgecolor='#444', fontsize=9)
        ax.grid(alpha=0.2)
    fig.suptitle('Distribution Plots: Goals, Shots, Possession', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/09_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 9 saved")

    # ─── 10. Clean Sheets Comparison ─────────────────────────────────────────────
    cs_df = df[['team', 'gk_clean_sheets']].sort_values('gk_clean_sheets', ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(12, 6))
    colors_cs = plt.cm.Blues(np.linspace(0.4, 0.9, len(cs_df)))
    bars = ax.bar(cs_df['team'], cs_df['gk_clean_sheets'], color=colors_cs, edgecolor='#222')
    ax.set_xlabel('Team', fontsize=12)
    ax.set_ylabel('Clean Sheets', fontsize=12)
    ax.set_title('Clean Sheets by Team (Top 15)', fontsize=14, fontweight='bold', pad=15)
    for bar, val in zip(bars, cs_df['gk_clean_sheets']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{val:.0f}', ha='center', va='bottom', fontsize=9, color='white')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/10_clean_sheets.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 10 saved")

    # ─── EDA Summary ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("EDA SUMMARY INSIGHTS")
    print("="*60)
    best_attack  = df.loc[df['goals'].idxmax(), 'team']
    best_defense = df.loc[df['goals_against'].idxmin(), 'team']

    disc_score = df['cards_yellow'] * 3 + df['cards_red'] * 10 + df['fouls'] * 0.5
    most_disciplined = df.loc[disc_score.idxmin(), 'team']

    highest_poss = df.loc[df['possession'].idxmax(), 'team']
    best_shot_acc = df.loc[df['shots_on_target_pct'].idxmax(), 'team']
    best_gk_df = df[df['gk_save_pct'] > 0]
    best_gk = best_gk_df.loc[best_gk_df['gk_save_pct'].idxmax(), 'team']

    print(f"  Best Attacking Team  : {best_attack} ({df.loc[df['goals'].idxmax(), 'goals']:.0f} goals)")
    print(f"  Best Defensive Team  : {best_defense} ({df.loc[df['goals_against'].idxmin(), 'goals_against']:.0f} goals conceded)")
    print(f"  Most Disciplined     : {most_disciplined}")
    print(f"  Highest Possession   : {highest_poss} ({df.loc[df['possession'].idxmax(), 'possession']:.1f}%)")
    print(f"  Best Shot Accuracy   : {best_shot_acc} ({df.loc[df['shots_on_target_pct'].idxmax(), 'shots_on_target_pct']:.1f}%)")
    print(f"  Best GK (Save%)      : {best_gk} ({best_gk_df.loc[best_gk_df['gk_save_pct'].idxmax(), 'gk_save_pct']:.1f}%)")
    print("="*60)


def plot_importance(forest, feature_cols, plot_dir: Path) -> None:
    plt.rcParams.update({
        'figure.facecolor': '#0e1117', 'axes.facecolor': '#0e1117',
        'axes.edgecolor': '#444', 'axes.labelcolor': 'white',
        'xtick.color': 'white', 'ytick.color': 'white',
        'text.color': 'white', 'grid.color': '#333'
    })

    fi = pd.Series(forest.feature_importances_, index=feature_cols).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(fi)))
    ax.barh(fi.index, fi.values, color=colors, edgecolor='#222')
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title('Random Forest — Feature Importance', fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    fi_plot = f'{plot_dir}/ml_feature_importance.png'
    plt.savefig(fi_plot, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Feature importance plot saved: {fi_plot}")


def cluster_teams(df: pd.DataFrame, plot_dir: Path) -> pd.DataFrame:
    df = df.copy()
    # Use attack/defense/gk/discipline/passing norms + possession for clustering
    cluster_features = ['attack_norm', 'defense_norm', 'gk_norm', 'discipline_norm',
                        'passing_norm', 'possession', 'goals_against', 'shots_on_target_pct']
    cluster_features = [f for f in cluster_features if f in df.columns]

    X_clust = df[cluster_features].fillna(0)
    scaler_c = StandardScaler()
    X_c_scaled = scaler_c.fit_transform(X_clust)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_c_scaled)

    # ── Auto-label clusters based on centroids ────────────────────────────────────
    centroid_df = pd.DataFrame(scaler_c.inverse_transform(kmeans.cluster_centers_),
                               columns=cluster_features)
    centroid_df['cluster'] = range(4)
    print("\nCluster centroids:")
    print(centroid_df.to_string(index=False))

    # Assign each style to the strongest remaining centroid on its defining metric.
    remaining = centroid_df.set_index('cluster')
    labels_map = {}
    for metric, label, ascending in [('possession', 'Possession Teams', False),
                                     ('attack_norm', 'Attack Teams', False),
                                     ('goals_against', 'Defensive Teams', True)]:
        cluster_id = remaining[metric].sort_values(ascending=ascending, kind='stable').index[0]
        labels_map[cluster_id] = label
        remaining = remaining.drop(cluster_id)
    labels_map[remaining.index[0]] = 'Balanced Teams'

    df['cluster_label'] = df['cluster'].map(labels_map)
    print("\nCluster label mapping:", labels_map)
    print("\nCluster distribution:")
    print(df['cluster_label'].value_counts().to_string())

    # ── PCA 2D ────────────────────────────────────────────────────────────────────
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_c_scaled)

    cluster_colors = {'Possession Teams': '#00d4aa', 'Attack Teams': '#ff6b6b',
                      'Defensive Teams': '#4ecdc4', 'Balanced Teams': '#ffd700'}

    fig, ax = plt.subplots(figsize=(12, 8))
    for lbl, color in cluster_colors.items():
        mask = df['cluster_label'] == lbl
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=color, label=lbl, s=120, alpha=0.85, edgecolors='#333', linewidths=0.8)
        for idx in df[mask].index:
            ax.annotate(df.loc[idx, 'team'], (X_pca[idx, 0], X_pca[idx, 1]),
                        fontsize=6, color='#ddd', alpha=0.9, ha='center', va='bottom')

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=11)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=11)
    ax.set_title('Team Clusters — PCA Projection (KMeans k=4)', fontsize=14, fontweight='bold', pad=15)
    ax.legend(facecolor='#1a1a2e', edgecolor='#444', fontsize=11)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    cluster_plot = f'{plot_dir}/ml_clusters_pca.png'
    plt.savefig(cluster_plot, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Cluster PCA plot saved: {cluster_plot}")
    return df
