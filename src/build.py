"""Rebuild the dashboard and API artifacts from the bundled tournament CSV."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import pandas as pd

from .analysis import cluster_teams, plot_eda, plot_importance
from .features import add_all_features
from .models import DEFAULT_FEATURES, train_models
from .preprocessing import clean_data, load_raw_data, validate_tournament


def fit_and_cluster(teams: pd.DataFrame, model_dir: Path, plot_dir: Path) -> pd.DataFrame:
    model_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    teams = teams.copy()
    teams["high_performer"] = (teams["points_per_game"] >= 1.5).astype(int)
    model, results = train_models(teams[DEFAULT_FEATURES], teams["high_performer"])
    for name, metrics in results.items():
        print(f"{name}: weighted F1 {metrics['cv_f1']:.3f}")
    plot_importance(results["Random Forest"]["model"], DEFAULT_FEATURES, plot_dir)
    joblib.dump(model, model_dir / "best_model.pkl")
    joblib.dump(DEFAULT_FEATURES, model_dir / "feature_list.pkl")
    return cluster_teams(teams, plot_dir)


def build() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = load_raw_data(root / "data" / "teams.csv")
    validate_tournament(raw)
    cleaned = clean_data(raw)
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory)
        plots = stage / "data" / "eda_plots"
        plot_eda(cleaned, plots)
        featured = fit_and_cluster(add_all_features(cleaned), stage / "models", plots)
        cleaned.to_csv(stage / "data" / "cleaned_teams.csv", index=False)
        featured.to_csv(stage / "data" / "featured_teams.csv", index=False)
        for path in list(stage.rglob("*")):
            if path.is_file():
                dest = root / path.relative_to(stage)
                dest.parent.mkdir(exist_ok=True, parents=True)
                # Create the published file in its destination so Windows inherits
                # the project's access rules instead of the staging directory's.
                pending = dest.with_name(f".{dest.name}.{uuid4().hex}.tmp")
                try:
                    with path.open("rb") as source, pending.open("xb") as target:
                        copyfileobj(source, target)
                    pending.replace(dest)
                finally:
                    pending.unlink(missing_ok=True)
    print(f"Built {len(featured)} teams, {raw.games.sum() // 2} matches, "
          f"{raw.on_goals_for.sum()} goals.")


if __name__ == "__main__":
    build()
