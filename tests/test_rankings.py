import unittest

import pandas as pd

from src.features import add_all_features


class Per90RankingsTest(unittest.TestCase):
    def test_extra_time_and_conversion_ratio(self):
        teams = pd.DataFrame({
            "minutes": [90, 120], "shots": [9, 12], "goals": [3, 4],
            "goals_per_shot_on_target": [0.5, 0.5], "gk_save_pct": [75, 75],
            "interceptions": [6, 8], "cards_yellow": [3, 4],
        })
        scores = add_all_features(teams)
        self.assertGreater(scores.attack_score[1], scores.attack_score[0])
        for name in ["attack_score", "defense_score", "discipline_score", "gk_score",
                     "overall_rating"]:
            self.assertEqual(scores[f"{name}_per90"][0], scores[f"{name}_per90"][1])
        self.assertAlmostEqual(scores.attack_score_per90[1], 5.8)

    def test_zero_minutes_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive minutes"):
            add_all_features(pd.DataFrame({"minutes": [0]}))
