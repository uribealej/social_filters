"""Known-output tests for fish-level summaries (src.fish_level_statistics)."""

import unittest

import numpy as np
import pandas as pd

from src.fish_level_statistics import (
    benjamini_hochberg,
    holm_adjust,
    leave_one_fish_out_means,
    sign_flip_test,
    summarize_fish_level_effects,
    t_interval,
)

FISH = list("abcde")


class SignFlipTests(unittest.TestCase):
    def test_exact_p_values(self):
        cases = {
            (0.1, 0.2, 0.3, 0.4, 0.5): {"greater": 0.03125, "less": 1.0, "two-sided": 0.0625},
            (1.0, -1.0): {"greater": 0.75, "two-sided": 1.0},
            (0.3, -0.1, 0.2, 0.4, 0.1): {"greater": 0.09375, "less": 0.96875, "two-sided": 0.1875},
        }
        for values, expected in cases.items():
            for alternative, p_value in expected.items():
                with self.subTest(values=values, alternative=alternative):
                    self.assertAlmostEqual(sign_flip_test(values, alternative), p_value)

    def test_missing_values_and_invalid_input(self):
        self.assertTrue(np.isnan(sign_flip_test([np.nan])))
        self.assertAlmostEqual(sign_flip_test([np.nan, 0.1, 0.2, 0.3, 0.4, 0.5], "greater"), 0.03125)
        with self.assertRaises(ValueError):
            sign_flip_test([1.0], "both")
        with self.assertRaises(ValueError):
            sign_flip_test(np.ones(21), "greater")


class IntervalAndAdjustmentTests(unittest.TestCase):
    def test_t_interval(self):
        np.testing.assert_allclose(t_interval([1, 2, 3, 4, 5]), (1.0367568385, 4.9632431615))
        self.assertTrue(np.isnan(t_interval([1.0])).all())
        with self.assertRaises(ValueError):
            t_interval([1, 2], confidence=1.0)

    def test_leave_one_fish_out(self):
        values = pd.Series([0.5, 0.4, 0.6, 0.3, 0.7, np.nan], index=FISH + ["f"])
        result = leave_one_fish_out_means(values)
        self.assertEqual(result.index.tolist(), FISH)
        np.testing.assert_allclose(result.to_numpy(), [0.5, 0.525, 0.475, 0.55, 0.45])
        self.assertTrue(leave_one_fish_out_means(pd.Series([1.0, np.nan], index=["a", "b"])).empty)

    def test_holm(self):
        np.testing.assert_allclose(holm_adjust([0.03125, 0.03125]), [0.0625, 0.0625])
        np.testing.assert_allclose(holm_adjust([0.01, 0.04, np.nan, 0.03]), [0.03, 0.06, np.nan, 0.06])

    def test_benjamini_hochberg(self):
        np.testing.assert_allclose(benjamini_hochberg([0.01, 0.04, 0.03, 0.2]), [0.04, 0.16 / 3, 0.16 / 3, 0.2])
        np.testing.assert_allclose(benjamini_hochberg([0.01, np.nan, 0.02]), [0.02, np.nan, 0.02])
        np.testing.assert_allclose(benjamini_hochberg([0.9, 0.95]), [0.95, 0.95])


class SummaryTests(unittest.TestCase):
    @staticmethod
    def _values():
        return pd.DataFrame({
            "outcome": ["P1"] * 5 + ["P2"] * 6,
            "fish_id": FISH + FISH + ["f"],
            "value": [0.5, 0.4, 0.6, 0.3, 0.7, 0.3, -0.1, 0.2, 0.4, 0.1, np.nan],
            "method": "mean_x_reliability",
        })

    def test_known_summary(self):
        result = summarize_fish_level_effects(self._values(), {"P1": 1, "P2": 1})
        summary = result["summary"].set_index("outcome")
        expected = {
            "P1": dict(n_fish=5, n_missing=0, n_expected_direction=5, mean=0.5, sd=0.1581139, ci_low=0.3036757,
                       ci_high=0.6963243, p_expected=0.03125, p_two_sided=0.0625, p_expected_holm=0.0625,
                       lofo_min=0.45, lofo_max=0.55),
            "P2": dict(n_fish=5, n_missing=1, n_expected_direction=4, mean=0.18, sd=0.1923538, ci_low=-0.0588388,
                       ci_high=0.4188388, p_expected=0.09375, p_two_sided=0.1875, p_expected_holm=0.09375,
                       lofo_min=0.125, lofo_max=0.25),
        }
        self.assertEqual(result["summary"].columns.tolist(), [
            "outcome", "expected_sign", "n_fish", "n_missing", "n_expected_direction", "mean", "sd", "ci_low",
            "ci_high", "p_expected", "p_two_sided", "p_expected_holm", "lofo_min", "lofo_max"])
        for outcome, values in expected.items():
            for column, value in values.items():
                with self.subTest(outcome=outcome, column=column):
                    self.assertAlmostEqual(summary.loc[outcome, column], value, places=6)

        per_fish = result["per_fish"]
        self.assertEqual(len(per_fish), 11)
        self.assertEqual(per_fish.columns.tolist(),
                         ["outcome", "fish_id", "value", "expected_sign", "in_expected_direction", "method"])
        not_expected = per_fish.loc[~per_fish["in_expected_direction"], ["outcome", "fish_id"]].values.tolist()
        self.assertEqual(not_expected, [["P2", "b"], ["P2", "f"]])

    def test_negative_expected_sign(self):
        summary = summarize_fish_level_effects(self._values(), {"P1": -1, "P2": 1})["summary"]
        p1 = summary.set_index("outcome").loc["P1"]
        self.assertEqual(p1["n_expected_direction"], 0)
        self.assertAlmostEqual(p1["p_expected"], 1.0)

    def test_invalid_input(self):
        values = self._values()
        with self.assertRaises(ValueError):
            summarize_fish_level_effects(values.drop(columns="value"), {"P1": 1, "P2": 1})
        with self.assertRaises(ValueError):
            summarize_fish_level_effects(values, {"P1": 1})
        with self.assertRaises(ValueError):
            summarize_fish_level_effects(values, {"P1": 1, "P2": 0})
        with self.assertRaises(ValueError):
            summarize_fish_level_effects(pd.concat([values, values.iloc[:1]]), {"P1": 1, "P2": 1})


if __name__ == "__main__":
    unittest.main()
