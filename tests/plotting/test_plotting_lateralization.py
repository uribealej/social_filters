"""Lateralization figures drawn from synthetic tables matching the result schemas."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.plotting_lateralization import (
    plot_fish_effects,
    plot_laterality_pairs,
    plot_observed_vs_null,
    plot_odds_ratios,
    plot_preferred_position_breakdown,
    plot_split_half_consistency,
)

FISH = ["fa", "fb"]
COLORS = {"fa": "#0072B2", "fb": "#E69F00", "fc": "#009E73"}
SETS = ["s1", "s2"]


def laterality_table(columns, fish=FISH, sets=SETS):
    """One row per fish x set x laterality; value = distinct number per cell."""
    rows = []
    for f_index, fish_id in enumerate(fish):
        for s_index, stim_set in enumerate(sets):
            for l_index, laterality in enumerate(("ipsi", "contra")):
                base = f_index + 0.1 * s_index + 0.01 * l_index
                rows.append({"fish_id": fish_id, "stim_set": stim_set, "laterality": laterality,
                             **{column: base + 0.001 * c_index for c_index, column in enumerate(columns)}})
    return pd.DataFrame(rows)


def cell(table, fish_id, stim_set, column):
    rows = table[(table.fish_id == fish_id) & (table.stim_set == stim_set)].set_index("laterality")
    return [rows.loc["contra", column], rows.loc["ipsi", column]]


class LateralityPairsTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_grid_lines_and_values(self):
        columns = ["frac_shared_of_responsive", "frac_selective_of_responsive"]
        table = laterality_table(columns)
        result = plot_laterality_pairs(table, columns, SETS, FISH, COLORS, figsize=(4, 4), ylabel="fraction")
        axes = result["axes"]
        self.assertEqual(axes.shape, (2, 2))
        for row, stim_set in enumerate(SETS):
            for column, value_column in enumerate(columns):
                axis = axes[row, column]
                self.assertEqual(len(axis.lines), 3)
                self.assertEqual([tick.get_text() for tick in axis.get_xticklabels()], ["contra", "ipsi"])
                for line, fish_id in zip(axis.lines[:2], FISH):
                    np.testing.assert_allclose(line.get_ydata(), cell(table, fish_id, stim_set, value_column))
            self.assertIn("fraction", axes[row, 0].get_ylabel())
        result["figure"].canvas.draw()

    def test_nan_leaves_gap_and_missing_fish_raises(self):
        table = laterality_table(["value"])
        table.loc[0, "value"] = np.nan
        result = plot_laterality_pairs(table, ["value"], SETS, FISH, COLORS, figsize=(3, 4))
        self.assertTrue(np.isnan(result["axes"][0, 0].lines[0].get_ydata()).any())
        result["figure"].canvas.draw()
        with self.assertRaisesRegex(ValueError, "fc"):
            plot_laterality_pairs(table, ["value"], SETS, ["fa", "fc"], COLORS, figsize=(3, 4))
        with self.assertRaisesRegex(ValueError, "missing columns"):
            plot_laterality_pairs(table, ["other"], SETS, FISH, COLORS, figsize=(3, 4))


class ObservedVsNullTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_set_panels_and_set_averaged_excess(self):
        table = laterality_table(["observed_fraction", "null_fraction"])
        table["excess_fraction"] = table["observed_fraction"] - 2 * table["null_fraction"]
        result = plot_observed_vs_null(table, SETS, FISH, COLORS, figsize=(6, 3))
        axes = result["axes"]
        self.assertEqual(len(axes), 3)
        for axis in axes[:2]:
            self.assertEqual(len(axis.lines), 4)
        summary_axis = axes[-1]
        self.assertEqual(len(summary_axis.lines), 4)  # 2 fish + mean + zero line
        for line, fish_id in zip(summary_axis.lines[:2], FISH):
            expected = np.mean([cell(table, fish_id, stim_set, "excess_fraction") for stim_set in SETS], axis=0)
            np.testing.assert_allclose(line.get_ydata(), expected)
        zero_lines = [line for line in summary_axis.lines if np.allclose(line.get_ydata(), 0)]
        self.assertEqual(len(zero_lines), 1)
        self.assertTrue(summary_axis.get_ylabel())
        result["figure"].canvas.draw()

    def test_missing_set_raises(self):
        table = laterality_table(["observed_fraction", "null_fraction", "excess_fraction"])
        with self.assertRaisesRegex(ValueError, "s3"):
            plot_observed_vs_null(table, ["s1", "s3"], FISH, COLORS, figsize=(6, 3))


class PreferredPositionTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_stacked_bar_heights(self):
        rows = [{"fish_id": fish_id, "stim_set": "s1", "laterality": laterality, "b_position": position,
                 "frac_of_responsive": 0.01 * (position + 1) + 0.1 * f_index}
                for f_index, fish_id in enumerate(FISH) for laterality in ("ipsi", "contra") for position in range(4)]
        table = pd.DataFrame(rows)
        result = plot_preferred_position_breakdown(table, ["s1"], FISH, ["B1", "B2", "B3", "B4"],
                                                   ["#c6dbef", "#6baed6", "#2171b5", "#08306b"], figsize=(4, 3))
        axis = result["axes"][0]
        self.assertEqual(len(axis.patches), 16)
        heights = sorted(patch.get_height() for patch in axis.patches)
        np.testing.assert_allclose(heights, sorted(table["frac_of_responsive"]))
        self.assertEqual(axis.get_ylabel(), "selective fraction of responsive")
        result["figure"].canvas.draw()


def fish_effect_tables(fish=("fa", "fb", "fc")):
    per_fish = pd.DataFrame({"outcome": ["P1"] * 3 + ["P2"] * 3, "fish_id": list(fish) * 2,
                             "value": [0.2, 0.1, 0.3, 0.1, -0.1, 0.2]})
    summary = pd.DataFrame({"outcome": ["P1", "P2"], "mean": [0.2, 0.0667], "ci_low": [0.05, -0.2],
                            "ci_high": [0.35, 0.3], "n_expected_direction": [3, 2], "n_fish": [3, 3]})
    return per_fish, summary


class FishEffectsTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_rows_fish_counts_and_reference(self):
        per_fish, summary = fish_effect_tables()
        labels = {"P1": "P1 excess", "P2": "P2 held-out"}
        result = plot_fish_effects(per_fish, summary, ["P1", "P2"], ["fa", "fb", "fc"], COLORS, figsize=(4, 2.5),
                                   outcome_labels=labels)
        axis = result["axes"][0]
        ticks = dict(zip(axis.get_yticks(), [label.get_text() for label in axis.get_yticklabels()]))
        self.assertEqual([ticks[y] for y in sorted(ticks, reverse=True)], ["P1 excess", "P2 held-out"])
        self.assertEqual(len(axis.collections), 3)
        texts = [text.get_text() for text in axis.texts]
        self.assertIn("3/3", texts)
        self.assertIn("2/3", texts)
        reference = [line for line in axis.lines if np.allclose(line.get_xdata(), 0)]
        self.assertEqual(len(reference), 1)
        self.assertEqual(axis.get_xlabel(), "ipsi - contra")
        result["figure"].canvas.draw()

    def test_nan_value_null_interval_and_log_scale(self):
        per_fish, summary = fish_effect_tables()
        per_fish.loc[4, "value"] = np.nan
        per_fish["null_low"], per_fish["null_high"] = -0.05, 0.05
        result = plot_fish_effects(per_fish, summary, ["P1", "P2"], ["fa", "fb", "fc"], COLORS, figsize=(4, 2.5))
        result["figure"].canvas.draw()
        positive = per_fish.assign(value=[1.5, 2.0, 0.8, 1.2, 1.1, 3.0]).drop(columns=["null_low", "null_high"])
        result = plot_fish_effects(positive, summary, ["P1", "P2"], ["fa", "fb", "fc"], COLORS, figsize=(4, 2.5),
                                   reference=1.0, log_scale=True)
        self.assertEqual(result["axes"][0].get_xscale(), "log")
        result["figure"].canvas.draw()
        with self.assertRaisesRegex(ValueError, "log_scale"):
            plot_fish_effects(per_fish, summary, ["P1", "P2"], ["fa", "fb", "fc"], COLORS, figsize=(4, 2.5),
                              log_scale=True)

    def test_missing_fish_row_raises(self):
        per_fish, summary = fish_effect_tables()
        with self.assertRaisesRegex(ValueError, "no rows"):
            plot_fish_effects(per_fish.iloc[1:], summary, ["P1", "P2"], ["fa", "fb", "fc"], COLORS,
                              figsize=(4, 2.5))


class SplitHalfTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def table(self):
        table = laterality_table(["consistency", "null_mean_consistency"])
        table["consistency"] = [0.8, 0.6, 0.7, np.nan, 0.9, 0.5, 0.75, 0.65]
        table["null_mean_consistency"] = 0.45
        table["null_q025"], table["null_q975"] = 0.3, 0.6
        return table

    @staticmethod
    def chance_labels(axis):
        return [line.get_label() for line in axis.lines if "chance" in line.get_label()]

    def test_chance_line_only_when_requested(self):
        result = plot_split_half_consistency(self.table(), SETS, FISH, COLORS, figsize=(4, 3))
        for axis in result["axes"]:
            self.assertEqual(self.chance_labels(axis), [])
        result["figure"].canvas.draw()
        result = plot_split_half_consistency(self.table(), SETS, FISH, COLORS, figsize=(4, 3), unselected_chance=0.25)
        for axis in result["axes"]:
            self.assertEqual(self.chance_labels(axis), ["unselected chance"])
        self.assertIn("consistency", result["axes"][0].get_ylabel())
        result["figure"].canvas.draw()


def association(odds_ratios, fish=FISH):
    return {"per_fish": pd.DataFrame({"fish_id": fish, "odds_ratio": odds_ratios}),
            "pooled": {"odds_ratio": 1.8, "ci_low": 1.1, "ci_high": 2.9},
            "leave_one_fish_out": pd.DataFrame({"fish_left_out": fish, "odds_ratio": [1.5, 2.1][:len(fish)]})}


class OddsRatioTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_log_axis_rows_and_infinite_marker(self):
        associations = {"left": association([1.4, np.inf]), "right": association([0.0, np.nan])}
        result = plot_odds_ratios(associations, ["left", "right"], FISH, COLORS, figsize=(4, 2.5))
        axis = result["axes"][0]
        self.assertEqual(axis.get_xscale(), "log")
        ticks = dict(zip(axis.get_yticks(), [label.get_text() for label in axis.get_yticklabels()]))
        self.assertEqual([ticks[y] for y in sorted(ticks, reverse=True)], ["left", "right"])
        low, high = axis.get_xlim()
        right_edge = [line for line in axis.lines if line.get_marker() == ">"]
        self.assertEqual(len(right_edge), 1)
        self.assertAlmostEqual(right_edge[0].get_xdata()[0], high)
        left_edge = [line for line in axis.lines if line.get_marker() == "<"]
        self.assertAlmostEqual(left_edge[0].get_xdata()[0], low)
        self.assertTrue(any(np.allclose(line.get_xdata(), 1.0) for line in axis.lines))
        result["figure"].canvas.draw()

    def test_missing_hemisphere_or_fish_raises(self):
        with self.assertRaisesRegex(ValueError, "right"):
            plot_odds_ratios({"left": association([1.0, 2.0])}, ["left", "right"], FISH, COLORS, figsize=(4, 2))
        with self.assertRaisesRegex(ValueError, "fb"):
            plot_odds_ratios({"left": association([1.0], fish=["fa"])}, ["left"], FISH, COLORS, figsize=(4, 2))


if __name__ == "__main__":
    unittest.main()
