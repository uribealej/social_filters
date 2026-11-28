"""Known-output tests for the fish x stimulus-set cohort rule."""

import unittest

import numpy as np
import pandas as pd

from src.lateralization_analysis import keep_included_sets
from src.several_fish_selection import included_fish, mask_excluded_sets, stimulus_set_inclusion


def _table():
    """Fish a: 4 neurons, B2 silent (1 of 4 active vs control 4 of 4); fish b: all fine."""
    return pd.DataFrame({
        "fish_id": ["a"] * 4 + ["b"] * 2,
        "C": [True, True, True, True, True, True],
        "B1": [True, True, True, False, True, True],
        "B2": [True, False, False, False, True, False],
        "left_group": ["shared", "partial", "B1", np.nan, "shared", "B1"],
        "left_n_active": [2, 1, 1, 0, 2, 1],
    })


class CohortInclusionTests(unittest.TestCase):
    def test_inclusion(self):
        inclusion = stimulus_set_inclusion(_table(), {"left": ["B1", "B2"]}, {"left": "C"}, 0.3)
        self.assertEqual(inclusion["fish_id"].tolist(), ["a", "b"])
        self.assertEqual(inclusion["weakest_stimulus"].tolist(), ["B2", "B2"])
        np.testing.assert_allclose(inclusion["ratio"], [0.25, 0.5])
        self.assertEqual(inclusion["included"].tolist(), [False, True])
        self.assertTrue(stimulus_set_inclusion(_table(), {"left": ["B1", "B2"]}, {"left": "C"}, 0.25)["included"].all())
        self.assertEqual(included_fish(inclusion, "left"), ["b"])
        with self.assertRaises(ValueError):
            included_fish(inclusion, "right")

    def test_silent_control_is_excluded(self):
        table = _table().assign(C=False)
        inclusion = stimulus_set_inclusion(table, {"left": ["B1"]}, {"left": "C"}, 0.25)
        self.assertTrue(inclusion["ratio"].isna().all())
        self.assertFalse(inclusion["included"].any())

    def test_mask_and_keep(self):
        table = _table()
        inclusion = stimulus_set_inclusion(table, {"left": ["B1", "B2"]}, {"left": "C"}, 0.3)
        masked = mask_excluded_sets(table, inclusion, {"left": ["B1", "B2", "left_group", "left_n_active"]})
        self.assertEqual(masked["B1"].tolist(), [False] * 4 + [True, True])
        self.assertTrue(masked.loc[:3, "left_group"].isna().all())
        self.assertTrue(masked.loc[:3, "left_n_active"].isna().all())
        self.assertEqual(masked.loc[4:, "left_group"].tolist(), ["shared", "B1"])
        self.assertTrue(masked["C"].all())  # columns not listed are untouched
        sets = pd.DataFrame({"fish_id": ["a", "a", "b"], "stim_set": ["left", "right", "left"]})
        inclusion_two = pd.concat([inclusion, pd.DataFrame({"fish_id": ["a"], "stim_set": ["right"], "included": [True]})])
        kept = keep_included_sets(sets, inclusion_two)
        self.assertEqual(list(zip(kept["fish_id"], kept["stim_set"])), [("a", "right"), ("b", "left")])
        self.assertEqual(kept.attrs["excluded_sets"], [("a", "left")])


if __name__ == "__main__":
    unittest.main()
