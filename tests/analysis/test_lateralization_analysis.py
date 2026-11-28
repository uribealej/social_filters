"""Known-output tests for src.lateralization_analysis (ipsi versus contra shared/selective neurons)."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src import lateralization_analysis as la
from src.analysis_definitions import ACTIVE_NEURON, SELECTIVE_NEURON, SHARED_NEURON
from src.reference_space import add_shared_selective_groups
from src.response_selectivity import TRIAL_RESPONSE_METHODS

nan = np.nan
SETS = {"L": ["P1", "P2"], "R": ["Q1", "Q2"]}
FIELD = {"L": "left", "R": "right"}
PREFIXES = {"L": "L", "R": "R"}


def _labelled_table():
    return pd.DataFrame({
        "fish_id": ["A"] * 9, "kept_row": range(9), "merged_column": range(10, 19), "plane": [0] * 9,
        "ap_um": np.arange(9.0), "z_ref_um": [50.0] * 9,
        "hemisphere": ["right"] * 4 + ["left"] * 4 + [nan],
        "ml_um": [30.0, 40, 5, 50, -30, -40, -8, -60, nan],
        "L_group": ["shared", "shared", "P1", nan, "P1", "partial", "shared", "P2", nan],
        "L_preferred": ["P1", "P2", "P1", nan, "P1", "P2", "P1", "P2", nan],
        "L_n_active": [2, 2, 1, 0, 1, 1, 2, 1, 0],
        "L_sparseness": [0.1, 0.2, 0.9, nan, 0.95, 0.5, 0.05, 0.8, nan],
        "L_max_response": [5, 4, 3, nan, 2, 1, 6, 2, nan],
        "R_group": ["Q1", "partial", "shared", nan, "shared", "shared", "Q2", nan, nan],
        "R_preferred": ["Q1", "Q2", "Q1", nan, "Q2", "Q1", "Q2", nan, nan],
        "R_n_active": [1, 1, 2, 0, 2, 2, 1, 0, 0],
        "R_sparseness": [0.9, 0.3, 0.1, nan, 0.2, 0.1, 0.85, nan, nan],
        "R_max_response": [1, 1, 3, nan, 2, 2, 1, nan, nan],
    })


def _neuron_sets():
    return la.build_neuron_set_table(_labelled_table(), SETS, PREFIXES, FIELD)


def _cell(table, stim_set, laterality, **extra):
    mask = (table["stim_set"] == stim_set) & (table["laterality"] == laterality)
    for column, value in extra.items():
        mask &= table[column] == value
    return table[mask.to_numpy()]


def _rule(method="mean_x_reliability"):
    return la.make_group_rule(method, ACTIVE_NEURON, SELECTIVE_NEURON, SHARED_NEURON)


class NeuronSetTableTests(unittest.TestCase):
    def test_set_stimulus_columns(self):
        labels = ["LeB1", "LeB2", "RiB1", "RiB2"]
        self.assertEqual(la.set_stimulus_columns(labels, {"left": ["LeB1", "LeB2"], "right": ["RiB2", "RiB1"]}),
                         {"left": [0, 1], "right": [3, 2]})
        with self.assertRaises(ValueError):
            la.set_stimulus_columns(labels, {"x": ["Z"]})

    def test_long_table(self):
        table = _labelled_table()
        sets = la.build_neuron_set_table(table, SETS, PREFIXES, FIELD,
                                         row_metadata=table[["fish_id", "kept_row", "merged_column"]])
        self.assertEqual(len(sets), 16)
        self.assertEqual(sets.attrs["n_no_hemisphere"], 1)
        self.assertEqual(sets["tensor_row"].tolist(), list(range(8)) * 2)
        left, right = sets[sets["stim_set"] == "L"], sets[sets["stim_set"] == "R"]
        self.assertEqual(left["laterality"].tolist(), ["contra"] * 4 + ["ipsi"] * 4)
        self.assertEqual(left["group_class"].tolist(), ["shared", "shared", "selective", "none", "selective",
                                                        "partial", "shared", "selective"])
        self.assertEqual(left["preferred_position"].tolist(), [0, 1, 0, -1, 0, 1, 0, 1])
        self.assertEqual(left["responsive"].tolist(), [True, True, True, False, True, True, True, True])
        self.assertEqual(left["lateral_um"].tolist(), [30, 40, 5, 50, 30, 40, 8, 60])
        self.assertEqual(right["laterality"].tolist(), ["ipsi"] * 4 + ["contra"] * 4)
        self.assertEqual(right["group_class"].tolist(), ["selective", "partial", "shared", "none", "shared",
                                                         "shared", "selective", "none"])
        self.assertEqual(right["preferred_position"].tolist(), [0, 1, 0, -1, 1, 0, 1, -1])

    def test_invalid_inputs(self):
        table = _labelled_table()
        bad_side = table.copy()
        bad_side.loc[2, "ml_um"] = -5.0
        with self.assertRaises(ValueError):
            la.build_neuron_set_table(bad_side, SETS, PREFIXES, FIELD)
        with self.assertRaises(ValueError):
            la.build_neuron_set_table(table, SETS, {"L": "L"}, FIELD)
        metadata = table[["fish_id", "kept_row", "merged_column"]].copy()
        metadata.loc[0, "merged_column"] = 99
        with self.assertRaises(ValueError):
            la.build_neuron_set_table(table, SETS, PREFIXES, FIELD, row_metadata=metadata)
        bad_group = table.copy()
        bad_group.loc[0, "L_group"] = "Q1"
        with self.assertRaises(ValueError):
            la.build_neuron_set_table(bad_group, SETS, PREFIXES, FIELD)

    def test_midline_band(self):
        banded = la.exclude_midline_band(_neuron_sets(), 10)
        self.assertEqual(len(banded), 12)
        self.assertEqual(banded.attrs["n_midline_excluded"], 4)
        self.assertFalse(banded["tensor_row"].isin([2, 6]).any())
        self.assertEqual(len(la.exclude_midline_band(_neuron_sets(), 0)), 16)
        with self.assertRaises(ValueError):
            la.exclude_midline_band(_neuron_sets(), -1)


class CountAndContrastTests(unittest.TestCase):
    COUNT_COLUMNS = ["n_kept", "n_responsive", "n_shared", "n_selective", "n_partial", "n_none"]

    def _counts(self, table, stim_set, laterality):
        return _cell(table, stim_set, laterality)[self.COUNT_COLUMNS].iloc[0].tolist()

    def test_counts(self):
        counts = la.count_groups_by_laterality(_neuron_sets())
        self.assertEqual(len(counts), 4)
        self.assertEqual(self._counts(counts, "L", "ipsi"), [4, 4, 1, 2, 1, 0])
        self.assertEqual(self._counts(counts, "L", "contra"), [4, 3, 2, 1, 0, 1])
        self.assertEqual(self._counts(counts, "R", "ipsi"), [4, 3, 1, 1, 1, 1])
        self.assertEqual(self._counts(counts, "R", "contra"), [4, 3, 2, 1, 0, 1])
        banded = la.count_groups_by_laterality(la.exclude_midline_band(_neuron_sets(), 10))
        self.assertEqual(self._counts(banded, "L", "ipsi"), [3, 3, 0, 2, 1, 0])
        self.assertEqual(self._counts(banded, "L", "contra"), [3, 2, 2, 0, 0, 1])

    def test_fractions_and_zero_rows(self):
        fractions = la.add_group_fractions(la.count_groups_by_laterality(_neuron_sets()))
        ipsi, contra = _cell(fractions, "L", "ipsi").iloc[0], _cell(fractions, "L", "contra").iloc[0]
        self.assertEqual(ipsi["frac_responsive_of_kept"], 1.0)
        self.assertEqual(ipsi["frac_selective_of_responsive"], 0.5)
        self.assertEqual(ipsi["frac_shared_of_responsive"], 0.25)
        self.assertEqual(contra["frac_responsive_of_kept"], 0.75)
        self.assertEqual(contra["frac_shared_of_kept"], 0.5)
        self.assertAlmostEqual(contra["frac_selective_of_responsive"], 1 / 3)
        sets = _neuron_sets()
        without = sets[~((sets["stim_set"] == "L") & (sets["laterality"] == "ipsi")).to_numpy()]
        empty = _cell(la.add_group_fractions(la.count_groups_by_laterality(without)), "L", "ipsi").iloc[0]
        self.assertEqual(empty["n_kept"], 0)
        self.assertTrue(np.isnan(empty["frac_responsive_of_kept"]))
        self.assertTrue(np.isnan(empty["frac_shared_of_responsive"]))

    def test_contrasts(self):
        fractions = la.add_group_fractions(la.count_groups_by_laterality(_neuron_sets()))
        contrasts = la.laterality_contrasts(fractions, ["frac_shared_of_kept", "frac_selective_of_responsive"])
        np.testing.assert_allclose(contrasts["frac_shared_of_kept_ipsi_minus_contra"], [-0.25, -0.25])
        np.testing.assert_allclose(contrasts["frac_selective_of_responsive_ipsi_minus_contra"], [1 / 6, 0.0],
                                   atol=1e-12)
        by_fish = la.ipsi_minus_contra_by_fish(fractions, "frac_selective_of_responsive")
        self.assertEqual(by_fish.columns.tolist(), ["fish_id", "value", "n_sets_used"])
        self.assertAlmostEqual(by_fish["value"].iloc[0], 1 / 12)
        self.assertEqual(by_fish["n_sets_used"].iloc[0], 2)
        self.assertAlmostEqual(la.ipsi_minus_contra_by_fish(fractions, "frac_shared_of_responsive")["value"].iloc[0],
                               -0.375)
        with self.assertRaises(ValueError):
            la.laterality_contrasts(fractions[fractions["laterality"] == "ipsi"], ["frac_shared_of_kept"])
        dominance = la.check_contralateral_dominance(fractions)
        self.assertEqual(dominance["contra_greater"].tolist(), [False, False])
        self.assertEqual(dominance["frac_responsive_of_kept_ipsi"].tolist(), [1.0, 0.75])

    def test_average_sets_within_fish(self):
        contrasts = pd.DataFrame({"fish_id": ["a", "a", "b", "b"], "stim_set": ["L", "R"] * 2,
                                  "d": [0.2, 0.6, 0.0, nan]})
        strict = la.average_sets_within_fish(contrasts, "d")
        np.testing.assert_allclose(strict["d"], [0.4, nan])
        self.assertEqual(strict["n_sets_used"].tolist(), [2, 1])
        np.testing.assert_allclose(la.average_sets_within_fish(contrasts, "d", require_all_sets=False)["d"],
                                   [0.4, 0.0])

    def test_preferred_position_table(self):
        table = la.selective_by_preferred_position(_neuron_sets(), 2)
        expected = {("L", "ipsi"): ([1, 1], [0.25, 0.25]), ("L", "contra"): ([1, 0], [1 / 3, 0]),
                    ("R", "ipsi"): ([1, 0], [1 / 3, 0]), ("R", "contra"): ([0, 1], [0, 1 / 3])}
        for (stim_set, laterality), (counts, fractions) in expected.items():
            cell = _cell(table, stim_set, laterality)
            self.assertEqual(cell["n_selective"].tolist(), counts)
            np.testing.assert_allclose(cell["frac_of_responsive"], fractions)
        with self.assertRaises(ValueError):
            la.selective_by_preferred_position(_neuron_sets(), 1)

    def test_mean_by_laterality_and_set_values(self):
        values = np.array([0, 1, 2, 3, 4, nan, 6, 7, 8.0])
        sets = la.add_set_values(_neuron_sets(), {"L": values, "R": values}, "v", 9)
        means = la.mean_by_laterality(sets, "v", "responsive")
        self.assertEqual(_cell(means, "L", "ipsi")["n_neurons"].item(), 3)
        self.assertAlmostEqual(_cell(means, "L", "ipsi")["v"].item(), 17 / 3)
        self.assertEqual(_cell(means, "L", "contra")["n_neurons"].item(), 3)
        self.assertAlmostEqual(_cell(means, "L", "contra")["v"].item(), 1.0)
        selective = la.mean_by_laterality(sets, "v", "selective")
        self.assertEqual(_cell(selective, "L", "contra")[["n_neurons", "v"]].iloc[0].tolist(), [1, 2.0])
        added = la.add_set_values(_neuron_sets(), {"L": np.arange(9) * 10.0, "R": np.arange(9) * 100.0}, "x", 9)
        self.assertEqual(added.loc[added["stim_set"] == "L", "x"].tolist(), [0, 10, 20, 30, 40, 50, 60, 70])
        self.assertEqual(added.loc[added["stim_set"] == "R", "x"].tolist(), [0, 100, 200, 300, 400, 500, 600, 700])
        with self.assertRaises(ValueError):
            la.add_set_values(_neuron_sets(), {"L": np.zeros(8), "R": np.zeros(8)}, "x", 9)
        with self.assertRaises(ValueError):
            la.add_set_values(_neuron_sets(), {"L": np.zeros(9)}, "x", 9)


class GroupRuleTests(unittest.TestCase):
    def test_make_group_rule(self):
        self.assertEqual(_rule(), {"method": "mean_x_reliability", "min_active_reps": 2,
                                   "require_positive_response": True, "sparseness_threshold": 0.7,
                                   "require_active_preferred": True, "min_shared_active": None})
        with self.assertRaises(ValueError):
            la.make_group_rule("max", ACTIVE_NEURON, SELECTIVE_NEURON, SHARED_NEURON)
        with self.assertRaises(ValueError):
            la.make_group_rule("mean", {}, SELECTIVE_NEURON, SHARED_NEURON)

    def test_method_dependent_neuron(self):
        auc, decisions = np.zeros((1, 4, 4)), np.zeros((1, 4, 4))
        auc[0, 0], decisions[0, 0] = 10, 1
        auc[0, 1], decisions[0, 1, 0] = 10, 1
        mean = la.assign_groups_from_trials(auc, decisions, _rule("mean"))
        np.testing.assert_allclose(mean["response"], [[10, 10, 0, 0]])
        np.testing.assert_allclose(mean["sparseness"], [2 / 3])
        self.assertEqual((mean["n_active"][0], mean["partial"][0], mean["selective"][0]), (1, True, False))
        weighted = la.assign_groups_from_trials(auc, decisions, _rule())
        np.testing.assert_allclose(weighted["response"], [[10, 2.5, 0, 0]])
        np.testing.assert_allclose(weighted["sparseness"], [0.8431372549])
        self.assertEqual((weighted["selective"][0], weighted["preferred_index"][0]), (True, 0))
        labels = ["B1", "B2", "B3", "B4"]
        self.assertEqual(la.group_labels_from_trials(weighted, labels).tolist(), ["B1"])
        self.assertEqual(la.group_labels_from_trials(mean, labels).tolist(), ["partial"])
        with self.assertRaises(ValueError):
            la.assign_groups_from_trials(auc, decisions, {**_rule(), "min_shared_active": 5})

    def test_contract_with_reference_space_groups(self):
        rng = np.random.default_rng(0)
        auc = rng.normal(0.5, 1, (300, 4, 4))
        decisions = (rng.random((300, 4, 4)) < 0.4).astype(float)
        labels = ["B1", "B2", "B3", "B4"]
        for method in TRIAL_RESPONSE_METHODS:
            for min_shared, require_active in ((None, True), (3, True), (None, False)):
                with self.subTest(method=method, min_shared=min_shared, require_active=require_active):
                    rule = {**_rule(method), "min_shared_active": min_shared,
                            "require_active_preferred": require_active}
                    groups = la.assign_groups_from_trials(auc, decisions, rule)
                    table = pd.DataFrame(groups["active"], columns=labels)
                    table["p_sparseness"] = groups["sparseness"]
                    table["p_preferred"] = [labels[i] if i >= 0 else nan for i in groups["preferred_index"]]
                    reference = add_shared_selective_groups(table, "p", labels, min_shared, 0.7,
                                                            require_active=require_active)
                    ours = pd.Series(la.group_labels_from_trials(groups, labels), dtype=object).fillna("none")
                    self.assertEqual(reference["p_group"].astype(object).fillna("none").tolist(), ours.tolist())
                    np.testing.assert_array_equal(reference["p_n_active"].to_numpy(), groups["n_active"])


class ShuffleNullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.permutations = la.draw_within_repetition_permutations(np.random.default_rng(1), 1, 6400, 4, 4)
        auc, decisions = np.zeros((2, 4, 4)), np.zeros((2, 4, 4))
        auc[0], decisions[0] = 5, 1
        auc[1, 0], decisions[1, 0] = 5, 1
        cls.auc, cls.decisions = auc, decisions
        cls.null = la.stimulus_label_shuffle_null(auc, decisions, ["f", "f"], ["ipsi", "contra"], _rule(),
                                                  cls.permutations, chunk_size=7, n_secondary_permutations=6400)

    def test_permutation_draws(self):
        perms = la.draw_within_repetition_permutations(np.random.default_rng(0), 2, 3, 4, 4)
        self.assertEqual(perms.shape, (2, 3, 4, 4))
        self.assertTrue((np.sort(perms, axis=-1) == np.arange(4)).all())
        np.testing.assert_array_equal(perms, la.draw_within_repetition_permutations(np.random.default_rng(0),
                                                                                    2, 3, 4, 4))
        np.testing.assert_array_equal(self.permutations[0, 0], [[0, 1, 2, 3], [3, 0, 2, 1], [3, 0, 1, 2],
                                                                [2, 3, 1, 0]])
        with self.assertRaises(ValueError):
            la.draw_within_repetition_permutations(np.random.default_rng(0), 0, 3, 4, 4)
        with self.assertRaises(ValueError):
            la.draw_within_repetition_permutations(0, 1, 3, 4, 4)

    def test_null_probabilities(self):
        neuron = self.null["neuron"]
        u, s = neuron.iloc[0], neuron.iloc[1]
        self.assertEqual(u["observed_group_class"], "shared")
        self.assertEqual((u["null_prob_shared"], u["null_prob_selective"], u["null_prob_responsive"]), (1.0, 0.0, 1.0))
        self.assertEqual(s["observed_group_class"], "selective")
        self.assertAlmostEqual(s["null_prob_selective"], 0.194375)
        self.assertLess(abs(s["null_prob_selective"] - 52 / 256), 0.02)
        self.assertAlmostEqual(s["null_prob_partial"], 0.708125)
        self.assertAlmostEqual(s["null_prob_responsive"], 0.9025)
        np.testing.assert_allclose([s[f"null_prob_selective_at_{k}"] for k in range(4)],
                                   [0.04734375, 0.0496875, 0.050625, 0.04671875])

    def test_chunk_independence_and_counts(self):
        whole = la.stimulus_label_shuffle_null(self.auc, self.decisions, ["f", "f"], ["ipsi", "contra"], _rule(),
                                               self.permutations, chunk_size=6400, n_secondary_permutations=6400)
        for key in ("neuron", "null_counts", "selected_null_consistency"):
            assert_frame_equal(self.null[key], whole[key], check_exact=True)
        counts = self.null["null_counts"]
        self.assertEqual(len(counts), 6400 * 2)
        for (fish, stratum), group in counts.groupby(["fish_id", "stratum"]):
            rows = self.null["neuron"][(self.null["neuron"]["stratum"] == stratum).to_numpy()]
            self.assertAlmostEqual(group["n_selective"].mean(), rows["null_prob_selective"].sum())

    def test_chunk_independence_random_data(self):
        rng = np.random.default_rng(3)
        auc = rng.normal(0.5, 1, (40, 4, 4))
        decisions = (rng.random((40, 4, 4)) < 0.5).astype(float)
        fish = np.repeat(["a", "b"], 20)
        stratum = np.tile(["ipsi", "contra", None, "ipsi"], 10)
        perms = la.draw_within_repetition_permutations(np.random.default_rng(4), 2, 50, 4, 4)
        results = [la.stimulus_label_shuffle_null(auc, decisions, fish, stratum, _rule("mean"), perms, chunk_size=c,
                                                  n_secondary_permutations=30) for c in (3, 50)]
        for key in ("neuron", "null_counts", "selected_null_consistency"):
            assert_frame_equal(results[0][key], results[1][key], check_exact=True)
        self.assertEqual(results[0]["null_counts"]["stratum"].unique().tolist(), ["ipsi", "contra", "unplaced"])

    def test_secondary_null(self):
        neuron = self.null["neuron"]
        self.assertAlmostEqual(neuron.loc[1, "null_mean_cv_contrast"], -0.66707064)
        self.assertEqual(neuron.loc[1, "null_n_cv_defined"], 5776)
        self.assertLess(abs(neuron.loc[1, "null_mean_cv_contrast"] + 152 / 232), 0.03)
        self.assertTrue(np.isnan(neuron.loc[0, "null_mean_cv_contrast"]))
        self.assertEqual(neuron.loc[0, "null_n_cv_defined"], 0)
        consistency = self.null["selected_null_consistency"]
        totals = consistency.groupby("stratum")[["n_selective", "n_defined", "sum_consistency"]].sum()
        self.assertEqual(totals.loc["contra"].tolist(), [1244, 114, 114.0])
        self.assertEqual(totals.loc["ipsi"].tolist(), [0, 0, 0.0])

    def test_null_corrects_cross_validation_bias(self):
        rng = np.random.default_rng(0)
        auc = rng.normal(0.2, 1, (500, 4, 4))
        decisions = np.ones_like(auc)
        perms = la.draw_within_repetition_permutations(np.random.default_rng(1), 1, 200, 4, 4)
        null = la.stimulus_label_shuffle_null(auc, decisions, ["f"] * 500, ["ipsi"] * 500, _rule("mean"), perms,
                                              n_secondary_permutations=200)
        observed = la.cross_validated_selectivity(auc, decisions, "mean")["cv_contrast"]
        self.assertLess(np.nanmean(observed), -0.2)
        self.assertLess(abs(np.nanmean(observed - null["neuron"]["null_mean_cv_contrast"].to_numpy())), 0.03)

    def test_invalid_null_inputs(self):
        args = (self.auc, self.decisions, ["f", "f"], ["ipsi", "contra"])
        with self.assertRaises(ValueError):
            la.stimulus_label_shuffle_null(*args, _rule(), self.permutations[:, :, :, :3])
        with self.assertRaises(ValueError):
            la.stimulus_label_shuffle_null(*args, _rule(), np.zeros((1, 2, 4, 4), dtype=int))
        with self.assertRaises(ValueError):
            la.stimulus_label_shuffle_null(*args, _rule(), self.permutations, chunk_size=0)
        with self.assertRaises(ValueError):
            la.stimulus_label_shuffle_null(*args, _rule("active_only"), self.permutations, n_secondary_permutations=1)
        with self.assertRaises(ValueError):
            la.stimulus_label_shuffle_null(self.auc, self.decisions, ["f", "g"], ["ipsi", "contra"], _rule(),
                                           self.permutations)

    def test_summarize_null_counts(self):
        null = pd.DataFrame({"permutation": range(5), "fish_id": "f", "stratum": "ipsi",
                             "n_selective": [0, 1, 2, 3, 4]})
        observed = pd.DataFrame({"fish_id": ["f"], "stratum": ["ipsi"], "n_selective": [3]})
        row = la.summarize_null_counts(null, observed).iloc[0]
        np.testing.assert_allclose(row[["observed", "null_mean", "null_q025", "null_q975", "p_count", "excess",
                                        "n_permutations"]].to_numpy(dtype=float), [3, 2, 0.1, 3.9, 0.5, 1, 5])
        with self.assertRaises(ValueError):
            la.summarize_null_counts(null, observed.assign(stratum="contra"))


class NullExcessTests(unittest.TestCase):
    def setUp(self):
        at = np.zeros((9, 2))
        at[2], at[3], at[4], at[5], at[7] = [0.4, 0.1], [0.1, 0], [0.5, 0], [0, 0.25], [0.25, 0]
        self.null = pd.DataFrame({"fish_id": ["A"] * 9, "null_prob_selective": at.sum(axis=1),
                                  "null_prob_selective_at_0": at[:, 0], "null_prob_selective_at_1": at[:, 1]})
        sets = _neuron_sets()
        self.left = sets[sets["stim_set"] == "L"].reset_index(drop=True)

    def test_excess(self):
        table = la.null_excess_by_laterality(self.left, {"L": self.null})
        ipsi, contra = _cell(table, "L", "ipsi").iloc[0], _cell(table, "L", "contra").iloc[0]
        np.testing.assert_allclose(ipsi[["n_responsive", "observed_selective", "null_expected_selective",
                                         "excess_count", "observed_fraction", "null_fraction",
                                         "excess_fraction"]].to_numpy(dtype=float), [4, 2, 1.0, 1.0, 0.5, 0.25, 0.25])
        np.testing.assert_allclose(contra[["n_responsive", "observed_selective", "null_expected_selective",
                                           "excess_count", "excess_fraction"]].to_numpy(dtype=float),
                                   [3, 1, 0.6, 0.4, 0.4 / 3])
        p1 = la.laterality_contrasts(table, ["excess_fraction"])["excess_fraction_ipsi_minus_contra"].item()
        self.assertAlmostEqual(p1, 0.25 - 0.4 / 3)

    def test_excluding_first_position(self):
        table = la.null_excess_by_laterality(self.left, {"L": self.null}, exclude_preferred_positions=(0,))
        ipsi, contra = _cell(table, "L", "ipsi").iloc[0], _cell(table, "L", "contra").iloc[0]
        self.assertEqual((ipsi["observed_selective"], contra["observed_selective"]), (1, 0))
        self.assertAlmostEqual(ipsi["null_expected_selective"], 0.25)
        self.assertAlmostEqual(ipsi["excess_fraction"], 0.1875)
        self.assertAlmostEqual(contra["null_expected_selective"], 0.1)
        self.assertAlmostEqual(contra["excess_fraction"], -0.1 / 3)
        with self.assertRaises(ValueError):
            la.null_excess_by_laterality(self.left, {"L": self.null}, exclude_preferred_positions=(2,))
        with self.assertRaises(ValueError):
            la.null_excess_by_laterality(self.left, {"L": self.null.assign(fish_id="B")})
        with self.assertRaises(ValueError):
            la.null_excess_by_laterality(_neuron_sets(), {"L": self.null})


class HeldOutPreferenceTests(unittest.TestCase):
    @staticmethod
    def _neurons():
        auc, decisions = np.zeros((3, 4, 4)), np.zeros((3, 4, 4))
        auc[0, 0], decisions[0, 0] = 5, 1
        auc[1, 0, [0, 1]], auc[1, 1, [2, 3]] = 5, 5
        decisions[1, 0, [0, 1]], decisions[1, 1, [2, 3]] = 1, 1
        return auc, decisions

    def test_repetition_splits(self):
        self.assertEqual(la.repetition_splits(4), [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))])
        self.assertEqual(len(la.repetition_splits(6)), 10)
        with self.assertRaises(ValueError):
            la.repetition_splits(3)

    def test_split_half_consistency(self):
        auc, decisions = self._neurons()
        for method in ("mean", "mean_x_reliability"):
            result = la.split_half_preference_consistency(auc, decisions, method)
            self.assertEqual(result["n_defined"].tolist(), [3, 1, 0])
            self.assertEqual(result["n_same"].tolist(), [3, 0, 0])
            np.testing.assert_allclose(result["consistency"], [1.0, 0.0, nan])
        with self.assertRaises(ValueError):
            la.split_half_preference_consistency(auc, decisions, "active_only")

    def test_cross_validated_selectivity(self):
        auc, decisions = self._neurons()
        result = la.cross_validated_selectivity(auc[:2], decisions[:2], "mean")
        np.testing.assert_allclose(result["cv_contrast"], [1.0, -1.0])
        self.assertEqual(result["n_defined"].tolist(), [6, 2])
        untuned = la.cross_validated_selectivity(np.full((1, 4, 4), 5.0), np.ones((1, 4, 4)), "mean")
        self.assertTrue(np.isnan(untuned["cv_contrast"][0]))
        self.assertEqual(untuned["n_defined"][0], 0)
        with self.assertRaises(ValueError):
            la.cross_validated_selectivity(auc, decisions, "max")

    def test_consistency_vs_selection_null(self):
        observed = pd.DataFrame({"fish_id": ["f"], "stim_set": ["L"], "laterality": ["ipsi"], "n_neurons": [3],
                                 "consistency": [0.9]})
        null = pd.DataFrame({"permutation": [0, 1], "fish_id": "f", "stim_set": "L", "laterality": "ipsi",
                             "n_selective": [3, 2], "n_defined": [2, 1], "sum_consistency": [2.0, 0.0]})
        row = la.consistency_vs_selection_null(observed, null).iloc[0]
        np.testing.assert_allclose(row[["null_mean_consistency", "null_q025", "null_q975", "n_null_permutations",
                                        "excess_consistency"]].to_numpy(dtype=float),
                                   [2 / 3, 0.025, 0.975, 2, 0.9 - 2 / 3])
        with self.assertRaises(ValueError):
            la.consistency_vs_selection_null(observed.assign(laterality="contra"), null)


class AmplitudeReliabilityTests(unittest.TestCase):
    def test_set_trial_metrics(self):
        auc = np.repeat(np.array([1.0, 5, 2, 0])[None, :, None], 4, axis=2)
        decisions = np.zeros((1, 4, 4))
        for stimulus, count in enumerate([4, 2, 3, 0]):
            decisions[0, stimulus, :count] = 1
        sets = pd.DataFrame({"tensor_row": [0], "stim_set": ["L"]})
        row = la.add_set_trial_metrics(sets, auc, decisions, {"L": [0, 1, 2, 3]}).iloc[0]
        self.assertEqual((row["peak_mean_auc"], row["peak_mean_position"], row["preferred_reliability"]),
                         (5.0, 1, 2.0))
        with self.assertRaises(ValueError):
            la.add_set_trial_metrics(sets.assign(tensor_row=1), auc, decisions, {"L": [0, 1, 2, 3]})

    def test_bins(self):
        sets = pd.DataFrame({"fish_id": ["f"] * 7 + ["g"] * 2, "stim_set": "L",
                             "responsive": [True] * 6 + [False] + [True] * 2,
                             "peak_mean_auc": [1, 2, 3, 4, 5, 6, 7, 1, 2.0],
                             "preferred_reliability": [0, 1, 2, 3, 4, 4, 4, 4, 4.0]})
        binned = la.add_amplitude_reliability_bins(sets)
        np.testing.assert_array_equal(binned["amp_bin"], [0, 0, 1, 1, 2, 2, nan, nan, nan])
        np.testing.assert_array_equal(binned["rel_bin"], [0, 0, 0, 1, 2, 2, nan, 2, 2])

    def test_stratified_excess(self):
        sets = pd.DataFrame({"fish_id": "f", "stim_set": "L", "laterality": ["ipsi", "contra"] * 4,
                             "responsive": True, "amp_bin": [0.0] * 4 + [1.0] * 4, "rel_bin": 0.0,
                             "selective": np.array([1, 0, 1, 0, 0, 0, 1, 0], dtype=bool),
                             "null_prob_selective": 0.5})
        result = la.stratified_excess(sets, min_neurons=1)
        strata = result["strata"]
        self.assertEqual(strata["n"].tolist(), [2, 2, 2, 2])
        np.testing.assert_allclose(strata["observed_fraction"], [1.0, 0.0, 0.5, 0.0])
        np.testing.assert_allclose(strata["excess"], [0.5, -0.5, 0.0, -0.5])
        by_set = result["by_fish_set"].iloc[0]
        self.assertEqual((by_set["excess_ipsi_minus_contra"], by_set["n_strata_used"], by_set["n_strata_skipped"]),
                         (0.75, 2, 0))
        strict = la.stratified_excess(sets, min_neurons=3)["by_fish_set"].iloc[0]
        self.assertTrue(np.isnan(strict["excess_ipsi_minus_contra"]))
        self.assertEqual((strict["n_strata_used"], strict["n_strata_skipped"]), (0, 2))


class CrossSetAssociationTests(unittest.TestCase):
    def test_cross_set_table(self):
        cross = la.build_cross_set_table(_neuron_sets())
        self.assertEqual(len(cross), 8)
        columns = ["hemisphere", "ipsi_set", "ipsi_group_class", "ipsi_n_active", "contra_set", "contra_group_class"]
        self.assertEqual(cross.loc[0, columns].tolist(), ["right", "R", "selective", 1, "L", "shared"])
        self.assertEqual(cross.loc[2, ["ipsi_group_class", "contra_group_class"]].tolist(), ["shared", "selective"])
        self.assertEqual(cross.loc[3, ["ipsi_group_class", "contra_group_class"]].tolist(), ["none", "none"])
        self.assertEqual(cross.loc[4, columns].tolist(), ["left", "L", "selective", 1, "R", "shared"])
        self.assertEqual(cross.loc[5, ["ipsi_group_class", "ipsi_n_active", "contra_group_class"]].tolist(),
                         ["partial", 1, "shared"])
        self.assertEqual(cross.loc[7, ["ipsi_group_class", "ipsi_n_active", "contra_group_class"]].tolist(),
                         ["selective", 1, "none"])
        same_field = la.build_neuron_set_table(_labelled_table(), SETS, PREFIXES, {"L": "left", "R": "left"})
        with self.assertRaises(ValueError):
            la.build_cross_set_table(same_field)

    @staticmethod
    def _expand(fish, table):
        (a, b), (c, d) = table
        rows = [(True, True)] * a + [(True, False)] * b + [(False, True)] * c + [(False, False)] * d
        return pd.DataFrame({"fish_id": fish, "exposure": [r[0] for r in rows], "outcome": [r[1] for r in rows]})

    def test_stratified_odds_ratio(self):
        table = pd.concat([self._expand("f1", [[8, 2], [2, 8]]), self._expand("f2", [[4, 4], [2, 6]])],
                          ignore_index=True)
        result = la.stratified_odds_ratio(table, "exposure", "outcome", ["fish_id"])
        np.testing.assert_allclose(result["per_fish"]["odds_ratio"], [16.0, 3.0])
        pooled = result["pooled"]
        np.testing.assert_allclose([pooled["odds_ratio"], pooled["ci_low"], pooled["ci_high"],
                                    pooled["breslow_day_p"]], [6.7142857, 1.5370603, 29.3297753, 0.2773943],
                                   rtol=1e-6)
        self.assertEqual((pooled["n_strata_used"], pooled["n_strata_dropped"]), (2, 0))
        np.testing.assert_allclose(result["leave_one_fish_out"]["odds_ratio"], [3.0, 16.0])
        with_f3 = la.stratified_odds_ratio(pd.concat([table, self._expand("f3", [[0, 3], [0, 5]])],
                                                     ignore_index=True), "exposure", "outcome", ["fish_id"])
        self.assertEqual(with_f3["per_stratum"]["used"].tolist(), [True, True, False])
        self.assertEqual(with_f3["pooled"]["n_strata_dropped"], 1)
        self.assertAlmostEqual(with_f3["pooled"]["odds_ratio"], pooled["odds_ratio"])
        f3 = with_f3["per_fish"].iloc[2]
        self.assertTrue(np.isnan(f3["odds_ratio"]))
        self.assertEqual(f3["n_strata_used"], 0)
        with self.assertRaises(ValueError):
            la.stratified_odds_ratio(table.assign(exposure=1), "exposure", "outcome", ["fish_id"])

    def test_identity_association_by_hemisphere(self):
        result = la.identity_association_by_hemisphere(la.build_cross_set_table(_neuron_sets()))
        self.assertEqual(list(result), ["right", "left"])
        left = result["left"]["per_stratum"]
        self.assertEqual(left[["a", "b", "c", "d", "used"]].iloc[0].tolist(), [1, 1, 1, 0, True])
        self.assertEqual(result["left"]["pooled"]["odds_ratio"], 0.0)
        self.assertEqual(result["left"]["pooled"]["n_strata_used"], 1)
        right = result["right"]["per_stratum"]
        self.assertEqual(right[["a", "b", "c", "d", "used"]].iloc[0].tolist(), [1, 0, 1, 0, False])
        self.assertTrue(np.isnan(result["right"]["pooled"]["odds_ratio"]))
        self.assertEqual(result["right"]["pooled"]["n_strata_used"], 0)


class TopographyTests(unittest.TestCase):
    def test_tuning_centre(self):
        angles = [49, 79, 109, 139]
        responses = [[1, 1, 1, 1], [0, 0, 0, 2], [1, 0, 0, 1], [2, -5, 0, 0], [-1, 0, 0, 0], [nan, 1, 0, 1]]
        np.testing.assert_allclose(la.compute_tuning_centre(responses, angles), [94, 139, 94, 49, nan, 109])
        with self.assertRaises(ValueError):
            la.compute_tuning_centre([[1, 2]], angles)

    def test_preference_angles(self):
        responses = {"L": np.ones((9, 2)), "R": np.ones((9, 2))}
        angled = la.add_preference_angles(_neuron_sets(), responses, {"L": [10, 30], "R": [10, 30]})
        np.testing.assert_allclose(angled["tuning_centre_deg"], 20.0)
        np.testing.assert_array_equal(angled.loc[angled["stim_set"] == "L", "preferred_angle_deg"],
                                      [10, 30, 10, nan, 10, 30, 10, 30])

    def test_spearman_by_fish(self):
        values = [0, 0, 1, 1, 2, 2, 3, 3]
        table = pd.DataFrame({"fish_id": ["a"] * 8 + ["b"] * 8 + ["c"] * 3,
                              "v": values * 2 + [0, 1, 2],
                              "ap": list(range(1, 9)) + list(range(101, 109)) + [1, 2, 3],
                              "lat": list(range(8, 0, -1)) * 2 + [3, 2, 1]})
        result = la.spearman_by_fish(table, "v", ["ap", "lat"], np.random.default_rng(0), n_permutations=999)
        per_fish = result["per_fish"].set_index(["fish_id", "axis"])
        for fish in ("a", "b"):
            self.assertAlmostEqual(per_fish.loc[(fish, "ap"), "rho"], 0.9759001, places=6)
            self.assertAlmostEqual(per_fish.loc[(fish, "lat"), "rho"], -0.9759001, places=6)
        self.assertFalse(per_fish.loc[("c", "ap"), "included"])
        self.assertTrue(np.isnan(per_fish.loc[("c", "ap"), "rho"]))
        for axis in ("ap", "lat"):
            self.assertAlmostEqual(per_fish.loc[("a", axis), "p_permutation"], 0.003)
            self.assertAlmostEqual(per_fish.loc[("b", axis), "p_permutation"], 0.001)
        summary = result["summary"].set_index("axis")
        self.assertEqual(summary.loc["ap", ["n_included", "n_positive", "n_negative"]].tolist(), [2, 2, 0])
        self.assertAlmostEqual(summary.loc["ap", "mean_rho"], 0.9759001, places=6)
        self.assertAlmostEqual(summary.loc["lat", "mean_rho"], -0.9759001, places=6)
        self.assertEqual(summary.loc["lat", ["n_positive", "n_negative"]].tolist(), [0, 2])
        np.testing.assert_allclose(summary["p_mean"], [0.001, 0.001])
        self.assertEqual(result["per_fish"].attrs["n_dropped"], 0)
        with self.assertRaises(ValueError):
            la.spearman_by_fish(table, "v", ["ap"], np.random.default_rng(0), n_permutations=0)


if __name__ == "__main__":
    unittest.main()


class OrchestrationTests(unittest.TestCase):
    """The per-set wrappers equal the direct calls they combine."""

    @staticmethod
    def _tensor():
        rng = np.random.default_rng(3)
        auc = rng.normal(2.0, 3.0, size=(9, 4, 4))
        decisions = (rng.random((9, 4, 4)) < 0.6).astype(float)
        return auc, decisions, {"L": [0, 1], "R": [2, 3]}

    def test_wrappers_match_direct_calls(self):
        auc, decisions, columns = self._tensor()
        table = _labelled_table()
        rule = _rule()
        nulls = la.run_shuffle_nulls(auc, decisions, columns, table["fish_id"], table["hemisphere"], FIELD, rule,
                                     np.random.default_rng(7), 20, n_secondary_permutations=10)
        rng = np.random.default_rng(7)
        for stim_set, field in FIELD.items():
            hem = table["hemisphere"].to_numpy(dtype=object)
            stratum = [None if pd.isna(h) else ("ipsi" if h == field else "contra") for h in hem]
            permutations = la.draw_within_repetition_permutations(rng, 1, 20, 2, 4)
            direct = la.stimulus_label_shuffle_null(auc[:, columns[stim_set]], decisions[:, columns[stim_set]],
                                                    table["fish_id"], stratum, rule, permutations,
                                                    n_secondary_permutations=10)
            assert_frame_equal(nulls[stim_set]["neuron"], direct["neuron"])
            assert_frame_equal(nulls[stim_set]["null_counts"], direct["null_counts"])
        counts = la.observed_vs_null_selective(nulls)
        for stim_set in FIELD:
            observed = nulls[stim_set]["neuron"].groupby("stratum")["observed_group_class"].apply(
                lambda v: int((v == "selective").sum()))
            mine = counts[counts["stim_set"] == stim_set].set_index("stratum")["observed"]
            self.assertEqual(mine.to_dict(), observed.astype(float).to_dict())

        neuron_sets = _neuron_sets()
        held_out = la.add_held_out_selectivity(neuron_sets, auc, decisions, columns, "mean_x_reliability", nulls)
        expected = la.cross_validated_selectivity(auc[:, columns["L"]], decisions[:, columns["L"]],
                                                  "mean_x_reliability")["cv_contrast"]
        rows = held_out["stim_set"] == "L"
        np.testing.assert_allclose(held_out.loc[rows, "cv_contrast"],
                                   expected[held_out.loc[rows, "tensor_row"]], equal_nan=True)
        np.testing.assert_allclose(held_out["cv_excess"], held_out["cv_contrast"] - held_out["null_mean_cv_contrast"],
                                   equal_nan=True)
        split = la.split_half_versus_null(neuron_sets, auc, decisions, columns, "mean_x_reliability", nulls)
        self.assertEqual(list(split.columns[:3]), ["fish_id", "stim_set", "laterality"])
        self.assertFalse((split["laterality"] == la.UNPLACED_STRATUM).any())
