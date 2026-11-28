"""Known-output tests for the repetition-combining methods of lifetime sparseness."""

import unittest

import numpy as np
import pandas as pd

from src.response_metrics import compute_zscore_response_auc
from src.several_fish_diagnostics import build_activity_response_weights, build_lifetime_sparseness_summary

N_TIME = 30  # 1 frame per second, no prestimulus period
TIMING = {"fps_2p": 1.0, "t_pre_s": 0.0}
ACTIVE_SETTINGS = {"motion_onset_s": 8.0, "tau_s": 1.0, "active_fraction_threshold": 0.10, "min_epoch_s": 1.0,
                   "min_active_reps": 2, "expected_reps": 4, "require_expected_reps": True}
DURATION = {"static_before_sec": 8.0, "motion_sec": 2.0, "static_after_sec": 0.0}


def _fish():
    """One neuron, stimuli A (id 1) and B (id 2), four repetitions.

    A: z = 10 in every repetition, significant in every repetition (active).
    B: z = 40 in repetition 1 only, significant only there (not active: 1 of 4).
    Mean responses are equal; the median, the activity gate and the reliability
    weight all favour A.
    """
    z_a = np.full((1, N_TIME, 4), 10.0)
    z_b = np.zeros((1, N_TIME, 4))
    z_b[:, :, 0] = 40.0
    raster_a = np.ones((1, N_TIME, 4))
    raster_b = np.zeros((1, N_TIME, 4))
    raster_b[:, :, 0] = 1.0
    return {"trial_aligned_traces_z_core": {1: z_a, 2: z_b}, "trial_aligned_traces_raster": {1: raster_a, 2: raster_b},
            "stimuli_durations": {"A": DURATION, "B": DURATION}, "stimuli_id_map": {"A": 1, "B": 2},
            "kept_neuron_indices": np.array([0])}


class RepetitionStatisticTests(unittest.TestCase):
    def test_median_ignores_one_outlier_repetition(self):
        trace = np.zeros((1, 3, 4))
        trace[0, :, :] = [10.0, 0.0, 0.0, 2.0]  # constant over the 3 frames of each repetition
        mean = compute_zscore_response_auc(trace, frame_indices=[0, 1, 2], fps_2p=1.0)
        median = compute_zscore_response_auc(trace, frame_indices=[0, 1, 2], fps_2p=1.0, rep_statistic="median")
        self.assertAlmostEqual(mean[0], 2 * 3.0)  # AUC over 2 s
        self.assertAlmostEqual(median[0], 2 * 1.0)

    def test_unknown_statistic_is_rejected(self):
        with self.assertRaises(ValueError):
            compute_zscore_response_auc(np.zeros((1, 2, 4)), [0, 1], fps_2p=1.0, rep_statistic="max")


class ActivityWeightTests(unittest.TestCase):
    def test_weights_follow_fish_and_stimulus_order(self):
        active = {"a": pd.DataFrame({1: [1, 0], 2: [0, 1]}), "b": pd.DataFrame({1: [1], 2: [1]})}
        counts = {"a": pd.DataFrame({1: [4, 1], 2: [0, 2]}), "b": pd.DataFrame({1: [3], 2: [2]})}
        gate = build_activity_response_weights(active, counts, ["b", "a"], [2, 1], 4, "active_only")
        np.testing.assert_array_equal(gate, [[1, 1], [0, 1], [1, 0]])
        reliability = build_activity_response_weights(active, counts, ["b", "a"], [2, 1], 4, "mean_x_reliability")
        np.testing.assert_allclose(reliability, [[0.5, 0.75], [0.0, 1.0], [0.5, 0.25]])


class SparsenessMethodTests(unittest.TestCase):
    @staticmethod
    def _sparseness(method):
        data = {"f": _fish()}
        summary = build_lifetime_sparseness_summary(data, ["f"], data["f"], TIMING, ["A", "B"],
                                                    response_method=method, active_settings=ACTIVE_SETTINGS)
        row = summary["summary_table"].iloc[0]
        return row["lifetime_sparseness"], row["preferred_stimulus"]

    def test_mean_sees_equal_responses(self):
        sparseness, _ = self._sparseness("mean")
        self.assertAlmostEqual(sparseness, 0.0)

    def test_median_and_activity_gate_make_the_neuron_selective(self):
        for method in ("median", "active_only"):
            sparseness, preferred = self._sparseness(method)
            self.assertAlmostEqual(sparseness, 1.0, msg=method)
            self.assertEqual(preferred, "A", msg=method)

    def test_reliability_weight(self):
        sparseness, preferred = self._sparseness("mean_x_reliability")
        responses = np.array([1.0, 0.25])  # A x 4/4, B x 1/4 (equal means)
        expected = (1 - responses.mean() ** 2 / (responses ** 2).mean()) / (1 - 1 / 2)
        self.assertAlmostEqual(sparseness, expected)
        self.assertEqual(preferred, "A")

    def test_activity_methods_need_settings(self):
        data = {"f": _fish()}
        with self.assertRaises(ValueError):
            build_lifetime_sparseness_summary(data, ["f"], data["f"], TIMING, ["A", "B"], response_method="active_only")
        with self.assertRaises(ValueError):
            build_lifetime_sparseness_summary(data, ["f"], data["f"], TIMING, ["A", "B"], response_method="max")


if __name__ == "__main__":
    unittest.main()


class PositiveResponseRuleTests(unittest.TestCase):
    def test_active_decision_needs_positive_mean_response(self):
        """B passes the significant-frame rule in every repetition but its z-score is below baseline."""
        from src.active_neuron_analysis import build_active_neuron_matrices_all_fish

        fish = _fish()
        fish["trial_aligned_traces_z_core"][2] = np.full((1, N_TIME, 4), -1.0)
        fish["trial_aligned_traces_raster"][2] = np.ones((1, N_TIME, 4))
        settings = {**ACTIVE_SETTINGS, "fps_2p": 1.0, "t_pre_s": 0.0}
        plain = build_active_neuron_matrices_all_fish({"f": fish}, ["f"], stim_order=[1, 2], **settings)
        gated = build_active_neuron_matrices_all_fish({"f": fish}, ["f"], stim_order=[1, 2],
                                                      require_positive_response=True, **settings)
        self.assertEqual(plain["f"].iloc[0].tolist(), [1, 1])
        self.assertEqual(gated["f"].iloc[0].tolist(), [1, 0])


class ArrayLifetimeSparsenessTests(unittest.TestCase):
    ROWS = [[1, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [-1, 2, 0, 0], [np.nan, 1, 0, 0], [2, 1, 0, 0]]
    EXPECTED = [1.0, 0.0, np.nan, 1.0, 1.0, 0.7333333333]

    def test_known_values_and_axis(self):
        from src.response_selectivity import compute_lifetime_sparseness

        rows = np.array(self.ROWS, dtype=float)
        np.testing.assert_allclose(compute_lifetime_sparseness(rows), self.EXPECTED)
        np.testing.assert_allclose(compute_lifetime_sparseness(rows.T, axis=0), self.EXPECTED)
        self.assertEqual(compute_lifetime_sparseness(rows[0]).shape, ())
        np.testing.assert_array_equal(rows, np.array(self.ROWS, dtype=float))  # input unchanged
        with self.assertRaises(ValueError):
            compute_lifetime_sparseness(np.ones((3, 1)))

    def test_equals_per_neuron_metrics(self):
        from src.response_selectivity import compute_lifetime_sparseness, compute_stimulus_selectivity_metrics

        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 4))
        x[rng.random((200, 4)) < 0.1] = np.nan
        per_row = [compute_stimulus_selectivity_metrics(row, list("abcd"))["lifetime_sparseness"] for row in x]
        self.assertTrue(np.array_equal(per_row, compute_lifetime_sparseness(x), equal_nan=True))

    def test_bit_identical_to_scalar_formula(self):
        """Python-float formula of the historical per-neuron metric; Python ``** 2`` can differ from x * x."""
        from src.response_selectivity import compute_lifetime_sparseness

        rows = np.random.default_rng(1).gamma(1.0, 5.0, size=(5000, 4))
        expected = []
        for row in rows:
            mean_r, mean_r2 = float(np.mean(row)), float(np.mean(row ** 2))
            expected.append((1.0 - ((mean_r ** 2) / mean_r2)) / (1.0 - 1.0 / 4))
        self.assertTrue(np.array_equal(compute_lifetime_sparseness(rows), expected))


class TrialResponseCombinationTests(unittest.TestCase):
    def test_active_rule(self):
        from src.response_selectivity import active_from_trial_decisions

        decisions = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]], dtype=float)
        auc = np.array([[5] * 4, [5] * 4, [-1] * 4], dtype=float)
        np.testing.assert_array_equal(active_from_trial_decisions(decisions, auc, 2, True), [True, False, False])
        np.testing.assert_array_equal(active_from_trial_decisions(decisions, auc, 2, False), [True, False, True])
        undecided = np.array([[1, np.nan, 1, 0]])
        all_nan_auc = np.full((1, 4), np.nan)
        np.testing.assert_array_equal(active_from_trial_decisions(undecided, all_nan_auc, 2, True), [False])
        np.testing.assert_array_equal(active_from_trial_decisions(undecided, all_nan_auc, 2, False), [True])
        with self.assertRaises(ValueError):
            active_from_trial_decisions(decisions, auc[:, :3], 2, True)
        with self.assertRaises(ValueError):
            active_from_trial_decisions(decisions, auc, 0, True)
        with self.assertRaises(ValueError):
            active_from_trial_decisions(decisions * 2, auc, 2, True)

    def test_methods(self):
        from src.response_selectivity import TRIAL_RESPONSE_METHODS, combine_trial_responses
        from src.several_fish_diagnostics import SPARSENESS_RESPONSE_METHODS

        auc = np.array([[[10, 10, 10, 10], [40, 0, 0, 0]]], dtype=float)
        decisions = np.array([[[1, 1, 1, 1], [1, 0, 0, 0]]], dtype=float)
        expected = {"mean": [[10, 10]], "median": [[10, 0]], "active_only": [[10, 0]],
                    "mean_x_reliability": [[10, 2.5]]}
        self.assertEqual(TRIAL_RESPONSE_METHODS, SPARSENESS_RESPONSE_METHODS)
        for method in TRIAL_RESPONSE_METHODS:
            with self.subTest(method=method):
                np.testing.assert_allclose(combine_trial_responses(auc, decisions, method), expected[method])
        with self.assertRaises(ValueError):
            combine_trial_responses(auc, decisions, "max")
        with self.assertRaises(ValueError):
            combine_trial_responses(auc, decisions[..., :2], "mean")

    def test_all_nan_repetitions_are_quiet(self):
        import warnings

        from src.response_selectivity import TRIAL_RESPONSE_METHODS, combine_trial_responses

        auc = np.full((1, 2, 4), np.nan)
        decisions = np.zeros((1, 2, 4))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for method in TRIAL_RESPONSE_METHODS:
                result = combine_trial_responses(auc, decisions, method)
                self.assertEqual(result.shape, (1, 2))
                if method != "active_only":
                    self.assertTrue(np.isnan(result).all(), method)
