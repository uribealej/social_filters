"""Known-output and contract tests for multifish_matrices.build_trial_response_tensor_all_fish."""

import unittest

import numpy as np

from src.active_neuron_analysis import build_active_neuron_matrices_all_fish
from src.multifish_matrices import build_trial_response_tensor_all_fish, build_zscore_response_matrices_all_fish
from src.response_selectivity import active_from_trial_decisions, combine_trial_responses, compute_lifetime_sparseness
from src.several_fish_diagnostics import build_lifetime_sparseness_summary
from tests.analysis.test_sparseness_response_methods import N_TIME, TIMING, _fish

DUR = {"static_before_sec": 8.0, "motion_sec": 2.0, "static_after_sec": 0.0}


def _settings(n_reps):
    """Activity rule with the default AUC window (onset 8 s, tau 6 s): frames 8..21 at 1 frame/s."""
    return {"motion_onset_s": 8.0, "tau_s": 6.0, "active_fraction_threshold": 0.10, "min_epoch_s": 1.0,
            "min_active_reps": 2, "expected_reps": n_reps, "require_expected_reps": True,
            "require_positive_response": True}


def _known_fish():
    """Three merged rows, two kept (merged 2 then merged 0), one stimulus 'S' (id 5), two repetitions."""
    z = np.zeros((3, N_TIME, 2))
    z[2, :, 0], z[2, :, 1] = 1.0, 2.0
    z[0] = -1.0
    raster = np.zeros((2, N_TIME, 2))
    raster[0, :, 0] = 1.0
    raster[1, 8:12, :] = 1.0
    return {"trial_aligned_traces_z_core": {5: z}, "trial_aligned_traces_raster": {5: raster},
            "stimuli_durations": {"S": DUR}, "stimuli_id_map": {"S": 5}, "kept_neuron_indices": np.array([2, 0])}


def _build(data, n_reps, fish_ids=("f",), stimuli=("S",)):
    return build_trial_response_tensor_all_fish(data, list(fish_ids), list(stimuli), TIMING["fps_2p"],
                                                TIMING["t_pre_s"], _settings(n_reps))


class KnownOutputTests(unittest.TestCase):
    def test_auc_decisions_and_row_order(self):
        result = _build({"f": _known_fish()}, 2)
        np.testing.assert_allclose(result["auc"], [[[13.0, 26.0]], [[-13.0, -13.0]]])
        np.testing.assert_array_equal(result["decisions"], [[[1, 0]], [[1, 1]]])
        self.assertEqual(result["stimulus_ids"], [5])
        self.assertEqual(result["stimulus_labels"], ["S"])
        metadata = result["row_metadata"]
        self.assertEqual(metadata.columns.tolist(), ["fish_id", "kept_row", "merged_column"])
        self.assertEqual(metadata["fish_id"].tolist(), ["f", "f"])
        self.assertEqual(metadata["kept_row"].tolist(), [0, 1])
        self.assertEqual(metadata["merged_column"].tolist(), [2, 0])
        self.assertEqual(metadata.index.tolist(), [0, 1])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            _build({"f": _known_fish()}, 3)
        fish = _known_fish()
        fish["trial_aligned_traces_raster"][5] = np.zeros((3, N_TIME, 2))
        with self.assertRaises(ValueError):
            _build({"f": fish}, 2)
        fish = _known_fish()
        fish["kept_neuron_indices"] = np.array([2, 3])
        with self.assertRaises(ValueError):
            _build({"f": fish}, 2)
        fish = _known_fish()
        fish["trial_aligned_traces_raster"][5] = np.zeros((2, N_TIME - 1, 2))
        with self.assertRaises(ValueError):
            _build({"f": fish}, 2)
        with self.assertRaises(ValueError):
            _build({"f": _known_fish()}, 2, fish_ids=())
        with self.assertRaises(ValueError):
            build_trial_response_tensor_all_fish({"f": _known_fish()}, ["f"], ["S"], 1.0, 0.0, {"tau_s": 6.0})

    def test_fish_must_agree(self):
        other = _known_fish()
        other["trial_aligned_traces_z_core"] = {5: np.zeros((3, N_TIME, 3))}
        other["trial_aligned_traces_raster"] = {5: np.zeros((2, N_TIME, 3))}
        settings = {**_settings(2), "require_expected_reps": False}
        with self.assertRaises(ValueError):
            build_trial_response_tensor_all_fish({"f": _known_fish(), "g": other}, ["f", "g"], ["S"], 1.0, 0.0,
                                                 settings)
        renamed = _known_fish()
        renamed["stimuli_id_map"] = {"T": 5}
        renamed["stimuli_durations"] = {"T": DUR}
        with self.assertRaises(ValueError):
            _build({"f": _known_fish(), "g": renamed}, 2, fish_ids=("f", "g"), stimuli=(5,))


class ExistingBuilderContractTests(unittest.TestCase):
    """The tensor reproduces the pooled responses, activity counts and sparseness of the existing builders."""

    @classmethod
    def setUpClass(cls):
        second = _fish()
        second["trial_aligned_traces_z_core"][1] = np.full((1, N_TIME, 4), -1.0)
        cls.data = {"f": _fish(), "g": second}
        cls.settings = _settings(4)
        cls.tensor = build_trial_response_tensor_all_fish(cls.data, ["f", "g"], ["A", "B"], TIMING["fps_2p"],
                                                          TIMING["t_pre_s"], cls.settings)

    def test_mean_auc_equals_response_matrix(self):
        mean_auc = np.nanmean(self.tensor["auc"], axis=2)
        np.testing.assert_allclose(mean_auc, [[130, 130], [-13, 130]])
        pooled = build_zscore_response_matrices_all_fish(self.data, ["A", "B"], fish_ids=["f", "g"], **TIMING)
        np.testing.assert_allclose(mean_auc, pooled["pooled_response_matrix"].to_numpy())

    def test_flags_equal_active_counts_and_matrices(self):
        matrices, counts = build_active_neuron_matrices_all_fish(
            self.data, ["f", "g"], stim_order=[1, 2], return_counts=True, **TIMING, **self.settings)
        n_responsive = np.nansum(self.tensor["decisions"], axis=2)
        np.testing.assert_array_equal(n_responsive, [[4, 1], [4, 1]])
        np.testing.assert_array_equal(n_responsive, np.vstack([counts["f"], counts["g"]]))
        active = active_from_trial_decisions(self.tensor["decisions"], self.tensor["auc"], 2, True)
        np.testing.assert_array_equal(active, [[True, False], [False, False]])
        np.testing.assert_array_equal(active, np.vstack([matrices["f"], matrices["g"]]).astype(bool))

    def test_combined_responses_reproduce_sparseness_summary(self):
        expected = {
            "mean": ([0.0, 1.0], [130, 130], ["A", "B"]),
            "median": ([1.0, np.nan], [130, 0], ["A", "B"]),
            "active_only": ([1.0, np.nan], [130, 0], ["A", "A"]),
            "mean_x_reliability": ([0.5294117647, 1.0], [130, 32.5], ["A", "B"]),
        }
        labels = np.array(self.tensor["stimulus_labels"])
        for method, (sparseness, max_response, preferred) in expected.items():
            with self.subTest(method=method):
                response = combine_trial_responses(self.tensor["auc"], self.tensor["decisions"], method)
                table = build_lifetime_sparseness_summary(self.data, ["f", "g"], self.data["f"], TIMING, ["A", "B"],
                                                          response_method=method,
                                                          active_settings=self.settings)["summary_table"]
                np.testing.assert_allclose(compute_lifetime_sparseness(response), sparseness)
                np.testing.assert_allclose(table["lifetime_sparseness"], sparseness)
                np.testing.assert_allclose(np.nanmax(response, axis=1), max_response, atol=1e-12)
                np.testing.assert_allclose(table["max_response"], max_response, atol=1e-12)
                self.assertEqual(labels[np.nanargmax(response, axis=1)].tolist(), preferred)
                self.assertEqual(table["preferred_stimulus"].tolist(), preferred)


if __name__ == "__main__":
    unittest.main()
