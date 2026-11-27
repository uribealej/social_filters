"""Known-output tests for placing kept neurons in the reference brain."""

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.reference_space import (
    add_activity_columns,
    add_midline_coordinates,
    add_selective_columns,
    add_shared_selective_groups,
    add_sparseness_columns,
    build_axis_profiles,
    build_kept_neuron_positions,
    exclusive_label_category,
    hemisphere_summary,
    load_midline_points,
    midline_frame,
    mirror_frame_left_right,
    read_nrrd_volume,
    resample_reference_to_frame,
    save_midline_points,
    smoothed_axis_profile,
    summarize_shared_selective_groups,
)


def _merged_map():
    """Two planes; plane0 keeps suite2p ROIs 3 and 7, plane1 keeps ROIs 0 and 5 (merged columns 0-3)."""
    merged_map = pd.DataFrame({
        "plane": ["plane0", "plane0", "plane1", "plane1"],
        "roi_index_in_plane": [0, 1, 0, 1],  # filtered position: must NOT be used for the join
        "filtered_roi_index": [3, 7, 0, 5],
        "global_col": [0, 1, 2, 3],
    })
    return merged_map


def _reference_table():
    """Every suite2p ROI of both planes; x encodes plane*100 + suite2p index."""
    rows = [{"plane": plane, "suite2p_index": index, "is_cell": True,
             "x_ref_um": plane * 100.0 + index, "y_ref_um": 1.0, "z_ref_um": 2.0}
            for plane in (0, 1) for index in range(8)]
    reference_table = pd.DataFrame(rows)
    reference_table.loc[(reference_table["plane"] == 1) & (reference_table["suite2p_index"] == 5), "x_ref_um"] = np.nan
    return reference_table


class KeptNeuronPositionTests(unittest.TestCase):
    def test_join_uses_suite2p_index_and_keeps_kept_order(self):
        positions = build_kept_neuron_positions("fish", [3, 1, 2], _merged_map(), _reference_table(), n_merged_columns=4)
        self.assertEqual(positions["kept_row"].tolist(), [0, 1, 2])
        self.assertEqual(positions["merged_column"].tolist(), [3, 1, 2])
        self.assertEqual(list(zip(positions["plane"], positions["suite2p_index"])), [(1, 5), (0, 7), (1, 0)])
        np.testing.assert_array_equal(positions["x_ref_um"].to_numpy(), [np.nan, 7.0, 100.0])  # (1, 5) has no position

    def test_stale_map_is_rejected(self):
        with self.assertRaises(ValueError):
            build_kept_neuron_positions("fish", [0], _merged_map().iloc[:3], _reference_table(), n_merged_columns=4)

    def test_kept_index_outside_merged_columns_is_rejected(self):
        with self.assertRaises(ValueError):
            build_kept_neuron_positions("fish", [0, 4], _merged_map(), _reference_table(), n_merged_columns=4)

    def test_roi_missing_from_reference_table_is_rejected(self):
        reference_table = _reference_table()
        reference_table = reference_table[~((reference_table["plane"] == 0) & (reference_table["suite2p_index"] == 7))]
        with self.assertRaises(ValueError):
            build_kept_neuron_positions("fish", [1], _merged_map(), reference_table, n_merged_columns=4)


class ActivityColumnTests(unittest.TestCase):
    def test_active_matrix_rows_follow_kept_rows_per_fish(self):
        positions = pd.concat([
            build_kept_neuron_positions("fish_a", [0, 1], _merged_map(), _reference_table(), 4),
            build_kept_neuron_positions("fish_b", [2], _merged_map(), _reference_table(), 4),
        ], ignore_index=True)
        active = {"fish_a": pd.DataFrame({1: [1, 0], 2: [0, 0]}), "fish_b": pd.DataFrame({1: [0], 2: [1]})}
        labelled = add_activity_columns(positions, active, [1, 2], ["FL1", "FL2"])
        self.assertEqual(labelled["FL1"].tolist(), [True, False, False])
        self.assertEqual(labelled["FL2"].tolist(), [False, False, True])
        self.assertNotIn("FL1", positions.columns)  # input left unchanged

    def test_row_count_mismatch_is_rejected(self):
        positions = build_kept_neuron_positions("fish_a", [0, 1], _merged_map(), _reference_table(), 4)
        with self.assertRaises(ValueError):
            add_activity_columns(positions, {"fish_a": pd.DataFrame({1: [1]})}, [1], ["FL1"])


class AxisProfileTests(unittest.TestCase):
    def test_profile_integrates_to_neuron_count(self):
        grid = np.arange(-100.0, 200.0, 0.5)
        profile = smoothed_axis_profile([10.0, 50.0, np.nan], grid, bandwidth_um=5.0)
        self.assertAlmostEqual(profile.sum() * 0.5, 2.0, places=3)
        self.assertAlmostEqual(grid[np.argmax(profile)], 10.0, delta=0.5)

    def test_density_has_unit_area_and_fraction_of_all_kept_is_one(self):
        table = pd.DataFrame({"x_ref_um": [0.0, 10.0, 20.0, 30.0], "y_ref_um": 0.0, "z_ref_um": 0.0,
                              "half": [True, True, False, False], "all": True})
        profiles = build_axis_profiles(table, ["half", "all"], axes=("x",), grid_step_um=0.5, bandwidth_um=3.0, min_kept_per_um=0.01)
        half = profiles[profiles["label"] == "half"]
        self.assertAlmostEqual(half["density"].sum() * 0.5, 1.0, places=2)
        self.assertEqual(int(half["n_neurons"].iloc[0]), 2)
        everything = profiles[profiles["label"] == "all"]["fraction"].dropna()
        np.testing.assert_allclose(everything, 1.0)


class MidlineFrameTests(unittest.TestCase):
    def test_frame_axes_signs_and_hemispheres(self):
        # Midline along reference +y (anterior = larger y); left point at smaller x.
        frame = midline_frame(anterior_point_um=(10.0, 20.0), posterior_point_um=(10.0, 0.0), left_point_um=(0.0, 10.0))
        np.testing.assert_allclose(frame["origin_xy_um"], [10.0, 10.0])
        table = pd.DataFrame({"x_ref_um": [10.0, 4.0, 13.0, np.nan], "y_ref_um": [25.0, 10.0, 5.0, 1.0]})
        framed = add_midline_coordinates(table, frame)
        np.testing.assert_allclose(framed["ap_um"].to_numpy()[:3], [15.0, 0.0, -5.0])
        np.testing.assert_allclose(framed["ml_um"].to_numpy()[:3], [0.0, -6.0, 3.0])
        self.assertEqual(framed["hemisphere"].tolist()[1:3], ["left", "right"])
        self.assertTrue(pd.isna(framed["hemisphere"].iloc[3]))

    def test_mirror_swaps_hemispheres_only(self):
        frame = midline_frame((10.0, 20.0), (10.0, 0.0), (0.0, 10.0))
        table = pd.DataFrame({"x_ref_um": [4.0, 13.0], "y_ref_um": [10.0, 5.0]})
        plain = add_midline_coordinates(table, frame)
        mirrored = add_midline_coordinates(table, mirror_frame_left_right(frame))
        np.testing.assert_allclose(mirrored["ml_um"], -plain["ml_um"])
        np.testing.assert_allclose(mirrored["ap_um"], plain["ap_um"])
        self.assertEqual(mirrored["hemisphere"].tolist(), ["right", "left"])
        self.assertFalse(mirror_frame_left_right(mirror_frame_left_right(frame))["mirrored"])

    def test_rotation_keeps_distances(self):
        frame = midline_frame((40.0, 10.0), (10.0, 40.0), (0.0, 0.0))
        table = pd.DataFrame({"x_ref_um": [3.0, 50.0], "y_ref_um": [7.0, 12.0]})
        framed = add_midline_coordinates(table, frame)
        original = np.hypot(*(table.iloc[0] - table.iloc[1]))
        rotated = np.hypot(*(framed[["ap_um", "ml_um"]].iloc[0] - framed[["ap_um", "ml_um"]].iloc[1]))
        self.assertAlmostEqual(original, rotated)
        self.assertLess(framed.loc[0, "ml_um"], 0)  # (3, 7) is on the left point's side

    def test_resampled_volume_follows_the_frame(self):
        volume = np.zeros((2, 40, 40), dtype=np.uint8)
        volume[:, 30, 10] = 200  # bright voxel at x = 10, y = 30 (1 µm voxels)
        frame = midline_frame((20.0, 30.0), (20.0, 10.0), (0.0, 20.0))  # anterior = +y, origin (20, 20)
        resampled = resample_reference_to_frame(volume, (1.0, 1.0, 2.0), frame, (-15, 15), (-15, 15), (0, 2), step_um=1.0)
        z, ap_index, ml_index = np.unravel_index(np.argmax(resampled["volume"]), resampled["volume"].shape)
        self.assertEqual((resampled["ap_um"][ap_index], resampled["ml_um"][ml_index]), (10.0, -10.0))


class MidlineFileTests(unittest.TestCase):
    def test_round_trip_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ref_midline.json"
            save_midline_points(path, (1, 2), (3, 4), (5, 6), "ref_a")
            save_midline_points(path, (10, 20), (30, 40), (50, 60), "ref_a", note="second")
            points = load_midline_points(path, reference_name="ref_a")
            self.assertEqual(points["anterior_point_um"], (10.0, 20.0))
            self.assertEqual(points["left_point_um"], (50.0, 60.0))
            self.assertEqual(len(list(Path(directory).glob("ref_midline_until_*.json"))), 1)
            with self.assertRaises(ValueError):
                load_midline_points(path, reference_name="ref_b")

    def test_picker_returns_clicked_points_in_order(self):
        from matplotlib.figure import Figure
        from src.plotting_reference_space import pick_midline_points
        volume = np.zeros((2, 10, 10), dtype=np.uint8)
        clicks = [(5.0, 1.0), (5.0, 9.0), (2.0, 5.0)]
        with mock.patch.object(Figure, "ginput", return_value=clicks):
            picked = pick_midline_points(volume, (1.0, 1.0, 2.0))
        self.assertEqual(picked, {"anterior_point_um": (5.0, 1.0), "posterior_point_um": (5.0, 9.0), "left_point_um": (2.0, 5.0)})
        with mock.patch.object(Figure, "ginput", return_value=clicks[:2]):
            self.assertIsNone(pick_midline_points(volume, (1.0, 1.0, 2.0)))


class SparsenessColumnTests(unittest.TestCase):
    def _table(self):
        return pd.DataFrame({"fish_id": ["a", "a", "b", "b"], "merged_column": [5, 9, 2, 7],
                             "FL1": [True, True, False, True], "FL2": [False, True, True, False]})

    def test_join_by_fish_and_merged_column_and_select(self):
        summary = pd.DataFrame({"fish_id": ["b", "b", "a", "a"], "neuron_id": [1, 0, 1, 0], "source_neuron_id": [7, 2, 9, 5],
                                "lifetime_sparseness": [0.9, 0.95, 0.5, 0.8],
                                "preferred_stimulus": ["FL1", "FL2", "FL2", "FL1"], "max_response": [1.0, 2.0, 3.0, 4.0]})
        joined = add_sparseness_columns(self._table(), summary, "left")
        self.assertEqual(joined["left_preferred"].tolist(), ["FL1", "FL2", "FL2", "FL1"])
        np.testing.assert_allclose(joined["left_sparseness"], [0.8, 0.5, 0.95, 0.9])
        selected = add_selective_columns(joined, "left", ["FL1", "FL2"], threshold=0.7)
        self.assertEqual(selected["FL1_selective"].tolist(), [True, False, False, True])
        self.assertEqual(selected["FL2_selective"].tolist(), [False, False, True, False])  # 0.5 is below the cutoff
        everyone = add_selective_columns(joined.assign(FL2=False), "left", ["FL2"], threshold=0.7, require_active=False)
        self.assertEqual(everyone["FL2_selective"].tolist(), [False, False, True, False])
        inactive = add_selective_columns(joined.assign(FL2=False), "left", ["FL2"], threshold=0.7)
        self.assertFalse(inactive["FL2_selective"].any())

    def test_missing_sparseness_row_is_rejected(self):
        summary = pd.DataFrame({"fish_id": ["a"], "source_neuron_id": [5], "lifetime_sparseness": [0.9],
                                "preferred_stimulus": ["FL1"], "max_response": [1.0]})
        with self.assertRaises(ValueError):
            add_sparseness_columns(self._table(), summary, "left")


class SharedSelectiveGroupTests(unittest.TestCase):
    @staticmethod
    def _table():
        """Rows: shared (4/4), shared but sparse, selective B2, partial 3/4, partial 1/4 (low sparseness), silent."""
        return pd.DataFrame({
            "B1": [True, True, False, True, True, False],
            "B2": [True, True, True, True, False, False],
            "B3": [True, True, False, True, False, False],
            "B4": [True, True, False, False, False, False],
            "s_sparseness": [0.1, 0.9, 0.8, 0.3, 0.5, 0.95],
            "s_preferred": ["B1", "B1", "B2", "B3", "B1", "B4"],
        })

    def test_groups(self):
        grouped = add_shared_selective_groups(self._table(), "s", ["B1", "B2", "B3", "B4"], 4, 0.7)
        self.assertEqual(grouped["s_n_active"].tolist(), [4, 4, 1, 3, 1, 0])
        self.assertEqual(grouped["s_shared"].tolist(), [True, True, False, False, False, False])
        self.assertFalse(grouped["B1_selective"].any())  # the sparse shared neuron stays shared
        self.assertEqual(grouped["B2_selective"].tolist(), [False, False, True, False, False, False])
        self.assertFalse(grouped["B4_selective"].any())  # silent neuron: not active for B4
        self.assertEqual(grouped["s_group"].tolist()[:5], ["shared", "shared", "B2", "partial", "partial"])
        self.assertTrue(pd.isna(grouped["s_group"].iloc[5]))
        self.assertEqual(grouped["s_partial_active"].tolist()[3:5], ["3 of 4", "1 of 4"])

    def test_three_of_four_join_shared(self):
        grouped = add_shared_selective_groups(self._table(), "s", ["B1", "B2", "B3", "B4"], 3, 0.7)
        self.assertEqual(grouped["s_shared"].tolist(), [True, True, False, True, False, False])
        self.assertEqual(int(grouped["s_partial"].sum()), 1)

    def test_selective_without_activity(self):
        grouped = add_shared_selective_groups(self._table(), "s", ["B1", "B2", "B3", "B4"], 4, 0.7, require_active=False)
        self.assertTrue(grouped["B4_selective"].iloc[5])
        self.assertEqual(grouped["s_group"].iloc[5], "B4")

    def test_none_means_all_labels(self):
        explicit = add_shared_selective_groups(self._table(), "s", ["B1", "B2", "B3", "B4"], 4, 0.7)
        default = add_shared_selective_groups(self._table(), "s", ["B1", "B2", "B3", "B4"], None, 0.7)
        pd.testing.assert_frame_equal(explicit, default)

    def test_group_summary(self):
        grouped = add_shared_selective_groups(self._table(), "s", ["B1", "B2", "B3", "B4"], 4, 0.7)
        counts = summarize_shared_selective_groups(grouped, "s", ["B1", "B2", "B3", "B4"])
        self.assertEqual(counts.to_dict(), {"shared": 2, "B1": 0, "B2": 1, "B3": 0, "B4": 0, "selective": 1,
                                            "1 of 4": 1, "2 of 4": 0, "3 of 4": 1})

    def test_invalid_shared_count(self):
        with self.assertRaises(ValueError):
            add_shared_selective_groups(self._table(), "s", ["B1", "B2"], 3, 0.7)


class CategoryAndHemisphereTests(unittest.TestCase):
    def test_exclusive_category(self):
        table = pd.DataFrame({"FL1": [True, False, True, False], "FL2": [False, True, True, False]})
        category = exclusive_label_category(table, ["FL1", "FL2"])
        self.assertEqual(category.tolist()[:3], ["FL1", "FL2", "multiple"])
        self.assertTrue(pd.isna(category.iloc[3]))

    def test_hemisphere_fractions_per_fish(self):
        table = pd.DataFrame({"fish_id": ["a", "a", "a", "b"], "hemisphere": ["left", "left", "right", "left"],
                              "FL1": [True, False, True, False]})
        summary = hemisphere_summary(table, ["FL1"]).set_index(["fish_id", "hemisphere"])
        self.assertEqual(summary.loc[("a", "left"), "n_kept"], 2)
        self.assertAlmostEqual(summary.loc[("a", "left"), "fraction"], 0.5)
        self.assertAlmostEqual(summary.loc[("a", "right"), "fraction"], 1.0)
        self.assertAlmostEqual(summary.loc[("b", "left"), "fraction"], 0.0)


class NrrdVolumeTests(unittest.TestCase):
    def _write_nrrd(self, directory, volume, encoding):
        header = (f"NRRD0004\ntype: unsigned char\ndimension: 3\nspace: left-posterior-superior\n"
                  f"sizes: {volume.shape[2]} {volume.shape[1]} {volume.shape[0]}\n"
                  f"space directions: (0.5,0,0) (0,0.5,0) (0,0,2)\nkinds: domain domain domain\n"
                  f"encoding: {encoding}\nspace origin: (0,0,0)\n\n").encode("ascii")
        payload = volume.tobytes()
        path = Path(directory) / f"volume_{encoding}.nrrd"
        path.write_bytes(header + (gzip.compress(payload) if encoding == "gzip" else payload))
        return path

    def test_reads_zyx_volume_and_spacing(self):
        volume = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)  # (z, y, x)
        with tempfile.TemporaryDirectory() as directory:
            for encoding in ("raw", "gzip"):
                loaded, spacing, origin = read_nrrd_volume(self._write_nrrd(directory, volume, encoding))
                np.testing.assert_array_equal(loaded, volume)
                np.testing.assert_allclose(spacing, [0.5, 0.5, 2.0])
                np.testing.assert_allclose(origin, [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
