# Analysis definitions

The shared rules behind every calcium-imaging analysis notebook: which neurons count as **active**, **selective** or
**shared**. They are defined once in [`src/analysis_definitions.py`](../src/analysis_definitions.py). Notebooks import
them instead of typing the numbers again, so every notebook makes the same decisions.

```python
from src.analysis_definitions import ACTIVE_NEURON, SELECTIVE_NEURON, SHARED_NEURON
ACTIVE_SETTINGS = dict(ACTIVE_NEURON)  # a deliberate exception is written here, with the reason
```

Rules for changing a definition:
- Change the value in `src/analysis_definitions.py` and in the table below together; the test
  `tests/contracts/test_analysis_definitions.py` fails if they differ.
- Add a line to [History](#history). Every notebook that imports the value changes with it.
- An experiment that needs a different value overrides it in its own notebook settings cell and says why. It does not
  change the shared value.

## Values

| Key | Value | Meaning |
|---|---|---|
| `ACTIVE_NEURON.motion_onset_s` | 8.0 | Response window starts at motion onset, 8 s after stimulus start |
| `ACTIVE_NEURON.tau_s` | 6.0 | Response window ends 2 × 6 s after motion end |
| `ACTIVE_NEURON.active_fraction_threshold` | 0.10 | A repetition responds if ≥ 10% of its window frames are significant |
| `ACTIVE_NEURON.min_epoch_s` | 1.0 | ... and it has a run of significant frames of ≥ 1 s |
| `ACTIVE_NEURON.min_active_reps` | 2 | Active if ≥ 2 repetitions respond |
| `ACTIVE_NEURON.expected_reps` | 4 | Repetitions per stimulus |
| `ACTIVE_NEURON.require_expected_reps` | True | Stop with an error if a stimulus has another number of repetitions |
| `ACTIVE_NEURON.require_positive_response` | True | Active also needs a positive mean response (see below) |
| `SELECTIVE_NEURON.sparseness_threshold` | 0.7 | Selective if lifetime sparseness > 0.7 |
| `SELECTIVE_NEURON.sparseness_method` | mean | Response per stimulus = mean z-score AUC over repetitions |
| `SELECTIVE_NEURON.require_active_preferred` | True | Selective neurons must be active for their preferred stimulus |
| `SHARED_NEURON.min_shared_active` | None | Shared = active for every stimulus of the set |

## Definitions

### Kept neuron
The neurons a notebook analyses: `plots/filtered_neurons_by_stimuli/<fish>_kept_neuron_indices.npy`, loaded by
`several_fish_loading.load_and_preflight_fish_raster_inputs`. Row *i* of every kept-neuron array (rasters, active
matrices, response matrices) is merged dF/F column `kept_neuron_indices[i]`.

### Response window
From motion onset (`motion_onset_s` after stimulus start) to motion end + 2 × `tau_s`. The same window is used for the
activity decision and for the response size. Owner: `trial_alignment.compute_response_window_frames`.

### Significant frame
A frame marked 1 in the significance raster (`trial_aligned_traces_raster`). The raster is computed once per
recording with the Romano-style noise model in `significant_trace_detection.py`. It marks significant *rises* compared
with each neuron's noise, not large amplitudes.

### Active neuron (for one stimulus)
1. **Responding repetition:** inside the response window, at least `active_fraction_threshold` of the frames are
   significant, and there is at least one run of significant frames of at least `min_epoch_s`.
2. **Active:** at least `min_active_reps` of the `expected_reps` repetitions respond.
3. **Positive response** (`require_positive_response`): the mean z-score response (below) is also > 0.

Step 3 removes neurons that pass steps 1-2 with one brief event while the trace stays below baseline for the rest of
the window. In Exp 5 this removed 272 of 14,978 active decisions (1.8%; 7-9% for flicker). Owner:
`active_neuron_analysis.build_active_neuron_matrices_all_fish` (steps 1-2:
`response_classification.build_active_neuron_matrix_from_trial_raster`).

### Response size
The z-score trace (`trial_aligned_traces_z_core`, z-scored over the whole recording) integrated over the response
window (area under the curve, z·s), one value per repetition, then combined over the repetitions. Owner:
`response_metrics.compute_zscore_response_auc`.

### Lifetime sparseness (over a set of stimuli)
For one neuron with responses *r₁ … rₙ* to the *n* stimuli of a set (negative responses set to 0):

S = (1 − (Σ rᵢ / n)² / (Σ rᵢ² / n)) / (1 − 1/n)

S = 0 means equal responses to every stimulus; S = 1 means a response to one stimulus only. With *n* = 4, S > 0.7
means the other responses are at most about a third of the best one. S is undefined (NaN) when every response is ≤ 0.
Owner: `response_selectivity.compute_stimulus_selectivity_metrics`, through
`several_fish_diagnostics.build_lifetime_sparseness_summary`.

`sparseness_method` sets the response *rᵢ* to each stimulus:

| Method | Response to each stimulus |
|---|---|
| `mean` (shared default) | Mean response size over repetitions. One strong repetition can dominate. |
| `median` | Median over repetitions (with 4 repetitions: mean of the two middle ones). Ignores a single outlier repetition. |
| `active_only` | Mean, set to 0 for stimuli the neuron is not active for. |
| `mean_x_reliability` | Mean × fraction of responding repetitions (step 1 of "active"). |

The choice of method is still being compared (Exp 5 reference-space notebook, section 7c); `mean` stays the default
until it is decided.

### Selective neuron (for one stimulus of a set)
Lifetime sparseness over the set > `sparseness_threshold`, that stimulus is the preferred (largest) response, and, with
`require_active_preferred`, the neuron is active for it. Owner: `reference_space.add_selective_columns`.

### Shared, selective and partial neurons (of a set)
Used when comparing a set such as the Exp 5 position sweeps B1-B4. Owner: `reference_space.add_shared_selective_groups`.
- **Shared:** active for at least `min_shared_active` stimuli of the set (`None` = all of them).
- **Selective:** not shared, and selective for one stimulus (above).
- **Partial:** active for at least one stimulus of the set, but neither shared nor selective.
- Neurons active for none of the stimuli belong to no group.

### Reference-brain positions and hemispheres
Kept neurons are placed in the reference brain `ref_L433_f02` through the registration pipeline's ROI tables
(`reference_space.load_cohort_kept_neuron_positions`). The brain axes come from three points clicked once on the
reference and saved in `Lab/Results/Paper/2p_derived/registration/ref_L433_f02_midline.json`. The reference image is
mirrored left-right, so notebooks apply `reference_space.mirror_frame_left_right` (`IMAGE_MIRRORED_LEFT_RIGHT = True`).
"Left/right" in stimulus names is the stimulus side seen by the fish, not the brain hemisphere.

## Not shared definitions
These belong to each experiment and stay in its notebook settings: cohort, blocks, stimulus IDs and order, controls,
frame rate (`fps_2p`), prestimulus time (`t_pre_s`), trace length (`t_post_s`) and figure settings. An experiment whose
stimuli start moving at another time overrides `motion_onset_s` in its notebook and says why.

## Notebooks using these definitions
Migrated: `notebooks/calcium/exp_05_map_positions/03_reference_space_maps.ipynb`.

Not yet migrated. These notebooks type the activity values themselves (0.10, 1 s, 2 of 4, onset 8 s, tau 6 s as of
2026-11-27, without the positive-response rule): `exp_01_flickering/02` and `03`, `exp_05_map_positions/01`,
`exp_07_trans_stat/01` and `02`, `exp_08_accumulation_ev/01`, `02` and `03`, `exp_09_rf_memory_inhibition/02` and
`shared/several_fish_reusable_analysis.ipynb`. Their sparseness thresholds also differ: 0.75 in notebooks 01 of Exp 1,
5, 7 and 8, and 0.6 in Exp 1 notebook 03. Migrate each one when it is next changed, and compare its counts before and
after.

## History
- 2026-11-27: first version. Activity rules = notebook 01 Cell 06 plus the new positive-response rule; sparseness
  threshold 0.7; sparseness method `mean`; shared = active for all stimuli of the set.
