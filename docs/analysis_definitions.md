# Analysis definitions and decisions

The shared rules behind every calcium-imaging analysis notebook: which neurons count as **active**, **selective** or
**shared**, which fish and stimulus sets enter an analysis, how significant frames are detected, and when a per-fish
result counts as supported. This is the single place for these decisions. They are defined once in [`src/analysis_definitions.py`](../src/analysis_definitions.py). Notebooks import
them instead of typing the numbers again, so every notebook makes the same decisions.

```python
from src.analysis_definitions import ACTIVE_NEURON, SELECTIVE_NEURON, SHARED_NEURON, COHORT_INCLUSION, FISH_LEVEL_DECISION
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
| `COHORT_INCLUSION.min_stimulus_to_control_ratio` | 0.25 | A fish's stimulus set is used only if every stimulus activates ≥ 25% as many neurons as the set's control |
| `FISH_LEVEL_DECISION.max_p_expected` | 0.05 | Supported if the exact one-sided sign-flip p < 0.05 ... |
| `FISH_LEVEL_DECISION.min_fraction_expected_direction` | 0.8 | ... and ≥ 80% of fish go in the expected direction |
| `SIGNIFICANCE_DETECTION.input_neurons` | kept | The detector runs on the kept neurons' merged dF/F only |
| `SIGNIFICANCE_DETECTION.n_bins` | 2200 | Grid bins of the transition-density estimate |
| `SIGNIFICANCE_DETECTION.k_neighbors` | 100 | Neighbours for the adaptive smoothing |
| `SIGNIFICANCE_DETECTION.confCutOff` | 90 | Confidence cut-off (%) of the significance map |
| `SIGNIFICANCE_DETECTION.tauDecay` | 6.0 | GCaMP decay time constant (s) |
| `SIGNIFICANCE_DETECTION.random_state` | 0 | Seed (the result is reproducible) |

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
until it is decided. With 4 repetitions, `mean` lets one strong repetition dominate; `median` needs a response in at
least 2 repetitions; `active_only` makes every neuron active for exactly one stimulus selective; `mean_x_reliability`
down-weights stimuli with few responding repetitions. On half of the repetitions (held-out tests) `median` equals
`mean` and `active_only` is not defined.

Local choices (not shared definitions): `exp_05_map_positions/04_shared_selective_lateralization.ipynb` uses
`mean_x_reliability` as its main method (user decision 2026-11-27) and repeats the result with the other three.

### Selective neuron (for one stimulus of a set)
Lifetime sparseness over the set > `sparseness_threshold`, that stimulus is the preferred (largest) response, and, with
`require_active_preferred`, the neuron is active for it. Owner: `reference_space.add_selective_columns`.

### Shared, selective and partial neurons (of a set)
Used when comparing a set such as the Exp 5 position sweeps B1-B4. Owner: `reference_space.add_shared_selective_groups`.
- **Shared:** active for at least `min_shared_active` stimuli of the set (`None` = all of them).
- **Selective:** not shared, and selective for one stimulus (above).
- **Partial:** active for at least one stimulus of the set, but neither shared nor selective.
- Neurons active for none of the stimuli belong to no group.

### Which fish and stimulus sets enter an analysis (cohort)
Two steps, applied to every fish the same way and decided before looking at the result:
1. **Quality review** (per fish): the experiment's review table
   `Results/Paper/2p_derived/<experiment>/experiment_overview.csv`. Fish with `Final decision` = exclude are not used.
2. **Silent-stimulus rule** (per fish and stimulus set, e.g. the left Bs): the set is used only if *every* stimulus of
   the set activates at least `min_stimulus_to_control_ratio` (25%) as many kept neurons as the set's control (Exp 5:
   LeBcontrol / RiBcontrol). One silent stimulus would turn shared neurons into partial ones and inflate selectivity,
   and the set's groups are defined on all its stimuli, so the whole set is left out for that fish; the fish's other
   set is still used. Owner: `several_fish_selection.stimulus_set_inclusion` (notebook maps:
   `mask_excluded_sets`; per-set analyses: `lateralization_analysis.keep_included_sets`).

So the two stimulus sets can have different fish. Per-fish results average the sets a fish has, so each fish counts
once. Exp 5 (2026-11-28, 10 fish x 2 sets): excluded ratios 0.07, 0.14, 0.15 and 0.248 (L684_f03 left, just below
0.25); included ratios 0.31 to 0.94. The rule compares stimuli with the set's own control, so a side that responds
weakly overall (L733_f05 left: control activates 39% of kept neurons, other sets 65-97%) is still included.

### Significant-frame detection (preprocessing)
`significant_trace_detection.compute_noise_model_romano_fast_modular` on the kept neurons' merged dF/F
(`dfof[:, kept_neuron_indices]`) with the `SIGNIFICANCE_DETECTION` values, saved as
`plots/significant_traces/<fish>_significant_traces.npz` (`raster`, `deltaF_center`), as in
`notebooks/calcium/shared/General_analysis_single_fish_reusable.ipynb` cells 12-13. The noise model is fitted on all
input neurons together, so fish with few kept neurons (e.g. L684_f03, 110) get a less constrained model; check the
raster against the z-score before accepting a new cache.

### When a per-fish result is supported
Fish are the unit of inference: each fish gives one value (e.g. ipsi − contra), and the summary is
`fish_level_statistics.summarize_fish_level_effects`. A result is **supported** when the exact one-sided sign-flip
p < `max_p_expected` **and** at least `min_fraction_expected_direction` of the fish go in the expected direction;
otherwise not supported (report k/n fish and the mean). The rule is fixed before running an analysis; results are
worded "k/n fish", and other p-values are descriptive. Sensitivity runs (e.g. without one fish) are reported beside
the main result, never instead of it.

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
Migrated: `notebooks/calcium/exp_05_map_positions/03_reference_space_maps.ipynb` and
`04_shared_selective_lateralization.ipynb` (both with the cohort rule and a cohort register).

Not yet migrated. These notebooks type the activity values themselves (0.10, 1 s, 2 of 4, onset 8 s, tau 6 s as of
2026-11-27, without the positive-response rule): `exp_01_flickering/02` and `03`, `exp_05_map_positions/01`,
`exp_07_trans_stat/01` and `02`, `exp_08_accumulation_ev/01`, `02` and `03`, `exp_09_rf_memory_inhibition/02` and
`shared/several_fish_reusable_analysis.ipynb`. Their sparseness thresholds also differ: 0.75 in notebooks 01 of Exp 1,
5, 7 and 8, and 0.6 in Exp 1 notebook 03. Migrate each one when it is next changed, and compare its counts before and
after.

## History
- 2026-11-28: added the cohort rule (quality review + silent-stimulus rule, ratio 0.25 to the control), the fish-level
  decision rule (p < 0.05 and ≥ 80% of fish) and the significant-frame detection settings. Exp 5 notebooks 03 and 04
  moved from 5 fish (both sets) to the rule-based cohort.
- 2026-11-27: first version. Activity rules = notebook 01 Cell 06 plus the new positive-response rule; sparseness
  threshold 0.7; sparseness method `mean`; shared = active for all stimuli of the set.
