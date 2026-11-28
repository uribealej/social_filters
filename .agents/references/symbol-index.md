# Symbol Index

Purpose

List the stable callable surface that notebooks and scripts already use so future changes start from the real owner modules instead of copying helpers into notebooks.

Use this file when

- A task mentions a helper name but not its owner.
- You need to decide whether a notebook cell should call an existing `src/` function.
- You need the smallest entrypoint into shared repo logic.

The active notebook/script evidence and compatibility classification for these symbols is recorded in `src-api-consumer-inventory.md`. The machine-readable consumer contract is `tests/contracts/src_api_consumers.json`.

## Trusted implementation patterns
- Import shared helpers from `src.*` in notebooks and scripts.
- Keep dFoF and raster arrays in the owner module conventions already used by the repo, usually `(T, N)` until a plotting helper intentionally transposes.
- Treat notebook-local copies of shared helpers as legacy unless the repo clearly moved authority back into the notebook.

## Public surface by module

### `src/dff_extraction.py`
- `process_suite2p_fluorescence` - end-to-end per-plane Suite2p to filtered dFoF extraction and retained ROI indices.

This is the documented notebook-facing gateway. The module's unprefixed
loading, baseline, and ROI-filter helpers remain callable for compatibility,
but have no active external repository consumer. S11 retained them because the
extraction gateway and S10 tests use them; review their public names during S12.

### `src/auxtrigger_extraction.py`
- `extract_aux_trigger_frames` - parse ScanImage TIFF metadata to recover aux-trigger events by frame.

`ScanImageTiffReader` is required when this function runs and is imported at
call time. The module itself must import without the TIFF reader installed;
missing readers raise an actionable `ImportError` from the function.

### `src/data_loading.py`
- `resolve_lab_root` - discover the local university OneDrive Lab/Data/2p root on either workstation; accepts an explicit Lab root or the `SOCIAL_FILTERS_LAB_ROOT` environment override; `require_analysis=True` also requires `Lab/Analysis` for cohort discovery.
- `load_reviewed_phase_experiment` - read and validate reviewed phase caches, session/timing provenance and retained-neuron identities; accept legacy phase-cache settings from the saved configuration without recomputing results.
- `load_phase_aligned_experiment` - opt-in session-matched loading with explicit phase metadata, logged-name aliases, block-local event times, and strict trial/frame/baseline validation.
- `save_phase_analysis_outputs` - write canonical caches plus per-trial timing and recording/configuration provenance; supports a validation output root.
- `load_2p_experiment` - high-level experiment bundle loader that assembles dFoF, cache lookups, paths, stimulus traces, and plane metadata; verifies merged-map rows against dFoF neurons and accepts a matching timestamped fallback.
- `load_and_align_2p_experiment` - load one fish and build aligned dFoF, raster, normalized, and z-score traces for several-fish notebooks.

Compatibility entrypoint:
- `transform_stimuli_duration` - preserves the historical data-loading import path while delegating all normalization logic to `src.stimuli_timeline.transform_stimuli_duration`.

Not public here yet:
- preprocessing notebook helpers such as `ensure_dir`, `find_experiments`, `plane_dir` / `plane_dirs`, and `experiment_prefix` are still duplicated outside `src/` and should not be treated as stable callable API.
- per-plane lookup helpers such as `load_dfof_for_plane` and `load_filtered_indices_for_plane` are still notebook-local duplication backlog until a later extraction slice moves them into an owner module.

### `src/stimuli_timeline.py`
- `first_trajectory_difference` - first differing coordinate/radius sample in two matching trajectory CSVs, in frames and seconds from stimulus appearance; identical assets return None/NaN.
- `stimulus_phase_intervals` - validate canonical duration fields and return nominal static/active/static spans in seconds from stimulus appearance.
- `validate_phase_metadata` - validate exclusive phase boundaries, durations and visibility against trajectory CSV assets. Preconditioning-only controls may have an empty test window and missing actual bout boundaries.
- `build_phase_trial_table` - construct unrounded phase times from per-fish block logs, validating aliases, trial order and block-contained baselines.
- `get_motion_timing_simple` - derive timing from trajectory CSVs using plain or dot-prefixed x, y, and radius changes.
- `transform_stimuli_duration` - canonical owner for normalizing extracted timing dictionaries into the downstream-facing timing contract.
- `get_angles_from_positions` - reverse rotated trajectory x/y coordinates into angle values for shared stimulus interpretation.
- `make_stimulus_traces_2` - convert experiment logs plus stimulus durations into the numeric stimulus trace and table used downstream.
- `extract_stimulus_chunks` - extract aligned chunks for sorted raster-style plots.

Boundary note:
- duplicated generator-side helpers such as `generate_circular_trajectory` are still backlog items under `scripts/stimuli/` and are not yet part of the public `src/` timing surface.

### `src/stimulus_visualization.py`
- `plot_stimulus_phase_timing` - plot explicit preconditioning, blank-delay, and bout metadata with visible-frame pulses, in configured condition order; exclude external pauses.
- `load_stimulus_trajectories` - load plain or multi-dot trajectory CSVs once into angle, dot-size, and visibility samples; uses the shared angle converter.
- `summarize_stimuli` - one row per stimulus with unique visible angles rounded to 0.1 degree in `[-180, 180)`, angle count, and recorded dot count.
- `plot_stimulus_traces` - per-stimulus angle/dot-size traces; unwrap angles only for plotting and retain off frames.
- `plot_stimulus_positions` - per-stimulus equal-marker polar panels using the summary's exact angle lists.
- `save_stimulus_report` - save two 300-dpi PNGs and a CSV with complete angle lists under the supplied output directory.

### `src/analysis_tools.py`
Supported compatibility facade: its explicit `__all__` callable surface remains available while new code imports the narrow owners listed below. See the [S12 compatibility decision](src-compatibility-decision.md).

- `build_trial_aligned_traces` - build trial windows keyed by stimulus id.
- `compute_trial_mean_response_metrics` - build per-stimulus trial-mean traces plus peak, AUC, and average response metrics.
- `resolve_selected_stimuli` - normalize ordered stimulus selections from names or IDs.
- `compute_response_window_frames` - compute clipped aligned-trace response-window frame indices; `motion_onset_s=None` opts into each stimulus's finite, nonnegative `static_before_sec`, while numeric onsets keep the fixed-start behavior. The tail is `2 * tau_s` and the end is exclusive.
- `compute_zscore_response_auc` - compute per-neuron z-score AUC for one stimulus, combined across repetitions by `rep_statistic` (`"mean"` default, or `"median"`).
- `compute_trial_auc_by_neuron` - compute per-neuron/per-trial AUC values for one stimulus response window.
- `compute_static_flicker_trial_metrics` - build per-trial and per-position static--flicker AUC, activity, category, and raster-display data for one fish.
- `validate_static_flicker_recruitment_result` - smoke-check one fish's static--flicker windows, categories, and raster-display rows.
- `compute_response_pair_index` - compute a paired stimulus preference index from a neuron-by-stimulus response matrix.
- `build_response_index_keep_mask` - convert a paired response index into a reusable neuron keep mask.
- `compute_stimulus_selectivity_metrics` - compute raw-response preference, raw selectivity index, and non-negative selectivity metrics.
- `classify_stimulus_specificity_neuron` - classify one neuron from sparseness, breadth, and positive response strength.
- `filter_neurons_by_trial_reliability` - keep neurons based on per-stimulus trial-to-trial reliability.
- `classify_responses_from_raster` - classify evoked and tardive responses from binary rasters and onset tables.
- `compute_left_right_index` - compute left-right preference metrics from mean traces.
- `compute_motion_delta_integrals` - build tidy per-neuron/per-trial motion-minus-fixed integral metrics for selected stimuli.
- `compute_motion_delta_peaks` - build tidy per-neuron/per-trial motion-minus-fixed peak metrics for selected stimuli.
- `build_neuron_order_groupwise_onset` - derive onset-based neuron ordering across response groups.
- `build_active_neuron_matrix_from_trial_raster` - build a neuron-by-stimulus active-decision matrix from trial-aligned rasters; `motion_onset_s=None` uses the shared per-stimulus motion window, including the `2 * tau_s` response tail.
- `find_file_with_suffix` - resolve a matching analysis file from a directory.
- `inspect_obj` - inspect a loaded object's type, shape, and available keys for interactive analysis.
- `plot_accepted_rejected_rasters` - show reliability-accepted and rejected neural traces.
- `plot_venn_3stim` - show three-stimulus response-set overlap.
- `zscore_dfof_from_prestim_baseline` - z-score dFoF using pre-stimulus baselines.

Canonical implementation owners after S06:

| Owner module | Responsibility |
| --- | --- |
| `src.trial_alignment` | Trial alignment, stimulus selection, timing lookup, and response-window frames |
| `src.response_metrics` | Trial means, AUCs, static--flicker trial metrics, and validation |
| `src.motion_metrics` | Motion-minus-fixed integral and peak metrics |
| `src.reliability` | Trial-to-trial reliability calculation, selection, and optional index saving |
| `src.response_classification` | Active-neuron matrices, raster response classes, left/right indices, and onset ordering |
| `src.response_selectivity` | Paired response indices and stimulus-selectivity metrics/classes |
| `src.response_normalization` | Pre-stimulus baseline z-scoring |
| `src.analysis_io` | File discovery and interactive object inspection |
| `src.plotting_reliability` | Reliability raster diagnostics and three-stimulus Venn figures; `src.plotting` remains the compatibility import |

### `src/trial_alignment.py`
- `select_event_window` - explicit half-open event-relative window selection on native sample centers, retaining requested and actual sample coverage. Optional `sample_period_s` raises when a nonempty window exceeds the available samples instead of truncating.
- `build_event_aligned_traces` - extract sequence/bout windows directly from event seconds; preserve neurons-by-time-by-trials arrays, actual sample times and anchor errors; fail on block crossings.
- `build_trial_aligned_traces` - build trial windows keyed by stimulus id; used directly by the shared single-fish notebook.
- `resolve_selected_stimuli` - normalize ordered stimulus selections from names or IDs.
- `compute_response_window_frames` - compute clipped aligned-trace response-window frame indices; `motion_onset_s=None` uses per-stimulus `static_before_sec`, with the existing `2 * tau_s` tail and exclusive end.
- `id_to_stimulus_name` - resolve a stimulus ID to its display name; public alias of the historical `_id_to_stimulus_name` helper shared with motion metrics.
- `stimulus_duration_entry` - resolve one stimulus's timing metadata; public alias of the historical `_stimulus_duration_entry` helper shared with response classification.
- `trial_aligned_time_axis` - derive the aligned time axis in seconds; public alias of the historical `_trial_aligned_time_axis` helper shared with response metrics and classification.

### `src/response_normalization.py`
- `zscore_dfof_from_prestim_baseline` - z-score dFoF using pre-stimulus baselines.

### `src/response_metrics.py`
- `compute_motion_decay_auc` - signed raw/duration-normalized AUC from each condition's motion onset through motion end plus an explicit decay tail, with finite-trial counts and actual/clipped window provenance.
- `compute_explicit_window_metrics` - per-neuron/repetition signed AUC, peaks and means using existing owners, with optional pre-bout level corrections and missing-window preservation.
- `compute_trial_mean_response_metrics` - build per-stimulus trial-mean traces and response metrics.
- `validate_static_flicker_recruitment_result` - check one fish's static--flicker windows, categories, and raster rows.

### `src/reliability.py`
- `filter_neurons_by_trial_reliability` - select reliable neurons and optionally save their indices.

### `src/response_classification.py`
- `first_persistent_response_onset` - first sustained nonnegative consensus-trace onset in seconds, or infinity; shared by bout ordering and control-onset comparisons.
- `classify_trial_raster_activity` - canonical active-frame fraction and consecutive-epoch decisions on explicit trial windows; missing windows remain NaN. The historical active-matrix helper delegates to the same rule.

### `src/multifish_analysis.py`
Supported compatibility facade: S07 moved scientific implementations into `src.multifish_matrices`, `src.static_flicker_analysis`, `src.bout_flicker_analysis`, `src.stimulus_specificity`, `src.stimulus_similarity`, and `src.active_neuron_analysis`. Documented public functions and the characterized selectivity re-export remain available; active notebooks use the owners. See the [S12 compatibility decision](src-compatibility-decision.md).

- `build_bout_flicker_position_analysis` - build pooled bout-referenced flicker-position comparison data.
- `compute_static_flicker_fish_level_statistics` - compute fish-level static--flicker tests, confidence intervals, and Holm-adjusted p-values.
- `combine_reps_one_stim` - combine one stimulus' trial-aligned repetitions by concatenating time or averaging repeats.
- `build_matrix_for_fish` - concatenate selected stimulus blocks into a per-fish matrix with optional kept-neuron indexing.
- `build_matrix_all_fish` - stack per-fish matrices for dFoF, raster, or z-score trial-aligned traces.
- `build_zscore_response_matrix_for_fish` - build one fish's neuron-by-stimulus z-score AUC response matrix.
- `build_zscore_response_matrices_all_fish` - build per-fish and pooled z-score AUC response matrices plus row metadata (`rep_statistic` passed to `compute_zscore_response_auc`).
- `build_neuron_stimulus_summary_table` - join response matrices, active decisions, and neuron identity metadata.
- `add_selectivity_metrics_to_summary_table` - add preference, sparseness, raw selectivity index, selectivity, and active-breadth metrics.
- `classify_stimulus_specificity_summary_table` - add adaptive neuron classes using configurable thresholds.
- `build_stimulus_specificity_neuron_order` - sort pooled rows by preferred stimulus, sparseness, and response strength.
- `build_stimulus_vector_similarity` - compute Pearson/cosine stimulus-vector similarity matrices and pairwise distance summaries.
- `resolve_segment_labels` - resolve short segment labels against selected stimulus labels.
- `build_segment_selectivity_permutation_summary` - compute pooled per-neuron segment-selectivity permutation summaries.
- `build_active_neuron_matrices_all_fish` - build one binary neuron-by-stimulus active matrix per fish.
- `compute_active_neuron_jaccard_overlap` - compute pairwise Jaccard overlap between active-neuron condition sets.
- `build_active_neuron_overlap_matrices_all_fish` - build pooled and mean-per-fish left/right active-neuron overlap matrices.
- `build_static_flicker_recruitment_analysis` - combine per-fish, per-position static--flicker metrics into category, shared-ΔAUC, and recruitment/amplification summaries.
- `build_pooled_active_trace_diagnostic` - pool binary trial-aligned traces and active decisions across fish for strictness diagnostics.
- `compute_stimulus_selectivity_metrics` - characterized compatibility re-export from `src.response_selectivity`.

### `src/motion_metrics.py`
- `compute_motion_delta_integrals` - build per-trial motion-minus-fixed integral metrics.
- `compute_motion_delta_peaks` - build per-trial motion-minus-fixed peak metrics.

### `src/multifish_matrices.py`
- `resolve_stimulus_key` - find an ID or string stimulus key in trial-aligned traces; public alias of the historical `_stim_key` helper shared with stimulus similarity.
- `build_matrix_all_fish` - stack per-fish matrices in fish and stimulus order.
- `build_zscore_response_matrix_for_fish` - build one fish's neuron-by-stimulus response matrix.
- `build_zscore_response_matrices_all_fish` - build per-fish and pooled response matrices with row metadata.
- `build_trial_response_tensor_all_fish` - per-repetition z-score AUC and responsive-repetition flags, kept neurons × stimuli × repetitions, in the activity rule's window, with row metadata (fish then kept order).

### `src/response_selectivity.py`
- `combine_trial_responses` - one response per neuron and stimulus from per-repetition data by sparseness method (`mean`, `median`, `active_only`, `mean_x_reliability`); equals `build_lifetime_sparseness_summary`.

### `src/fish_level_statistics.py`
Fish as the unit of inference (exact sign-flip test, t-interval, leave-one-fish-out, Holm, Benjamini-Hochberg).
- `summarize_fish_level_effects` - per-fish values and per-outcome summary: k/n in the expected direction, equal-fish mean, t-interval, exact sign-flip p, Holm, LOFO range.
- `benjamini_hochberg` - BH-adjusted q-values of a fixed family.

### `src/lateralization_analysis.py`
Ipsi- versus contralateral shared/selective neurons per stimulus set (laterality = hemisphere relative to the set's visual field; differences are ipsi − contra).
- `set_stimulus_columns` - tensor column indices of each stimulus set.
- `make_group_rule` - shared/selective/partial rule for a sparseness method from the shared definitions.
- `assign_groups_from_trials` - the group rule recomputed from per-repetition data (equals `reference_space.add_shared_selective_groups`).
- `group_labels_from_trials` - groups as `{prefix}_group` labels.
- `build_neuron_set_table` - long table, one row per placed kept neuron and set, with laterality and group class.
- `count_groups_by_laterality` - group counts per fish × set × laterality.
- `add_group_fractions` - shared/selective/partial fractions of responsive and of kept neurons.
- `check_contralateral_dominance` - positive control: contra responsive fraction vs ipsi per fish and set.
- `ipsi_minus_contra_by_fish` - per-fish ipsi − contra of a value, averaged over sets.
- `average_sets_within_fish` - average a per-fish-and-set contrast over sets.
- `run_shuffle_nulls` - within-repetition stimulus-label shuffle null of the group rule for every set, stratified by laterality.
- `observed_vs_null_selective` - observed selective counts versus the null per fish × set × laterality.
- `null_excess_by_laterality` - P1 table: selective fraction minus its null expectation (optionally without some preferred positions).
- `add_held_out_selectivity` - P2: cross-validated selectivity contrast per neuron, optionally minus its shuffle-null mean.
- `split_half_versus_null` - split-half preferred-B consistency of selective neurons vs the selection-matched null.
- `selective_by_preferred_position` - selective fraction per preferred position.
- `mean_by_laterality` - mean of a per-neuron value per fish × set × laterality.
- `add_set_values` - attach per-set per-neuron values by tensor row.
- `add_set_trial_metrics` - method-independent amplitude and reliability covariates.
- `add_amplitude_reliability_bins` - amplitude tertile × reliability strata.
- `stratified_excess` - null-corrected selective excess within amplitude × reliability strata.
- `exclude_midline_band` - drop neurons closer than a distance to the midline.
- `keep_included_sets` - keep only the long-table rows of fish x sets passing the cohort rule.
- `build_cross_set_table` - each neuron's groups for both sets.
- `identity_association_by_hemisphere` - ipsi-selective vs contra-shared odds ratios per fish, Mantel-Haenszel pooled and leave-one-fish-out.
- `add_preference_angles` - preferred-B centre angle (selective) and tuning centre (response-weighted angle).
- `spearman_by_fish` - within-fish Spearman of a value with position axes, with a within-fish permutation null.

### `src/plotting_lateralization.py`
- `plot_laterality_pairs` - contra vs ipsi value per fish, one panel per set and value.
- `plot_observed_vs_null` - P1 headline: observed and null selective fractions and the excess per fish.
- `plot_preferred_position_breakdown` - selective neurons by preferred position, stacked contra/ipsi bars per fish.
- `plot_fish_effects` - per-fish forest plot with equal-fish mean, interval and k/n per outcome.
- `plot_split_half_consistency` - split-half consistency vs its selection-matched null.
- `plot_odds_ratios` - per-fish, pooled and leave-one-fish-out odds ratios on a log axis.

### `src/analysis_definitions.py`
Shared rules imported by notebooks, explained in `docs/analysis_definitions.md` (kept equal by `tests/contracts/test_analysis_definitions.py`).
- `ACTIVE_NEURON` - active-neuron rule; `dict(ACTIVE_NEURON)` = kwargs of `build_active_neuron_matrices_all_fish` (Cell 06 rules + positive mean response).
- `SELECTIVE_NEURON` - lifetime-sparseness threshold, sparseness method and active-preferred requirement for selective neurons.
- `SHARED_NEURON` - `min_shared_active` for `add_shared_selective_groups` (None = all stimuli of the set).
- `COHORT_INCLUSION` - minimum stimulus/control active-fraction ratio for a fish x stimulus set to be analysed.
- `FISH_LEVEL_DECISION` - supported = one-sided sign-flip p below `max_p_expected` and at least `min_fraction_expected_direction` of fish in the expected direction.
- `SIGNIFICANCE_DETECTION` - significant-frame detector settings (kept neurons only).

### `src/active_neuron_analysis.py`
- `build_control_bin_overlap` - same-bin significant activity containment relative to Control, with native per-trial epoch decisions, retained identities, raw counts, equal-fish percentages/SEM and empty-bin NaNs.
- `build_control_onset_comparison` - per-fish control/stimulus onset transitions and earlier/same/later/no-onset counts, with identity audit and equal-fish summaries; empty reference bins stay NaN.
- `compute_active_neuron_containment` - directional row-A/column-B active-neuron intersection divided by A's size; empty sources are NaN.
- `build_active_neuron_matrices_all_fish` - build per-fish active-neuron decisions; `require_positive_response=True` also requires a positive mean z-score AUC in the same window (shared definition `ACTIVE_NEURON`).
- `build_pooled_active_trace_diagnostic` - align pooled binary traces with active decisions and row metadata.

### `src/stimulus_similarity.py`
- `compute_population_pattern_correlation` - finite matching-time Pearson correlations across neurons, returning one r per time point; constant population vectors yield NaN.
- `build_stimulus_vector_similarity` - compute selected stimulus-vector similarity and pairwise summaries.

### `src/stimulus_specificity.py`
- `build_family_responsive_membership_fractions` - exclude zero-active categories and divide mutually exclusive membership counts by any-family-responsive neurons separately per fish/side/family; empty responsive populations yield NaN.
- `build_active_membership_table` - preserve neuron rows and summarize every binary membership and breadth category, with kept-neuron denominators and missing fractions for empty populations.

### `src/neuron_ordering.py`
- `compute_single_sort_order` - order `(time, neurons)` traces with existing modes or optional `rastermap`; Rastermap returns a full row permutation, with nonfinite/constant neurons last and displayed values unchanged.
- `build_response_profile_sort_order(..., sort_mode="pearson"|"euclidean")` - average-linkage leaf order with stable trailing unclusterable rows; default `preferred` retains the existing largest-response order.
- `build_response_profile_sort_order` - display neurons by largest signed selected response, descending magnitude, and stable source-order ties; missing profiles last.

### `src/bout_flicker_analysis.py`
- `build_bout_flicker_position_analysis` - derive trajectory-matched bout/flicker position responses and neuron ordering.

### `src/static_flicker_analysis.py`
- `build_static_flicker_recruitment_analysis` - combine per-fish static--flicker responses into recruitment summaries.
- `compute_static_flicker_fish_level_statistics` - calculate fish-level comparisons and adjusted p-values.

### `src/several_fish_reporting.py`
- `save_analysis_report_run` - save a timestamped several-fish run folder with settings, comments, metadata, tables, and optional notebook export.
- `export_notebook_report` - export a saved notebook to a report folder through nbconvert.
- `slugify_label` - make report and figure labels safe for filenames; public alias of the historical `_slugify_label` helper shared with several-fish figures.

### `src/several_fish_loading.py`
- `load_reviewed_phase_cohort` - inspect readiness for every requested fish, load only consistent saved results, and align matched retained z-score/raster populations without rerunning detection.
- `align_phase_cohort` - return a new cohort with sequence/bout alignments rebuilt for another `display_pre_s`/`recovery_s` (seconds after bout offset) from the already loaded traces; no disk reload, input cohort unchanged, block crossings raise. Exp 9 uses `recovery_s=15` for 10 s/15 s bout windows.
- `load_and_preflight_fish_raster_inputs` - load and validate an ordered several-fish raster cohort and return its notebook bundle; `data_base=None` discovers paired Lab roots from OneDrive environment variables, the user's home, then the legacy D-drive layout, while explicit parent paths keep their existing lookup behavior.

### `src/several_fish_selection.py`
- `stimulus_set_inclusion` - cohort rule per fish x stimulus set: every stimulus must activate >= `COHORT_INCLUSION` ratio of the set control's active fraction.
- `mask_excluded_sets` - clear an excluded fish x set's columns (bool -> False, others -> NaN), keeping neuron rows.
- `included_fish` - fish included for one set.
- `build_active_group_masks` - prepare any/all response masks for explicit stimulus groups without changing neuron row order.
- `resolve_stimulus_set` - resolve ordered stimulus IDs or names against a reference fish.
- `resolve_response_control_columns` - resolve left/right controls to response-matrix columns.
- `build_selected_neuron_summary` - prepare row-aligned summary tables, preference index, keep mask, and selected responses.
- `build_fish_keep_masks` - split a pooled neuron keep mask into per-fish response-row masks.
- `build_filtered_trial_aligned_traces_for_fish` - select one fish's filtered neuron-by-time-by-trial traces.
- `subset_active_matrices` - subset per-fish active matrices to ordered stimulus columns.
- `filter_active_matrices_by_keep_mask` - apply a pooled keep mask to per-fish active-matrix rows.

### `src/several_fish_diagnostics.py`
- `build_left_right_active_overlap_diagnostics` - prepare Cell 06 activity decisions, both side diagnostics and exact decision-then-mean permutations once, without plotting; records fish/retained/source neuron identities for reuse in z-score panels; passes `require_positive_response`.
- `build_shared_control_auc_analysis` - reuse section-6 binary decisions to compare control-minus-stimulus AUC within pairwise shared neurons, retaining source identities, empty/missing counts, per-fish means and equal-fish summaries.
- `build_stimulus_panel_display` - trial-mean stimulus matrices and per-fish/pooled-neuron traces with one shared neuron permutation, source-row identities, nominal phase intervals, and stimulus-relative seconds. Optional `trace_type='raster'` uses saved significant-activity retained rows; default remains z-score.
- `build_phase_population_display` - adapt phase bundles to existing pooled-matrix, repetition, ordering and per-fish mean helpers while preserving original neuron/fish row identities; `sort_scope` selects within-fish/pooled sorting, and one-based `repetitions` selects display trials with a fixed all-trial sorting reference. `sort_stimulus_keys`, `sort_alignment`, `sort_window_s` optionally restrict the reference conditions and nominal display time window.
- `build_phase_stimulus_panel_displays` - pooled phase panels by trace type and stimulus side, retaining original IDs, chosen repetitions and Exp 9 phase annotations; supports shared Corravg/Rastermap/left-right-index/unsorted orders or identity-checked per-side `cell06` recruitment orders. Both types share row order; no neuron filtering or new significance calculation.
- `build_phase_sequence_panel_displays` - re-extract full-sequence panel windows from reviewed continuous traces, preserving cached panel row orders and repetition selections; configurable baseline and post-bout recovery in seconds, with no sorting or changes to native measurements. Exp 9 Cell 04c defaults to a 15 s recovery.
  Returns exact `time_bounds_s` for duration-proportional plotting through the requested bout-offset recovery endpoint.
- `build_phase_sequence_repetition_displays` - `(cohort, panel_displays, repetitions, t_pre_s=5.0, recovery_s=15.0)`: the same full-sequence window, cached rows/orders and phase timing as `build_phase_sequence_panel_displays`, but one single-trial display per one-based repetition (trace type -> side -> repetition); significant matrices stay the saved 0/1 traces. Unavailable repetitions raise; Exp 9 Cell 04d.
- `build_phase_population_analysis` - `(cohort, settings)`: native-sample trial/neuron/fish tables (AUC, peak, mean z, active-trial counts and fractions) for each configured bout window plus the explicit preconditioning phase, and window coverage. Windows beyond the aligned samples raise ValueError.
- `build_phase_recruitment_analysis` - select one-based repetitions from native-window activity decisions; preserve neuron identity for C1 overlap and new-after-own-preconditioning memberships, complete per-fish counts/fractions, unique recruitment across conditions and one-preconditioning-plus-bouts display inputs. Any measured `bout_window` (e.g. `bout_10s`) and display `bout_bounds` covered by the cohort alignment are supported; uncovered display windows raise.
- `build_phase_control_comparison` - per side, compare a test control's bout-active neurons (e.g. C2) with its own preconditioning and a reference bout (e.g. C1) using the same repetition/passing-trial rule; returns per-neuron memberships, per-fish counts/fractions of test-active neurons, x categories and raster/decision displays with grouped rows (optional reference-only group).
- `build_phase_control_shared_nopre_response` - `(cohort, trial_metrics, comparison, trace_window_s=(-5.0, 15.0), baseline_window=None, baseline_window_s=None)`: from a `build_phase_control_comparison` result, select neurons active in both reference and test bouts but inactive in the test's preconditioning (checked against group code 2; missing decisions excluded, never 0); per-neuron window mean z (the comparison's `bout_window`, selected repetitions), per-fish means (fish without neurons NaN), equal-fish means/SEMs and bout-aligned equal-fish time courses with per-fish neuron counts. Opt-in `baseline_window` (a measured window label, e.g. `'pre_bout'` = -2 to 0 s from bout onset) with its `baseline_window_s` seconds subtracts each trial's baseline mean z before averaging repetitions and baseline-subtracts the traces per neuron/trial; the default keeps uncorrected values.
- `reorder_phase_recruitment_rows` - `(recruitment, trial_metrics, mode="pre_then_reference_auc", reference=None, window="bout_15s", metric="auc_z_s")`: returns a new recruitment result (input unchanged) whose displays put the consistent preconditioning pool (group 0) first in its current order, then all other rows by the reference bout (default each side's C1) per-neuron repetition-mean metric, high to low, NaN last, ties stable; adds `row_sort`, `row_segments`, `row_description` and `sort_mode`/`sort_value` row metadata. `mode="groups"` keeps the grouped order.
- `select_phase_panel_rows` - restrict a prepared phase panel (e.g. 04c full-sequence z-scores) to given fish/neuron rows in order, recomputing per-fish means over the selected rows only.
- `build_phase_recruitment_strength_inputs` - adapt phase trial metrics to `plot_recruitment_strength_summary`: per-fish window mean z of all retained neurons, active fraction, and control-minus-condition mean z in shared active neurons (selected repetitions, passing-trial rule, missing stays NaN).
- `build_pooled_response_profiles` - concatenate all-kept neurons in configured fish/source order, align left/right identities, and derive one display order from joint non-control response features without changing response values.
- `build_family_lifetime_sparseness` - reuse prepared signed profiles for positive-response sparseness within rocking/flicker; retain complete-profile exclusions, activity flags, identities, per-fish summaries, and equal-fish CDFs.
- `build_response_breadth_profiles` - reuse aligned activity/similarity bundles for family memberships, equal-fish breadth/combination summaries, signed profile panels, and retained display-row identities.
- `build_response_similarity_comparison` - reuse prepared signed normalized responses for all-kept and side-specific all-rocking populations; return per-fish/equal-fish Jaccard, Pearson, cosine, identities, and valid-count tables.
- `build_recruitment_containment_analysis` - prepare aligned kept-neuron activity/AUC tables, window metadata, per-fish containment/Jaccard matrices, equal-fish means, and control/all-rocking containment summaries.
- `build_all_fish_raster_inputs` - prepare pooled raster matrix, optional left-right index, and stable neuron ordering.
- `build_lifetime_sparseness_summary` - prepare selected response matrix, per-neuron selectivity metrics, and sparseness summary; `response_method` is `"mean"` (default), `"median"`, `"active_only"` (non-active stimuli set to 0) or `"mean_x_reliability"` (× responsive-repetition fraction); the last two need `active_settings`.
- `build_activity_response_weights` - per-neuron, per-stimulus 0/1 activity gate or responsive-repetition fraction used by those methods.
- `build_motion_active_counts` - prepare ordered per-fish active-neuron counts.
- `build_response_window_validation` - prepare ordered response-window rows across fish and stimuli.
- `build_high_sparseness_raster_data` - prepare a sorted high-sparseness raster matrix and row order.
- `build_pooled_mean_trace_by_stimulus` - prepare per-fish mean traces for each selected stimulus.
- `build_diagnostic_trace_source_data` - align z-score diagnostic traces to active-matrix rows.
- `apply_diagnostic_keep_mask` - filter pooled diagnostic trace, decision, and metadata rows.
- `build_decision_then_mean_sort_order` - order diagnostic rows by active decisions and mean trace.
- `build_metric_sort_order` - order diagnostic rows by a per-neuron summary metric.
- `build_overlap_diagnostic_data` - prepare overlap matrices and pooled trace diagnostics.

### `src/several_fish_figures.py`
- `plot_recruitment_strength_summary` - one three-row figure per side combining population activity, recruitment and shared-neuron normalized AUC differences, with ID-aligned shared stimulus labels, one legend and configurable muted colors; optional `side_stimuli` preserves a requested complete stimulus-ID permutation on each side without changing values or the default order. Optional `ylabels`, `show_legend`, `legend_fontsize`, `show_title` and `title_suffix` (a second title line, e.g. the analysed repetitions) keep defaults unchanged.
- `plot_shared_control_auc` - separate side figures of per-fish shared-neuron AUC differences, with zero reference, equal-fish means, matched limits and raw/normalized metric selection.
- `plot_all_fish_stimulus_figures` - redraw per-side layouts from an already prepared/sorted stimulus display without loading traces, rebuilding trial means, sorting, or mutating it. Optional `side_order_sources` reuses each side's identity-checked Cell 06 order and adds `side_displays` with the displayed row metadata. `layouts`, `mean_mode` and `show_fish_traces` select displayed layouts, pooled-neuron/equal-fish means and fish overlays; defaults preserve all layouts and equal-fish means.
  Optional `proportional_widths=True` gives each condition its own time limits and width proportional to its duration; the default keeps equal-width, shared-limit panels. `show_legend`/`legend_fontsize` control the phase legend.
- `plot_prepared_left_right_active_overlap_diagnostics` - redraw cached Cell 06 overlap/raster diagnostics without repeating classification or sorting; returns shallow side copies with optional figure handles, leaving cached preparation unchanged.
- `build_all_fish_stimulus_figures` - separate per-side raster, equal-fish mean, and raster-over-mean layouts using one prepared display and common scales.
- `plot_phase_cohort_rasters` - phase-aware mean/concatenated pooled rasters with shared scales, original repeat markers and fish boundaries only for within-fish sorting; `raster_cmap` defaults to grayscale (`Greys`), and `zscore_cmap` independently controls z-score colors (default magma). Titles identify the sorting reference.
- `plot_phase_cohort_means` - retained-neuron population means per fish and an equally weighted fish mean.
- `plot_phase_recruitment_rasters` - one side's pooled preconditioning mean followed by control and conditioned bouts, fixed membership-grouped rows and classification strips. Also draws `build_phase_control_comparison` displays; `show_row_labels=False` hides group labels, plus legend/colorbar/title/font controls; `compact_layout=True` keeps the legend inside fixed-size (mm) SVG canvases and shortens the preconditioning x label; `window_label` adds the bout window to the title; `show_membership_strips=False`/`show_group_lines=False` hide the strips and dotted row boundaries (a reordered display draws only its pre/rest boundary); `rows_top_down=True` draws the first `neuron_order` row at the top (strips, lines and labels follow; the title always states 'top to bottom', also for descriptions without a direction). `plot_phase_recruitment_decisions` takes the same `rows_top_down` option.
- `plot_phase_recruitment_counts` - C1-shared and new-after-preconditioning count bars (equal-fish means) with individual fish points. Style keywords (`fish_color`, `mean_color`, `show_fish_identity=False` for single-color dots without lines, legend/value/title controls, `compact_layout=True` for an in-canvas legend and value text above the fish dots) are shared with the proportions and control-comparison bars; counts/proportions also take `window_label` for the title.
- `plot_phase_control_comparison_summary` - per-side bars of test-bout-active neuron counts and the percentage also active in own preconditioning and in the reference bout; the title states the bout window in seconds.
- `plot_phase_control_shared_nopre_response` - one side of `build_phase_control_shared_nopre_response`: top, reference/test bout time courses (equal-fish mean, optional SEM band, shaded quantification window and bout); bottom, paired per-fish window mean z with equal-fish mean bars, anonymous fish dots (optional connecting lines), value labels and the reference − test difference; color, legend, title and font controls. A baseline-corrected result relabels the y axes ('Mean z-score − pre-bout'), states the baseline in the title and shades its span (`shade_baseline`, `baseline_color`).
- `plot_phase_recruitment_proportions` - two percentage rows: shared C1/stimulus neurons divided by same-side C1-active neurons, and new-after-own-preconditioning neurons divided by all retained neurons per fish; equal-fish means and individual points, with undefined/incomplete values missing.
- `plot_phase_recruitment_decisions` - Exp 7-style paired mean-trace and binary active-decision panels using the stable pooled preconditioning criterion and per-condition bout decisions, with matching neuron rows; also draws control-comparison displays, with optional hidden row labels/title, `panel_fontsize`, `window_label`, `show_group_lines` and `compact_layout=True` (short 'Pre' label, vertical decision ticks, layout re-fitted to the canvas). Defaults reproduce the Cell 06b figure.
- `plot_pooled_response_profiles` - separate left/right all-fish heatmaps with matched neuron rows and a common raw signed-response color scale; optional explicit color saturation preserves values and marks colorbar extensions.
- `plot_response_breadth_summary(..., denominator="family_responsive")` selects the prepared conditional tables and omits 0/None/000; the default `all_kept` view remains supported.
- Summary helpers `plot_recruitment_activity_summary`, `plot_recruitment_containment_summary`, `plot_response_breadth_summary`, `plot_family_lifetime_sparseness`, and `plot_family_sparseness_summary` accept `separate=True` to return an ordered dictionary of panel names to `(Figure, Axes)` pairs (row order, then left/right). `figsize` sizes each separate panel. `individual_style="anonymous_points"` uses gray fish dots, a black equal-fish mean, and Fish/Mean legends; existing grid/identified defaults remain supported.
- `plot_family_lifetime_sparseness` - mirror family cumulative distributions for a fixed population, showing individual fish and equal-fish mean CDFs.
- `plot_family_sparseness_summary` - mirror per-fish mean lifetime sparseness with population rows and rocking/flicker comparisons.
- `plot_response_breadth_summary` - mirror family breadth or exact membership fractions with paired fish and equal-fish means.
- `plot_response_profile_panels` - mirror per-fish signed continuous profiles with shared full-range color limits across populations; optional ordered `fish_ids` subsets produce compact blocks without rescaling.
- `plot_response_similarity_comparison` - mirror left/right stimulus similarity with all-kept/core population rows and fixed metric color limits.
- `plot_recruitment_activity_summary` - mirrored per-fish recruitment fractions and signed AUC normalized by observed integration span.
- `plot_recruitment_containment_matrices` - mirrored directional-containment and Jaccard heatmaps with equal fish weighting and shared fraction scales.
- `plot_recruitment_containment_summary` - mirrored per-fish containment in control and the intersection of rocking variants.
- `build_all_fish_raster_figure` - orchestrate the pooled raster figure with configured labels and sorting.
- `build_plot_all_fish_mean_zscore_traces` - render mean z-score traces for an ordered stimulus set.
- `plot_left_right_active_overlap_diagnostics` - render left/right active-neuron overlap and raster diagnostics.
- `plot_motion_active_neuron_counts` - render ordered per-stimulus active counts.
- `plot_lifetime_sparseness_analysis` - render lifetime sparseness and high-sparseness raster figures.

### `src/reusable_several_fish.py`
Supported compatibility facade for the documented historical several-fish callables below; new code imports their owners directly. See the [S12 compatibility decision](src-compatibility-decision.md).

- `resolve_stimulus_set` - historical notebook import; implementation in `src/several_fish_selection.py`.
- `save_analysis_report_run` - historical notebook import; implementation in `src/several_fish_reporting.py`.
- `export_notebook_report` - historical notebook import; implementation in `src/several_fish_reporting.py`.
- `build_response_window_validation` - historical notebook import; implementation in `src/several_fish_diagnostics.py`.
- `resolve_response_control_columns` - historical import; implementation in `src/several_fish_selection.py`.
- `build_selected_neuron_summary` - historical notebook import; implementation in `src/several_fish_selection.py`.
- `build_high_sparseness_raster_data` - historical notebook import; implementation in `src/several_fish_diagnostics.py`.
- `build_pooled_mean_trace_by_stimulus` - historical notebook import; implementation in `src/several_fish_diagnostics.py`.
- `build_fish_keep_masks` - historical notebook import; implementation in `src/several_fish_selection.py`.
- `build_filtered_trial_aligned_traces_for_fish` - historical notebook import; implementation in `src/several_fish_selection.py`.
- `subset_active_matrices` - historical import; implementation in `src/several_fish_selection.py`.
- `filter_active_matrices_by_keep_mask` - historical import; implementation in `src/several_fish_selection.py`.
- `build_overlap_diagnostic_data` - historical notebook import; implementation in `src/several_fish_diagnostics.py`.
- `build_diagnostic_trace_source_data` - historical import; implementation in `src/several_fish_diagnostics.py`.
- `apply_diagnostic_keep_mask` - historical import; implementation in `src/several_fish_diagnostics.py`.
- `build_decision_then_mean_sort_order` - historical import; implementation in `src/several_fish_diagnostics.py`.
- `build_metric_sort_order` - historical import; implementation in `src/several_fish_diagnostics.py`.
- `load_and_preflight_fish_raster_inputs` - historical notebook import; implementation in `src/several_fish_loading.py`.
- `build_all_fish_raster_figure` - historical notebook import; implementation in `src/several_fish_figures.py`.
- `build_plot_all_fish_mean_zscore_traces` - historical notebook import; implementation in `src/several_fish_figures.py`.
- `plot_left_right_active_overlap_diagnostics` - historical notebook import; implementation in `src/several_fish_figures.py`.
- `plot_motion_active_neuron_counts` - historical notebook import; implementation in `src/several_fish_figures.py`.
- `plot_lifetime_sparseness_analysis` - historical notebook import; implementation in `src/several_fish_figures.py`.

### `src/lme_feature_decomposition.py`
- `build_lme_response_table` - convert per-fish neuron-by-stimulus response matrices plus editable stimulus metadata into a long LME response table.
- `validate_lme_response_table` - validate fish/neuron/stimulus row contracts, metadata labels, duplicates, missing responses, and response ranges while printing compact summaries.
- `fit_lme_models` - fit an editable dict/list of statsmodels mixed-effects model specs while reporting failures and continuing remaining fits.
- `summarize_lme_model_results` - extract fixed effects, random-effect variances, fit statistics, and model metadata into tidy result tables.

### `src/significant_trace_detection.py`
- `compute_noise_model_romano_fast_modular` - canonical Romano-style detector; current behavior is the default, while `mode="legacy"` reproduces V1 behavior through the same implementation.
- `clean_binary_raster_columns` - remove non-finite or zero-variance raster columns before correlation-based sorting.
- `plot_dff_and_raster` - plot centered dFoF and a binary raster with one shared neuron order.
- `compare_significant_trace_versions` - diagnostic comparison of canonical legacy and current modes.

Compatibility facades:
- `src.significant_traces` preserves historical V1 signatures and delegates differing stages to canonical `mode="legacy"`.
- `src.significant_traces_v2` preserves historical V2 signatures and delegates to canonical current mode.
- New analysis must import `src.significant_trace_detection`; the shared single-fish notebook has migrated to this owner.
- Both mode-specific paths remain supported under the [S12 compatibility decision](src-compatibility-decision.md).

### `src/plotting.py`
Supported compatibility facade: S08 moved figure construction into the `src.plotting_*` modules. Neuron ordering and timing preparation live in `src.neuron_ordering` and `src.stimuli_timeline`. Documented public figure functions remain available; active notebooks use the owners. See the [S12 compatibility decision](src-compatibility-decision.md).

- `add_stimuli_markers` - add stimulus timing markers to an existing axis.
- `list_stimulus_names` - discover stimulus names from `*_trajectory.*` files by stripping `_trajectory`.
- `build_stimulus_style_maps` - build reusable stimulus color and linestyle dictionaries from discovered stimulus names.
- `plot_similarity_heatmaps` - plot Pearson and cosine stimulus-vector similarity heatmaps.
- `plot_similarity_by_distance` - plot pairwise stimulus-vector similarity as a function of selected-order distance.
- `plot_motion_delta_distribution` - plot motion-minus-fixed metric distributions grouped by selected stimulus labels.
- `plot_active_trace_decision_diagnostic` - plot pooled binary trace diagnostics beside strict active-neuron decisions, with an optional active-count trace panel.
- `plot_stimulus_specificity_sparseness` - plot lifetime sparseness against maximum response strength.
- `plot_stimulus_specificity_selectivity_index` - plot raw selectivity index against maximum response strength.
- `plot_active_stimuli_histogram` - plot the distribution of active-stimulus counts.
- `plot_preferred_stimulus_distribution` - plot preferred-stimulus counts in selected stimulus order.
- `plot_stimulus_specificity_summary` - render the three stimulus-specificity summary plots together.
- `plot_lme_model_outputs` - render fixed-effect, AIC/BIC, observed-vs-fitted, and response-distribution plots for LME feature-decomposition results.
- `plot_sorted_chunks_single_mode` - build and plot one sorted stimulus-chunk raster.
- `plot_stimulus_means` - plot per-stimulus mean traces with style dictionaries and optional save behavior.
- `plot_allfish_flat_raster` - render flattened multi-fish matrices with stimulus movement markers and optional mean trace panels.
- `plot_static_flicker_classification_raster` - render independent left and right category-ordered static--flicker significant-raster figures.
- `plot_static_flicker_category_proportions` - render per-position, per-fish stacked category proportions.
- `plot_pooled_static_flicker_category_proportions` - render descriptive category proportions after pooling neurons across fish.
- `plot_shared_static_flicker_auc_summary` - render separate left/right shared-neuron AUC comparisons with per-stimulus distributions of per-fish mean ΔAUC.
- `plot_recruitment_amplification` - render per-position, per-fish recruitment and amplification components.
- `plot_bout_flicker_position_cell06_style` - render the active Cell 06-style bout/flicker position comparison figure.
- `raster_with_stimuli` - render a single-fish raster with stimulus timing annotations.

### `src/plotting_common.py`
- `save_publication_figure` - export PDF/SVG/PNG at the configured physical canvas size, preserving editable vector text and explicit raster DPI.
- `save_figure_set` - optionally export a dict of figures as `<prefix>_<name>[_<tag>].<fmt>`; `save=False` writes nothing, `tag` (e.g. `'poster'`) marks an alternative version.
- `list_stimulus_names` - discover stimulus names from trajectory files.
- `build_stimulus_style_maps` - build stimulus color and linestyle dictionaries.

### `src/plotting_single_fish.py`
- `add_phase_annotations` - reuse explicit preconditioning/blank/bout shading on an existing axis, including concatenated repetitions.
- `plot_significant_trace_comparison` - matching original/centered dFoF and binary rasters, optionally sorted by original peak; preserves all retained neurons and original ID mapping.
- `plot_significant_trace_examples` - original-ID single-neuron or reproducible high-activity trace examples with detected-frame markers; display selection does not alter saved arrays.
- `plot_phase_timing` - real-duration phase overview, including bout-only controls.
- `plot_continuous_phase_raster` - continuous recording raster with phase strips and imaging-block boundaries.
- `prepare_phase_response_display` - trial means and a shared order from the existing neuron-ordering helper.
- `plot_phase_aligned_responses` - condition-ordered mean rasters and phase-annotated trace panels; `trace_mode="population"` averages the trial means of exactly all displayed raster neurons with equal neuron weights, while the default individual mode preserves existing callers.
- `add_stimuli_markers` - add stimulus timing markers to an existing axis.
- `raster_with_stimuli` - render a single-fish raster with stimulus timing annotations.
- `plot_sorted_chunks_single_mode` - build and plot one sorted stimulus-chunk raster.

### `src/plotting_all_fish.py`
- `plot_stimulus_response_panels` - independent raster, fish-mean, or combined stimulus columns with shared scales and a grouped phase legend (`show_legend`, `legend_fontsize`). Optional `phase_trials`/`alignment` metadata reuses explicit preconditioning/delay/bout annotations; other displays retain canonical static/active timing.
  Optional `proportional_widths=True` uses independent column limits and duration-proportional widths, preserving a common physical seconds scale. `time_bounds_s` provides exact requested limits when available; otherwise sample edges define the bounds.
- `plot_stimulus_response_panel_grid` - stack several identity-matched panel displays (e.g. one per repetition) as labelled rows of one condition grid, reusing the per-panel raster, mean and phase-shading routines of `plot_stimulus_response_panels`; binary significant grids with (0, 1) limits get 0/1 colorbar ticks; optional mean row under each raster row (`show_traces`), `proportional_widths`, legend and label controls. Exp 9 Cell 04d.
- `plot_stimulus_means` - plot per-stimulus mean traces with optional save behavior and configurable `ylabel` units (default ΔF/F).
- `plot_allfish_flat_raster` - render pooled flattened matrices with optional mean panels.

### `src/plotting_diagnostics.py`
- `plot_paired_fish_values(..., individual_style="anonymous_points")` hides fish identities and connections while preserving per-fish values, deterministic offsets, missing values, and equal-fish means.
- `plot_paired_fish_values` - ordered paired fish measurements and an equal-fish mean, leaving missing values as gaps.
- `plot_fraction_matrix` - annotated fraction heatmap with missing cells masked and a fixed zero-to-one scale.
- `plot_active_trace_decision_diagnostic` - plot pooled trace and strict active-decision diagnostics.
- `plot_motion_delta_distribution` - plot motion-minus-fixed metric distributions.

### `src/plotting_specificity.py`
- `plot_family_sparseness_cdf(..., individual_style="anonymous_points")` shows gray per-fish CDF evaluation dots and the unchanged black mean CDF.
- `plot_family_sparseness_cdf` - render prepared fish and mean lifetime-sparseness CDFs with fixed axes and explicit missing-distribution annotation.
- `plot_signed_response_profiles` - render ordered signed neuron-by-condition activity with symmetric color limits, masked missing values, and explicit empty panels.
- `plot_stimulus_similarity_matrix` - annotated Jaccard or signed Pearson/cosine matrix with fixed metric limits and masked undefined cells.
- `plot_similarity_heatmaps` - plot Pearson and cosine stimulus-vector similarity heatmaps.
- `plot_similarity_by_distance` - plot selected-order distance summaries.
- `plot_stimulus_specificity_sparseness` - plot lifetime sparseness and response strength.
- `plot_stimulus_specificity_selectivity_index` - plot selectivity index and response strength.
- `plot_active_stimuli_histogram` - plot active-stimulus counts.
- `plot_preferred_stimulus_distribution` - plot preferred-stimulus counts in selected order.

### `src/plotting_onset_comparison.py`
- `plot_control_bin_overlap` - selected same-time Control sharing curves with descriptive SEM and per-fish Control support counts, from cached bin decisions.
- `plot_control_onset_heatmaps` - ordered control-onset versus stimulus-onset matrices with a no-onset column and equal-fish percentages.
- `plot_control_onset_summary` - same-bin/any-onset sharing curves and per-fish reference-bin counts from prepared onset comparisons.

### `src/plotting_bout_position.py`
- `plot_bout_flicker_position_cell06_style` - render the matched bout/flicker Cell 06-style figure.

### `src/reference_space.py`
- `load_cohort_kept_neuron_positions` - reference-brain positions (µm) of every kept neuron in pooled fish → kept order, joined through the loader's validated merged map (`plane`, `filtered_roi_index`) to the registration pipeline's `<fish>_roi_positions_in_ref.csv`; raises on any unmatched kept neuron.
- `build_kept_neuron_positions` - the same join for one fish (pure).
- `add_activity_columns` - add one bool column per stimulus from per-fish active matrices whose rows follow kept order.
- `build_axis_profiles` - Gaussian-smoothed per-label density (unit area) and fraction-of-kept profiles along reference x, y, z or, with `axis_columns=FRAME_COLUMNS`, brain axes ml, ap, z.
- `FRAME_COLUMNS` - brain-axis column names: `ml_um` (right +, 0 = midline), `ap_um` (anterior +), `z_ref_um`.
- `midline_frame` - brain axes from hand-picked anterior/posterior midline points and a left-hemisphere point (reference x, y µm).
- `add_midline_coordinates` - add `ap_um`, `ml_um` and `hemisphere` (NaN without a position).
- `mirror_frame_left_right` - reverse the medio-lateral axis of a frame for a left-right mirrored image (hemispheres swap, ap unchanged).
- `save_midline_points` - write the reference brain's clicked midline points as JSON (previous file kept as a dated backup).
- `load_midline_points` - read them back, checking the reference name.
- `resample_reference_to_frame` - reference anatomy rotated onto the brain axes, shape (z, ap, ml), with coordinate vectors.
- `exclusive_label_category` - the single label a neuron is active for, `"multiple"`, or NaN.
- `add_sparseness_columns` - join `build_lifetime_sparseness_summary` rows (sparseness, preferred stimulus, max response) to kept neurons by fish and merged column.
- `add_selective_columns` - bool `<label>_selective`: sparseness above a strict threshold, preferred = label, optionally active for it.
- `summarize_shared_selective_groups` - counts of shared, selective per label and partial ("k of N") neurons from `add_shared_selective_groups`.
- `add_shared_selective_groups` - split a stimulus set's responsive neurons into shared (active for ≥ `min_shared_active` labels), selective (not shared, `add_selective_columns` rule) and partial (`<prefix>_group`, `<prefix>_partial_active` = "k of N").
- `hemisphere_summary` - per fish × hemisphere × label kept/active counts and fraction.
- `read_nrrd_volume` - read a raw/gzip 3D NRRD as a (z, y, x) array plus x, y, z spacing and origin, without ITK.

### `src/plotting_reference_space.py`
All maps use the brain axes: `top` (fish's left on the left, anterior up), `front` (ml × depth), `side` (ap × depth).
- `frame_limits_um` - per-axis bounding box of placed neurons plus a margin.
- `plot_stimulus_maps` - label columns × view rows of labelled neurons over all kept neurons on the resampled reference.
- `plot_category_maps` - several labels merged per panel (e.g. FL1-FL3), neurons coloured by `exclusive_label_category`.
- `plot_axis_profiles` - density or fraction-of-kept profiles along each axis, one row per label group.
- `plot_maps_with_marginals` - several labels in one map per view with density/fraction curves along the map edges (ml above, ap/depth on the right).
- `plot_hemisphere_fractions` - per-label left/right-hemisphere fractions: equal-fish mean bars and paired fish dots.
- `plot_neurons_3d` - one 3D panel per label in brain axes.
- `plot_stimulus_maps_by_fish` - fish rows × label columns of one view, with active/kept counts.
- `pick_midline_points` - click anterior, posterior and left-hemisphere points on the reference top view in an interactive window (`%matplotlib tk`).
- `plot_midline_calibration` - unrotated reference with µm grid, the hand-picked midline, anterior arrow, left marker and hemisphere-coloured neurons.

### `src/plotting_static_flicker.py`
- `plot_static_flicker_classification_raster` - render independent left/right category-ordered rasters.
- `plot_pooled_static_flicker_category_proportions` - render pooled category proportions.
- `plot_shared_static_flicker_auc_summary` - render shared-neuron AUC comparisons.
- `plot_recruitment_amplification` - render recruitment and amplification components.

### `src/plotting_lme.py`
- `plot_lme_model_outputs` - render model fit and response-distribution figures.

### `src/population_trajectories.py`
- `build_control_pattern_similarity` - within-fish same-time Control correlation curves, equal-fish r/SEM/counts, optional matched split-half repeatability or all-trial means.
- `build_population_trajectory_analysis` - shared condition-mean PCA per fish/side (historical default), count-balanced pooled PCA or both, original neuron identities, and full-space RMS/crossvalidated squared distance/pattern correlation on native times.
- `build_joint_population_pca` - one count-balanced pooled PCA across sides on intersected original neuron identities within fish, with joint-identity audit and (side,label) path keys.
- `test_population_separation` - block-paired condition-label swaps with equal-fish means, maximum-over-time correction and Bonferroni across all configured side/pairs; preserves negative squared estimates.
- `evaluate_population_contrasts` - compare candidate/control neuron–time response patterns on disjoint discovery/validation repetition splits without selecting on validation.
- `check_population_subsampling` - repeated equal-count neuron draws with identities fixed across pair/time/trials; distance quantiles describe neuron-sampling sensitivity.

### `src/plotting_population_trajectories.py`
- `plot_control_similarity_curves` - selected same-time Pearson curves with equal-fish SEM and optional matched Control split-half reference.
- `plot_pooled_population_trajectories` - flexible mean-only panels or a single selected overlay, optional explicit joint PCA fit, per-condition side styles/legend labels, independent legend font/location/anchor controls, native-time markers and optional focus emphasis.
- `plot_control_distance_overlay` - superpose selected stimulus-versus-Control distance curves per side or on joint axes, equal-fish SEM and optional symlog; return first-corrected-evidence times as a table without plot annotations.
- `plot_population_distance` - early/context views of full-space crossvalidated squared distances, equal-fish SEM and corrected evidence, with optional fish lines.
- `plot_population_trajectories` - cached 2D/3D shared-PCA paths for one fish/side, optional repetitions and native-time/event markers.
- `plot_population_separation` - full-space fish/mean/SEM curves for configured pairs, asset-difference lines and optional corrected separation evidence.

## Ownership notes
- If a notebook calls one of the symbols above, start in its implementation owner before editing the notebook; inspect a facade only when its compatibility surface matters.
- If a public helper signature or return contract changes, update this file and the consumer inventory. Update a stage map or output document when its stage flow or file contract changes.
