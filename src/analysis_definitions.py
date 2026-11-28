"""Shared analysis definitions: the rules every analysis notebook uses.

One place for what "active", "selective" and "shared" mean, so all notebooks
make the same decisions. ``docs/analysis_definitions.md`` explains each value
and names the code that applies it; ``tests/contracts/test_analysis_definitions.py``
fails when that document and these values disagree.

Use in a notebook (copy, then override only on purpose, next to the import)::

    from src.analysis_definitions import ACTIVE_NEURON, SELECTIVE_NEURON, SHARED_NEURON
    ACTIVE_SETTINGS = dict(ACTIVE_NEURON)

Change a value here only together with the document, and note the change in
its "History" section: every notebook that imports it changes with it.
"""

DEFINITIONS_VERSION = "2026-11-27"

# Keyword arguments of active_neuron_analysis.build_active_neuron_matrices_all_fish
# (and several_fish_diagnostics.build_left_right_active_overlap_diagnostics);
# fps_2p and t_pre_s come from each experiment's timing.
ACTIVE_NEURON = {
    "motion_onset_s": 8.0,  # response window start, seconds after stimulus start
    "tau_s": 6.0,  # window ends 2 * tau_s after motion end
    "active_fraction_threshold": 0.10,  # >= 10% significant frames in the window, per repetition
    "min_epoch_s": 1.0,  # with at least one run of significant frames this long
    "min_active_reps": 2,  # in at least this many repetitions
    "expected_reps": 4,
    "require_expected_reps": True,
    "require_positive_response": True,  # and a positive mean z-score response (AUC) in the window
}

# Lifetime sparseness over a set of stimuli (several_fish_diagnostics.build_lifetime_sparseness_summary)
# and the selective rule (reference_space.add_selective_columns / add_shared_selective_groups).
SELECTIVE_NEURON = {
    "sparseness_threshold": 0.7,  # strict: sparseness > threshold
    "sparseness_method": "mean",  # response per stimulus: mean z-score AUC over repetitions
    "require_active_preferred": True,  # active (ACTIVE_NEURON) for the preferred stimulus
}

# Shared neurons of a stimulus set (reference_space.add_shared_selective_groups).
SHARED_NEURON = {
    "min_shared_active": None,  # None = active for every stimulus of the set
}

# Which fish x stimulus set enter an analysis (several_fish_selection.stimulus_set_inclusion).
# Quality exclusions come first from the experiment's review table
# (Results/Paper/2p_derived/<experiment>/experiment_overview.csv, "Final decision" = exclude).
COHORT_INCLUSION = {
    "min_stimulus_to_control_ratio": 0.25,  # every stimulus of the set activates >= 25% as many kept neurons as the set's control
}

# When a per-fish effect counts as supported (fish are the unit of inference).
FISH_LEVEL_DECISION = {
    "max_p_expected": 0.05,  # exact one-sided sign-flip p (fish_level_statistics.summarize_fish_level_effects)
    "min_fraction_expected_direction": 0.8,  # and at least this fraction of fish in the expected direction
}

# Significant-frame raster (preprocessing; significant_trace_detection.compute_noise_model_romano_fast_modular,
# as in notebooks/calcium/shared/General_analysis_single_fish_reusable.ipynb cells 12-13).
SIGNIFICANCE_DETECTION = {
    "input_neurons": "kept",  # the merged dF/F columns in kept_neuron_indices only
    "n_bins": 2200,
    "k_neighbors": 100,
    "confCutOff": 90,
    "tauDecay": 6.0,
    "random_state": 0,
}
