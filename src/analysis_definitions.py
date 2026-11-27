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
