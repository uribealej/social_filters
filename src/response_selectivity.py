"""Response-index and stimulus-selectivity calculations."""

import warnings

import numpy as np
import pandas as pd

# Ways to combine one neuron's per-repetition responses to a stimulus into one
# response (same values and order as several_fish_diagnostics.SPARSENESS_RESPONSE_METHODS).
TRIAL_RESPONSE_METHODS = ("mean", "median", "active_only", "mean_x_reliability")

def compute_response_pair_index(response_matrix, left_stimulus, right_stimulus, eps=1e-12):
    """
    Compute a paired preference index from a neuron-by-stimulus response matrix.

    The returned index is ``(left - right) / (left + right)``. Missing
    configured stimulus columns return an all-NaN vector so notebooks can keep
    running with ``left_right_filter_mode='none'`` while still reporting the
    missing control pair.
    """
    response_matrix = pd.DataFrame(response_matrix)
    n_rows = response_matrix.shape[0]
    index_values = np.full(n_rows, np.nan, dtype=float)

    if left_stimulus not in response_matrix.columns or right_stimulus not in response_matrix.columns:
        return index_values

    left = response_matrix[left_stimulus].to_numpy(dtype=float)
    right = response_matrix[right_stimulus].to_numpy(dtype=float)
    denom = left + right
    finite = np.isfinite(left) & np.isfinite(right) & np.isfinite(denom) & (np.abs(denom) > eps)
    index_values[finite] = (left[finite] - right[finite]) / denom[finite]
    return index_values

def build_response_index_keep_mask(index_values, mode="none", threshold=0.3, value_range=(-0.3, 0.3)):
    """
    Build a neuron keep mask from a paired response index.

    Modes match the reusable notebook settings:
    ``none``, ``abs``, ``left``, ``right``, and ``range``.
    """
    index_values = np.asarray(index_values, dtype=float)
    mode = str(mode)

    if mode == "none":
        return np.ones(index_values.shape[0], dtype=bool)
    if mode == "abs":
        return np.isfinite(index_values) & (np.abs(index_values) >= float(threshold))
    if mode == "left":
        return np.isfinite(index_values) & (index_values >= float(threshold))
    if mode == "right":
        return np.isfinite(index_values) & (index_values <= -float(threshold))
    if mode == "range":
        lo, hi = value_range
        return np.isfinite(index_values) & (index_values >= float(lo)) & (index_values <= float(hi))

    raise ValueError("mode must be 'none', 'abs', 'left', 'right', or 'range'.")

def compute_stimulus_selectivity_metrics(response_values, stimulus_labels):
    """
    Compute raw-response preference and non-negative selectivity metrics.

    ``preferred_stimulus``, ``max_response``, and ``mean_response`` use raw
    response values. ``selectivity_index`` uses raw response values only when
    the preferred response is positive and the mean other response is
    non-negative; this avoids unstable ratios when excitation is cancelled by
    negative responses. ``simple_selectivity`` and ``lifetime_sparseness`` use
    responses clipped at zero for selectivity only.
    """
    response_values = np.asarray(response_values, dtype=float).ravel()
    stimulus_labels = list(stimulus_labels)

    if response_values.ndim != 1:
        raise ValueError("response_values must be 1D.")
    if response_values.size != len(stimulus_labels):
        raise ValueError("response_values and stimulus_labels must have the same length.")
    if response_values.size < 2:
        raise ValueError("At least two stimuli are required for selectivity metrics.")

    if np.all(np.isnan(response_values)):
        preferred_idx = None
        preferred_stimulus = np.nan
        max_response = np.nan
        mean_response = np.nan
    else:
        preferred_idx = int(np.nanargmax(response_values))
        preferred_stimulus = stimulus_labels[preferred_idx]
        max_response = float(np.nanmax(response_values))
        mean_response = float(np.nanmean(response_values))

    if preferred_idx is None:
        selectivity_index = np.nan
    else:
        other_responses = np.delete(response_values, preferred_idx)
        finite_other_responses = other_responses[np.isfinite(other_responses)]
        if finite_other_responses.size == 0:
            selectivity_index = np.nan
        else:
            preferred_response = float(response_values[preferred_idx])
            mean_other_response = float(np.mean(finite_other_responses))
            denominator = preferred_response + mean_other_response
            if (
                preferred_response <= 0.0
                or mean_other_response < 0.0
                or not np.isfinite(denominator)
                or np.isclose(denominator, 0.0)
            ):
                selectivity_index = np.nan
            else:
                selectivity_index = float(
                    (preferred_response - mean_other_response) / denominator
                )

    positive_responses = np.where(
        np.isfinite(response_values),
        np.maximum(response_values, 0.0),
        0.0,
    )
    total_positive = float(np.sum(positive_responses))

    if total_positive <= 0.0:
        simple_selectivity = np.nan
        lifetime_sparseness = np.nan
    else:
        simple_selectivity = float(np.max(positive_responses) / total_positive)
        lifetime_sparseness = float(compute_lifetime_sparseness(positive_responses))

    return {
        "preferred_stimulus": preferred_stimulus,
        "max_response": max_response,
        "mean_response": mean_response,
        "simple_selectivity": simple_selectivity,
        "selectivity_index": selectivity_index,
        "lifetime_sparseness": lifetime_sparseness,
    }

def classify_stimulus_specificity_neuron(
    lifetime_sparseness,
    n_active_stimuli,
    response_breadth,
    max_positive_response,
    high_lifetime_sparseness=0.70,
    intermediate_lifetime_sparseness=0.40,
    broad_breadth_threshold=0.80,
    strong_response_threshold=np.nan,
    weak_response_threshold=np.nan,
):
    """
    Classify one neuron from selectivity metrics and positive response strength.
    """
    if (
        not np.isfinite(max_positive_response)
        or max_positive_response <= 0.0
        or not np.isfinite(lifetime_sparseness)
    ):
        return "Weak/unclear"

    if np.isfinite(weak_response_threshold) and max_positive_response <= weak_response_threshold:
        return "Weak/unclear"

    if (
        response_breadth >= broad_breadth_threshold
        and np.isfinite(strong_response_threshold)
        and max_positive_response >= strong_response_threshold
    ):
        return "Strong broad responder"

    if n_active_stimuli == 1 and lifetime_sparseness >= high_lifetime_sparseness:
        return "Stimulus-specific neuron"

    if (
        n_active_stimuli > 1
        and response_breadth < broad_breadth_threshold
        and lifetime_sparseness >= intermediate_lifetime_sparseness
    ):
        return "Subset-selective neuron"

    if (
        response_breadth >= broad_breadth_threshold
        and lifetime_sparseness < intermediate_lifetime_sparseness
    ):
        return "Broadly active neuron"

    return "Weak/unclear"


def compute_lifetime_sparseness(responses, axis=-1):
    """
    Lifetime sparseness of responses along a stimulus axis (array form).

    Responses are clipped at zero (non-finite values count as 0), then
    ``LS = (1 - mean(r+)**2 / mean(r+**2)) / (1 - 1/S)``, with S the length
    of ``axis``. LS is 0 for equal responses to every stimulus and 1 for a
    response to one stimulus only. This is the single implementation used by
    ``compute_stimulus_selectivity_metrics``.

    Parameters
    ----------
    responses : array-like
        Float responses (z-score AUC, z*s) with the stimuli along ``axis``;
        NaN allowed. Not modified.
    axis : int
        Stimulus axis.

    Returns
    -------
    np.ndarray
        Float array with ``axis`` removed (a 0-d array for 1-D input); NaN
        where no response is positive.

    Raises
    ------
    ValueError
        If ``axis`` has fewer than two stimuli.
    """
    values = np.moveaxis(np.asarray(responses, dtype=float), axis, -1)
    n_stimuli = values.shape[-1]
    if n_stimuli < 2:
        raise ValueError(f"Lifetime sparseness needs at least two stimuli; axis has {n_stimuli}.")
    rows = values.reshape(-1, n_stimuli)
    positive = np.where(np.isfinite(rows), np.maximum(rows, 0.0), 0.0)
    mean_r = np.mean(positive, axis=-1)
    mean_r2 = np.mean(positive ** 2, axis=-1)
    # Square the mean with an array exponent (C pow, like the historical scalar formula) rather than
    # ``** 2`` (x * x for arrays): results then match the per-neuron metrics bit for bit at any shape.
    squared_mean = np.power(mean_r, np.full(mean_r.shape, 2.0))
    defined = (np.sum(positive, axis=-1) > 0.0) & (mean_r2 > 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sparseness = (1.0 - (squared_mean / mean_r2)) / (1.0 - (1.0 / n_stimuli))
    return np.where(defined, sparseness, np.nan).reshape(values.shape[:-1])


def _check_trial_arrays(auc, decisions):
    auc = np.asarray(auc, dtype=float)
    decisions = np.asarray(decisions, dtype=float)
    if auc.shape != decisions.shape:
        raise ValueError(f"auc {auc.shape} and decisions {decisions.shape} must have the same shape.")
    if auc.ndim < 2:
        raise ValueError(f"Per-repetition arrays need shape (..., stimuli, repetitions); got {auc.shape}.")
    return auc, decisions


def _quiet_rep_mean(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=-1)


def active_from_trial_decisions(decisions, auc, min_active_reps, require_positive_response):
    """
    Apply the active-neuron rule to per-repetition decisions (array form).

    Same rule as ``active_neuron_analysis.build_active_neuron_matrices_all_fish``:
    a neuron is active for a stimulus when it is responsive in at least
    ``min_active_reps`` repetitions and, if ``require_positive_response``,
    its mean AUC over repetitions is positive (an all-NaN mean is not positive).

    Parameters
    ----------
    decisions : array-like
        Shape (..., n_stimuli, n_reps): per-repetition responsive flags, 1/0,
        NaN for an undecided repetition (counts as not responsive).
    auc : array-like
        Same shape: per-repetition z-score AUC (z*s).
    min_active_reps : int
        Minimum number of responsive repetitions (>= 1).
    require_positive_response : bool
        Also require a positive mean AUC.

    Returns
    -------
    np.ndarray
        Bool array of shape (..., n_stimuli).

    Raises
    ------
    ValueError
        If the shapes differ, ``min_active_reps < 1``, or a finite decision
        is not 0 or 1.
    """
    auc, decisions = _check_trial_arrays(auc, decisions)
    if min_active_reps < 1:
        raise ValueError(f"min_active_reps must be >= 1, got {min_active_reps}.")
    finite = decisions[np.isfinite(decisions)]
    if not np.isin(finite, (0.0, 1.0)).all():
        raise ValueError("decisions must be 0, 1 or NaN.")
    active = np.nansum(decisions, axis=-1) >= min_active_reps
    if require_positive_response:
        active &= np.nan_to_num(_quiet_rep_mean(auc), nan=0.0) > 0.0
    return active


def combine_trial_responses(auc, decisions, method, min_active_reps=2, require_positive_response=True):
    """
    Combine per-repetition responses into one response per stimulus.

    Methods (R = length of the last axis of the arrays passed, e.g. 2 for a
    half of four repetitions):

    - ``"mean"``: mean AUC over repetitions.
    - ``"median"``: median AUC over repetitions.
    - ``"mean_x_reliability"``: mean AUC x (responsive repetitions / R).
    - ``"active_only"``: mean AUC, set to 0 where the neuron is not active
      (``active_from_trial_decisions`` with the two rule arguments).

    NaN repetitions are ignored; all-NaN repetitions give NaN (no warning).
    Applied to full data these equal the responses of
    ``several_fish_diagnostics.build_lifetime_sparseness_summary``.

    Parameters
    ----------
    auc : array-like
        Shape (..., n_stimuli, n_reps): per-repetition z-score AUC (z*s).
    decisions : array-like
        Same shape: per-repetition responsive flags (1/0/NaN).
    method : str
        One of ``TRIAL_RESPONSE_METHODS``.
    min_active_reps, require_positive_response :
        Active rule, used by ``"active_only"`` only.

    Returns
    -------
    np.ndarray
        Float array of shape (..., n_stimuli), z*s.

    Raises
    ------
    ValueError
        For an unknown method or mismatched shapes.
    """
    if method not in TRIAL_RESPONSE_METHODS:
        raise ValueError(f"method must be one of {TRIAL_RESPONSE_METHODS}, got {method!r}.")
    auc, decisions = _check_trial_arrays(auc, decisions)
    if method == "median":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(auc, axis=-1)
    mean = _quiet_rep_mean(auc)
    if method == "mean":
        return mean
    if method == "mean_x_reliability":
        return mean * (np.nansum(decisions, axis=-1) / float(auc.shape[-1]))
    active = active_from_trial_decisions(decisions, auc, min_active_reps, require_positive_response)
    return mean * active
