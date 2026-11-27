"""Trial response, AUC, and static-flicker response metrics."""

import numpy as np
import pandas as pd

from src.trial_alignment import (
    resolve_selected_stimuli, trial_aligned_time_axis, compute_response_window_frames,
)


def compute_motion_decay_auc(traces, stimulus_duration, fps_2p, t_pre_s, decay_s=5.0):
    """Measure signed AUC during motion plus an explicit post-motion tail.

    traces is (neurons, time, trials), in z-score units. Canonical duration
    metadata supplies static_before_sec and motion_sec; no baseline subtraction
    or rectification is added. The window is [motion onset, motion end + decay_s)
    on the nominal aligned axis, clipped to available samples. Reuse the window
    owner (whose tau_s convention is half the total extension) and AUC owner.

    Return raw_auc (z-score seconds), normalized_auc (raw / actual trapezoidal
    sample span), n_valid_trials, and window provenance. Any nonfinite sample
    invalidates that neuron/trial; average only its fully finite trials. No
    finite trials gives NaN. Single-sample integration spans one frame period.
    """
    arr = np.asarray(traces, dtype=float)
    if arr.ndim != 3 or not arr.shape[2] or not np.isfinite(decay_s) or decay_s < 0:
        raise ValueError("Expected (neurons, time, nonempty trials) and nonnegative decay_s.")
    from src.stimuli_timeline import stimulus_phase_intervals
    stimulus_phase_intervals(stimulus_duration)
    window = compute_response_window_frames(
        arr.shape[1], fps_2p, t_pre_s=t_pre_s,
        motion_onset_s=stimulus_duration["static_before_sec"],
        motion_duration_s=stimulus_duration["motion_sec"], tau_s=decay_s / 2,
    )
    indices = window["frame_indices"]
    auc = compute_trial_auc_by_neuron(arr, indices, time_s=window["time_s"], fps_2p=fps_2p)
    valid = np.isfinite(arr[:, indices, :]).all(axis=1)
    auc[~valid] = np.nan
    counts = valid.sum(axis=1)
    average = np.full(arr.shape[0], np.nan)
    np.divide(np.where(valid, auc, 0).sum(axis=1), counts, out=average, where=counts > 0)
    times = window["time_s"][indices]
    span = float(times[-1] - times[0]) if len(times) > 1 else 1 / fps_2p
    return {"raw_auc": average, "normalized_auc": average / span,
            "n_valid_trials": counts, "window": {
                "start_s": window["start_s"],
                "motion_end_s": float(stimulus_duration["static_before_sec"] + stimulus_duration["motion_sec"]),
                "decay_s": float(decay_s), "requested_end_s": window["requested_end_s"],
                "observed_end_s": window["end_s"], "first_sample_s": float(times[0]),
                "last_sample_s": float(times[-1]), "integration_span_s": span,
                "n_frames": len(indices), "n_trials": arr.shape[2],
                "window_clipped": window["end_s"] < window["requested_end_s"] - 1e-9,
            }}


def compute_explicit_window_metrics(traces, frame_indices, time_s, fps_2p, baseline=None):
    """Per-neuron/per-trial signed metrics using existing AUC/peak owners.

    Input is (neurons, time, trials); all returned measurements are (neurons,
    trials). Nonfinite windows remain missing, never filled with zero. Optional
    baseline (neurons, trials) supplies descriptive pre-bout level corrections.
    """
    arr = np.asarray(traces, dtype=float)
    indices = np.asarray(frame_indices, dtype=int)
    if arr.ndim != 3:
        raise ValueError("Expected (neurons, time, trials).")
    shape = (arr.shape[0], arr.shape[2])
    output = {k: np.full(shape, np.nan) for k in
              ("auc_z_s", "peak_z", "mean_z", "delta_auc_z_s", "delta_peak_z", "delta_mean_z")}
    if not len(indices):
        return output
    output["auc_z_s"] = compute_trial_auc_by_neuron(arr, indices, time_s=time_s, fps_2p=fps_2p)
    # The established peak/mean helper operates on trial means; give it one
    # repetition at a time rather than introducing another peak implementation.
    for rep in range(arr.shape[2]):
        selected = arr[:, indices, rep:rep + 1]
        valid = np.isfinite(selected).all(axis=(1, 2))
        output["auc_z_s"][~valid, rep] = np.nan
        if not valid.any():
            continue
        result = compute_trial_mean_response_metrics({0: selected[valid]},
            stimuli_ids=[0], fps_2p=fps_2p, t_pre_s=0, t_post_s=None)
        output["peak_z"][valid, rep] = result["peaks"][0]
        output["mean_z"][valid, rep] = result["averages"][0]
        output["auc_z_s"][~valid, rep] = np.nan
    if baseline is not None:
        baseline = np.asarray(baseline, dtype=float)
        if baseline.shape != shape:
            raise ValueError("Pre-bout levels must match (neurons, trials).")
        corrected = arr - baseline[:, None, :]
        output["delta_auc_z_s"] = compute_trial_auc_by_neuron(corrected, indices, time_s=time_s, fps_2p=fps_2p)
        output["delta_peak_z"] = output["peak_z"] - baseline
        output["delta_mean_z"] = output["mean_z"] - baseline
        output["delta_auc_z_s"][~(np.isfinite(arr[:, indices, :]).all(axis=1) & np.isfinite(baseline))] = np.nan
    return output

def compute_trial_mean_response_metrics(
    trial_aligned_traces,
    stimuli_ids=None,
    fps_2p=2.0,
    t_pre_s=5.0,
    t_post_s=None,
    kept_neuron_indices=None,
):
    """
    Build per-stimulus trial-mean traces plus simple response metrics.

    ``trial_aligned_traces`` is expected to map stimulus IDs to arrays shaped
    ``(n_neurons, n_time, n_trials)``. The returned ``mean_traces`` dict keeps
    the plotting convention used by ``src.plotting.plot_stimulus_means``:
    each value is shaped ``(n_selected_neurons, n_time)``.
    """
    if stimuli_ids is None:
        stimuli_ids = list(trial_aligned_traces.keys())

    pre_frames = int(round(float(t_pre_s) * float(fps_2p)))
    dt = 1.0 / float(fps_2p)

    if kept_neuron_indices is not None:
        kept_neuron_indices = np.asarray(kept_neuron_indices, dtype=int).ravel()

    mean_traces = {}
    peaks = {}
    aucs = {}
    averages = {}

    for stim in stimuli_ids:
        if stim not in trial_aligned_traces:
            raise KeyError(f"Stimulus {stim!r} not found in trial_aligned_traces.")

        trace = np.asarray(trial_aligned_traces[stim], dtype=float)
        if trace.ndim != 3:
            raise ValueError(
                "Each trial-aligned trace must be shaped "
                "(n_neurons, n_time, n_trials)."
            )

        if kept_neuron_indices is not None:
            if kept_neuron_indices.size and (
                kept_neuron_indices.min() < 0
                or kept_neuron_indices.max() >= trace.shape[0]
            ):
                raise IndexError(
                    f"kept_neuron_indices contains values outside stimulus {stim!r} "
                    f"neuron axis of length {trace.shape[0]}."
                )
            trace = trace[kept_neuron_indices, :, :]

        mean_trace = np.nanmean(trace, axis=2)
        n_time = mean_trace.shape[1]
        if t_post_s is None:
            stop_frame = n_time
        else:
            stop_frame = min(n_time, pre_frames + int(round(float(t_post_s) * float(fps_2p))))
        start_frame = min(pre_frames, n_time)

        response_trace = mean_trace[:, start_frame:stop_frame]
        mean_traces[stim] = mean_trace

        if response_trace.shape[1] == 0:
            n_neurons = mean_trace.shape[0]
            peaks[stim] = np.full(n_neurons, np.nan, dtype=float)
            aucs[stim] = np.full(n_neurons, np.nan, dtype=float)
            averages[stim] = np.full(n_neurons, np.nan, dtype=float)
        else:
            peaks[stim] = np.nanmax(response_trace, axis=1)
            aucs[stim] = np.trapezoid(np.nan_to_num(response_trace), dx=dt, axis=1)
            averages[stim] = np.nanmean(response_trace, axis=1)

    return {
        "mean_traces": mean_traces,
        "peaks": peaks,
        "aucs": aucs,
        "averages": averages,
        "pre_frames": pre_frames,
        "response_start_frame": pre_frames,
    }

def compute_zscore_response_auc(trial_aligned_trace, frame_indices, time_s=None, fps_2p=None,
                                rep_statistic="mean"):
    """
    Compute per-neuron z-score AUC, combined across repetitions, for one stimulus.

    Parameters
    ----------
    trial_aligned_trace : array
        Shape ``(n_neurons, n_time, n_reps)``.
    frame_indices : array-like
        Response-window frame indices along the time axis.
    time_s : array-like, optional
        Full aligned time axis. When provided, integration uses the selected
        times. Otherwise ``fps_2p`` supplies a constant frame interval.
    fps_2p : float, optional
        Frame rate used when ``time_s`` is not provided.
    rep_statistic : {"mean", "median"}
        How the per-repetition AUCs are combined. ``"median"`` ignores a
        single outlier repetition (with 4 repetitions it is the mean of the
        two middle values).

    Returns
    -------
    np.ndarray
        One AUC response per neuron (NaN repetitions ignored).
    """
    if rep_statistic not in ("mean", "median"):
        raise ValueError(f"rep_statistic must be 'mean' or 'median', got {rep_statistic!r}.")
    arr = np.asarray(trial_aligned_trace, dtype=float)
    if arr.ndim != 3:
        raise ValueError(
            f"trial_aligned_trace has shape {arr.shape}; "
            "expected (n_neurons, n_time, n_reps)."
        )

    frame_indices = np.asarray(frame_indices, dtype=int).ravel()
    if frame_indices.size == 0:
        raise ValueError("frame_indices must contain at least one frame.")
    if np.any(frame_indices < 0) or np.any(frame_indices >= arr.shape[1]):
        raise IndexError(
            "frame_indices are outside the trace time axis "
            f"with n_time={arr.shape[1]}."
        )

    response = arr[:, frame_indices, :]
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    if time_s is not None:
        time_s = np.asarray(time_s, dtype=float)
        if time_s.ndim != 1 or time_s.shape[0] != arr.shape[1]:
            raise ValueError(
                "time_s must be a 1D array with one entry per trace frame."
            )
        x = time_s[frame_indices]
        if x.size == 1:
            if fps_2p is None:
                raise ValueError("fps_2p is required for single-frame AUC windows.")
            auc_by_rep = response[:, 0, :] / float(fps_2p)
        else:
            auc_by_rep = trapz(response, x=x, axis=1)
    else:
        if fps_2p is None:
            raise ValueError("Either time_s or fps_2p is required.")
        if fps_2p <= 0:
            raise ValueError("fps_2p must be > 0")
        if frame_indices.size == 1:
            auc_by_rep = response[:, 0, :] / float(fps_2p)
        else:
            auc_by_rep = trapz(response, dx=1.0 / float(fps_2p), axis=1)

    if rep_statistic == "median":
        return np.nanmedian(auc_by_rep, axis=1)
    return np.nanmean(auc_by_rep, axis=1)

def compute_trial_auc_by_neuron(trial_aligned_trace, frame_indices, time_s=None, fps_2p=None):
    """
    Return per-neuron, per-trial AUC values for a response window.

    Parameters mirror ``compute_zscore_response_auc``, but this keeps the
    repetition axis instead of averaging over repetitions. The returned array
    has shape ``(n_neurons, n_reps)``.
    """
    arr = np.asarray(trial_aligned_trace, dtype=float)
    if arr.ndim != 3:
        raise ValueError(
            f"trial_aligned_trace has shape {arr.shape}; "
            "expected (n_neurons, n_time, n_reps)."
        )

    frame_indices = np.asarray(frame_indices, dtype=int).ravel()
    if frame_indices.size == 0:
        raise ValueError("frame_indices must contain at least one frame.")
    if np.any(frame_indices < 0) or np.any(frame_indices >= arr.shape[1]):
        raise IndexError(
            "frame_indices are outside the trace time axis "
            f"with n_time={arr.shape[1]}."
        )

    response = arr[:, frame_indices, :]
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    if time_s is not None:
        time_s = np.asarray(time_s, dtype=float)
        if time_s.ndim != 1 or time_s.shape[0] != arr.shape[1]:
            raise ValueError(
                "time_s must be a 1D array with one entry per trace frame."
            )
        x = time_s[frame_indices]
        if x.size == 1:
            if fps_2p is None:
                raise ValueError("fps_2p is required for single-frame AUC windows.")
            return response[:, 0, :] / float(fps_2p)
        return trapz(response, x=x, axis=1)

    if fps_2p is None:
        raise ValueError("Either time_s or fps_2p is required.")
    if fps_2p <= 0:
        raise ValueError("fps_2p must be > 0")
    if frame_indices.size == 1:
        return response[:, 0, :] / float(fps_2p)
    return trapz(response, dx=1.0 / float(fps_2p), axis=1)

def _longest_true_run(values):
    """Return the longest consecutive True run in a one-dimensional array."""
    values = np.asarray(values, dtype=bool).ravel()
    if values.size == 0:
        return 0
    padded = np.r_[False, values, False].astype(np.int8)
    transitions = np.flatnonzero(np.diff(padded))
    return int(np.max(transitions[1::2] - transitions[::2], initial=0))

def compute_static_flicker_trial_metrics(
    trial_aligned_traces_zscore,
    trial_aligned_traces_raster,
    side_stimuli,
    stimuli_durations,
    stimuli_id_map,
    fps_2p=2.0,
    t_pre_s=5.0,
    static_window_s=4.0,
    flicker_window_s=4.0,
    static_center_offset_s=-4.0,
    flicker_center_offset_s=4.0,
    min_consecutive_active_frames=2,
    min_active_trial_fraction=0.5,
    kept_neuron_indices=None,
    fish_id=None,
):
    """Build per-trial static--flicker metrics for one fish.

    Each window is centred on an editable offset from flicker onset. With the
    defaults, 4-s static and flicker windows are ``[onset - 6, onset - 2)``
    and ``[onset + 2, onset + 6)`` respectively. Input arrays use the
    repository's ``(neurons, time, trials)`` trial-aligned convention.
    """
    if static_window_s <= 0 or flicker_window_s <= 0:
        raise ValueError("static_window_s and flicker_window_s must be > 0.")
    if min_consecutive_active_frames < 1:
        raise ValueError("min_consecutive_active_frames must be >= 1.")
    if not 0 < min_active_trial_fraction <= 1:
        raise ValueError("min_active_trial_fraction must be in (0, 1].")

    side_stimuli = {str(side): list(stimuli) for side, stimuli in side_stimuli.items()}
    if set(side_stimuli) != {"left", "right"}:
        raise ValueError("side_stimuli must contain exactly 'left' and 'right'.")

    available = set(trial_aligned_traces_zscore)
    available_raster = set(trial_aligned_traces_raster)
    resolved_by_side = {}
    for side, selection in side_stimuli.items():
        resolved = resolve_selected_stimuli(
            selection,
            stimuli_id_map=stimuli_id_map,
            available_stimuli=available,
        )
        missing_raster = [stim for stim in resolved["stimulus_ids"] if stim not in available_raster]
        if missing_raster:
            raise KeyError(f"Significant raster is missing {side} stimulus IDs: {missing_raster}.")
        resolved_by_side[side] = resolved

    id_to_name = {int(value): str(name) for name, value in stimuli_id_map.items()}
    trial_rows = []
    window_rows = []
    display_rows = []

    for side, resolved in resolved_by_side.items():
        n_neurons_side = None
        for stim_id, stimulus in zip(resolved["stimulus_ids"], resolved["stimulus_labels"]):
            zscore = np.asarray(trial_aligned_traces_zscore[stim_id], dtype=float)
            raster = np.asarray(trial_aligned_traces_raster[stim_id], dtype=float)
            if zscore.ndim != 3 or raster.ndim != 3:
                raise ValueError(
                    f"Stimulus {stim_id!r} needs matching (neurons, time, trials) z-score and raster arrays."
                )
            if zscore.shape != raster.shape and kept_neuron_indices is not None:
                kept = np.asarray(kept_neuron_indices, dtype=int).ravel()
                if (
                    raster.shape[0] == kept.size
                    and kept.size > 0
                    and kept.min() >= 0
                    and kept.max() < zscore.shape[0]
                    and zscore.shape[1:] == raster.shape[1:]
                ):
                    zscore = zscore[kept, :, :]
            if zscore.shape != raster.shape:
                raise ValueError(
                    f"Stimulus {stim_id!r} has incompatible z-score and raster shapes: "
                    f"{zscore.shape} versus {raster.shape}."
                )
            if n_neurons_side is None:
                n_neurons_side = zscore.shape[0]
            elif n_neurons_side != zscore.shape[0]:
                raise ValueError(f"{side} stimuli do not share the same neuron count.")

            stimulus_name = id_to_name.get(int(stim_id), str(stimulus))
            duration = stimuli_durations.get(stimulus_name)
            if duration is None or "static_before_sec" not in duration:
                raise ValueError(f"Missing static_before_sec timing for stimulus {stimulus_name!r}.")
            onset_s = float(duration["static_before_sec"])
            stimulus_offset_s = onset_s + float(duration.get("motion_sec", 0.0))
            time_s = trial_aligned_time_axis(zscore.shape[1], fps_2p=fps_2p, t_pre_s=t_pre_s)
            static_center_s = onset_s + float(static_center_offset_s)
            flicker_center_s = onset_s + float(flicker_center_offset_s)
            static_start_s = static_center_s - float(static_window_s) / 2.0
            static_stop_s = static_center_s + float(static_window_s) / 2.0
            flicker_start_s = flicker_center_s - float(flicker_window_s) / 2.0
            flicker_stop_s = flicker_center_s + float(flicker_window_s) / 2.0
            static_frames = np.flatnonzero((time_s >= static_start_s) & (time_s < static_stop_s))
            flicker_frames = np.flatnonzero((time_s >= flicker_start_s) & (time_s < flicker_stop_s))
            expected_static = int(round(float(static_window_s) * float(fps_2p)))
            expected_flicker = int(round(float(flicker_window_s) * float(fps_2p)))
            if static_frames.size != expected_static or flicker_frames.size != expected_flicker:
                raise ValueError(
                    f"Stimulus {stimulus_name!r} cannot provide requested static/flicker windows "
                    f"at {fps_2p:g} Hz."
                )

            static_auc = compute_trial_auc_by_neuron(zscore, static_frames, time_s=time_s, fps_2p=fps_2p)
            flicker_auc = compute_trial_auc_by_neuron(zscore, flicker_frames, time_s=time_s, fps_2p=fps_2p)
            static_events = raster[:, static_frames, :] > 0
            flicker_events = raster[:, flicker_frames, :] > 0
            static_active = np.apply_along_axis(
                lambda trace: _longest_true_run(trace) >= min_consecutive_active_frames,
                1,
                static_events,
            )
            flicker_active = np.apply_along_axis(
                lambda trace: _longest_true_run(trace) >= min_consecutive_active_frames,
                1,
                flicker_events,
            )

            for neuron_id in range(zscore.shape[0]):
                for trial_id in range(zscore.shape[2]):
                    trial_rows.append({
                        "fish_id": fish_id,
                        "side": side,
                        "stim_id": int(stim_id),
                        "stimulus": stimulus_name,
                        "neuron_id": neuron_id,
                        "trial_id": trial_id,
                        "static_auc": static_auc[neuron_id, trial_id],
                        "flicker_auc": flicker_auc[neuron_id, trial_id],
                        "static_active_trial": bool(static_active[neuron_id, trial_id]),
                        "flicker_active_trial": bool(flicker_active[neuron_id, trial_id]),
                    })
            window_rows.append({
                "fish_id": fish_id,
                "side": side,
                "stim_id": int(stim_id),
                "stimulus": stimulus_name,
                "flicker_onset_s": onset_s,
                "stimulus_offset_s": stimulus_offset_s,
                "static_center_s": static_center_s,
                "flicker_center_s": flicker_center_s,
                "static_start_s": static_start_s,
                "static_stop_s": static_stop_s,
                "flicker_start_s": flicker_start_s,
                "flicker_stop_s": flicker_stop_s,
                "static_n_frames": int(static_frames.size),
                "flicker_n_frames": int(flicker_frames.size),
            })
            static_display = np.nanmean(raster[:, static_frames, :], axis=2)
            flicker_display = np.nanmean(raster[:, flicker_frames, :], axis=2)
            for neuron_id in range(n_neurons_side):
                display_rows.append({
                    "fish_id": fish_id,
                    "side": side,
                    "stim_id": int(stim_id),
                    "stimulus": stimulus_name,
                    "neuron_id": neuron_id,
                    "static_raster": static_display[neuron_id],
                    "flicker_raster": flicker_display[neuron_id],
                    "static_time_s": time_s[static_frames] - onset_s,
                    "flicker_time_s": time_s[flicker_frames] - onset_s,
                    "stimulus_offset_relative_s": stimulus_offset_s - onset_s,
                    "static_window_s": float(static_window_s),
                    "flicker_window_s": float(flicker_window_s),
                })

    trial_metrics = pd.DataFrame(trial_rows)
    stimulus_metrics = (
        trial_metrics.groupby(["fish_id", "side", "stim_id", "stimulus", "neuron_id"], dropna=False)
        .agg(
            static_auc=("static_auc", "mean"),
            flicker_auc=("flicker_auc", "mean"),
            static_active_trial_fraction=("static_active_trial", "mean"),
            flicker_active_trial_fraction=("flicker_active_trial", "mean"),
        )
        .reset_index()
    )
    neuron_stimulus_metrics = stimulus_metrics.copy()
    neuron_stimulus_metrics["valid_neuron"] = (
        np.isfinite(neuron_stimulus_metrics["static_auc"]) & np.isfinite(neuron_stimulus_metrics["flicker_auc"])
    )
    neuron_stimulus_metrics["static_active"] = (
        neuron_stimulus_metrics["static_active_trial_fraction"] >= float(min_active_trial_fraction)
    ) & neuron_stimulus_metrics["valid_neuron"]
    neuron_stimulus_metrics["flicker_active"] = (
        neuron_stimulus_metrics["flicker_active_trial_fraction"] >= float(min_active_trial_fraction)
    ) & neuron_stimulus_metrics["valid_neuron"]
    category_conditions = [
        ~neuron_stimulus_metrics["static_active"] & ~neuron_stimulus_metrics["flicker_active"],
        neuron_stimulus_metrics["static_active"] & ~neuron_stimulus_metrics["flicker_active"],
        neuron_stimulus_metrics["static_active"] & neuron_stimulus_metrics["flicker_active"],
        ~neuron_stimulus_metrics["static_active"] & neuron_stimulus_metrics["flicker_active"],
    ]
    category_labels = ["non-responsive", "static-only", "shared", "newly recruited"]
    neuron_stimulus_metrics["category"] = np.select(category_conditions, category_labels, default="invalid")
    neuron_stimulus_metrics.loc[~neuron_stimulus_metrics["valid_neuron"], "category"] = "invalid"
    neuron_stimulus_metrics["delta_auc"] = neuron_stimulus_metrics["flicker_auc"] - neuron_stimulus_metrics["static_auc"]

    display_data = pd.DataFrame(display_rows).merge(
        neuron_stimulus_metrics[["fish_id", "side", "stim_id", "neuron_id", "category", "valid_neuron"]],
        on=["fish_id", "side", "stim_id", "neuron_id"],
        how="left",
        validate="one_to_one",
    )
    return {
        "trial_metrics": trial_metrics,
        "stimulus_metrics": stimulus_metrics,
        "neuron_stimulus_metrics": neuron_stimulus_metrics,
        "shared_neuron_metrics": neuron_stimulus_metrics.loc[
            neuron_stimulus_metrics["category"] == "shared"
        ].copy(),
        "window_validation": pd.DataFrame(window_rows),
        "classification_raster_data": display_data,
    }

def validate_static_flicker_recruitment_result(result, fps_2p=2.0):
    """Raise concise errors when one-fish static--flicker outputs are inconsistent."""
    windows = pd.DataFrame(result["window_validation"])
    neuron_metrics = pd.DataFrame(result["neuron_stimulus_metrics"])
    raster_data = pd.DataFrame(result["classification_raster_data"])
    if windows.empty or neuron_metrics.empty or raster_data.empty:
        raise ValueError("Static--flicker smoke check received empty analysis outputs.")
    static_duration = windows["static_stop_s"] - windows["static_start_s"]
    flicker_duration = windows["flicker_stop_s"] - windows["flicker_start_s"]
    expected_static_frames = np.rint(static_duration.to_numpy() * float(fps_2p)).astype(int)
    expected_flicker_frames = np.rint(flicker_duration.to_numpy() * float(fps_2p)).astype(int)
    if not np.array_equal(windows["static_n_frames"].to_numpy(), expected_static_frames):
        raise ValueError("Static window frame count does not match its duration.")
    if not np.array_equal(windows["flicker_n_frames"].to_numpy(), expected_flicker_frames):
        raise ValueError("Flicker window frame count does not match its duration.")
    valid = neuron_metrics.loc[neuron_metrics["valid_neuron"]]
    expected_categories = {"non-responsive", "static-only", "shared", "newly recruited"}
    if not set(valid["category"]).issubset(expected_categories):
        raise ValueError("Neuron categories are not mutually exclusive expected labels.")
    if raster_data.duplicated(["fish_id", "side", "stim_id", "neuron_id"]).any():
        raise ValueError("Classification raster data has duplicate neuron rows.")
