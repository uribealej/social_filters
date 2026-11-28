"""Ipsilateral versus contralateral comparison of shared and selective neurons.

Generic analysis of neurons grouped per stimulus set (``reference_space``
groups: shared, selective, partial, none) by their laterality: ``"ipsi"`` when
the neuron's hemisphere is on the side of the stimulated visual field of the
set, ``"contra"`` otherwise. Every difference is ipsi minus contra.

Contents:

- A1: a long neuron x set table, group counts and fractions per fish x set x
  laterality, ipsi-minus-contra contrasts and their average over sets within
  fish.
- Null: the group rule recomputed from per-repetition data and a
  within-repetition stimulus-label shuffle null.
- A2: held-out (cross-validated) selectivity, split-half preference
  consistency with a selection-matched null, amplitude x reliability strata.
- A4: association between being selective for the ipsilateral set and being
  shared for the contralateral set (Mantel-Haenszel odds ratios).
- A5: within-fish Spearman correlation of preference with position.

Fish are the unit of inference: these functions return per-fish values that
``fish_level_statistics`` summarizes. All functions are pure (no printing,
plotting or file I/O) and return new objects. Units: AUC in z*s, positions in
micrometres, angles in degrees.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from src.response_selectivity import (
    TRIAL_RESPONSE_METHODS,
    active_from_trial_decisions,
    combine_trial_responses,
    compute_lifetime_sparseness,
)

GROUP_CLASSES = ("shared", "selective", "partial", "none")
LATERALITIES = ("ipsi", "contra")
HEMISPHERES = ("left", "right")
UNPLACED_STRATUM = "unplaced"
GROUP_RULE_KEYS = ("method", "min_active_reps", "require_positive_response", "sparseness_threshold",
                   "require_active_preferred", "min_shared_active")
_CELL_KEYS = ["fish_id", "stim_set", "laterality"]
_SET_SUFFIXES = ("group", "preferred", "n_active", "sparseness", "max_response")
_TOLERANCE = 1e-12


# ----------------------------------------------------------------------------- helpers

def _require_columns(table, columns, what="table"):
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{what} is missing columns {missing}.")


def _first_appearance(values):
    return list(dict.fromkeys(values))


def _laterality_grid(neuron_sets):
    """Full fish x stim_set x laterality grid (first-appearance order)."""
    fish = _first_appearance(neuron_sets["fish_id"])
    sets = _first_appearance(neuron_sets["stim_set"])
    return pd.DataFrame(list(itertools.product(fish, sets, LATERALITIES)), columns=_CELL_KEYS)


def _check_lateralities(neuron_sets):
    bad = set(neuron_sets["laterality"]) - set(LATERALITIES)
    if bad:
        raise ValueError(f"laterality values must be in {LATERALITIES}; got {sorted(map(str, bad))}.")


def _ratio(numerator, denominator):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    defined = denominator > 0
    return np.where(defined, numerator / np.where(defined, denominator, 1.0), np.nan)


def _preferred_index(responses, require_positive=False, unique=False):
    """Index of the largest response along the last axis (NaN = -inf, first on ties).

    Returns -1 where every response is NaN, and, when requested, where the
    maximum is not positive or is tied (``np.isclose``) with another stimulus.
    """
    filled = np.asarray(responses, dtype=float)
    filled = np.where(np.isnan(filled), -np.inf, filled)
    index = np.argmax(filled, axis=-1)
    peak = np.take_along_axis(filled, index[..., None], axis=-1)[..., 0]
    defined = peak > -np.inf
    if require_positive:
        defined &= peak > 0
    if unique:
        with np.errstate(invalid="ignore"):
            defined &= np.isclose(filled, peak[..., None]).sum(axis=-1) == 1
    return np.where(defined, index, -1)


def _trial_arrays(auc, decisions, ndim=None):
    auc = np.asarray(auc, dtype=float)
    decisions = np.asarray(decisions, dtype=float)
    if auc.shape != decisions.shape or auc.ndim < 2:
        raise ValueError(f"auc {auc.shape} and decisions {decisions.shape} must have the same shape (..., S, R).")
    if ndim is not None and auc.ndim != ndim:
        raise ValueError(f"Expected {ndim}-D per-repetition arrays, got shape {auc.shape}.")
    return auc, decisions


def _check_rule(rule):
    missing = [key for key in GROUP_RULE_KEYS if key not in rule]
    if missing:
        raise ValueError(f"group rule is missing keys {missing}; build it with make_group_rule.")
    if rule["method"] not in TRIAL_RESPONSE_METHODS:
        raise ValueError(f"rule method must be one of {TRIAL_RESPONSE_METHODS}, got {rule['method']!r}.")


def _check_split_method(method):
    if method not in TRIAL_RESPONSE_METHODS:
        raise ValueError(f"method must be one of {TRIAL_RESPONSE_METHODS}, got {method!r}.")
    if method == "active_only":
        raise ValueError("'active_only' is not defined on half of the repetitions (the active rule needs all of them).")


# ----------------------------------------------------------------------------- A1: long table

def set_stimulus_columns(stimulus_labels, stimulus_sets):
    """Tensor column indices of each stimulus set.

    Args:
        stimulus_labels (sequence): Labels of the tensor's stimulus axis
            (``build_trial_response_tensor_all_fish`` ``stimulus_labels``).
        stimulus_sets (dict): ``{stim_set: [labels in b_position order]}``.

    Returns:
        dict: ``{stim_set: [column index of each label]}`` in b_position order.

    Raises:
        ValueError: If a set label is not among ``stimulus_labels``.
    """
    labels = list(stimulus_labels)
    columns = {}
    for stim_set, set_labels in stimulus_sets.items():
        missing = [label for label in set_labels if label not in labels]
        if missing:
            raise ValueError(f"Set {stim_set!r} labels {missing} are not tensor stimuli {labels}.")
        columns[stim_set] = [labels.index(label) for label in set_labels]
    return columns


def _set_rows(frame, placed, stim_set, labels, prefix, field, extra_columns):
    sub = frame.loc[placed]
    group = np.array([np.nan if pd.isna(value) else value for value in sub[f"{prefix}_group"]], dtype=object)
    allowed = {"shared", "partial", *labels}
    bad = sorted({str(value) for value in group if not pd.isna(value) and value not in allowed})
    if bad:
        raise ValueError(f"{prefix}_group has values {bad} outside 'shared', 'partial' and the set labels {labels}.")
    group_class = np.array(["none" if pd.isna(value) else value if value in ("shared", "partial")
                            else "selective" for value in group], dtype=object)
    preferred = [np.nan if pd.isna(value) else value for value in sub[f"{prefix}_preferred"]]
    bad = sorted({str(value) for value in preferred if not pd.isna(value) and value not in labels})
    if bad:
        raise ValueError(f"{prefix}_preferred has values {bad} outside the set labels {labels}.")
    position = np.array([labels.index(value) if isinstance(value, str) else -1 for value in preferred], dtype=int)
    selective = group_class == "selective"
    if any(group[i] != preferred[i] for i in np.flatnonzero(selective)):
        raise ValueError(f"{prefix}_group selective labels must equal {prefix}_preferred.")
    hemisphere = sub["hemisphere"].to_numpy(dtype=object)
    rows = pd.DataFrame({
        "tensor_row": np.flatnonzero(placed),
        "fish_id": sub["fish_id"].to_numpy(),
        "kept_row": sub["kept_row"].to_numpy(dtype=int),
        "merged_column": sub["merged_column"].to_numpy(dtype=int),
        "stim_set": stim_set,
        "hemisphere": hemisphere,
        "laterality": np.where(hemisphere == field, "ipsi", "contra"),
        "group": pd.Series(group, dtype=object),
        "group_class": group_class,
        "responsive": group_class != "none",
        "shared": group_class == "shared",
        "selective": selective,
        "partial": group_class == "partial",
        "preferred_position": position,
        "sparseness": sub[f"{prefix}_sparseness"].to_numpy(dtype=float),
        "max_response": sub[f"{prefix}_max_response"].to_numpy(dtype=float),
        "n_active": sub[f"{prefix}_n_active"].to_numpy(dtype=int),
        "lateral_um": np.abs(sub["ml_um"].to_numpy(dtype=float)),
    })
    for column in extra_columns:
        rows[column] = sub[column].to_numpy()
    return rows


def build_neuron_set_table(table, stimulus_sets, group_prefixes, set_visual_field, row_metadata=None,
                           extra_columns=("plane", "ap_um", "ml_um", "z_ref_um")):
    """Long table with one row per placed kept neuron and stimulus set (table T0).

    Args:
        table (DataFrame): Labelled kept-neuron table, one row per kept neuron;
            positional row i is tensor row i (fish then kept order). Columns
            ``fish_id, kept_row, merged_column, hemisphere, ml_um`` (micrometres,
            right positive), ``extra_columns`` and, per set, ``{prefix}_group,
            {prefix}_preferred, {prefix}_n_active, {prefix}_sparseness,
            {prefix}_max_response`` (``reference_space.add_shared_selective_groups``).
        stimulus_sets (dict): ``{stim_set: [labels, frontal -> posterior]}``.
        group_prefixes (dict): ``{stim_set: column prefix}``.
        set_visual_field (dict): ``{stim_set: "left" or "right"}``, stimulated visual field.
        row_metadata (DataFrame or None): Tensor ``row_metadata``; must equal
            ``table[["fish_id", "kept_row", "merged_column"]]`` row by row.
        extra_columns (sequence): Columns copied unchanged.

    Returns:
        DataFrame: Rows in set order, then table order: ``tensor_row, fish_id,
        kept_row, merged_column, stim_set, hemisphere, laterality, group``
        (raw), ``group_class`` (``GROUP_CLASSES``), ``responsive, shared,
        selective, partial`` (bool), ``preferred_position`` (b_position, -1 if
        none), ``sparseness, max_response`` (z*s), ``n_active``, ``lateral_um``
        (abs(ml_um)) and the extra columns. Neurons without a hemisphere are
        dropped; ``attrs["n_no_hemisphere"]`` counts them.

    Raises:
        ValueError: Dict keys differ, a field is not left/right, columns are
            missing, (fish_id, kept_row) repeats, a group or preferred label is
            not in the set, hemisphere disagrees with the sign of ml_um, or
            ``row_metadata`` does not match.
    """
    if not set(stimulus_sets) == set(group_prefixes) == set(set_visual_field):
        raise ValueError("stimulus_sets, group_prefixes and set_visual_field must have the same keys.")
    bad_fields = {s: f for s, f in set_visual_field.items() if f not in HEMISPHERES}
    if bad_fields:
        raise ValueError(f"Visual fields must be 'left' or 'right': {bad_fields}.")
    extra_columns = list(extra_columns)
    set_columns = [f"{group_prefixes[s]}_{suffix}" for s in stimulus_sets for suffix in _SET_SUFFIXES]
    _require_columns(table, ["fish_id", "kept_row", "merged_column", "hemisphere", "ml_um", *extra_columns,
                             *set_columns])
    frame = table.reset_index(drop=True)
    if frame.duplicated(["fish_id", "kept_row"]).any():
        raise ValueError("table repeats (fish_id, kept_row) rows.")
    if row_metadata is not None:
        keys = ["fish_id", "kept_row", "merged_column"]
        _require_columns(row_metadata, keys, "row_metadata")
        if len(row_metadata) != len(frame) or any(row_metadata[k].tolist() != frame[k].tolist() for k in keys):
            raise ValueError("row_metadata does not match the table's fish_id, kept_row and merged_column.")
    placed = frame["hemisphere"].notna().to_numpy()
    hemisphere = frame.loc[placed, "hemisphere"].to_numpy(dtype=object)
    ml_um = frame.loc[placed, "ml_um"].to_numpy(dtype=float)
    if not np.isin(hemisphere, HEMISPHERES).all():
        raise ValueError(f"hemisphere values must be in {HEMISPHERES} or NaN.")
    if not np.isfinite(ml_um).all() or ((hemisphere == "left") != (ml_um < 0)).any():
        raise ValueError("hemisphere must be 'left' exactly where ml_um < 0.")
    pieces = [_set_rows(frame, placed, stim_set, list(labels), group_prefixes[stim_set], set_visual_field[stim_set],
                        extra_columns) for stim_set, labels in stimulus_sets.items()]
    neuron_sets = pd.concat(pieces, ignore_index=True)
    neuron_sets.attrs = {"n_no_hemisphere": int((~placed).sum())}
    return neuron_sets


def exclude_midline_band(neuron_sets, min_lateral_um):
    """Drop neurons closer to the midline than ``min_lateral_um``.

    Args:
        neuron_sets (DataFrame): T0 long table (``lateral_um``, micrometres).
        min_lateral_um (float): Keep rows with ``lateral_um >= min_lateral_um`` (>= 0).

    Returns:
        DataFrame: A copy of the kept rows (new RangeIndex);
        ``attrs["n_midline_excluded"]`` = rows removed.

    Raises:
        ValueError: If ``min_lateral_um`` is negative or not finite.
    """
    if not np.isfinite(min_lateral_um) or min_lateral_um < 0:
        raise ValueError(f"min_lateral_um must be finite and >= 0, got {min_lateral_um}.")
    keep = neuron_sets["lateral_um"].to_numpy(dtype=float) >= min_lateral_um
    kept = neuron_sets.loc[keep].reset_index(drop=True)
    kept.attrs = {**neuron_sets.attrs, "n_midline_excluded": int((~keep).sum())}
    return kept


# ----------------------------------------------------------------------------- A1: counts and contrasts

def count_groups_by_laterality(neuron_sets):
    """Count group classes per fish x stim_set x laterality (table T1 counts).

    Args:
        neuron_sets (DataFrame): T0 long table.

    Returns:
        DataFrame: Full grid (zero rows kept): ``fish_id, stim_set, laterality,
        n_kept, n_responsive, n_shared, n_selective, n_partial, n_none`` (int).

    Raises:
        ValueError: Missing columns, or group_class / laterality values outside
            ``GROUP_CLASSES`` / ``LATERALITIES``.
    """
    _require_columns(neuron_sets, [*_CELL_KEYS, "group_class"])
    _check_lateralities(neuron_sets)
    bad = set(neuron_sets["group_class"]) - set(GROUP_CLASSES)
    if bad:
        raise ValueError(f"group_class values must be in {GROUP_CLASSES}; got {sorted(map(str, bad))}.")
    indicator = neuron_sets[_CELL_KEYS].reset_index(drop=True)
    for group in GROUP_CLASSES:
        indicator[f"n_{group}"] = (neuron_sets["group_class"] == group).to_numpy(dtype=int)
    summed = indicator.groupby(_CELL_KEYS, sort=False).sum().reset_index()
    counts = _laterality_grid(neuron_sets).merge(summed, on=_CELL_KEYS, how="left")
    class_columns = [f"n_{g}" for g in GROUP_CLASSES]
    counts[class_columns] = counts[class_columns].fillna(0).astype(int)
    counts.insert(3, "n_kept", counts[class_columns].sum(axis=1).astype(int))
    counts.insert(4, "n_responsive", (counts["n_kept"] - counts["n_none"]).astype(int))
    return counts


def add_group_fractions(counts):
    """Add group fractions of kept and of responsive neurons (table T1).

    Args:
        counts (DataFrame): ``count_groups_by_laterality`` output.

    Returns:
        DataFrame: A copy with ``frac_{g}_of_kept`` (g = responsive, shared,
        selective, partial) and ``frac_{g}_of_responsive`` (shared, selective,
        partial); NaN when the denominator is 0.
    """
    _require_columns(counts, ["n_kept", "n_responsive", "n_shared", "n_selective", "n_partial"])
    fractions = counts.copy()
    for group in ("responsive", "shared", "selective", "partial"):
        fractions[f"frac_{group}_of_kept"] = _ratio(fractions[f"n_{group}"], fractions["n_kept"])
    for group in ("shared", "selective", "partial"):
        fractions[f"frac_{group}_of_responsive"] = _ratio(fractions[f"n_{group}"], fractions["n_responsive"])
    return fractions


def laterality_contrasts(per_laterality, value_columns):
    """Ipsi and contra values side by side and their difference, per fish x set.

    Args:
        per_laterality (DataFrame): One row per (fish_id, stim_set, laterality),
            e.g. T1, T2 or T4.
        value_columns (sequence): Numeric columns to contrast.

    Returns:
        DataFrame: One row per (fish_id, stim_set) in first-appearance order with
        ``{col}_ipsi, {col}_contra, {col}_ipsi_minus_contra`` per value column.

    Raises:
        ValueError: Missing columns, duplicate cells, or a (fish, set) without
            an ipsi or a contra row.
    """
    value_columns = list(value_columns)
    _require_columns(per_laterality, [*_CELL_KEYS, *value_columns])
    if per_laterality.duplicated(_CELL_KEYS).any():
        raise ValueError("per_laterality repeats (fish_id, stim_set, laterality) rows.")
    rows = []
    for (fish_id, stim_set), group in per_laterality.groupby(["fish_id", "stim_set"], sort=False):
        by_laterality = group.set_index("laterality")
        if not set(LATERALITIES) <= set(by_laterality.index):
            raise ValueError(f"Fish {fish_id!r}, set {stim_set!r} lacks an ipsi or a contra row.")
        row = {"fish_id": fish_id, "stim_set": stim_set}
        for column in value_columns:
            ipsi = float(by_laterality.at["ipsi", column])
            contra = float(by_laterality.at["contra", column])
            row.update({f"{column}_ipsi": ipsi, f"{column}_contra": contra,
                        f"{column}_ipsi_minus_contra": ipsi - contra})
        rows.append(row)
    columns = ["fish_id", "stim_set"] + [f"{c}_{s}" for c in value_columns for s in ("ipsi", "contra",
                                                                                         "ipsi_minus_contra")]
    return pd.DataFrame(rows, columns=columns)


def average_sets_within_fish(contrasts, value_column, require_all_sets=True):
    """Average an already-differenced value over stimulus sets within each fish.

    Args:
        contrasts (DataFrame): ``fish_id`` and ``value_column``, one row per fish x set.
        value_column (str): Column to average.
        require_all_sets (bool): NaN for a fish when any of its sets is NaN.

    Returns:
        DataFrame: ``fish_id, {value_column}, n_sets_used`` (sets with a finite
        value), fish in first-appearance order (table T6).
    """
    _require_columns(contrasts, ["fish_id", value_column])
    rows = []
    for fish_id, group in contrasts.groupby("fish_id", sort=False):
        values = group[value_column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        n_used = int(finite.sum())
        incomplete = n_used == 0 or (require_all_sets and n_used < values.size)
        rows.append({"fish_id": fish_id, value_column: np.nan if incomplete else float(values[finite].mean()),
                     "n_sets_used": n_used})
    return pd.DataFrame(rows, columns=["fish_id", value_column, "n_sets_used"])


def ipsi_minus_contra_by_fish(per_laterality, value_column, require_all_sets=True):
    """Per-fish ipsi-minus-contra contrast, formed per set and then averaged over sets.

    Args:
        per_laterality (DataFrame): One row per (fish_id, stim_set, laterality).
        value_column (str): Column to contrast.
        require_all_sets (bool): Passed to ``average_sets_within_fish``.

    Returns:
        DataFrame: ``fish_id, value, n_sets_used`` (table T6; the caller adds ``outcome``).
    """
    contrasts = laterality_contrasts(per_laterality, [value_column])
    column = f"{value_column}_ipsi_minus_contra"
    return average_sets_within_fish(contrasts, column, require_all_sets).rename(columns={column: "value"})


def check_contralateral_dominance(fractions, column="frac_responsive_of_kept"):
    """Positive control: is the contra value greater than the ipsi value in each fish x set?

    Args:
        fractions (DataFrame): One row per (fish_id, stim_set, laterality) with ``column``.
        column (str): Value to compare.

    Returns:
        DataFrame: ``fish_id, stim_set, {column}_ipsi, {column}_contra,
        contra_greater`` (bool; NaN values give False).
    """
    contrasts = laterality_contrasts(fractions, [column])
    result = contrasts[["fish_id", "stim_set", f"{column}_ipsi", f"{column}_contra"]].copy()
    with np.errstate(invalid="ignore"):
        result["contra_greater"] = (result[f"{column}_contra"].to_numpy(dtype=float)
                                    > result[f"{column}_ipsi"].to_numpy(dtype=float))
    return result


def selective_by_preferred_position(neuron_sets, n_positions):
    """Selective neurons by preferred stimulus position (table T3).

    Args:
        neuron_sets (DataFrame): T0 long table.
        n_positions (int): Stimuli per set (b_position 0..n_positions-1).

    Returns:
        DataFrame: Full grid fish x set x laterality x b_position: ``n_selective``,
        ``n_responsive`` (of the fish x set x laterality cell) and
        ``frac_of_responsive`` (NaN when n_responsive is 0).

    Raises:
        ValueError: If a selective row's preferred_position is outside 0..n_positions-1.
    """
    _require_columns(neuron_sets, [*_CELL_KEYS, "selective", "responsive", "preferred_position"])
    _check_lateralities(neuron_sets)
    selective = neuron_sets[neuron_sets["selective"].to_numpy(dtype=bool)]
    positions = selective["preferred_position"].to_numpy(dtype=int)
    if ((positions < 0) | (positions >= n_positions)).any():
        raise ValueError(f"Selective neurons must prefer a position in 0..{n_positions - 1}.")
    n_responsive = neuron_sets.groupby(_CELL_KEYS, sort=False)["responsive"].sum().to_dict()
    n_selective = selective.groupby([*_CELL_KEYS, "preferred_position"], sort=False).size().to_dict()
    rows = []
    for cell in _laterality_grid(neuron_sets).itertuples(index=False):
        responsive = int(n_responsive.get(tuple(cell), 0))
        for position in range(n_positions):
            count = int(n_selective.get((*cell, position), 0))
            rows.append({**cell._asdict(), "b_position": position, "n_selective": count, "n_responsive": responsive,
                         "frac_of_responsive": count / responsive if responsive else np.nan})
    return pd.DataFrame(rows, columns=[*_CELL_KEYS, "b_position", "n_selective", "n_responsive",
                                       "frac_of_responsive"])


def mean_by_laterality(neuron_sets, value_column, subset_column=None):
    """Mean of a per-neuron value per fish x set x laterality (table T4).

    Args:
        neuron_sets (DataFrame): T0 long table with ``value_column``.
        value_column (str): Numeric column (NaN ignored).
        subset_column (str or None): Bool column selecting rows (e.g.
            ``"responsive"``); None uses all rows.

    Returns:
        DataFrame: Full grid: ``fish_id, stim_set, laterality, n_neurons``
        (finite values) and ``{value_column}`` (mean; NaN when none).
    """
    _require_columns(neuron_sets, [*_CELL_KEYS, value_column] + ([subset_column] if subset_column else []))
    _check_lateralities(neuron_sets)
    rows = neuron_sets if subset_column is None else neuron_sets[neuron_sets[subset_column].to_numpy(dtype=bool)]
    values = rows[value_column].to_numpy(dtype=float)
    finite = rows.loc[np.isfinite(values), _CELL_KEYS].assign(_value=values[np.isfinite(values)])
    summary = finite.groupby(_CELL_KEYS, sort=False)["_value"].agg(["size", "mean"]).reset_index()
    means = _laterality_grid(neuron_sets).merge(summary, on=_CELL_KEYS, how="left")
    means["n_neurons"] = means.pop("size").fillna(0).astype(int)
    means[value_column] = means.pop("mean").astype(float)
    return means


def add_set_values(neuron_sets, values_by_set, column, n_tensor_rows):
    """Attach a per-neuron, per-set value to the long table by tensor row.

    Args:
        neuron_sets (DataFrame): T0 long table (``stim_set``, ``tensor_row``).
        values_by_set (dict): ``{stim_set: 1-D array or Series of length
            n_tensor_rows}``; position (or Series index 0..n-1) = tensor row.
        column (str): New column name.
        n_tensor_rows (int): Number of tensor rows (N).

    Returns:
        DataFrame: A copy with ``column``.

    Raises:
        ValueError: ``column`` already present, a set of the table missing, a
            wrong length or index, or a tensor_row outside 0..N-1.
    """
    _require_columns(neuron_sets, ["stim_set", "tensor_row"])
    if column in neuron_sets.columns:
        raise ValueError(f"Column {column!r} is already in the table.")
    tensor_rows = neuron_sets["tensor_row"].to_numpy(dtype=int)
    if tensor_rows.size and (tensor_rows.min() < 0 or tensor_rows.max() >= n_tensor_rows):
        raise ValueError(f"tensor_row values must be in 0..{n_tensor_rows - 1}.")
    stim_sets = neuron_sets["stim_set"].to_numpy(dtype=object)
    arrays = {}
    for stim_set in _first_appearance(stim_sets):
        if stim_set not in values_by_set:
            raise ValueError(f"values_by_set has no values for set {stim_set!r}.")
        values = values_by_set[stim_set]
        if isinstance(values, pd.Series) and list(values.index) != list(range(len(values))):
            raise ValueError(f"Series for set {stim_set!r} must be indexed by tensor row 0..n-1.")
        values = np.asarray(values)
        if values.ndim != 1 or values.size != n_tensor_rows:
            raise ValueError(f"Values for set {stim_set!r} must be 1-D of length {n_tensor_rows}, got {values.shape}.")
        arrays[stim_set] = values
    result = neuron_sets.copy()
    column_values = np.empty(len(result), dtype=np.result_type(*arrays.values()) if arrays else float)
    for stim_set, values in arrays.items():
        rows = stim_sets == stim_set
        column_values[rows] = values[tensor_rows[rows]]
    result[column] = column_values
    return result


# ----------------------------------------------------------------------------- group rule on trials

def make_group_rule(method, active_settings, selective_settings, shared_settings):
    """Collect the shared/selective/partial rule for per-repetition data.

    Args:
        method (str): Response method (``TRIAL_RESPONSE_METHODS``); explicit, so
            ``selective_settings["sparseness_method"]`` is ignored.
        active_settings, selective_settings, shared_settings (dict): Shaped like
            ``analysis_definitions.ACTIVE_NEURON``, ``SELECTIVE_NEURON``, ``SHARED_NEURON``.

    Returns:
        dict: Keys ``GROUP_RULE_KEYS``.

    Raises:
        ValueError: Unknown method or a missing setting.
    """
    if method not in TRIAL_RESPONSE_METHODS:
        raise ValueError(f"method must be one of {TRIAL_RESPONSE_METHODS}, got {method!r}.")
    try:
        return {"method": method,
                "min_active_reps": active_settings["min_active_reps"],
                "require_positive_response": active_settings["require_positive_response"],
                "sparseness_threshold": selective_settings["sparseness_threshold"],
                "require_active_preferred": selective_settings["require_active_preferred"],
                "min_shared_active": shared_settings["min_shared_active"]}
    except KeyError as error:
        raise ValueError(f"Missing group-rule setting {error.args[0]!r}.") from error


def assign_groups_from_trials(auc, decisions, rule):
    """Shared / selective / partial groups from per-repetition data of one stimulus set.

    Same rule as ``reference_space.add_shared_selective_groups`` applied to
    ``several_fish_diagnostics.build_lifetime_sparseness_summary`` output:
    response per stimulus by ``combine_trial_responses``; lifetime sparseness
    over the set; active flags by ``active_from_trial_decisions``; preferred =
    largest response (NaN ignored, first on ties); shared = active for at least
    ``min_shared_active`` stimuli (None = all); selective = not shared,
    sparseness > threshold and (if required) active for the preferred stimulus;
    partial = active for >= 1 stimulus and neither.

    Args:
        auc (array-like): (..., S, R) per-repetition z-score AUC (z*s), stimuli in b_position order.
        decisions (array-like): (..., S, R) per-repetition responsive flags (1/0/NaN).
        rule (dict): ``make_group_rule`` output.

    Returns:
        dict: ``response`` (..., S) z*s, ``sparseness`` (...), ``preferred_index``
        (...) int (-1 when all responses are NaN), ``active`` (..., S) bool,
        ``n_active`` (...) int, and bool (...) ``shared``, ``selective``,
        ``partial``, ``responsive``.

    Raises:
        ValueError: Shape mismatch, an invalid rule, or ``min_shared_active`` outside 1..S.
    """
    _check_rule(rule)
    auc, decisions = _trial_arrays(auc, decisions)
    n_stimuli = auc.shape[-2]
    min_shared = n_stimuli if rule["min_shared_active"] is None else rule["min_shared_active"]
    if not 1 <= min_shared <= n_stimuli:
        raise ValueError(f"min_shared_active must be between 1 and {n_stimuli}, got {min_shared}.")
    min_reps, positive = rule["min_active_reps"], rule["require_positive_response"]
    response = combine_trial_responses(auc, decisions, rule["method"], min_reps, positive)
    sparseness = compute_lifetime_sparseness(response)
    active = active_from_trial_decisions(decisions, auc, min_reps, positive)
    preferred = _preferred_index(response)
    n_active = active.sum(axis=-1)
    shared = n_active >= min_shared
    selective = ~shared & (np.nan_to_num(sparseness, nan=-np.inf) > rule["sparseness_threshold"]) & (preferred >= 0)
    if rule["require_active_preferred"]:
        selective &= np.take_along_axis(active, np.maximum(preferred, 0)[..., None], axis=-1)[..., 0]
    partial = (n_active >= 1) & ~shared & ~selective
    return {"response": response, "sparseness": sparseness, "preferred_index": preferred, "active": active,
            "n_active": n_active, "shared": shared, "selective": selective, "partial": partial,
            "responsive": shared | selective | partial}


def _group_classes(groups):
    classes = np.full(np.shape(groups["shared"]), "none", dtype=object)
    for name in ("partial", "selective", "shared"):
        classes[groups[name]] = name
    return classes


def group_labels_from_trials(groups, labels):
    """Group labels in the ``reference_space`` ``{prefix}_group`` convention.

    Args:
        groups (dict): ``assign_groups_from_trials`` output.
        labels (sequence): Set labels in b_position order (length S).

    Returns:
        np.ndarray: Object array (...): ``"shared"``, the preferred label for
        selective neurons, ``"partial"``, NaN otherwise.

    Raises:
        ValueError: If the number of labels differs from S.
    """
    labels = np.asarray(list(labels), dtype=object)
    if np.shape(groups["response"])[-1] != labels.size:
        raise ValueError(f"Expected {np.shape(groups['response'])[-1]} labels, got {labels.size}.")
    names = np.full(np.shape(groups["shared"]), np.nan, dtype=object)
    names[groups["shared"]] = "shared"
    names[groups["partial"]] = "partial"
    selective = np.asarray(groups["selective"])
    names[selective] = labels[np.asarray(groups["preferred_index"])[selective]]
    return names


# ----------------------------------------------------------------------------- shuffle null

def draw_within_repetition_permutations(rng, n_fish, n_permutations, n_stimuli, n_reps):
    """Draw stimulus-label permutations within each repetition, shared by the neurons of a fish.

    Args:
        rng (numpy.random.Generator): Seeded by the caller.
        n_fish, n_permutations, n_stimuli, n_reps (int): Sizes (>= 1).

    Returns:
        np.ndarray: Int array (n_fish, n_permutations, n_reps, n_stimuli);
        ``[f, p, r]`` is the stimulus order of repetition r in permutation p for
        every neuron of fish f (keeps noise correlations). Exactly
        ``rng.permuted(np.tile(np.arange(n_stimuli), (n_fish, n_permutations, n_reps, 1)), axis=-1)``.

    Raises:
        ValueError: A size < 1 or ``rng`` not a Generator.
    """
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator.")
    sizes = (n_fish, n_permutations, n_stimuli, n_reps)
    if any(int(size) != size or size < 1 for size in sizes):
        raise ValueError(f"All sizes must be integers >= 1, got {sizes}.")
    return rng.permuted(np.tile(np.arange(n_stimuli), (n_fish, n_permutations, n_reps, 1)), axis=-1)


def _sum_by_cell(values, cell_of_row, n_cells):
    """Sum (N, P) values over the neurons of each cell -> (P, n_cells); exact per permutation column."""
    summed = np.zeros((values.shape[1], n_cells), dtype=np.int64 if values.dtype == bool else float)
    for cell in range(n_cells):
        rows = cell_of_row == cell
        if rows.any():
            summed[:, cell] = values[rows].sum(axis=0)
    return summed


def stimulus_label_shuffle_null(auc, decisions, row_fish, row_stratum, rule, permutations, chunk_size=200,
                                n_secondary_permutations=0):
    """Within-repetition stimulus-label shuffle null of the group rule for one stimulus set.

    In permutation p, neuron n of fish f gets ``auc_p[n, s, r] = auc[n,
    permutations[f, p, r, s], r]`` (the AUC and responsive flag of a cell move
    together) and the full group rule (``assign_groups_from_trials``) is
    recomputed. This tests exchangeability of a neuron's (stimulus, repetition)
    cells within each repetition. A truly tuned neuron still passes the rule in
    many shuffles (a clean one-stimulus neuron has null_prob_selective 52/256
    with 4 x 4 cells), so the null mean is an upper bound on the chance count
    and observed minus null is a lower bound on the number of tuned neurons; it
    is not a false-positive count. Results depend only on the data and
    ``permutations``, never on ``chunk_size``.

    Args:
        auc, decisions (array-like): (N, S, R) of one set (b_position order);
            AUC in z*s, flags 1/0/NaN.
        row_fish (array-like): (N,) fish ids; fish order = first appearance =
            axis 0 of ``permutations``.
        row_stratum (array-like): (N,) labels (e.g. laterality); missing values
            become ``"unplaced"``.
        rule (dict): ``make_group_rule`` output.
        permutations (np.ndarray): (n_fish, P, R, S) from ``draw_within_repetition_permutations``.
        chunk_size (int): Permutations per vectorized step (memory ~ N x
            chunk x S x R x 8 bytes per array).
        n_secondary_permutations (int): K; the first K permutations also compute
            ``split_half_preference_consistency`` of null-selective neurons and
            ``cross_validated_selectivity`` of every neuron (stores N x K floats).

    Returns:
        dict: ``neuron`` (index = tensor row 0..N-1: ``fish_id, stratum,
        observed_group_class, null_prob_responsive, null_prob_shared,
        null_prob_selective, null_prob_partial, null_prob_selective_at_{k}``
        (k = preferred b_position) and, with K > 0, ``null_mean_cv_contrast``
        (NaN if never defined) and ``null_n_cv_defined``); ``null_counts``
        (table T3n, full grid P x fish x strata); ``selected_null_consistency``
        (None, or with K > 0 ``permutation, fish_id, stratum, n_selective,
        n_defined, sum_consistency``, full grid); ``settings``.

    Raises:
        ValueError: Shape mismatches, ``permutations`` not matching the fish or
            S/R or not permutations, ``chunk_size < 1``, K outside 0..P, or
            K > 0 with method ``"active_only"``.
    """
    _check_rule(rule)
    auc, decisions = _trial_arrays(auc, decisions, ndim=3)
    n_neurons, n_stimuli, n_reps = auc.shape
    row_fish = np.asarray(row_fish, dtype=object)
    stratum = np.array([UNPLACED_STRATUM if pd.isna(value) else value for value in row_stratum], dtype=object)
    if row_fish.shape != (n_neurons,) or stratum.shape != (n_neurons,):
        raise ValueError(f"row_fish and row_stratum must have length {n_neurons}.")
    fish_order = _first_appearance(row_fish)
    permutations = np.asarray(permutations)
    if (permutations.ndim != 4 or not np.issubdtype(permutations.dtype, np.integer)
            or permutations.shape[0] != len(fish_order) or permutations.shape[2:] != (n_reps, n_stimuli)):
        raise ValueError(f"permutations must be an int array ({len(fish_order)}, P, {n_reps}, {n_stimuli}); "
                         f"got {permutations.dtype} {permutations.shape}.")
    if not (np.sort(permutations, axis=-1) == np.arange(n_stimuli)).all():
        raise ValueError("Every permutations[f, p, r] must be a permutation of the stimulus indices.")
    n_permutations = permutations.shape[1]
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    n_secondary = int(n_secondary_permutations)
    if not 0 <= n_secondary <= n_permutations:
        raise ValueError(f"n_secondary_permutations must be in 0..{n_permutations}, got {n_secondary}.")
    if n_secondary:
        _check_split_method(rule["method"])

    present = set(stratum)
    strata = [s for s in LATERALITIES if s in present] + [s for s in _first_appearance(stratum)
                                                        if s not in LATERALITIES]
    fish_index = np.array([fish_order.index(fish) for fish in row_fish], dtype=int)
    cell_of_row = fish_index * len(strata) + np.array([strata.index(s) for s in stratum], dtype=int)
    n_cells = len(fish_order) * len(strata)
    classes = ("responsive", "shared", "selective", "partial")
    totals = {name: np.zeros(n_neurons, dtype=np.int64) for name in classes}
    at_position = np.zeros((n_neurons, n_stimuli), dtype=np.int64)
    cell_counts = {name: np.zeros((n_permutations, n_cells), dtype=np.int64) for name in classes}
    if n_secondary:
        cv_null = np.full((n_neurons, n_secondary), np.nan)
        consistency_counts = {"n_selective": np.zeros((n_secondary, n_cells), dtype=np.int64),
                              "n_defined": np.zeros((n_secondary, n_cells), dtype=np.int64),
                              "sum_consistency": np.zeros((n_secondary, n_cells))}

    for start in range(0, n_permutations, chunk_size):
        stop = min(start + chunk_size, n_permutations)
        order = np.swapaxes(permutations[fish_index, start:stop], -1, -2)  # (N, chunk, S, R)
        auc_p = np.take_along_axis(np.broadcast_to(auc[:, None], order.shape), order, axis=2)
        decisions_p = np.take_along_axis(np.broadcast_to(decisions[:, None], order.shape), order, axis=2)
        groups = assign_groups_from_trials(auc_p, decisions_p, rule)
        for name in classes:
            totals[name] += groups[name].sum(axis=1)
            cell_counts[name][start:stop] = _sum_by_cell(groups[name], cell_of_row, n_cells)
        for position in range(n_stimuli):
            at_position[:, position] += (groups["selective"] & (groups["preferred_index"] == position)).sum(axis=1)
        if start < n_secondary:
            stop_secondary = min(stop, n_secondary)
            width = stop_secondary - start
            auc_s, decisions_s = auc_p[:, :width], decisions_p[:, :width]
            cv_null[:, start:stop_secondary] = cross_validated_selectivity(auc_s, decisions_s,
                                                                           rule["method"])["cv_contrast"]
            consistency = split_half_preference_consistency(auc_s, decisions_s, rule["method"])["consistency"]
            selective = groups["selective"][:, :width]
            defined = selective & np.isfinite(consistency)
            rows = slice(start, stop_secondary)
            consistency_counts["n_selective"][rows] = _sum_by_cell(selective, cell_of_row, n_cells)
            consistency_counts["n_defined"][rows] = _sum_by_cell(defined, cell_of_row, n_cells)
            consistency_counts["sum_consistency"][rows] = _sum_by_cell(np.where(defined, consistency, 0.0),
                                                                       cell_of_row, n_cells)

    observed = assign_groups_from_trials(auc, decisions, rule)
    neuron = pd.DataFrame({"fish_id": row_fish, "stratum": stratum, "observed_group_class": _group_classes(observed)},
                          index=pd.RangeIndex(n_neurons))
    for name in classes:
        neuron[f"null_prob_{name}"] = totals[name] / n_permutations
    for position in range(n_stimuli):
        neuron[f"null_prob_selective_at_{position}"] = at_position[:, position] / n_permutations
    cells = list(itertools.product(fish_order, strata))

    def grid_table(counts, n_rows):
        table = pd.DataFrame({"permutation": np.repeat(np.arange(n_rows), n_cells),
                              "fish_id": np.tile(np.array([c[0] for c in cells], dtype=object), n_rows),
                              "stratum": np.tile(np.array([c[1] for c in cells], dtype=object), n_rows)})
        for name, values in counts.items():
            table[name] = values.ravel()
        return table

    selected_null_consistency = None
    if n_secondary:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            neuron["null_mean_cv_contrast"] = np.nanmean(cv_null, axis=1)
        neuron["null_n_cv_defined"] = np.isfinite(cv_null).sum(axis=1)
        selected_null_consistency = grid_table(consistency_counts, n_secondary)
    return {"neuron": neuron,
            "null_counts": grid_table({f"n_{name}": cell_counts[name] for name in classes}, n_permutations),
            "selected_null_consistency": selected_null_consistency,
            "settings": {"n_permutations": n_permutations, "chunk_size": chunk_size,
                         "n_secondary_permutations": n_secondary, "rule": dict(rule)}}


def summarize_null_counts(null_counts, observed_counts, count_column="n_selective", by=("fish_id", "stratum")):
    """Observed count versus its shuffle-null distribution per cell.

    Args:
        null_counts (DataFrame): ``permutation``, ``by`` columns and ``count_column`` (T3n).
        observed_counts (DataFrame): ``by`` columns and ``count_column``, one row per cell.
        count_column (str): Count to compare.
        by (sequence): Cell columns.

    Returns:
        DataFrame: Per cell (null first-appearance order): ``by`` columns,
        ``observed, null_mean, null_q025, null_q975`` (linear quantiles),
        ``p_count = (1 + #(null >= observed)) / (1 + P)`` (descriptive),
        ``excess = observed - null_mean``, ``n_permutations``.

    Raises:
        ValueError: Missing columns, repeated observed cells, or a null cell
            without an observed row.
    """
    by = list(by)
    _require_columns(null_counts, ["permutation", *by, count_column], "null_counts")
    _require_columns(observed_counts, [*by, count_column], "observed_counts")
    if observed_counts.duplicated(by).any():
        raise ValueError("observed_counts repeats cells.")
    observed = {tuple(row[:-1]): float(row[-1]) for row in
                observed_counts[[*by, count_column]].itertuples(index=False, name=None)}
    rows = []
    for key, group in null_counts.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        if key not in observed:
            raise ValueError(f"No observed count for cell {dict(zip(by, key))}.")
        null = group[count_column].to_numpy(dtype=float)
        value = observed[key]
        rows.append({**dict(zip(by, key)), "observed": value, "null_mean": float(null.mean()),
                     "null_q025": float(np.quantile(null, 0.025)), "null_q975": float(np.quantile(null, 0.975)),
                     "p_count": float((1 + np.sum(null >= value)) / (1 + null.size)),
                     "excess": value - float(null.mean()), "n_permutations": int(null.size)})
    return pd.DataFrame(rows, columns=[*by, "observed", "null_mean", "null_q025", "null_q975", "p_count", "excess",
                                       "n_permutations"])


def null_excess_by_laterality(neuron_sets, null_neurons, exclude_preferred_positions=()):
    """Primary P1 table: selective fraction of responsive neurons minus its shuffle-null expectation (table T2).

    Args:
        neuron_sets (DataFrame): T0 long table (optionally midline-filtered).
        null_neurons (dict): ``{stim_set: stimulus_label_shuffle_null(...)["neuron"]}``.
        exclude_preferred_positions (sequence): b_positions whose selective
            neurons are left out of both the observed and the null count (e.g. (0,)).

    Returns:
        DataFrame: Full grid fish x set x laterality: ``n_kept, n_responsive,
        observed_selective, null_expected_selective`` (sum over all the cell's
        rows of the null selective probability), ``excess_count,
        observed_fraction, null_fraction, excess_fraction`` (fractions of all
        responsive neurons; NaN when there is none). P1 per fish =
        ``ipsi_minus_contra_by_fish(table, "excess_fraction")``.

    Raises:
        ValueError: A set without null table, a tensor_row missing from it, a
            fish_id mismatch, or an excluded position outside 0..S-1.
    """
    _require_columns(neuron_sets, [*_CELL_KEYS, "tensor_row", "responsive", "selective", "preferred_position"])
    _check_lateralities(neuron_sets)
    exclude = sorted({int(position) for position in exclude_preferred_positions})
    stim_sets = neuron_sets["stim_set"].to_numpy(dtype=object)
    null_probability = np.zeros(len(neuron_sets))
    for stim_set in _first_appearance(stim_sets):
        if stim_set not in null_neurons:
            raise ValueError(f"null_neurons has no table for set {stim_set!r}.")
        table = null_neurons[stim_set]
        n_positions = sum(column.startswith("null_prob_selective_at_") for column in table.columns)
        if any(not 0 <= position < n_positions for position in exclude):
            raise ValueError(f"Excluded positions {exclude} must be in 0..{n_positions - 1}.")
        rows = stim_sets == stim_set
        tensor_rows = neuron_sets.loc[rows, "tensor_row"].to_numpy(dtype=int)
        if not np.isin(tensor_rows, table.index).all():
            raise ValueError(f"Null table of set {stim_set!r} lacks some tensor rows.")
        matched = table.loc[tensor_rows]
        if matched["fish_id"].tolist() != neuron_sets.loc[rows, "fish_id"].tolist():
            raise ValueError(f"Null table of set {stim_set!r} has different fish_id for some tensor rows.")
        if exclude:
            kept = [f"null_prob_selective_at_{k}" for k in range(n_positions) if k not in exclude]
            null_probability[rows] = matched[kept].to_numpy(dtype=float).sum(axis=1)
        else:
            null_probability[rows] = matched["null_prob_selective"].to_numpy(dtype=float)
    observed = (neuron_sets["selective"].to_numpy(dtype=bool)
                & ~np.isin(neuron_sets["preferred_position"].to_numpy(dtype=int), exclude))
    work = neuron_sets[_CELL_KEYS].assign(n_kept=1, n_responsive=neuron_sets["responsive"].to_numpy(dtype=int),
                                          observed_selective=observed.astype(int),
                                          null_expected_selective=null_probability)
    summed = work.groupby(_CELL_KEYS, sort=False).sum().reset_index()
    table = _laterality_grid(neuron_sets).merge(summed, on=_CELL_KEYS, how="left")
    for column in ("n_kept", "n_responsive", "observed_selective"):
        table[column] = table[column].fillna(0).astype(int)
    table["null_expected_selective"] = table["null_expected_selective"].fillna(0.0).astype(float)
    table["excess_count"] = table["observed_selective"] - table["null_expected_selective"]
    table["observed_fraction"] = _ratio(table["observed_selective"], table["n_responsive"])
    table["null_fraction"] = _ratio(table["null_expected_selective"], table["n_responsive"])
    table["excess_fraction"] = table["observed_fraction"] - table["null_fraction"]
    return table


# ----------------------------------------------------------------------------- A2: held-out preference

def repetition_splits(n_reps):
    """All unordered equal splits of the repetitions, repetition 0 in the first half.

    Args:
        n_reps (int): Even number of repetitions (>= 2).

    Returns:
        list: ``[(first_half, second_half), ...]`` tuples of repetition indices,
        in ``itertools.combinations`` order.

    Raises:
        ValueError: For an odd ``n_reps`` or ``n_reps < 2``.
    """
    if n_reps < 2 or n_reps % 2:
        raise ValueError(f"n_reps must be even and >= 2, got {n_reps}.")
    return [(first, tuple(r for r in range(n_reps) if r not in first))
            for first in itertools.combinations(range(n_reps), n_reps // 2) if 0 in first]


def _check_splits(splits, n_reps):
    splits = repetition_splits(n_reps) if splits is None else [(tuple(a), tuple(b)) for a, b in splits]
    for first, second in splits:
        if (not first or not second or set(first) & set(second)
                or any(not 0 <= r < n_reps for r in (*first, *second))):
            raise ValueError(f"Invalid split {first} | {second} for {n_reps} repetitions.")
    return splits


def _half_preference(auc, decisions, half, method):
    response = combine_trial_responses(auc[..., list(half)], decisions[..., list(half)], method)
    return _preferred_index(response, require_positive=True, unique=True)


def split_half_preference_consistency(auc, decisions, method, splits=None):
    """How often two halves of the repetitions agree on the preferred stimulus.

    Each half's preference is the stimulus with the largest combined response
    (``combine_trial_responses`` on that half) when it is positive and unique
    (``np.isclose`` ties are undefined). A split counts when both halves are
    defined. Meant for already-selected (selective) neurons; compare it with
    the selection-matched null of ``stimulus_label_shuffle_null``.

    Args:
        auc, decisions (array-like): (..., S, R) per-repetition AUC (z*s) and flags.
        method (str): ``"mean"``, ``"median"`` or ``"mean_x_reliability"``.
        splits (list or None): ``repetition_splits(R)`` when None.

    Returns:
        dict: ``n_defined`` (...) int, ``n_same`` (...) int, ``consistency``
        (...) float = n_same / n_defined (NaN when n_defined is 0).

    Raises:
        ValueError: For ``"active_only"``, an unknown method, shapes or invalid splits.
    """
    _check_split_method(method)
    auc, decisions = _trial_arrays(auc, decisions)
    n_defined = np.zeros(auc.shape[:-2], dtype=int)
    n_same = np.zeros(auc.shape[:-2], dtype=int)
    for first, second in _check_splits(splits, auc.shape[-1]):
        preferred_first = _half_preference(auc, decisions, first, method)
        preferred_second = _half_preference(auc, decisions, second, method)
        defined = (preferred_first >= 0) & (preferred_second >= 0)
        n_defined += defined
        n_same += defined & (preferred_first == preferred_second)
    consistency = np.where(n_defined > 0, n_same / np.maximum(n_defined, 1), np.nan)
    return {"n_defined": n_defined, "n_same": n_same, "consistency": consistency}


def cross_validated_selectivity(auc, decisions, method, splits=None):
    """Threshold-free held-out selectivity contrast (primary P2 per neuron).

    For each split and both directions, the preferred stimulus is chosen on
    the training half (positive, unique maximum) and the contrast is measured
    on the test half with clipped responses r+ (non-finite -> 0):
    ``(r+_pref - mean(r+_others)) / (r+_pref + mean(r+_others))``, undefined
    when the training preference is undefined or the denominator is 0. No
    threshold or group selection is involved. For untuned noisy neurons the
    index is biased toward negative values (the training maximum regresses on
    the test half), so compare it with the shuffle-null mean
    ``null_mean_cv_contrast`` of ``stimulus_label_shuffle_null``.

    Args:
        auc, decisions (array-like): (..., S, R) per-repetition AUC (z*s) and flags.
        method (str): ``"mean"``, ``"median"`` or ``"mean_x_reliability"``.
        splits (list or None): ``repetition_splits(R)`` when None.

    Returns:
        dict: ``cv_contrast`` (...) float in [-1, 1], mean over defined
        split-directions (NaN if none); ``n_defined`` (...) int, 0..2 x n_splits.

    Raises:
        ValueError: For ``"active_only"``, an unknown method, shapes or invalid splits.
    """
    _check_split_method(method)
    auc, decisions = _trial_arrays(auc, decisions)
    n_stimuli = auc.shape[-2]
    total = np.zeros(auc.shape[:-2])
    n_defined = np.zeros(auc.shape[:-2], dtype=int)
    for first, second in _check_splits(splits, auc.shape[-1]):
        for train, test in ((first, second), (second, first)):
            preferred = _half_preference(auc, decisions, train, method)
            response = combine_trial_responses(auc[..., list(test)], decisions[..., list(test)], method)
            positive = np.where(np.isfinite(response), np.maximum(response, 0.0), 0.0)
            at_preferred = np.take_along_axis(positive, np.maximum(preferred, 0)[..., None], axis=-1)[..., 0]
            others = (positive.sum(axis=-1) - at_preferred) / (n_stimuli - 1)
            denominator = at_preferred + others
            defined = (preferred >= 0) & (denominator > 0)
            total += np.where(defined, (at_preferred - others) / np.where(defined, denominator, 1.0), 0.0)
            n_defined += defined
    return {"cv_contrast": np.where(n_defined > 0, total / np.maximum(n_defined, 1), np.nan), "n_defined": n_defined}


def consistency_vs_selection_null(observed, null_consistency):
    """Observed split-half consistency of selective neurons versus the selection-matched null (table T5).

    Args:
        observed (DataFrame): ``mean_by_laterality(neuron_sets, "consistency",
            "selective")`` (``fish_id, stim_set, laterality, n_neurons, consistency``).
        null_consistency (DataFrame): ``selected_null_consistency`` tables of the
            sets concatenated, with ``stim_set`` added and ``stratum`` renamed
            ``laterality``.

    Returns:
        DataFrame: Per observed cell: ``n_neurons, consistency,
        null_mean_consistency`` (sum of sum_consistency / sum of n_defined over
        permutations, neuron-weighted like the observed mean), ``null_q025,
        null_q975`` (quantiles of the per-permutation means over permutations
        with n_defined > 0), ``n_null_permutations`` (those permutations),
        ``excess_consistency``.

    Raises:
        ValueError: Missing columns or an observed cell without null rows.
    """
    _require_columns(observed, [*_CELL_KEYS, "n_neurons", "consistency"], "observed")
    _require_columns(null_consistency, [*_CELL_KEYS, "permutation", "n_selective", "n_defined", "sum_consistency"],
                     "null_consistency")
    null_cells = {key: group for key, group in null_consistency.groupby(_CELL_KEYS, sort=False)}
    rows = []
    for cell in observed[[*_CELL_KEYS, "n_neurons", "consistency"]].itertuples(index=False, name=None):
        key = tuple(cell[:3])
        if key not in null_cells:
            raise ValueError(f"No null rows for cell {dict(zip(_CELL_KEYS, key))}.")
        n_defined = null_cells[key]["n_defined"].to_numpy(dtype=float)
        sums = null_cells[key]["sum_consistency"].to_numpy(dtype=float)
        usable = n_defined > 0
        per_permutation = sums[usable] / n_defined[usable]
        null_mean = float(sums.sum() / n_defined.sum()) if usable.any() else np.nan
        low, high = np.quantile(per_permutation, [0.025, 0.975]) if usable.any() else (np.nan, np.nan)
        rows.append({**dict(zip(_CELL_KEYS, key)), "n_neurons": int(cell[3]), "consistency": float(cell[4]),
                     "null_mean_consistency": null_mean, "null_q025": float(low), "null_q975": float(high),
                     "n_null_permutations": int(usable.sum()), "excess_consistency": float(cell[4]) - null_mean})
    return pd.DataFrame(rows, columns=[*_CELL_KEYS, "n_neurons", "consistency", "null_mean_consistency", "null_q025",
                                       "null_q975", "n_null_permutations", "excess_consistency"])


def add_set_trial_metrics(neuron_sets, auc, decisions, set_columns):
    """Add method-independent amplitude and reliability covariates per neuron and set.

    Args:
        neuron_sets (DataFrame): T0 long table.
        auc, decisions (array-like): Full tensor (N, S_total, R): AUC (z*s), flags.
        set_columns (dict): ``set_stimulus_columns`` output.

    Returns:
        DataFrame: A copy with ``peak_mean_auc`` (largest mean-over-repetitions
        AUC of the set, z*s), ``peak_mean_position`` (its b_position, first on
        ties, -1 if all NaN) and ``preferred_reliability`` (responsive
        repetitions at that position, 0..R; NaN when -1).

    Raises:
        ValueError: Shapes, a tensor_row beyond the tensor, or a set without columns.
    """
    auc, decisions = _trial_arrays(auc, decisions, ndim=3)
    _require_columns(neuron_sets, ["tensor_row", "stim_set"])
    tensor_rows = neuron_sets["tensor_row"].to_numpy(dtype=int)
    if tensor_rows.size and tensor_rows.max() >= auc.shape[0]:
        raise ValueError(f"tensor_row {tensor_rows.max()} is beyond the tensor's {auc.shape[0]} rows.")
    stim_sets = neuron_sets["stim_set"].to_numpy(dtype=object)
    peak = np.full(len(neuron_sets), np.nan)
    position = np.full(len(neuron_sets), -1, dtype=int)
    reliability = np.full(len(neuron_sets), np.nan)
    for stim_set in _first_appearance(stim_sets):
        if stim_set not in set_columns:
            raise ValueError(f"set_columns has no columns for set {stim_set!r}.")
        columns = list(set_columns[stim_set])
        rows = stim_sets == stim_set
        auc_set, decisions_set = auc[tensor_rows[rows]][:, columns], decisions[tensor_rows[rows]][:, columns]
        mean = combine_trial_responses(auc_set, decisions_set, "mean")
        best = _preferred_index(mean)
        index = np.maximum(best, 0)[:, None]
        defined = best >= 0
        peak[rows] = np.where(defined, np.take_along_axis(mean, index, axis=1)[:, 0], np.nan)
        counts = np.nansum(decisions_set, axis=-1)
        reliability[rows] = np.where(defined, np.take_along_axis(counts, index, axis=1)[:, 0], np.nan)
        position[rows] = best
    result = neuron_sets.copy()
    result["peak_mean_auc"] = peak
    result["peak_mean_position"] = position
    result["preferred_reliability"] = reliability
    return result


def add_amplitude_reliability_bins(neuron_sets, n_amplitude_bins=3, reliability_edges=(0, 2, 3, 4)):
    """Bin responsive neurons by peak amplitude and by preferred-stimulus reliability.

    ``amp_bin``: rank-based quantile bin of ``peak_mean_auc`` within fish x
    stim_set, pooled over laterality (``pd.qcut(values.rank(method="first"),
    n_amplitude_bins, labels=False)``; fish x sets with fewer finite values
    than bins get NaN). ``rel_bin``: ``pd.cut(preferred_reliability,
    reliability_edges, labels=False, include_lowest=True)``. Non-responsive rows get NaN.

    Args:
        neuron_sets (DataFrame): T0 table with ``add_set_trial_metrics`` columns.
        n_amplitude_bins (int): Amplitude bins (>= 1).
        reliability_edges (sequence): Increasing bin edges (repetition counts).

    Returns:
        DataFrame: A copy with float columns ``amp_bin`` and ``rel_bin``.

    Raises:
        ValueError: Missing columns, ``n_amplitude_bins < 1`` or non-increasing edges.
    """
    _require_columns(neuron_sets, ["fish_id", "stim_set", "responsive", "peak_mean_auc", "preferred_reliability"])
    edges = np.asarray(reliability_edges, dtype=float)
    if n_amplitude_bins < 1 or edges.size < 2 or not (np.diff(edges) > 0).all():
        raise ValueError("n_amplitude_bins must be >= 1 and reliability_edges strictly increasing (>= 2 edges).")
    responsive_rows = np.flatnonzero(neuron_sets["responsive"].to_numpy(dtype=bool))
    responsive = neuron_sets.iloc[responsive_rows]
    amp_bin = np.full(len(neuron_sets), np.nan)
    for indices in responsive.groupby(["fish_id", "stim_set"], sort=False).indices.values():
        values = responsive["peak_mean_auc"].iloc[indices].astype(float)
        if values.notna().sum() >= n_amplitude_bins:
            bins = pd.qcut(values.rank(method="first"), n_amplitude_bins, labels=False)
            amp_bin[responsive_rows[indices]] = bins.to_numpy(dtype=float)
    rel_bin = np.full(len(neuron_sets), np.nan)
    rel_bin[responsive_rows] = pd.cut(responsive["preferred_reliability"].astype(float), edges, labels=False,
                                      include_lowest=True).to_numpy(dtype=float)
    result = neuron_sets.copy()
    result["amp_bin"] = amp_bin
    result["rel_bin"] = rel_bin
    return result


def stratified_excess(neuron_sets, null_column="null_prob_selective", outcome_column="selective",
                      strata=("amp_bin", "rel_bin"), min_neurons=5):
    """Observed-minus-null selective fraction within amplitude x reliability strata.

    Among responsive rows with every stratum defined, per fish x set x stratum x
    laterality: ``n``, ``observed_fraction`` (mean of the outcome),
    ``null_fraction`` (mean of ``null_column``), ``excess``. Per fish x set:
    weighted mean over strata where both lateralities have >= ``min_neurons``
    rows of (excess_ipsi - excess_contra), weight n_ipsi * n_contra / (n_ipsi + n_contra).

    Args:
        neuron_sets (DataFrame): T0 table with ``null_column`` (``add_set_values``),
            the bool ``outcome_column`` and the strata columns.
        null_column, outcome_column (str): Null probability and observed outcome.
        strata (sequence): Stratum columns.
        min_neurons (int): Minimum rows per laterality for a stratum to count (>= 1).

    Returns:
        dict: ``strata`` (``fish_id, stim_set, <strata>, laterality, n,
        observed_fraction, null_fraction, excess``) and ``by_fish_set``
        (``fish_id, stim_set, excess_ipsi_minus_contra, n_strata_used,
        n_strata_skipped``; every fish x set of the table). Per fish:
        ``average_sets_within_fish(by_fish_set, "excess_ipsi_minus_contra")``.

    Raises:
        ValueError: Missing columns or ``min_neurons < 1``.
    """
    strata = list(strata)
    _require_columns(neuron_sets, [*_CELL_KEYS, "responsive", null_column, outcome_column, *strata])
    _check_lateralities(neuron_sets)
    if min_neurons < 1:
        raise ValueError(f"min_neurons must be >= 1, got {min_neurons}.")
    defined = neuron_sets["responsive"].to_numpy(dtype=bool) & np.isfinite(
        neuron_sets[strata].to_numpy(dtype=float)).all(axis=1)
    work = neuron_sets.loc[defined, [*_CELL_KEYS, *strata]].assign(
        _outcome=neuron_sets.loc[defined, outcome_column].to_numpy(dtype=float),
        _null=neuron_sets.loc[defined, null_column].to_numpy(dtype=float))
    groups = {key: group for key, group in work.groupby(["fish_id", "stim_set"], sort=False)}
    strata_rows, set_rows = [], []
    for fish_id, stim_set in itertools.product(_first_appearance(neuron_sets["fish_id"]),
                                               _first_appearance(neuron_sets["stim_set"])):
        differences, weights, skipped = [], [], 0
        if (fish_id, stim_set) in groups:
            for key, cell in groups[(fish_id, stim_set)].groupby(strata, sort=True):
                key = key if isinstance(key, tuple) else (key,)
                summary = {}
                for laterality in LATERALITIES:
                    rows = cell[cell["laterality"] == laterality]
                    observed = float(rows["_outcome"].mean()) if len(rows) else np.nan
                    null = float(rows["_null"].mean()) if len(rows) else np.nan
                    summary[laterality] = (len(rows), observed - null)
                    strata_rows.append({"fish_id": fish_id, "stim_set": stim_set, **dict(zip(strata, key)),
                                        "laterality": laterality, "n": len(rows), "observed_fraction": observed,
                                        "null_fraction": null, "excess": observed - null})
                (n_ipsi, excess_ipsi), (n_contra, excess_contra) = summary["ipsi"], summary["contra"]
                if n_ipsi >= min_neurons and n_contra >= min_neurons:
                    differences.append(excess_ipsi - excess_contra)
                    weights.append(n_ipsi * n_contra / (n_ipsi + n_contra))
                else:
                    skipped += 1
        value = float(np.dot(weights, differences) / np.sum(weights)) if weights else np.nan
        set_rows.append({"fish_id": fish_id, "stim_set": stim_set, "excess_ipsi_minus_contra": value,
                         "n_strata_used": len(weights), "n_strata_skipped": skipped})
    return {"strata": pd.DataFrame(strata_rows, columns=["fish_id", "stim_set", *strata, "laterality", "n",
                                                         "observed_fraction", "null_fraction", "excess"]),
            "by_fish_set": pd.DataFrame(set_rows, columns=["fish_id", "stim_set", "excess_ipsi_minus_contra",
                                                           "n_strata_used", "n_strata_skipped"])}


# ----------------------------------------------------------------------------- A4: cross-set identity

def build_cross_set_table(neuron_sets):
    """One row per neuron with its group for the ipsilateral and the contralateral set.

    Args:
        neuron_sets (DataFrame): T0 long table with two sets of opposite visual fields.

    Returns:
        DataFrame: Tensor-row order: ``fish_id, tensor_row, hemisphere, ipsi_set,
        ipsi_group_class, ipsi_n_active, contra_set, contra_group_class``.

    Raises:
        ValueError: If a neuron lacks exactly one ipsi and one contra row.
    """
    _require_columns(neuron_sets, ["fish_id", "tensor_row", "hemisphere", "stim_set", "laterality", "group_class",
                                   "n_active"])
    ipsi = neuron_sets[neuron_sets["laterality"] == "ipsi"].set_index("tensor_row")
    contra = neuron_sets[neuron_sets["laterality"] == "contra"].set_index("tensor_row")
    rows = np.unique(neuron_sets["tensor_row"].to_numpy(dtype=int))
    if (not ipsi.index.is_unique or not contra.index.is_unique or len(ipsi) != rows.size
            or len(contra) != rows.size or len(neuron_sets) != 2 * rows.size):
        raise ValueError("Each neuron needs exactly one ipsi and one contra row (two sets of opposite fields).")
    ipsi, contra = ipsi.loc[rows], contra.loc[rows]
    return pd.DataFrame({"fish_id": ipsi["fish_id"].to_numpy(), "tensor_row": rows,
                         "hemisphere": ipsi["hemisphere"].to_numpy(), "ipsi_set": ipsi["stim_set"].to_numpy(),
                         "ipsi_group_class": ipsi["group_class"].to_numpy(),
                         "ipsi_n_active": ipsi["n_active"].to_numpy(dtype=int),
                         "contra_set": contra["stim_set"].to_numpy(),
                         "contra_group_class": contra["group_class"].to_numpy()})


def _mantel_haenszel(cells):
    """Mantel-Haenszel odds ratio of (k, 4) a, b, c, d rows; inf if only the denominator is 0."""
    if len(cells) == 0:
        return np.nan
    a, b, c, d = np.asarray(cells, dtype=float).T
    n = a + b + c + d
    numerator, denominator = np.sum(a * d / n), np.sum(b * c / n)
    if denominator == 0:
        return np.inf if numerator > 0 else np.nan
    return float(numerator / denominator)


def _pooled_odds_ratio(cells, confidence):
    result = {"odds_ratio": np.nan, "ci_low": np.nan, "ci_high": np.nan, "breslow_day_p": np.nan}
    if len(cells) == 0:
        return result
    from statsmodels.stats.contingency_tables import StratifiedTable

    tables = [np.array([[a, b], [c, d]], dtype=float) for a, b, c, d in cells]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        stratified = StratifiedTable(tables)
        low, high = stratified.oddsratio_pooled_confint(alpha=1.0 - confidence)
        result.update(odds_ratio=float(stratified.oddsratio_pooled),
                      ci_low=float(low) if np.isfinite(low) else np.nan,
                      ci_high=float(high) if np.isfinite(high) else np.nan)
        if len(tables) >= 2:
            result["breslow_day_p"] = float(stratified.test_equal_odds().pvalue)
    return result


def stratified_odds_ratio(table, exposure_column, outcome_column, strata_columns, fish_column="fish_id",
                          confidence=0.95):
    """Mantel-Haenszel odds ratio of a bool outcome given a bool exposure, strata nested in fish (table T8).

    Per stratum (fish x strata columns): a = exposure & outcome, b = exposure &
    ~outcome, c = ~exposure & outcome, d = ~exposure & ~outcome; a stratum is
    ``used`` when all four margins are positive. Effect sizes only; no confirmatory p.

    Args:
        table (DataFrame): One row per neuron.
        exposure_column, outcome_column (str): Bool columns.
        strata_columns (sequence): Stratum columns (the fish column is always prepended).
        fish_column (str): Fish id column.
        confidence (float): Confidence level of the pooled interval.

    Returns:
        dict: ``per_stratum`` (strata columns, ``a, b, c, d`` int, ``used``),
        ``per_fish`` (``fish_id, odds_ratio`` (MH over the fish's used strata; inf
        if only its denominator is 0; NaN without used stratum), ``n_strata_used,
        n_neurons``), ``pooled`` (statsmodels ``StratifiedTable`` over all used
        strata: ``odds_ratio, ci_low, ci_high`` (non-finite -> NaN),
        ``breslow_day_p`` (>= 2 used strata), ``n_strata_used, n_strata_dropped``)
        and ``leave_one_fish_out`` (``fish_left_out, odds_ratio, ci_low, ci_high``).

    Raises:
        ValueError: Missing columns or non-bool exposure / outcome.
    """
    keys = [fish_column] + [column for column in strata_columns if column != fish_column]
    _require_columns(table, [*keys, exposure_column, outcome_column])
    for column in (exposure_column, outcome_column):
        if not pd.api.types.is_bool_dtype(table[column]):
            raise ValueError(f"Column {column!r} must be bool.")
    exposure = table[exposure_column].to_numpy(dtype=bool)
    outcome = table[outcome_column].to_numpy(dtype=bool)
    work = table[keys].assign(a=(exposure & outcome).astype(int), b=(exposure & ~outcome).astype(int),
                              c=(~exposure & outcome).astype(int), d=(~exposure & ~outcome).astype(int))
    per_stratum = work.groupby(keys, sort=False)[["a", "b", "c", "d"]].sum().reset_index()
    a, b, c, d = (per_stratum[k].to_numpy() for k in "abcd")
    per_stratum["used"] = (a + b > 0) & (c + d > 0) & (a + c > 0) & (b + d > 0)
    used = per_stratum[per_stratum["used"]]
    fish_order = _first_appearance(table[fish_column])
    n_neurons = table.groupby(fish_column, sort=False).size()
    per_fish = pd.DataFrame([{"fish_id": fish,
                              "odds_ratio": _mantel_haenszel(used.loc[used[fish_column] == fish, list("abcd")]
                                                             .to_numpy()),
                              "n_strata_used": int((used[fish_column] == fish).sum()),
                              "n_neurons": int(n_neurons[fish])} for fish in fish_order],
                            columns=["fish_id", "odds_ratio", "n_strata_used", "n_neurons"])
    pooled = _pooled_odds_ratio(used[list("abcd")].to_numpy(), confidence)
    pooled.update(n_strata_used=int(len(used)), n_strata_dropped=int(len(per_stratum) - len(used)))
    leave_one_out = []
    for fish in fish_order:
        others = _pooled_odds_ratio(used.loc[used[fish_column] != fish, list("abcd")].to_numpy(), confidence)
        leave_one_out.append({"fish_left_out": fish, "odds_ratio": others["odds_ratio"],
                              "ci_low": others["ci_low"], "ci_high": others["ci_high"]})
    return {"per_stratum": per_stratum, "per_fish": per_fish, "pooled": pooled,
            "leave_one_fish_out": pd.DataFrame(leave_one_out, columns=["fish_left_out", "odds_ratio", "ci_low",
                                                                       "ci_high"])}


def identity_association_by_hemisphere(cross_table, universe=("selective", "partial")):
    """Is selectivity for the ipsilateral set associated with being shared for the contralateral set?

    Per hemisphere (appearance order), among neurons whose ipsi-set group class
    is in ``universe``: exposure = ipsi selective, outcome = contra-set shared,
    strata = fish x ``ipsi_n_active`` (stimuli active for in the ipsi set).

    Args:
        cross_table (DataFrame): ``build_cross_set_table`` output.
        universe (sequence): Ipsi group classes kept.

    Returns:
        dict: ``{hemisphere: stratified_odds_ratio(...) result}`` (T8 per hemisphere).
    """
    _require_columns(cross_table, ["fish_id", "hemisphere", "ipsi_group_class", "ipsi_n_active",
                                   "contra_group_class"])
    results = {}
    for hemisphere in _first_appearance(cross_table["hemisphere"]):
        rows = cross_table[(cross_table["hemisphere"] == hemisphere).to_numpy()
                           & cross_table["ipsi_group_class"].isin(list(universe)).to_numpy()]
        table = pd.DataFrame({"fish_id": rows["fish_id"].to_numpy(),
                              "ipsi_n_active": rows["ipsi_n_active"].to_numpy(dtype=int),
                              "exposure": (rows["ipsi_group_class"] == "selective").to_numpy(dtype=bool),
                              "outcome": (rows["contra_group_class"] == "shared").to_numpy(dtype=bool)})
        results[hemisphere] = stratified_odds_ratio(table, "exposure", "outcome", ["fish_id", "ipsi_n_active"])
    return results


# ----------------------------------------------------------------------------- A5: topography

def compute_tuning_centre(responses, centre_angles):
    """Response-weighted mean stimulus angle (tuning centre).

    Args:
        responses (array-like): (..., S) responses (z*s); clipped at 0, non-finite -> 0.
        centre_angles (sequence): S stimulus centre angles (degrees).

    Returns:
        np.ndarray: (...) angle in degrees; NaN where no response is positive.

    Raises:
        ValueError: If S differs from the number of angles.
    """
    responses = np.asarray(responses, dtype=float)
    angles = np.asarray(centre_angles, dtype=float).ravel()
    if responses.shape[-1] != angles.size:
        raise ValueError(f"responses have {responses.shape[-1]} stimuli but {angles.size} angles were given.")
    positive = np.where(np.isfinite(responses), np.maximum(responses, 0.0), 0.0)
    total = positive.sum(axis=-1)
    return np.where(total > 0, (positive * angles).sum(axis=-1) / np.where(total > 0, total, 1.0), np.nan)


def add_preference_angles(neuron_sets, responses_by_set, centre_angles):
    """Add the preferred-stimulus angle and the tuning centre of every neuron and set.

    Args:
        neuron_sets (DataFrame): T0 long table.
        responses_by_set (dict): ``{stim_set: (N_tensor, S) combined responses}`` (z*s).
        centre_angles (dict): ``{stim_set: [S angles in degrees, b_position order]}``.

    Returns:
        DataFrame: A copy with ``preferred_angle_deg`` (angle of
        ``preferred_position``; NaN when -1) and ``tuning_centre_deg``.

    Raises:
        ValueError: A set missing, shapes, or tensor rows / positions out of range.
    """
    _require_columns(neuron_sets, ["tensor_row", "stim_set", "preferred_position"])
    tensor_rows = neuron_sets["tensor_row"].to_numpy(dtype=int)
    positions = neuron_sets["preferred_position"].to_numpy(dtype=int)
    stim_sets = neuron_sets["stim_set"].to_numpy(dtype=object)
    preferred_angle = np.full(len(neuron_sets), np.nan)
    centre = np.full(len(neuron_sets), np.nan)
    for stim_set in _first_appearance(stim_sets):
        if stim_set not in responses_by_set or stim_set not in centre_angles:
            raise ValueError(f"Set {stim_set!r} needs responses and centre angles.")
        angles = np.asarray(centre_angles[stim_set], dtype=float)
        responses = np.asarray(responses_by_set[stim_set], dtype=float)
        rows = stim_sets == stim_set
        if responses.ndim != 2 or responses.shape[1] != angles.size or tensor_rows[rows].max() >= responses.shape[0]:
            raise ValueError(f"Responses of set {stim_set!r} must be (N_tensor, {angles.size}); got {responses.shape}.")
        if positions[rows].max() >= angles.size:
            raise ValueError(f"preferred_position of set {stim_set!r} exceeds its {angles.size} stimuli.")
        centre[rows] = compute_tuning_centre(responses[tensor_rows[rows]], angles)
        preferred_angle[rows] = np.where(positions[rows] >= 0, angles[np.maximum(positions[rows], 0)], np.nan)
    result = neuron_sets.copy()
    result["preferred_angle_deg"] = preferred_angle
    result["tuning_centre_deg"] = centre
    return result


def _rank_correlations(value_ranks, axis_ranks, permutation):
    x = value_ranks - value_ranks.mean()
    y = axis_ranks - axis_ranks.mean()
    scale = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))
    return float(x @ y / scale), x[permutation] @ y / scale


def spearman_by_fish(table, value_column, axis_columns, rng, n_permutations=2000, min_neurons=8,
                     min_distinct_values=2):
    """Within-fish Spearman correlation of a value with position axes, with a permutation null (table T9).

    Rows with a non-finite value or axis are dropped first. For every fish (in
    first-appearance order, included or not) one permutation matrix
    ``rng.permuted(np.tile(np.arange(n), (n_permutations, 1)), axis=1)`` is
    drawn and shared by the axes; null rho = Pearson correlation of the
    permuted value ranks with the axis ranks (average ranks), ``p = (1 +
    #(|null| >= |observed|)) / (1 + P)``. The summary's ``p_mean`` uses the
    equal-fish mean of the included fish at the same permutation index.
    Benjamini-Hochberg over a fixed family is applied by the caller.

    Args:
        table (DataFrame): One subset of the long table (e.g. ipsi selective
            rows of one set); ``fish_id``, ``value_column``, ``axis_columns``.
        value_column (str): E.g. ``preferred_angle_deg`` (degrees).
        axis_columns (sequence): Position columns (micrometres), e.g. ``ap_um``.
        rng (numpy.random.Generator): Seeded by the caller.
        n_permutations (int): Permutations per fish (>= 1).
        min_neurons (int): Minimum rows for a fish to be included.
        min_distinct_values (int): Minimum distinct values for a fish to be included.

    Returns:
        dict: ``per_fish`` (``fish_id, axis, n, n_distinct_values, included,
        rho, p_permutation``; ``attrs["n_dropped"]``) and ``summary`` (``axis,
        n_included, mean_rho, n_positive, n_negative, p_mean``).

    Raises:
        ValueError: Missing columns, ``n_permutations < 1`` or ``rng`` not a Generator.
    """
    axis_columns = list(axis_columns)
    _require_columns(table, ["fish_id", value_column, *axis_columns])
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}.")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator.")
    values = table[value_column].to_numpy(dtype=float)
    axes = table[axis_columns].to_numpy(dtype=float)
    keep = np.isfinite(values) & np.isfinite(axes).all(axis=1)
    fish_ids = table["fish_id"].to_numpy(dtype=object)
    rows, observed, nulls = [], {axis: [] for axis in axis_columns}, {axis: [] for axis in axis_columns}
    for fish in _first_appearance(fish_ids):
        in_fish = keep & (fish_ids == fish)
        fish_values, fish_axes = values[in_fish], axes[in_fish]
        n = int(in_fish.sum())
        permutation = rng.permuted(np.tile(np.arange(n), (n_permutations, 1)), axis=1)
        n_distinct = int(np.unique(fish_values).size)
        for j, axis in enumerate(axis_columns):
            included = (n >= min_neurons and n_distinct >= min_distinct_values
                        and np.unique(fish_axes[:, j]).size > 1)
            rho = p_value = np.nan
            if included:
                rho = float(stats.spearmanr(fish_values, fish_axes[:, j]).statistic)
                obs, null = _rank_correlations(stats.rankdata(fish_values), stats.rankdata(fish_axes[:, j]),
                                               permutation)
                p_value = float((1 + np.sum(np.abs(null) >= abs(obs) - _TOLERANCE)) / (1 + n_permutations))
                observed[axis].append((rho, obs))
                nulls[axis].append(null)
            rows.append({"fish_id": fish, "axis": axis, "n": n, "n_distinct_values": n_distinct,
                         "included": bool(included), "rho": rho, "p_permutation": p_value})
    per_fish = pd.DataFrame(rows, columns=["fish_id", "axis", "n", "n_distinct_values", "included", "rho",
                                           "p_permutation"])
    per_fish.attrs = {"n_dropped": int((~keep).sum())}
    summary = []
    for axis in axis_columns:
        rhos = np.array([pair[0] for pair in observed[axis]])
        p_mean = mean_rho = np.nan
        if rhos.size:
            mean_rho = float(rhos.mean())
            observed_mean = np.mean([pair[1] for pair in observed[axis]])
            null_mean = np.mean(nulls[axis], axis=0)
            p_mean = float((1 + np.sum(np.abs(null_mean) >= abs(observed_mean) - _TOLERANCE)) / (1 + n_permutations))
        summary.append({"axis": axis, "n_included": int(rhos.size), "mean_rho": mean_rho,
                        "n_positive": int((rhos > 0).sum()), "n_negative": int((rhos < 0).sum()), "p_mean": p_mean})
    return {"per_fish": per_fish, "summary": pd.DataFrame(summary, columns=["axis", "n_included", "mean_rho",
                                                                            "n_positive", "n_negative", "p_mean"])}


# ----------------------------------------------------------------------------- orchestration per stimulus set

def run_shuffle_nulls(auc, decisions, set_columns, row_fish, hemisphere, set_visual_field, rule, rng,
                      n_permutations, n_secondary_permutations=0):
    """``stimulus_label_shuffle_null`` for every stimulus set, stratified by laterality.

    Args:
        auc, decisions (array-like): (N, S_all, R) tensor (``build_trial_response_tensor_all_fish``).
        set_columns (dict): ``set_stimulus_columns`` output.
        row_fish (array-like): (N,) fish id per tensor row.
        hemisphere (array-like): (N,) ``"left"``, ``"right"`` or NaN per tensor row.
        set_visual_field (dict): ``{stim_set: "left" or "right"}``.
        rule (dict): ``make_group_rule`` output.
        rng (numpy.random.Generator): Seeded by the caller; sets draw in ``set_columns`` order.
        n_permutations (int): Permutations per set.
        n_secondary_permutations (int): As ``stimulus_label_shuffle_null``.

    Returns:
        dict: ``{stim_set: stimulus_label_shuffle_null(...) result}``; strata are
        ``"ipsi"``, ``"contra"`` and ``"unplaced"`` (no hemisphere).

    Raises:
        ValueError: A set without visual field, or the errors of the null.
    """
    auc, decisions = _trial_arrays(auc, decisions, ndim=3)
    row_fish = np.asarray(row_fish, dtype=object)
    hemisphere = np.asarray(hemisphere, dtype=object)
    n_fish = len(_first_appearance(row_fish))
    nulls = {}
    for stim_set, columns in set_columns.items():
        if stim_set not in set_visual_field:
            raise ValueError(f"set_visual_field has no field for set {stim_set!r}.")
        placed = np.array([not pd.isna(value) for value in hemisphere])
        stratum = np.where(placed, np.where(hemisphere == set_visual_field[stim_set], "ipsi", "contra"), None)
        permutations = draw_within_repetition_permutations(rng, n_fish, n_permutations, len(columns), auc.shape[-1])
        nulls[stim_set] = stimulus_label_shuffle_null(auc[:, columns], decisions[:, columns], row_fish, stratum,
                                                      rule, permutations,
                                                      n_secondary_permutations=n_secondary_permutations)
    return nulls


def observed_vs_null_selective(nulls):
    """Observed selective count versus its shuffle-null distribution, per fish x set x laterality.

    Args:
        nulls (dict): ``run_shuffle_nulls`` output.

    Returns:
        DataFrame: ``stim_set`` plus the ``summarize_null_counts`` columns
        (``fish_id, stratum, observed, null_mean, null_q025, null_q975, p_count,
        excess, n_permutations``) for every cell of each null grid.
    """
    tables = []
    for stim_set, null in nulls.items():
        neuron = null["neuron"]
        observed = (neuron.assign(n_selective=(neuron["observed_group_class"] == "selective").astype(int))
                    .groupby(["fish_id", "stratum"], sort=False)["n_selective"].sum().reset_index())
        grid = null["null_counts"][["fish_id", "stratum"]].drop_duplicates()
        observed = grid.merge(observed, on=["fish_id", "stratum"], how="left").fillna({"n_selective": 0})
        tables.append(summarize_null_counts(null["null_counts"], observed).assign(stim_set=stim_set))
    return pd.concat(tables, ignore_index=True)


def add_held_out_selectivity(neuron_sets, auc, decisions, set_columns, method, nulls=None):
    """Add the held-out selectivity contrast (P2) per neuron and set.

    Args:
        neuron_sets (DataFrame): T0 long table.
        auc, decisions (array-like): (N, S_all, R) tensor.
        set_columns (dict): ``set_stimulus_columns`` output.
        method (str): ``"mean"``, ``"median"`` or ``"mean_x_reliability"``.
        nulls (dict or None): ``run_shuffle_nulls`` output with secondary
            permutations; adds the null mean and the null-corrected value.

    Returns:
        DataFrame: A copy with ``cv_contrast`` and, with ``nulls``,
        ``null_mean_cv_contrast`` and ``cv_excess = cv_contrast - null_mean_cv_contrast``.
    """
    auc, decisions = _trial_arrays(auc, decisions, ndim=3)
    values = {s: cross_validated_selectivity(auc[:, c], decisions[:, c], method)["cv_contrast"]
              for s, c in set_columns.items()}
    result = add_set_values(neuron_sets, values, "cv_contrast", auc.shape[0])
    if nulls is not None:
        null_means = {s: nulls[s]["neuron"]["null_mean_cv_contrast"].to_numpy() for s in set_columns}
        result = add_set_values(result, null_means, "null_mean_cv_contrast", auc.shape[0])
        result["cv_excess"] = result["cv_contrast"] - result["null_mean_cv_contrast"]
    return result


def split_half_versus_null(neuron_sets, auc, decisions, set_columns, method, nulls):
    """Split-half preference consistency of selective neurons versus the selection-matched null (table T5).

    Args:
        neuron_sets (DataFrame): T0 long table built with the same method as ``nulls``.
        auc, decisions (array-like): (N, S_all, R) tensor.
        set_columns (dict): ``set_stimulus_columns`` output.
        method (str): Response method of the groups.
        nulls (dict): ``run_shuffle_nulls`` output with secondary permutations.

    Returns:
        DataFrame: ``consistency_vs_selection_null`` output (placed neurons only).
    """
    auc, decisions = _trial_arrays(auc, decisions, ndim=3)
    values = {s: split_half_preference_consistency(auc[:, c], decisions[:, c], method)["consistency"]
              for s, c in set_columns.items()}
    with_values = add_set_values(neuron_sets, values, "consistency", auc.shape[0])
    observed = mean_by_laterality(with_values, "consistency", "selective")
    null = pd.concat([nulls[s]["selected_null_consistency"].assign(stim_set=s) for s in set_columns])
    null = null.rename(columns={"stratum": "laterality"})
    return consistency_vs_selection_null(observed, null[null["laterality"] != UNPLACED_STRATUM])


def keep_included_sets(neuron_sets, inclusion):
    """Keep only the rows of fish x sets that pass the cohort rule.

    Args:
        neuron_sets (DataFrame): T0 long table (``fish_id``, ``stim_set``).
        inclusion (DataFrame): ``several_fish_selection.stimulus_set_inclusion`` output.

    Returns:
        DataFrame: The included rows (same columns and order); ``attrs`` keep
        ``n_no_hemisphere`` and add ``excluded_sets`` (list of (fish_id, stim_set)).
    """
    _require_columns(neuron_sets, ["fish_id", "stim_set"])
    _require_columns(inclusion, ["fish_id", "stim_set", "included"], "inclusion")
    included = set(map(tuple, inclusion.loc[inclusion["included"], ["fish_id", "stim_set"]].to_numpy()))
    keys = list(zip(neuron_sets["fish_id"], neuron_sets["stim_set"]))
    kept = neuron_sets[[key in included for key in keys]].reset_index(drop=True)
    kept.attrs = {**neuron_sets.attrs, "excluded_sets": sorted({key for key in keys if key not in included})}
    return kept
