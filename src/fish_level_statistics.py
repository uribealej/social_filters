"""Fish-level summaries of per-fish effects.

Fish are the unit of inference: each outcome is one value per fish (for
example an ipsilateral-minus-contralateral contrast), and every test here acts
on those per-fish values. With few fish the exact sign-flip p-values have a
floor (with 5 fish: one-sided >= 1/32, two-sided >= 1/16), so p-values are
descriptive and results are worded "consistent in k/n fish".
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.static_flicker_analysis import _exact_sign_flip_pvalue, _holm_adjust

SIGN_FLIP_ALTERNATIVES = ("two-sided", "greater", "less")
MAX_SIGN_FLIP_VALUES = 20
_ONE_SIDED_TOLERANCE = 1e-12


def _finite(values):
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values)]


def sign_flip_test(values, alternative="two-sided"):
    """
    Exact sign-flip test of a zero mean over all 2**n sign patterns.

    Parameters
    ----------
    values : array-like
        Per-fish values (any unit); NaN values are dropped.
    alternative : {"two-sided", "greater", "less"}
        ``"greater"``: P(null mean >= observed mean); ``"less"``: P(null mean
        <= observed mean); ``"two-sided"``: P(|null mean| >= |observed mean|)
        (``static_flicker_analysis._exact_sign_flip_pvalue``). One-sided
        comparisons use a tolerance of 1e-12.

    Returns
    -------
    float
        Exact p-value; NaN when no value is finite.

    Raises
    ------
    ValueError
        For an unknown alternative or more than 20 finite values.
    """
    if alternative not in SIGN_FLIP_ALTERNATIVES:
        raise ValueError(f"alternative must be one of {SIGN_FLIP_ALTERNATIVES}, got {alternative!r}.")
    values = _finite(values)
    if values.size > MAX_SIGN_FLIP_VALUES:
        raise ValueError(f"Exact sign flipping supports at most {MAX_SIGN_FLIP_VALUES} values, got {values.size}.")
    if values.size == 0:
        return np.nan
    if alternative == "two-sided":
        return float(_exact_sign_flip_pvalue(values))
    null_sums = np.zeros(1)
    for value in values:
        null_sums = np.concatenate([null_sums + value, null_sums - value])
    null_means = null_sums / values.size
    observed = float(np.mean(values))
    if alternative == "greater":
        return float(np.mean(null_means >= observed - _ONE_SIDED_TOLERANCE))
    return float(np.mean(null_means <= observed + _ONE_SIDED_TOLERANCE))


def t_interval(values, confidence=0.95):
    """
    Student-t confidence interval of the mean of the finite values.

    Parameters
    ----------
    values : array-like
        Per-fish values; NaN dropped.
    confidence : float
        Coverage in (0, 1).

    Returns
    -------
    tuple of float
        ``(low, high)`` = mean -/+ t(n - 1) * sd(ddof 1) / sqrt(n), in the
        unit of ``values``; ``(nan, nan)`` with fewer than two finite values.

    Raises
    ------
    ValueError
        If ``confidence`` is not in (0, 1).
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    values = _finite(values)
    if values.size < 2:
        return (np.nan, np.nan)
    half_width = stats.t.ppf(0.5 + confidence / 2.0, values.size - 1) * np.std(values, ddof=1) / np.sqrt(values.size)
    mean = float(np.mean(values))
    return (float(mean - half_width), float(mean + half_width))


def leave_one_fish_out_means(fish_values):
    """
    Mean of the other fish, leaving out each fish in turn.

    Parameters
    ----------
    fish_values : pandas.Series
        One value per fish, indexed by fish ID; NaN fish are dropped first.

    Returns
    -------
    pandas.Series
        Float, indexed by the left-out fish (input order); empty with fewer
        than two finite fish.
    """
    values = pd.Series(fish_values, dtype=float).dropna()
    if len(values) < 2:
        return pd.Series(dtype=float, name="leave_one_fish_out_mean")
    means = (values.sum() - values) / (len(values) - 1)
    return means.rename("leave_one_fish_out_mean")


def holm_adjust(p_values):
    """
    Holm step-down adjusted p-values over the finite values.

    Parameters
    ----------
    p_values : array-like
        P-values; NaN stays NaN and is not counted.

    Returns
    -------
    np.ndarray
        Adjusted p-values (capped at 1) in the input order.
    """
    return _holm_adjust(p_values)


def benjamini_hochberg(p_values):
    """
    Benjamini-Hochberg step-up adjusted p-values (false discovery rate).

    Adjusted p of rank i (of m finite values) = min over ranks k >= i of
    p_(k) * m / k, capped at 1.

    Parameters
    ----------
    p_values : array-like
        P-values; NaN stays NaN and is not counted in m.

    Returns
    -------
    np.ndarray
        Adjusted p-values in the input order.
    """
    values = np.asarray(p_values, dtype=float).ravel()
    adjusted = np.full(values.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return adjusted
    order = finite[np.argsort(values[finite], kind="stable")]
    ranks = np.arange(1, order.size + 1)
    scaled = values[order] * order.size / ranks
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return adjusted


def _summarize_outcome(outcome, sign, values, fish_ids, confidence):
    finite = values[np.isfinite(values)]
    lofo = leave_one_fish_out_means(pd.Series(values, index=fish_ids))
    ci_low, ci_high = t_interval(finite, confidence)
    return {
        "outcome": outcome,
        "expected_sign": sign,
        "n_fish": int(finite.size),
        "n_missing": int(values.size - finite.size),
        "n_expected_direction": int(np.sum(np.sign(finite) == sign)),
        "mean": float(np.mean(finite)) if finite.size else np.nan,
        "sd": float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_expected": sign_flip_test(finite, "greater" if sign > 0 else "less"),
        "p_two_sided": sign_flip_test(finite, "two-sided"),
        "lofo_min": float(lofo.min()) if len(lofo) else np.nan,
        "lofo_max": float(lofo.max()) if len(lofo) else np.nan,
    }


def summarize_fish_level_effects(fish_values, expected_signs, confidence=0.95):
    """
    Summarize per-fish values of one or more outcomes.

    Parameters
    ----------
    fish_values : pandas.DataFrame
        Long table with ``outcome`` (str), ``fish_id`` and ``value`` (float,
        NaN allowed), one row per outcome and fish; extra columns are carried
        into ``per_fish``.
    expected_signs : dict
        Outcome -> expected direction, +1 or -1.
    confidence : float
        Coverage of the t-interval.

    Returns
    -------
    dict
        ``per_fish``: the input rows with ``expected_sign`` and
        ``in_expected_direction`` (sign(value) == expected sign; zero and NaN
        are False) after ``outcome, fish_id, value``.
        ``summary``: one row per outcome (input order) with ``outcome,
        expected_sign, n_fish`` (finite), ``n_missing`` (NaN),
        ``n_expected_direction, mean, sd`` (ddof 1), ``ci_low, ci_high``
        (``t_interval``), ``p_expected`` (one-sided sign-flip in the expected
        direction), ``p_two_sided, p_expected_holm`` (Holm over the outcomes
        of this call), ``lofo_min, lofo_max`` (``leave_one_fish_out_means``).

    Raises
    ------
    ValueError
        Missing columns; an outcome without an expected sign; a sign other
        than +1/-1; duplicate (outcome, fish_id) rows.
    """
    table = pd.DataFrame(fish_values)
    missing = [column for column in ("outcome", "fish_id", "value") if column not in table.columns]
    if missing:
        raise ValueError(f"fish_values is missing columns {missing}.")
    outcomes = list(pd.unique(table["outcome"]))
    signs = {}
    for outcome in outcomes:
        if outcome not in expected_signs:
            raise ValueError(f"Outcome {outcome!r} has no expected sign.")
        sign = expected_signs[outcome]
        if sign not in (1, -1):
            raise ValueError(f"Expected sign of {outcome!r} must be +1 or -1, got {sign!r}.")
        signs[outcome] = int(sign)
    duplicated = table.duplicated(["outcome", "fish_id"])
    if duplicated.any():
        raise ValueError(f"Duplicate (outcome, fish_id) rows: {table.loc[duplicated, ['outcome', 'fish_id']].values.tolist()}.")

    values = table["value"].to_numpy(dtype=float)
    expected = table["outcome"].map(signs).to_numpy(dtype=int)
    carried = [column for column in table.columns if column not in ("outcome", "fish_id", "value")]
    per_fish = table[["outcome", "fish_id", "value"]].reset_index(drop=True)
    per_fish["value"] = values
    per_fish["expected_sign"] = expected
    per_fish["in_expected_direction"] = np.isfinite(values) & (np.sign(values) == expected)
    per_fish = pd.concat([per_fish, table[carried].reset_index(drop=True)], axis=1)

    rows = []
    for outcome in outcomes:
        mask = (table["outcome"] == outcome).to_numpy()
        rows.append(_summarize_outcome(outcome, signs[outcome], values[mask],
                                       table["fish_id"].to_numpy()[mask], confidence))
    summary = pd.DataFrame(rows)
    summary.insert(summary.columns.get_loc("p_two_sided") + 1, "p_expected_holm",
                   holm_adjust(summary["p_expected"].to_numpy(dtype=float)))
    return {"per_fish": per_fish, "summary": summary}
