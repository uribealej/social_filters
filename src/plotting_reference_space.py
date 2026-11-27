"""Figures of analysed neurons in the common reference brain, in brain axes.

Inputs come from ``reference_space``: a table with one row per kept neuron
(``ml_um``, ``ap_um``, ``z_ref_um`` from ``add_midline_coordinates`` plus bool
label columns) and the reference anatomy resampled onto the same frame
(``resample_reference_to_frame``). Views:

- ``"top"``: medio-lateral (fish's left on the left) by antero-posterior (anterior up),
  maximum projection over depth;
- ``"front"``: medio-lateral by depth (depth increasing downwards), projection over ap;
- ``"side"``: antero-posterior (anterior right) by depth, projection over ml.

``plot_midline_calibration`` shows the unrotated reference with the hand-picked
midline, to check the frame before using it.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1 import make_axes_locatable

from src.reference_space import FRAME_COLUMNS

VIEW_SPECS = {
    # horizontal axis, vertical axis, projected axis, vertical axis increasing upwards
    "top": ("ml", "ap", "z", True),
    "front": ("ml", "z", "ap", False),
    "side": ("ap", "z", "ml", False),
}
VIEW_NAMES = {"top": "top", "front": "front", "side": "side"}
AXIS_LABELS = {"ml": "medio-lateral (µm), right +", "ap": "antero-posterior (µm), anterior +", "z": "depth z (µm)",
               "x": "x (µm)", "y": "y (µm)"}
RESAMPLED_AXIS = {"z": 0, "ap": 1, "ml": 2}  # numpy axis of each frame axis in the resampled volume
DEFAULT_KEPT_STYLE = {"s": 1.0, "color": "0.85", "alpha": 0.6}  # all kept neurons: light context
DEFAULT_ACTIVE_STYLE = {"s": 2.0, "alpha": 0.85}
HEMISPHERE_ORDER = ("left", "right")


def frame_limits_um(table, margin_um=15.0):
    """Bounding box of the placed neurons in the midline frame, plus a margin.

    Args:
        table (DataFrame): Rows with ``ml_um``, ``ap_um`` and ``z_ref_um``.
        margin_um (float): Margin on both sides (micrometres).

    Returns:
        dict: ``{"ml": (low, high), "ap": ..., "z": ...}`` in micrometres.
    """
    limits = {axis: (float(table[column].min()) - margin_um, float(table[column].max()) + margin_um)
              for axis, column in FRAME_COLUMNS.items()}
    return limits


def frame_projection(resampled, view, limits_um, clip_percentiles=(1, 99.5)):
    """Maximum projection of the resampled anatomy for one view, scaled to 0-1.

    Only the slab inside ``limits_um`` along the projected axis is used.

    Args:
        resampled (dict): ``reference_space.resample_reference_to_frame`` output.
        view (str): ``"top"``, ``"front"`` or ``"side"``.
        limits_um (dict): Per-axis (low, high) micrometres.
        clip_percentiles (tuple): Intensity percentiles mapped to 0 and 1.

    Returns:
        dict: ``image`` (rows follow the vertical axis, ascending) and ``extent``
        (left, right, bottom, top) for ``imshow(origin="lower")``.
    """
    horizontal, vertical, projected, _ = VIEW_SPECS[view]
    coordinates = {"ml": resampled["ml_um"], "ap": resampled["ap_um"], "z": resampled["z_um"]}
    low, high = limits_um[projected]
    keep = (coordinates[projected] >= low) & (coordinates[projected] <= high)
    slab = np.compress(keep, resampled["volume"], axis=RESAMPLED_AXIS[projected])
    projection = slab.max(axis=RESAMPLED_AXIS[projected]).astype(float)
    if RESAMPLED_AXIS[horizontal] < RESAMPLED_AXIS[vertical]:  # rows must follow the vertical axis
        projection = projection.T
    low_value, high_value = np.percentile(projection, clip_percentiles)
    image = np.clip((projection - low_value) / max(high_value - low_value, 1e-9), 0, 1)
    h_values, v_values = coordinates[horizontal], coordinates[vertical]
    extent = (h_values[0], h_values[-1], v_values[0], v_values[-1])
    return {"image": image, "extent": extent}


def _set_view_limits(axis, view, limits_um):
    """Apply the view's display range; depth increases downwards, anterior points up."""
    horizontal, vertical, _, upwards = VIEW_SPECS[view]
    axis.set_xlim(limits_um[horizontal])
    axis.set_ylim(limits_um[vertical] if upwards else limits_um[vertical][::-1])
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])


def _draw_background(axis, projection, background_cmap, background_brightness):
    """Draw the anatomy, dimmed so dots stay readable (vmax > 1 darkens it)."""
    axis.imshow(projection["image"], cmap=background_cmap, extent=projection["extent"], origin="lower",
                interpolation="nearest", vmin=0, vmax=1 / max(background_brightness, 1e-3))


def _scatter_view(axis, table, view, **style):
    """Scatter neurons at their frame coordinates for one view."""
    horizontal, vertical, _, _ = VIEW_SPECS[view]
    axis.scatter(table[FRAME_COLUMNS[horizontal]], table[FRAME_COLUMNS[vertical]], linewidths=0, **style)


def _draw_midline(axis, view, limits_um, color="white", line_width=0.6):
    """Dashed midline (ml = 0) on views that show the medio-lateral axis."""
    horizontal, vertical, _, _ = VIEW_SPECS[view]
    if horizontal == "ml":
        axis.plot([0, 0], limits_um[vertical], color=color, linestyle="--", linewidth=line_width)


def _add_scale_bar(axis, view, limits_um, length_um, color="white", font_size=6):
    """Horizontal scale bar in the lower-left corner of a map panel."""
    horizontal, vertical, _, upwards = VIEW_SPECS[view]
    (h_low, h_high), (v_low, v_high) = limits_um[horizontal], limits_um[vertical]
    x0 = h_low + 0.06 * (h_high - h_low)
    y0 = v_low + 0.08 * (v_high - v_low) if upwards else v_high - 0.08 * (v_high - v_low)
    axis.plot([x0, x0 + length_um], [y0, y0], color=color, linewidth=1.5, solid_capstyle="butt")
    axis.text(x0 + length_um / 2, y0, f"{length_um:g} µm\n", color=color, ha="center", va="bottom" if upwards else "top",
              fontsize=font_size, linespacing=0.6)


def _view_heights(views, limits_um):
    """Panel height ratios so every view shares one micrometre scale."""
    return [np.ptp(limits_um[VIEW_SPECS[view][1]]) for view in views]


def plot_stimulus_maps(table, labels, colors, resampled, views=("top", "front"), limits_um=None, figsize=(7, 4),
                       font_size=7, kept_style=None, active_style=None, titles=None, background_cmap="gray",
                       background_brightness=0.55, scale_bar_um=50.0, show_midline=True, clip_percentiles=(1, 99.5)):
    """One column per label, one row per view: where each label's neurons lie.

    All kept neurons are drawn as light context, the label's active neurons on
    top in its colour.

    Args:
        table (DataFrame): Frame coordinates plus one bool column per label.
        labels (sequence): Label columns, one panel column each.
        colors (dict): Label to colour.
        resampled (dict): Reference anatomy in the frame (``resample_reference_to_frame``).
        views (sequence): Rows, any of ``"top"``, ``"front"``, ``"side"``.
        limits_um (dict or None): Per-axis display range; None fits the neurons.
        figsize (tuple): Figure size in inches.
        font_size (float): Font size in points.
        kept_style, active_style (dict or None): Scatter styles; ``kept_style={}`` hides context.
        titles (dict or None): Label to panel title.
        background_cmap (str): Colormap of the anatomy.
        background_brightness (float): 0-1; lower values dim the anatomy.
        scale_bar_um (float or None): Scale-bar length on the first panel.
        show_midline (bool): Dashed line at ml = 0.
        clip_percentiles (tuple): Anatomy contrast range.

    Returns:
        dict: ``figure``, ``axes`` (views by labels) and ``counts`` (label to n drawn).
    """
    placed = table.dropna(subset=list(FRAME_COLUMNS.values()))
    limits_um = limits_um or frame_limits_um(placed)
    kept_style = DEFAULT_KEPT_STYLE if kept_style is None else kept_style
    active_style = active_style or DEFAULT_ACTIVE_STYLE
    titles = titles or {}
    projections = {view: frame_projection(resampled, view, limits_um, clip_percentiles) for view in views}
    counts = {}
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(len(views), len(labels), figsize=figsize, squeeze=False,
                                    gridspec_kw={"height_ratios": _view_heights(views, limits_um)}, layout="compressed")
        for column, label in enumerate(labels):
            active = placed.loc[placed[label].astype(bool)]
            counts[label] = len(active)
            for row, view in enumerate(views):
                axis = axes[row, column]
                _draw_background(axis, projections[view], background_cmap, background_brightness)
                if kept_style:
                    _scatter_view(axis, placed, view, **kept_style)
                _scatter_view(axis, active, view, color=colors.get(label, "C0"), **active_style)
                if show_midline:
                    _draw_midline(axis, view, limits_um)
                _set_view_limits(axis, view, limits_um)
            axes[0, column].set_title(f"{titles.get(label, label)} (n={counts[label]})", fontsize=font_size)
        for row, view in enumerate(views):
            axes[row, 0].set_ylabel(VIEW_NAMES[view], fontsize=font_size)
        if scale_bar_um:
            _add_scale_bar(axes[0, 0], views[0], limits_um, scale_bar_um, font_size=font_size * 0.85)
    return {"figure": figure, "axes": axes, "counts": counts}


def plot_category_maps(table, category_columns, category_order, colors, resampled, views=("top", "front"),
                       limits_um=None, figsize=(7, 4), font_size=7, kept_style=None, active_style=None,
                       titles=None, background_cmap="gray", background_brightness=0.55, scale_bar_um=50.0,
                       show_midline=True, clip_percentiles=(1, 99.5)):
    """Several labels merged in one panel: each neuron coloured by its category.

    Typical use: one column for the left flicker positions and one for the right,
    each neuron coloured by the single position it responds to (or "multiple").
    Categories are drawn in ``category_order`` (later ones on top).

    Args:
        table (DataFrame): Frame coordinates plus the category columns.
        category_columns (dict): Column title to category column name (one panel column each).
        category_order (dict): Same keys; categories to draw, in drawing and legend order.
        colors (dict): Category to colour.
        resampled (dict): Reference anatomy in the frame.
        views, limits_um, figsize, font_size, kept_style, active_style, background_cmap,
        background_brightness, scale_bar_um, show_midline, clip_percentiles: As ``plot_stimulus_maps``.
        titles (dict or None): Category to legend text.

    Returns:
        dict: ``figure``, ``axes`` (views by columns) and ``counts`` (DataFrame,
        neurons per column and category).
    """
    placed = table.dropna(subset=list(FRAME_COLUMNS.values()))
    limits_um = limits_um or frame_limits_um(placed)
    kept_style = DEFAULT_KEPT_STYLE if kept_style is None else kept_style
    active_style = active_style or DEFAULT_ACTIVE_STYLE
    titles = titles or {}
    projections = {view: frame_projection(resampled, view, limits_um, clip_percentiles) for view in views}
    counts = {}
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(len(views), len(category_columns), figsize=figsize, squeeze=False,
                                    gridspec_kw={"height_ratios": _view_heights(views, limits_um)}, layout="compressed")
        for column, (panel_title, category_column) in enumerate(category_columns.items()):
            for row, view in enumerate(views):
                axis = axes[row, column]
                _draw_background(axis, projections[view], background_cmap, background_brightness)
                if kept_style:
                    _scatter_view(axis, placed, view, **kept_style)
                for category in category_order[panel_title]:
                    members = placed.loc[placed[category_column] == category]
                    counts[(panel_title, category)] = len(members)
                    _scatter_view(axis, members, view, color=colors.get(category, "C0"),
                                  label=f"{titles.get(category, category)} (n={len(members)})" if row == 0 else None,
                                  **active_style)
                if show_midline:
                    _draw_midline(axis, view, limits_um)
                _set_view_limits(axis, view, limits_um)
            axes[0, column].set_title(panel_title, fontsize=font_size)
            axes[-1, column].legend(*axes[0, column].get_legend_handles_labels(), loc="upper center",
                                    bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=font_size * 0.85,
                                    markerscale=2.5, handletextpad=0.2, columnspacing=0.8)
        for row, view in enumerate(views):
            axes[row, 0].set_ylabel(VIEW_NAMES[view], fontsize=font_size)
        if scale_bar_um:
            _add_scale_bar(axes[0, 0], views[0], limits_um, scale_bar_um, font_size=font_size * 0.85)
    count_table = pd.Series(counts).rename_axis(["panel", "category"]).unstack("panel")
    return {"figure": figure, "axes": axes, "counts": count_table}


def _draw_marginal(axis, profiles, axis_name, labels, colors, value, orientation, show_kept, kept_color, line_width):
    """Density (or fraction) curves of each label along one axis, on a marginal axis.

    ``orientation="horizontal"``: position on x (above a map); ``"vertical"``:
    position on y (right of a map).
    """
    axis_rows = profiles[profiles["axis"] == axis_name]
    curves = ([("kept", kept_color, True)] if show_kept and value == "density" else []) + [(label, colors.get(label, "C0"), False) for label in labels]
    peak = 0.0
    for label, color, filled in curves:
        curve = axis_rows[axis_rows["label"] == label]
        if curve.empty:
            continue
        positions, values = curve["position_um"].to_numpy(), curve[value].to_numpy()
        peak = max(peak, float(np.nanmax(values)) if np.isfinite(values).any() else 0.0)
        if orientation == "horizontal":
            if filled:
                axis.fill_between(positions, values, color=color, linewidth=0)
            else:
                axis.plot(positions, values, color=color, linewidth=line_width)
        elif filled:
            axis.fill_betweenx(positions, values, color=color, linewidth=0)
        else:
            axis.plot(values, positions, color=color, linewidth=line_width)
    # Set the value range once, after all curves, so the tallest curve fits.
    value_limits = (0, peak * 1.05 if peak > 0 else 1)
    if orientation == "horizontal":
        axis.set_ylim(value_limits)
    else:
        axis.set_xlim(value_limits)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    if orientation == "horizontal":
        axis.spines["bottom"].set_visible(True)
    else:
        axis.spines["left"].set_visible(True)


def plot_maps_with_marginals(table, labels, colors, resampled, profiles, views=("top", "front"), value="density",
                             limits_um=None, figsize=(4, 5), font_size=7, kept_style=None, active_style=None,
                             titles=None, title=None, background_cmap="gray", background_brightness=0.55,
                             scale_bar_um=50.0, show_midline=True, marginal_size="22%", show_kept_marginal=True,
                             kept_color="0.75", line_width=1.0, clip_percentiles=(1, 99.5)):
    """Several labels in one map per view, with their distributions along the edges.

    The first view gets a curve panel above it (its horizontal axis); every view
    gets one on its right (its vertical axis). Curves come from
    ``reference_space.build_axis_profiles`` on the same frame axes (ml, ap, z):
    ``value="density"`` draws each label's unit-area distribution with all kept
    neurons as a grey reference; ``"fraction"`` draws the share of kept neurons
    carrying each label. Curves share the map's micrometre axis exactly.

    Args:
        table (DataFrame): Frame coordinates plus one bool column per label.
        labels (sequence): Bool label columns, drawn in this order (later on top).
        colors (dict): Label to colour.
        resampled (dict): Reference anatomy in the frame (``resample_reference_to_frame``).
        profiles (DataFrame): ``build_axis_profiles`` output for these labels (axes ml, ap, z).
        views (sequence): Map rows, any of ``"top"``, ``"front"``, ``"side"``.
        value (str): ``"density"`` or ``"fraction"`` for the edge curves.
        limits_um (dict or None): Per-axis display range; None fits the neurons.
        figsize (tuple): Figure size in inches.
        font_size (float): Font size in points.
        kept_style, active_style (dict or None): Scatter styles; ``kept_style={}`` hides context dots.
        titles (dict or None): Label to legend text.
        title (str or None): Figure title.
        background_cmap (str): Colormap of the anatomy.
        background_brightness (float): 0-1; lower values dim the anatomy.
        scale_bar_um (float or None): Scale-bar length on the first map.
        show_midline (bool): Dashed line at ml = 0.
        marginal_size (str): Edge-panel size relative to its map, e.g. ``"22%"``.
        show_kept_marginal (bool): Grey kept-neuron density on the edges (density only).
        kept_color (str): Colour of that reference.
        line_width (float): Curve width in points.
        clip_percentiles (tuple): Anatomy contrast range.

    Returns:
        dict: ``figure``, ``axes`` (maps), ``marginal_axes`` (dict view -> list) and
        ``counts`` (label to neurons drawn).
    """
    if value not in {"density", "fraction"}:
        raise ValueError("value must be 'density' or 'fraction'.")
    placed = table.dropna(subset=list(FRAME_COLUMNS.values()))
    limits_um = limits_um or frame_limits_um(placed)
    kept_style = DEFAULT_KEPT_STYLE if kept_style is None else kept_style
    active_style = active_style or DEFAULT_ACTIVE_STYLE
    titles = titles or {}
    counts = {label: int(placed[label].astype(bool).sum()) for label in labels}
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(len(views), 1, figsize=figsize, squeeze=False,
                                    gridspec_kw={"height_ratios": _view_heights(views, limits_um)})
        marginal_axes = {}
        for row, view in enumerate(views):
            axis = axes[row, 0]
            horizontal, vertical, _, _ = VIEW_SPECS[view]
            _draw_background(axis, frame_projection(resampled, view, limits_um, clip_percentiles),
                             background_cmap, background_brightness)
            if kept_style:
                _scatter_view(axis, placed, view, **kept_style)
            for label in labels:
                _scatter_view(axis, placed.loc[placed[label].astype(bool)], view, color=colors.get(label, "C0"),
                              label=f"{titles.get(label, label)} (n={counts[label]})" if row == 0 else None, **active_style)
            if show_midline:
                _draw_midline(axis, view, limits_um)
            _set_view_limits(axis, view, limits_um)
            axis.set_ylabel(VIEW_NAMES[view], fontsize=font_size)
            divider = make_axes_locatable(axis)
            marginal_axes[view] = []
            if row == 0:  # curve along the horizontal axis, above the first map
                top = divider.append_axes("top", size=marginal_size, pad=0.03, sharex=axis)
                _draw_marginal(top, profiles, horizontal, labels, colors, value, "horizontal",
                               show_kept_marginal, kept_color, line_width)
                marginal_axes[view].append(top)
            right = divider.append_axes("right", size=marginal_size, pad=0.03, sharey=axis)
            _draw_marginal(right, profiles, vertical, labels, colors, value, "vertical",
                           show_kept_marginal, kept_color, line_width)
            marginal_axes[view].append(right)
        if scale_bar_um:
            _add_scale_bar(axes[0, 0], views[0], limits_um, scale_bar_um, font_size=font_size * 0.85)
        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, legend_labels, loc="lower center", ncol=min(len(labels), 3), frameon=False,
                      fontsize=font_size * 0.9, markerscale=2.5, handletextpad=0.2, columnspacing=0.8)
        if title:
            figure.suptitle(title, fontsize=font_size)
        figure.subplots_adjust(left=0.08, right=0.98, top=0.92 if title else 0.97, bottom=0.12, hspace=0.08)
    return {"figure": figure, "axes": axes, "marginal_axes": marginal_axes, "counts": counts}


def plot_axis_profiles(profiles, label_groups, colors, value="density", axes_order=("ml", "ap", "z"),
                       figsize=(7, 4), font_size=7, line_width=1.0, linestyles=None, titles=None,
                       kept_color="0.75", show_kept=True, show_midline=True):
    """Distribution of each label's neurons along each axis.

    Rows are label groups, columns are axes. ``value="density"``: each label's
    neurons as a unit-area curve, with all kept neurons as a grey reference
    (where the label's neurons lie). ``value="fraction"``: share of the kept
    neurons at each position that carry the label (where responsiveness is
    enriched, independent of how many neurons were imaged there).

    Args:
        profiles (DataFrame): ``reference_space.build_axis_profiles`` output.
        label_groups (dict): Row name to labels drawn in that row, in legend order.
        colors (dict): Label to colour.
        value (str): ``"density"`` or ``"fraction"``.
        axes_order (sequence): Axis columns, as named in ``profiles``.
        figsize (tuple): Figure size in inches.
        font_size (float): Font size in points.
        line_width (float): Curve width in points.
        linestyles (dict or None): Label to line style.
        titles (dict or None): Label to legend text.
        kept_color (str): Colour of the kept-neuron reference.
        show_kept (bool): Draw the kept-neuron reference (density only).
        show_midline (bool): Dotted vertical line at ml = 0 on the ml axis.

    Returns:
        dict: ``figure`` and ``axes`` (groups by axes).
    """
    if value not in {"density", "fraction"}:
        raise ValueError("value must be 'density' or 'fraction'.")
    linestyles, titles = linestyles or {}, titles or {}
    y_label = "Density (1/µm)" if value == "density" else "Fraction of kept neurons"
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(len(label_groups), len(axes_order), figsize=figsize, squeeze=False, layout="constrained")
        for row, (group, labels) in enumerate(label_groups.items()):
            for column, axis_name in enumerate(axes_order):
                axis = axes[row, column]
                axis_rows = profiles[profiles["axis"] == axis_name]
                if show_kept and value == "density":
                    kept = axis_rows[axis_rows["label"] == "kept"]
                    axis.fill_between(kept["position_um"], kept["density"], color=kept_color, linewidth=0,
                                      label=f"kept (n={int(kept['n_neurons'].iloc[0])})")
                for label in labels:
                    curve = axis_rows[axis_rows["label"] == label]
                    axis.plot(curve["position_um"], curve[value], color=colors.get(label, "C0"),
                              linestyle=linestyles.get(label, "-"), linewidth=line_width,
                              label=f"{titles.get(label, label)} (n={int(curve['n_neurons'].iloc[0])})")
                if show_midline and axis_name == "ml":
                    axis.axvline(0, color="0.4", linestyle=":", linewidth=0.8)
                axis.set_xlabel(AXIS_LABELS.get(axis_name, f"{axis_name} (µm)"))
                axis.spines[["top", "right"]].set_visible(False)
                axis.set_ylim(bottom=0)
                if column == 0:
                    axis.set_ylabel(f"{group}\n{y_label}")
            axes[row, -1].legend(frameon=False, fontsize=font_size * 0.85, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return {"figure": figure, "axes": axes}


def plot_hemisphere_fractions(summary, label_groups, colors, figsize=(7, 3), font_size=7, titles=None,
                              fish_color="0.55", marker_size=3.0):
    """Fraction of kept neurons active per hemisphere: one panel per label group.

    Each label gets a left- and a right-hemisphere column; grey dots are fish,
    the bar is the equal-fish mean (each fish weighs the same).

    Args:
        summary (DataFrame): ``reference_space.hemisphere_summary`` output.
        label_groups (dict): Panel title to labels, in x order.
        colors (dict): Label to colour (left hemisphere filled, right hatched).
        figsize (tuple): Figure size in inches.
        font_size (float): Font size in points.
        titles (dict or None): Label to tick text.
        fish_color (str): Colour of the fish dots and lines.
        marker_size (float): Fish dot size in points.

    Returns:
        dict: ``figure``, ``axes`` and ``means`` (DataFrame of equal-fish means).
    """
    titles = titles or {}
    means = summary.groupby(["label", "hemisphere"])["fraction"].mean().rename("mean_fraction").reset_index()
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(1, len(label_groups), figsize=figsize, squeeze=False, sharey=True, layout="constrained")
        for axis, (group, labels) in zip(axes[0], label_groups.items()):
            for index, label in enumerate(labels):
                positions = {"left": index - 0.2, "right": index + 0.2}
                for hemisphere in HEMISPHERE_ORDER:
                    mean = means.query("label == @label and hemisphere == @hemisphere")["mean_fraction"]
                    axis.bar(positions[hemisphere], float(mean.iloc[0]) if len(mean) else np.nan, width=0.36,
                             color=colors.get(label, "C0") if hemisphere == "left" else "white",
                             edgecolor=colors.get(label, "C0"), linewidth=0.8, hatch=None if hemisphere == "left" else "////")
                per_fish = summary[summary["label"] == label].pivot(index="fish_id", columns="hemisphere", values="fraction")
                for _, fish in per_fish.iterrows():
                    axis.plot([positions["left"], positions["right"]], [fish.get("left", np.nan), fish.get("right", np.nan)],
                              color=fish_color, linewidth=0.5, marker="o", markersize=marker_size, zorder=3)
            axis.set_xticks(range(len(labels)), [titles.get(label, label) for label in labels])
            axis.set_title(f"{group}\nfilled = left, hatched = right hemisphere", fontsize=font_size)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0, 0].set_ylabel("Fraction of kept neurons active")
    return {"figure": figure, "axes": axes, "means": means}


def plot_neurons_3d(table, labels, colors, elev=25.0, azim=-60.0, ncols=2, figsize=(7, 5), font_size=7,
                    kept_style=None, active_style=None, titles=None, limits_um=None, show_axis_labels=True,
                    n_ticks=3, depth_exaggeration=1.0):
    """3D scatter of each label's neurons in the midline frame, one panel per label.

    Axes: medio-lateral (right +), antero-posterior (anterior +), depth (downwards).
    ``depth_exaggeration=1`` keeps true proportions.

    Args:
        table (DataFrame): Frame coordinates plus one bool column per label.
        labels (sequence): Labels, one panel each.
        colors (dict): Label to colour.
        elev, azim (float): Viewing angles in degrees (Matplotlib convention).
        ncols (int): Panels per row.
        figsize (tuple): Figure size in inches.
        font_size (float): Font size in points.
        kept_style (dict or None): Scatter style of kept neurons; ``{}`` hides them.
        active_style (dict or None): Scatter style of labelled neurons.
        titles (dict or None): Label to panel title.
        limits_um (dict or None): Per-axis display range; None fits the neurons.
        show_axis_labels (bool): Write axis names.
        n_ticks (int): Approximate number of ticks per axis.
        depth_exaggeration (float): Display stretch of depth.

    Returns:
        dict: ``figure`` and ``axes`` (list of 3D axes).
    """
    placed = table.dropna(subset=list(FRAME_COLUMNS.values()))
    limits_um = limits_um or frame_limits_um(placed, margin_um=5.0)
    kept_style = {"s": 0.5, "color": "0.6", "alpha": 0.2} if kept_style is None else kept_style
    active_style = active_style or {"s": 2.0, "alpha": 0.9}
    titles = titles or {}
    ml_column, ap_column, z_column = FRAME_COLUMNS["ml"], FRAME_COLUMNS["ap"], FRAME_COLUMNS["z"]
    nrows = int(np.ceil(len(labels) / ncols))
    with plt.rc_context({"font.size": font_size}):
        figure = plt.figure(figsize=figsize, layout="constrained")
        axes = []
        for index, label in enumerate(labels):
            axis = figure.add_subplot(nrows, ncols, index + 1, projection="3d")
            if kept_style:
                axis.scatter(placed[ml_column], placed[ap_column], placed[z_column], linewidths=0, depthshade=False, **kept_style)
            active = placed.loc[placed[label].astype(bool)]
            axis.scatter(active[ml_column], active[ap_column], active[z_column], color=colors.get(label, "C0"),
                         linewidths=0, depthshade=False, **active_style)
            axis.set_xlim(limits_um["ml"])
            axis.set_ylim(limits_um["ap"])
            axis.set_zlim(limits_um["z"][::-1])  # depth downwards
            # zoom < 1 leaves room inside the panel for the axis labels.
            axis.set_box_aspect([np.ptp(limits_um["ml"]), np.ptp(limits_um["ap"]), np.ptp(limits_um["z"]) * depth_exaggeration],
                               zoom=0.85)
            axis.view_init(elev=elev, azim=azim)
            axis.set_title(f"{titles.get(label, label)} (n={len(active)})", fontsize=font_size)
            axis.tick_params(labelsize=font_size * 0.8, pad=0)
            for axis_object in (axis.xaxis, axis.yaxis, axis.zaxis):
                axis_object.set_major_locator(plt.MaxNLocator(n_ticks))
                axis_object.set_pane_color((1, 1, 1, 0))
            if show_axis_labels:
                axis.set_xlabel("ml (µm)", labelpad=0)
                axis.set_ylabel("ap (µm)", labelpad=0)
                axis.set_zlabel("z (µm)", labelpad=0)
            axes.append(axis)
    return {"figure": figure, "axes": axes}


def plot_stimulus_maps_by_fish(table, labels, colors, resampled, fish_ids, view="top", limits_um=None,
                               figsize=(7, 8), font_size=7, kept_style=None, active_style=None, titles=None,
                               background_cmap="gray", background_brightness=0.55, show_midline=True,
                               clip_percentiles=(1, 99.5)):
    """One row per fish, one column per label, one view: is a pattern present in every fish?

    Args:
        table (DataFrame): Frame coordinates, ``fish_id`` and one bool column per label.
        labels (sequence): Label columns.
        colors (dict): Label to colour.
        resampled (dict): Reference anatomy in the frame.
        fish_ids (sequence): Fish rows, in order.
        view (str): ``"top"``, ``"front"`` or ``"side"``.
        limits_um, figsize, font_size, kept_style, active_style, background_cmap,
        background_brightness, show_midline, clip_percentiles: As ``plot_stimulus_maps``.
        titles (dict or None): Label to column title.

    Returns:
        dict: ``figure``, ``axes`` (fish by labels) and ``counts`` (DataFrame,
        labelled neurons per fish and label).
    """
    placed = table.dropna(subset=list(FRAME_COLUMNS.values()))
    limits_um = limits_um or frame_limits_um(placed)
    kept_style = DEFAULT_KEPT_STYLE if kept_style is None else kept_style
    active_style = active_style or DEFAULT_ACTIVE_STYLE
    titles = titles or {}
    projection = frame_projection(resampled, view, limits_um, clip_percentiles)
    counts = {}
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(len(fish_ids), len(labels), figsize=figsize, squeeze=False, layout="compressed")
        for row, fish_id in enumerate(fish_ids):
            fish_table = placed[placed["fish_id"] == fish_id]
            for column, label in enumerate(labels):
                axis = axes[row, column]
                active = fish_table.loc[fish_table[label].astype(bool)]
                counts[(fish_id, label)] = len(active)
                _draw_background(axis, projection, background_cmap, background_brightness)
                if kept_style:
                    _scatter_view(axis, fish_table, view, **kept_style)
                _scatter_view(axis, active, view, color=colors.get(label, "C0"), **active_style)
                if show_midline:
                    _draw_midline(axis, view, limits_um)
                _set_view_limits(axis, view, limits_um)
                axis.text(0.03, 0.04, f"n={len(active)}/{len(fish_table)}", color="white",
                          transform=axis.transAxes, fontsize=font_size * 0.8)
            axes[row, 0].set_ylabel(fish_id, fontsize=font_size)
        for column, label in enumerate(labels):
            axes[0, column].set_title(titles.get(label, label), fontsize=font_size)
    count_table = pd.Series(counts).rename_axis(["fish_id", "label"]).unstack("label").loc[list(fish_ids), list(labels)]
    return {"figure": figure, "axes": axes, "counts": count_table}


def pick_midline_points(volume, spacing_xyz_um, z_range_um=None, current_points=None, figsize=(9, 9),
                        grid_step_um=20.0, clip_percentiles=(1, 99.5)):
    """Click the midline and the left hemisphere on the reference top view.

    Needs an interactive Matplotlib backend (in a notebook: ``%matplotlib tk``),
    which opens a separate window. Click, in order: (1) a midline point at the
    anterior end, (2) a midline point at the posterior end, (3) any point inside
    the hemisphere that looks left in the image (for a mirrored image, apply
    ``reference_space.mirror_frame_left_right`` afterwards). Right-click removes
    the last click; the toolbar zoom can be used between clicks (switch it off
    again before clicking).

    Args:
        volume (ndarray): Reference anatomy, shape (z, y, x).
        spacing_xyz_um (sequence): Reference voxel size (micrometres), x, y, z.
        z_range_um (tuple or None): Depths to project (micrometres); None uses all.
        current_points (dict or None): Points to show for comparison
            (``anterior_point_um``, ``posterior_point_um``, ``left_point_um``).
        figsize (tuple): Window size in inches.
        grid_step_um (float): Grid spacing (micrometres).
        clip_percentiles (tuple): Anatomy contrast range.

    Returns:
        dict or None: ``anterior_point_um``, ``posterior_point_um``, ``left_point_um``
        as reference (x, y) micrometres; None if fewer than three points were clicked.
    """
    z_slices = slice(None) if z_range_um is None else slice(int(z_range_um[0] / spacing_xyz_um[2]),
                                                             int(np.ceil(z_range_um[1] / spacing_xyz_um[2])) + 1)
    top = volume[z_slices].max(axis=0).astype(float)
    low, high = np.percentile(top, clip_percentiles)
    width_um, height_um = top.shape[1] * spacing_xyz_um[0], top.shape[0] * spacing_xyz_um[1]
    figure, axis = plt.subplots(figsize=figsize)
    axis.imshow(np.clip((top - low) / max(high - low, 1e-9), 0, 1), cmap="gray", extent=(0, width_um, height_um, 0))
    if current_points is not None:
        anterior, posterior = (np.asarray(current_points[key]) for key in ("anterior_point_um", "posterior_point_um"))
        axis.plot([anterior[0], posterior[0]], [anterior[1], posterior[1]], color="red", linestyle="--", linewidth=1,
                  label="current midline")
        axis.text(*current_points["left_point_um"], "L", color="red", fontsize=12, ha="center", va="center")
        axis.legend(loc="lower right")
    axis.set_xticks(np.arange(0, width_um, grid_step_um))
    axis.set_yticks(np.arange(0, height_um, grid_step_um))
    axis.tick_params(labelsize=7)
    axis.grid(color="yellow", alpha=0.25, linewidth=0.4)
    axis.set_title("Click: 1) anterior midline point  2) posterior midline point  3) inside the hemisphere that LOOKS left\n"
                   "(mirrored image? set IMAGE_MIRRORED_LEFT_RIGHT)   right-click = undo last, Enter = finish", fontsize=9)
    clicks = figure.ginput(n=3, timeout=0, show_clicks=True)
    plt.close(figure)
    if len(clicks) < 3:
        return None
    picked = {key: tuple(round(float(value), 1) for value in click)
              for key, click in zip(("anterior_point_um", "posterior_point_um", "left_point_um"), clicks)}
    return picked


def plot_midline_calibration(volume, spacing_xyz_um, frame, anterior_point_um, posterior_point_um, left_point_um,
                             table=None, z_range_um=None, figsize=(6, 6), font_size=7, grid_step_um=20.0,
                             clip_percentiles=(1, 99.5)):
    """Unrotated reference top view with a micrometre grid and the hand-picked midline.

    Use it to read reference (x, y) coordinates for the midline points and to
    check the result: the dashed line should follow the midline, the arrow
    should point anterior, and the clicked "L" point is labelled with the
    hemisphere it stands for (the fish's right when the frame is mirrored).

    Args:
        volume (ndarray): Reference anatomy, shape (z, y, x).
        spacing_xyz_um (sequence): Reference voxel size (micrometres), x, y, z.
        frame (dict): ``reference_space.midline_frame`` output.
        anterior_point_um, posterior_point_um, left_point_um (sequence): The (x, y) points used.
        table (DataFrame or None): Neurons with ``x_ref_um``, ``y_ref_um`` (and ``hemisphere``) to overlay.
        z_range_um (tuple or None): Depths to project (micrometres); None uses all.
        figsize (tuple): Figure size in inches.
        font_size (float): Font size in points.
        grid_step_um (float): Grid spacing (micrometres).
        clip_percentiles (tuple): Anatomy contrast range.

    Returns:
        dict: ``figure`` and ``axis``.
    """
    z_slices = slice(None) if z_range_um is None else slice(int(z_range_um[0] / spacing_xyz_um[2]),
                                                             int(np.ceil(z_range_um[1] / spacing_xyz_um[2])) + 1)
    top = volume[z_slices].max(axis=0).astype(float)
    low, high = np.percentile(top, clip_percentiles)
    width_um, height_um = top.shape[1] * spacing_xyz_um[0], top.shape[0] * spacing_xyz_um[1]
    with plt.rc_context({"font.size": font_size}):
        figure, axis = plt.subplots(figsize=figsize, layout="constrained")
        axis.imshow(np.clip((top - low) / max(high - low, 1e-9), 0, 1), cmap="gray", extent=(0, width_um, height_um, 0))
        if table is not None:
            hemisphere_colors = {"left": "#4c9be8", "right": "#f28e2b"}
            for hemisphere, color in hemisphere_colors.items():
                members = table[table.get("hemisphere") == hemisphere] if "hemisphere" in table else table.iloc[:0]
                axis.scatter(members["x_ref_um"], members["y_ref_um"], s=1, color=color, alpha=0.5, linewidths=0,
                             label=f"{hemisphere} hemisphere (n={len(members)})")
            axis.legend(loc="lower right", fontsize=font_size * 0.85, markerscale=4, frameon=True)
        anterior, posterior, left = (np.asarray(point, dtype=float) for point in (anterior_point_um, posterior_point_um, left_point_um))
        span = np.linalg.norm(anterior - posterior)
        line = np.array([frame["origin_xy_um"] - frame["ap_unit_xy"] * span * 1.5, frame["origin_xy_um"] + frame["ap_unit_xy"] * span * 1.5])
        axis.plot(line[:, 0], line[:, 1], color="yellow", linestyle="--", linewidth=1)
        axis.annotate("anterior", xy=anterior + frame["ap_unit_xy"] * 25, xytext=anterior, color="yellow",
                      arrowprops={"arrowstyle": "->", "color": "yellow"}, fontsize=font_size)
        axis.plot(*posterior, marker="o", color="yellow", markersize=4)
        # Name the clicked point by the hemisphere it now stands for (a mirrored frame turns it into the right).
        clicked_side = "left" if np.dot(left - frame["origin_xy_um"], frame["ml_unit_xy"]) < 0 else "right"
        axis.text(*left, f"L click\n= fish's {clicked_side}", color="cyan", fontsize=font_size, ha="center",
                  va="center", fontweight="bold")
        axis.set_xlim(0, width_um)
        axis.set_ylim(height_um, 0)  # keep the midline line inside the image
        axis.set_xticks(np.arange(0, width_um, grid_step_um))
        axis.set_yticks(np.arange(0, height_um, grid_step_um))
        axis.tick_params(labelsize=font_size * 0.75)
        plt.setp(axis.get_xticklabels(), rotation=90)
        axis.grid(color="yellow", alpha=0.25, linewidth=0.4)
        axis.set_xlabel("reference x (µm)")
        axis.set_ylabel("reference y (µm)")
        axis.set_title(f"Midline frame: rotation {frame['rotation_deg']:.1f}° from +x", fontsize=font_size)
    return {"figure": figure, "axis": axis}
