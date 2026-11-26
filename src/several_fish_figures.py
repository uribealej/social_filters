"""High-level several-fish figure orchestration for calcium notebooks."""

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

import src.active_neuron_analysis as active_neuron_analysis
import src.plotting_all_fish as plot_all_fish
import src.plotting_diagnostics as plot_diagnostics
import src.plotting_specificity as plot_specificity
import src.trial_alignment as trial_alignment
from src.several_fish_diagnostics import (
    build_all_fish_raster_inputs, build_high_sparseness_raster_data,
    build_lifetime_sparseness_summary, build_motion_active_counts,
    build_overlap_diagnostic_data, build_pooled_mean_trace_by_stimulus,
    build_stimulus_panel_display, build_left_right_active_overlap_diagnostics,
)
from src.several_fish_reporting import slugify_label


def plot_phase_cohort_rasters(display, trace_type="zscore", combine_mode="mean",
                               figsize=(20, 9), z_limits=(-1, 4), raster_cmap="Greys",
                               zscore_cmap="magma"):
    """Plot pooled matrices, original repeat numbers and optional fish boundaries.

    raster_cmap controls significant activity (default: white=0, black=1).
    zscore_cmap controls z-score heatmaps without changing z_limits.
    Pooled sorting uses neuron positions without fish boundaries. Returns fig,
    axes; input display matrices and original neuron identities are unchanged.
    """
    from src.plotting_single_fish import add_phase_annotations
    from matplotlib.patches import Patch

    ids, keys = display["stimulus_ids"], display["stimulus_keys"]
    fig, axes = plt.subplots(2, int(np.ceil(len(ids) / 2)), figsize=figsize,
        sharex=True, sharey=True, squeeze=False, layout="constrained")
    reference = display["reference"]
    fps = reference["fps_2p"]
    order = display["neuron_order"]
    counts = display["row_metadata"].groupby("fish_id", sort=False).size()
    grouped = display.get("sort_scope", "within_fish") == "within_fish"
    largest = 0
    for ax, sid, key in zip(axes.flat, ids, keys):
        values = display["matrices"][trace_type, combine_mode][sid][order]
        times = reference["time_s"][sid]
        period = len(times) / fps
        repeats = 1 if combine_mode == "mean" else reference["trial_aligned_traces"][sid].shape[2]
        left = times[0] - 0.5 / fps if combine_mode == "mean" else 0
        right = left + values.shape[1] / fps
        largest = max(largest, right)
        im = ax.imshow(values, aspect="auto", interpolation="nearest", origin="lower",
            extent=[left, right, -0.5, len(order) - 0.5], cmap=raster_cmap if trace_type == "raster" else zscore_cmap,
            vmin=0 if trace_type == "raster" else z_limits[0],
            vmax=1 if trace_type == "raster" else z_limits[1])
        row = reference["trials"].loc[reference["trials"].stimulus_id == sid].iloc[0]
        anchor = row.onset_s if display["alignment"] == "sequence" else row.bout_onset_s
        numbers = display.get("repetition_numbers", {}).get(sid,
            list(range(1, reference["trial_aligned_traces"][sid].shape[2] + 1)))
        for rep in range(repeats):
            offset = 0 if combine_mode == "mean" else rep * period - times[0]
            add_phase_annotations(ax, row, anchor, offset)
            if combine_mode == "concat":
                ax.axvline(rep * period, color="gray", linewidth=0.5)
                ax.text((rep + 0.5) * period, 0.98, str(numbers[rep]), transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=7, color="#555555",
                        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
        for boundary in counts.cumsum().to_numpy()[:-1] if grouped else []:
            ax.axhline(boundary - 0.5, color="cyan", linewidth=0.7)
        ax.set_title(f"{key}\nTrials {', '.join(map(str, numbers))}", fontsize=10)
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    minimum = min(reference["time_s"][sid][0] - 0.5 / fps for sid in ids) if combine_mode == "mean" else 0
    for ax in axes.flat[:len(ids)]:
        ax.set_xlim(minimum, largest)
    for ax in axes[-1]:
        ax.set_xlabel(f"From {display['alignment']} onset (s)" if combine_mode == "mean" else "Concatenated trials (s)", fontsize=8)
    centers = counts.cumsum() - counts / 2
    for ax in axes[:, 0]:
        if grouped:
            ax.set(yticks=centers.to_numpy(), yticklabels=counts.index, ylabel="Fish / pooled neurons")
        else:
            ax.set_ylabel("Pooled neurons (sorted)")
    units = ("Trial activation fraction" if combine_mode == "mean" else "Event (0/1)") if trace_type == "raster" else "Z-score"
    fig.colorbar(im, ax=axes.ravel().tolist(), label=units, shrink=0.7)
    cohort_label = "SINGLE-FISH preview" if len(display["fish_ids"]) == 1 else f"{len(display['fish_ids'])} fish"
    scope_label = "within fish" if grouped else "across fish"
    sorting = display.get("sort_reference", {})
    keys_label = "+".join(sorting.get("stimulus_keys") or ["all conditions"])
    window_label = "full window" if sorting.get("window_s") is None else f"{sorting['window_s'][0]:g}-{sorting['window_s'][1]:g} s"
    fig.suptitle(f"{cohort_label} | {display['alignment']}-aligned | {trace_type} | {combine_mode} | {len(order)} reliable neurons\n"
                 f"{display.get('sort_mode', 'corravg')} sorting {scope_label}: {keys_label}, "
                 f"{sorting.get('alignment', 'sequence')} {window_label} (all trials)")
    fig.legend(handles=[Patch(color=color, alpha=0.5, label=name) for name, color in
        [("Preconditioning", "#b59bd6"), ("Blank delay", "#d9dde3"), ("Bout", "#52b9b1")]],
        loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False)
    fig.canvas.draw()
    return fig, axes


def plot_phase_cohort_means(display, figsize=(20, 7)):
    """Individual fish population means with an equally weighted fish mean."""
    from src.plotting_single_fish import add_phase_annotations

    ids = display["stimulus_ids"]
    fig, axes = plt.subplots(2, int(np.ceil(len(ids) / 2)), figsize=figsize,
        sharex=True, sharey=True, squeeze=False, layout="constrained")
    colors = plt.get_cmap("tab10")
    reference = display["reference"]
    for ax, sid, key in zip(axes.flat, ids, display["stimulus_keys"]):
        values, times = display["fish_means"][sid], reference["time_s"][sid]
        for i, fid in enumerate(display["fish_ids"]):
            ax.plot(times, values[i], color=colors(i % 10), alpha=0.5, linewidth=0.7, label=fid)
        ax.plot(times, np.nanmean(values, axis=0), color="black", linewidth=1.5, label="Equal-fish mean")
        row = reference["trials"].loc[reference["trials"].stimulus_id == sid].iloc[0]
        add_phase_annotations(ax, row, row.onset_s if display["alignment"] == "sequence" else row.bout_onset_s)
        ax.axhline(0, color="gray", linewidth=0.5)
        numbers = display.get("repetition_numbers", {}).get(sid,
            list(range(1, reference["trial_aligned_traces"][sid].shape[2] + 1)))
        ax.set_title(f"{key}\nTrials {', '.join(map(str, numbers))}", fontsize=10)
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    xmin = min(reference["time_s"][sid][0] for sid in ids)
    xmax = max(reference["time_s"][sid][-1] for sid in ids)
    axes[0, 0].set_xlim(xmin, xmax)
    for ax in axes[-1]:
        ax.set_xlabel(f"From {display['alignment']} onset (s)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Population mean z-score")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=min(5, len(labels)), frameon=False)
    fig.suptitle(f"{'SINGLE-FISH preview' if len(display['fish_ids']) == 1 else str(len(display['fish_ids'])) + ' fish'} | {display['alignment']}-aligned | equal fish weights")
    fig.canvas.draw()
    return fig, axes


def _phase_cohort_label(display):
    """Return 'SINGLE-FISH preview' or 'N fish' for a phase display bundle."""
    n_fish = (len(display["fish_ids"]) if "fish_ids" in display
              else display["row_metadata"].fish_id.nunique())
    return "SINGLE-FISH preview" if n_fish == 1 else f"{n_fish} fish"


def _phase_row_segments(display):
    """Return (boundaries, [(label, center)]) for the displayed row order.

    Group-sorted displays use membership-group changes; a reordered display
    (``row_segments`` from ``reorder_phase_recruitment_rows``) uses only its own
    nonempty segments, so no intra-group boundaries are implied.
    """
    if "row_segments" in display:
        segments = [(label, start, stop) for label, start, stop in display["row_segments"] if stop > start]
        boundaries = [start - 0.5 for _, start, _ in segments[1:]]
        return boundaries, [(f"{label} ({stop - start})", (start + stop - 1) / 2) for label, start, stop in segments]
    groups = display["displayed_row_metadata"].group.to_numpy()
    labels = []
    for group in np.unique(groups):
        positions = np.flatnonzero(groups == group)
        labels.append((f"{display['group_labels'][group]} ({len(positions)})", positions.mean()))
    return list(np.flatnonzero(np.diff(groups)) + 0.5), sorted(labels, key=lambda item: item[1])


def _resolve_neuron_scale(scale, n_rows):
    """Return the scale-bar length in neurons, or None when no bar is requested.

    scale is None/False (no bar), 'auto' (largest 1/2/5 x 10^k <= 20% of rows)
    or a positive int no larger than n_rows.
    """
    if scale is None or scale is False:
        return None
    if scale == "auto":
        target = max(n_rows * 0.2, 1)
        magnitude = 10 ** np.floor(np.log10(target))
        return int(max(step * magnitude for step in (1, 2, 5) if step * magnitude <= target))
    if isinstance(scale, bool) or not isinstance(scale, (int, np.integer)) or not 0 < scale <= n_rows:
        raise ValueError(f"neuron_scale_bar must be None, 'auto' or an int in 1..{n_rows}; got {scale!r}.")
    return int(scale)


def _draw_neuron_scale_bar(ax, n_neurons, fontsize=None, offset_pt=-3.0, linewidth=1.0):
    """Draw a vertical bar spanning n_neurons rows outside ax's left edge, labelled 'N neurons'.

    Rows are in data units (one neuron per row). The bar starts at the visually
    lowest row edge, so it works for normal and inverted y axes; call it after
    any axis inversion. offset_pt is the bar's distance from the left spine in
    points (negative = outside), so spacing does not depend on panel width.
    The artists are unclipped so constrained/tight layout reserves their space.
    """
    from matplotlib.transforms import blended_transform_factory, offset_copy

    base = blended_transform_factory(ax.transAxes, ax.transData)
    bar_transform = offset_copy(base, fig=ax.figure, x=offset_pt, units="points")
    text_transform = offset_copy(base, fig=ax.figure, x=offset_pt - 1.5, units="points")
    bottom, top = ax.get_ylim()
    end = bottom + np.sign(top - bottom) * n_neurons
    ax.plot([0, 0], [bottom, end], transform=bar_transform, color="black",
            linewidth=linewidth, solid_capstyle="butt", clip_on=False)
    ax.text(0, bottom, f"{n_neurons} neurons", transform=text_transform,  # Starts at the bar base.
            rotation=90, ha="right", va="bottom", fontsize=fontsize, clip_on=False)


def plot_phase_recruitment_rasters(recruitment, side, figsize=(20, 9), show_row_labels=True,
                                   show_legend=True, legend_fontsize=8, show_colorbar=True,
                                   show_title=True, panel_fontsize=None, compact_layout=False,
                                   window_label=None, show_membership_strips=True,
                                   show_group_lines=True, rows_top_down=False,
                                   neuron_scale_bar=None, panel_titles=None,
                                   panel_title_colors=None, pre_xlabel=None, bout_xlabel=None,
                                   share_bout_xlabel=False, colorbar_label=None):
    """One pooled preconditioning panel followed by control/condition bout panels.

    Grayscale is the fraction of selected trials with significant activity,
    averaged across conditioned stimuli only in the preconditioning panel.
    Membership strips use native-window classifications; rows stay identical
    across panels. Returns (figure, axes), without changing prepared inputs.

    Works for ``build_phase_recruitment_analysis`` and
    ``build_phase_control_comparison`` results. Optional display keys
    (``panel_titles``, ``pre_strip_label``, ``strip_labels``,
    ``row_description``) replace the default Cell 06b wording.

    Appearance options (defaults reproduce the original figure):
        show_row_labels (bool): False hides group tick labels and leader lines
            (rows keep their sorted grouping and dotted group boundaries).
        show_legend (bool) / legend_fontsize (float): membership-strip legend.
        show_colorbar (bool): grayscale colorbar.
        show_title (bool): figure suptitle.
        panel_fontsize (float or None): panel titles, x labels and ticks; None
            keeps the original 10/9/8 pt sizes.
        compact_layout (bool): for small fixed-size (mm) exports. The legend is
            placed inside the canvas (constrained layout reserves its space, so
            fixed-size SVGs do not clip it) and the preconditioning x label is
            shortened to 'From pre onset (s)'. False keeps the original layout.
        window_label (str or None): appended to the title, e.g.
            'bouts 0-15 s after onset'.
        show_membership_strips (bool): False removes the coloured membership
            strip at the right edge of every panel.
        show_group_lines (bool): False removes the dotted row-boundary lines.
            A display reordered by ``reorder_phase_recruitment_rows`` draws only
            its pre/rest boundary, never membership-group boundaries.
        rows_top_down (bool): True draws the first row of ``neuron_order`` at
            the top (rows, strips, group lines and row labels flip together).
            False keeps the original bottom-to-top order.
        neuron_scale_bar (None, 'auto' or int): vertical scale bar of that many
            neurons left of the first panel, replacing the 'Neurons' y label
            when row labels are hidden. 'auto' picks 1/2/5 x 10^k <= 20% of rows.
        panel_titles (dict or None): panel key ('preconditioning' or a
            condition name) -> title; overrides the display's panel_titles.
            Keys for panels not in this figure (e.g. the other side) are ignored.
        panel_title_colors (dict or None): panel key -> title text colour
            (same key rules; missing keys keep the default colour).
        pre_xlabel / bout_xlabel (str or None): replace the default
            preconditioning / bout-panel x labels.
        share_bout_xlabel (bool): draw the bout x label once, centred under
            all bout panels, instead of under every panel. The layout is then
            frozen after the first draw so the saved file matches the display.
        colorbar_label (str or None): replaces 'Significant-frame fraction'.
    """
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    display = recruitment["displays"][side]
    conditions, order = display["conditions"], display["neuron_order"]
    if not len(order):
        raise ValueError(f"{side}: no neurons to display.")
    scale = _resolve_neuron_scale(neuron_scale_bar, len(order))
    panels = ["preconditioning", *conditions]
    titles = {**display.get("panel_titles", {}), **(panel_titles or {})}
    title_colors = panel_title_colors or {}
    if bout_xlabel is None:
        bout_xlabel = "From bout onset (s)"
    if pre_xlabel is None:
        pre_xlabel = "From pre onset (s)" if compact_layout else "From preconditioning onset (s)"
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, sharey=True,
        squeeze=False, layout="constrained")
    axes = axes[0]
    colors = ["#eeeeee", "#377eb8", "#ff8c28", "#984ea3", "#777777"]
    boundaries, segment_labels = _phase_row_segments(display)
    for ax, panel in zip(axes, panels):
        values = display["matrices"][panel][order]
        times = display["time_s"][panel]
        dt = times[1] - times[0] if len(times) > 1 else 0.5
        im = ax.imshow(values, origin="lower", aspect="auto", interpolation="nearest",
            cmap="Greys", vmin=0, vmax=1,
            extent=[times[0] - dt / 2, times[-1] + dt / 2, -0.5, len(order) - 0.5])
        if panel == "preconditioning":
            codes = display["pre_active_pool"][order]
            codes = np.where(np.isfinite(codes), codes, 2)
            cmap = ListedColormap(["#eeeeee", "#4daf4a", "#777777"])
            limit = 2
            ax.set_title(titles.get(panel, "Preconditioning\nConditioned-stimulus mean"),
                         fontsize=panel_fontsize or 9, **({"color": title_colors[panel]} if panel in title_colors else {}))
            ax.set_xlabel(pre_xlabel, fontsize=panel_fontsize or 8)
        else:
            codes = display["membership_codes"][panel][order]
            cmap, limit = ListedColormap(colors), 4
            ax.set_title(titles.get(panel, panel + " bout"), fontsize=panel_fontsize or 10,
                         **({"color": title_colors[panel]} if panel in title_colors else {}))
            # A short placeholder reserves the label height without widening panels.
            ax.set_xlabel("(s)" if share_bout_xlabel else bout_xlabel, fontsize=panel_fontsize or 8)
        if show_membership_strips:
            strip = ax.inset_axes([0.973, 0, 0.027, 1])
            strip.imshow(codes[:, None], aspect="auto", origin="lower", interpolation="nearest",
                cmap=cmap, vmin=0, vmax=limit)
            strip.set_axis_off()
            if rows_top_down:
                strip.invert_yaxis()
        for boundary in boundaries if show_group_lines else []:
            ax.axhline(boundary, color="#555555", linestyle=":", linewidth=0.5)
        ax.tick_params(labelsize=panel_fontsize or 8)
    if show_row_labels:
        labels = [label for label, _ in segment_labels]
        centers = [center for _, center in segment_labels]
        # Keep labels for small recruitment groups readable, with leaders to rows.
        label_positions = []
        for center in centers:
            label_positions.append(max(center, label_positions[-1] + len(order) * 0.025)
                                   if label_positions else center)
        axes[0].set(yticks=label_positions, yticklabels=labels, ylabel="Same pooled neurons in every panel")
        from matplotlib.transforms import blended_transform_factory
        transform = blended_transform_factory(axes[0].transAxes, axes[0].transData)
        for actual, position in zip(centers, label_positions):
            if actual != position:
                axes[0].plot([-0.035, 0], [position, actual], transform=transform,
                    color="#555555", linewidth=0.5, clip_on=False)
    else:
        axes[0].set_yticks([])
        axes[0].set_ylabel("" if scale else "Neurons", fontsize=panel_fontsize)
    if rows_top_down:
        axes[0].invert_yaxis()  # shared y: every panel flips together
    if scale:
        _draw_neuron_scale_bar(axes[0], scale, fontsize=panel_fontsize or 8,
                               offset_pt=-40.0 if show_row_labels else -3.0)
    if show_colorbar:
        fig.colorbar(im, ax=axes.tolist(), label=colorbar_label or "Significant-frame fraction",
                     shrink=0.7, pad=0.015)
    if show_legend:
        pre_label = display.get("pre_strip_label",
            f"Preconditioning-active in >= {recruitment.get('pre_active_fraction', np.nan):.0%} of presentations")
        strip_labels = display.get("strip_labels", {1: "Shared with C1", 2: "New after own preconditioning",
                                                    3: "Both memberships", 4: "Unclassified"})
        placement = (dict(loc="outside lower center") if compact_layout
                     else dict(loc="lower center", bbox_to_anchor=(0.5, -0.065)))
        fig.legend(handles=[Patch(color="#4daf4a", label=pre_label)]
            + [Patch(color=colors[i], label=label) for i, label in sorted(strip_labels.items())],
            ncol=3, frameon=False, fontsize=legend_fontsize, **placement)
    if show_title:
        window_text = f" | {window_label}" if window_label else ""
        description = display.get("row_description",
            "Rows: consistent preconditioning, C1-active, additional bout recruitment by condition, other")
        if rows_top_down:  # Always state the flipped direction; defaults keep old titles.
            description = description.replace("bottom to top", "top to bottom")
            if "top to bottom" not in description:
                description = description.replace("Rows:", "Rows, top to bottom:", 1)
        fig.suptitle(f"{side.capitalize()} | {_phase_cohort_label(display)} | significant activity | repetitions "
            f"{', '.join(map(str, display['repetitions']))}{window_text} | {len(order)} neurons\n"
            + description)
    fig.canvas.draw()
    if share_bout_xlabel and len(axes) > 1:
        _center_shared_xlabel(fig, axes[1:], bout_xlabel, panel_fontsize or 8)
    return fig, axes


def _center_shared_xlabel(fig, label_axes, text, fontsize):
    """Replace placeholder x labels on label_axes with one label centred beneath them.

    Call after a draw so the layout engine has reserved the placeholder label
    height. The layout is then frozen (layout engine 'none', colorbars kept),
    so later draws and fixed-size saves keep the same axes positions.
    """
    renderer = fig.canvas.get_renderer()
    box = label_axes[0].xaxis.label.get_window_extent(renderer).transformed(fig.transFigure.inverted())
    fig.set_layout_engine("none")
    for ax in label_axes:
        ax.set_xlabel("")
    left, right = label_axes[0].get_position().x0, label_axes[-1].get_position().x1
    fig.text((left + right) / 2, box.y1, text, ha="center", va="top", fontsize=fontsize)


def plot_phase_recruitment_decisions(recruitment, side, figsize=(14, 8), show_row_labels=True,
                                     show_title=True, compact_layout=False, panel_fontsize=None,
                                     window_label=None, show_group_lines=True,
                                     rows_top_down=False, neuron_scale_bar=None):
    """Reuse the Exp 7 trace/decision diagnostic with strict 0/1 phase columns.

    Preconditioning decisions use the pooled trial fraction; bout decisions
    retain the per-condition passing-repetition rule. NaN is gray, not zero.
    Returns figure and (trace axis, decision axis) with the same row ordering
    and orientation as the recruitment rasters. Also accepts
    ``build_phase_control_comparison`` results (optional display keys
    ``decision_labels`` and ``decision_title``). show_row_labels=False hides
    neuron-index ticks; show_title=False omits the suptitle. Defaults reproduce
    the original figure.

    compact_layout=True is for small fixed-size (mm) exports: 'Preconditioning'
    becomes 'Pre', decision tick labels are vertical, and the layout is
    re-fitted (tight layout) so x labels, rotated ticks and colorbar labels
    stay inside the canvas without overlapping. panel_fontsize (pt) sets every
    title, label, tick and colorbar text; None keeps rcParams sizes.
    window_label (str or None) is appended to the title. show_group_lines=False
    removes the dotted row-boundary lines (a reordered display has only its
    pre/rest boundary). rows_top_down=True draws the first row of
    ``neuron_order`` at the top, matching rasters drawn with the same option.
    neuron_scale_bar (None, 'auto' or int) draws a vertical 'N neurons' bar left
    of the trace panel, as in ``plot_phase_recruitment_rasters``.
    """
    from matplotlib.colors import ListedColormap

    display = recruitment["displays"][side]
    keys =["preconditioning", *display["conditions"]]
    if not len(display["neuron_order"]):
        raise ValueError(f"{side}: no neurons to display.")
    scale = _resolve_neuron_scale(neuron_scale_bar, len(display["neuron_order"]))
    blocks = [display["matrices"][key] for key in keys]
    labels = display.get("decision_labels", ["Preconditioning", *display["conditions"]])
    if compact_layout:
        labels = ["Pre" if label == "Preconditioning" else label for label in labels]
    diagnostic = dict(trace_matrix=np.concatenate(blocks, axis=1),
        decision_matrix=display["decision_matrix"],
        stim_labels=labels,
        trace_block_widths=[block.shape[1] for block in blocks], combine_mode="mean")
    decision_cmap = ListedColormap(["white", "black"]).with_extremes(bad="#999999")
    fig, axes, _ = plot_diagnostics.plot_active_trace_decision_diagnostic(
        diagnostic, fps_2p=display["fps_2p"], t_pre_s=0,
        neuron_order=display["neuron_order"], figsize=figsize,
        decision_cmap=decision_cmap, trace_title="Mean significant activity")
    if not rows_top_down:
        axes[0].invert_yaxis()  # imshow default is top-down; original is bottom-up
    axes[0].get_subplotspec().get_gridspec().update(wspace=0.45)
    axes[0].images[0].colorbar.set_label("Mean significant activity")
    axes[1].set_title("Binary active decision")
    axes[1].images[0].colorbar.set_ticks([0, 1])
    axes[1].images[0].colorbar.set_label("0 inactive / 1 active")
    for boundary in np.arange(len(keys) - 1) + 0.5:
        axes[1].axvline(boundary, color="#cccccc", linewidth=0.5)
    boundaries, _ = _phase_row_segments(display)
    for boundary in boundaries if show_group_lines else []:
        for ax in axes:
            ax.axhline(boundary, color="#555555", linestyle=":", linewidth=0.5)
    if not show_row_labels:
        axes[0].set_yticks([])
        axes[0].set_ylabel("" if scale else "Neurons")
    if scale:
        _draw_neuron_scale_bar(axes[0], scale, fontsize=panel_fontsize or plt.rcParams["font.size"],
                               offset_pt=-40.0 if show_row_labels else -3.0)
    if show_title:
        if "decision_title" in display:
            rule = display["decision_title"]
        else:
            pool = recruitment["preconditioning_pool"].loc[lambda t: t.side.eq(side)]
            expected, minimum = int(pool.n_expected_trials.iloc[0]), int(pool.min_passing_trials.iloc[0])
            rule = (f"preconditioning: >= {minimum}/{expected} passing trials | "
                    f"bouts: >= {recruitment['min_active_reps']}/{len(display['repetitions'])}")
        window_text = f" | {window_label}" if window_label else ""
        fig.suptitle(f"{side.capitalize()} | {_phase_cohort_label(display)} | {rule} | "
            "repetitions " + ", ".join(map(str, display["repetitions"])) + window_text,
            **({} if panel_fontsize is None else dict(fontsize=panel_fontsize)))
    if panel_fontsize is not None:
        for ax in fig.axes:
            for text in [ax.title, ax.xaxis.label, ax.yaxis.label,
                         *ax.get_xticklabels(), *ax.get_yticklabels()]:
                text.set_fontsize(panel_fontsize)
    if compact_layout:
        plt.setp(axes[1].get_xticklabels(), rotation=90, ha="center")
        # Re-fit margins and gaps to the real text extents (fixed-size exports
        # use the canvas as drawn, so nothing may fall outside it). Matplotlib
        # flags the hand-built GridSpec as not tight_layout-compatible, but the
        # re-fit is correct for this single-row layout (checked on rendered figures).
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*not compatible with tight_layout.*")
            fig.tight_layout(rect=(0, 0, 1, 0.95 if show_title else 1), pad=0.4, w_pad=0.6)
    fig.canvas.draw()
    return fig, axes


def _plot_fish_bar_panels(table, fish_ids, side_conditions, metrics, figsize, title,
                          proportion=False, fish_color=None, mean_color=None,
                          show_fish_identity=True, show_legend=True, legend_fontsize=8,
                          value_fontsize=8, show_values=True, show_title=True,
                          compact_layout=False):
    """Equal-fish mean bars with per-fish points, rows = metrics, columns = sides.

    table has one row per fish_id/side/condition with numeric metric columns.
    metrics are (column, title, ylabel) tuples or dicts with those keys plus
    optional ``conditions`` (side -> categories for that row) and
    ``proportion`` (percent axis for that row). Bars average defined fish
    values equally; missing values are N/A, never zero.
    show_fish_identity=True draws tab10 connected points with a fish-ID legend
    (original style); False draws single-color dots without lines and a
    'Fish'/'Mean' legend. fish_color/mean_color default to the original gray
    bars and tab10 points (or '0.4' anonymous dots).
    compact_layout=True (for fixed-size mm exports) keeps the legend inside
    the canvas and writes each mean value above the higher of its bar and its
    highest fish dot, so dots do not cover it. False keeps the original layout.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    specs = [dict(zip(("metric", "title", "ylabel"), spec)) if not isinstance(spec, dict) else dict(spec)
             for spec in metrics]
    fig, axes = plt.subplots(len(specs), len(side_conditions), figsize=figsize,
        sharey="row", squeeze=False, layout="constrained")
    colors = plt.get_cmap("tab10")
    bar_color = "#cccccc" if mean_color is None else mean_color
    dot_color = "0.4" if fish_color is None else fish_color
    for j, side in enumerate(side_conditions):
        for i, spec in enumerate(specs):
            conditions = list(spec.get("conditions", side_conditions)[side])
            as_percent = spec.get("proportion", proportion)
            ax = axes[i, j]
            values = table.loc[table.side.eq(side)].pivot(index="fish_id", columns="condition", values=spec["metric"])
            values = values.reindex(index=fish_ids, columns=conditions)
            x = np.arange(len(conditions))
            means = values.mean(axis=0).to_numpy()
            bars = ax.bar(x, means, color=bar_color, width=0.65, zorder=1)
            if show_values and compact_layout:
                tops = np.fmax(means, values.max(axis=0).to_numpy(dtype=float))
                for position, (mean, top) in enumerate(zip(means, tops)):
                    if np.isfinite(mean):
                        ax.annotate(f"{mean:.1%}" if as_percent else f"{mean:.1f}", (position, top),
                            xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                            fontsize=value_fontsize, annotation_clip=False)
            elif show_values:
                labels = [(f"{v:.1%}" if as_percent else f"{v:.1f}") if np.isfinite(v) else "N/A" for v in means]
                ax.bar_label(bars, labels=labels, padding=4, fontsize=value_fontsize)
            for position in np.flatnonzero(~np.isfinite(means)):
                ax.text(position, 0.025, "N/A", transform=ax.get_xaxis_transform(),
                        ha="center", fontsize=value_fontsize, color="#555555")
            for k, fid in enumerate(fish_ids):
                offset = x + (k - (len(fish_ids) - 1) / 2) * 0.025
                if show_fish_identity:
                    ax.plot(offset, values.loc[fid], ".-", linewidth=0.5, markersize=5,
                        color=colors(k % 10) if fish_color is None else fish_color,
                        alpha=0.75, label=fid, zorder=2)
                else:
                    ax.plot(offset, values.loc[fid], "o", linestyle="none", markersize=2.5,
                        color=dot_color, alpha=0.9, zorder=2, label="_nolegend_")
            ax.set(xticks=x, xticklabels=conditions, ylabel=spec["ylabel"],
                   title=f"{side.capitalize()}: {spec['title']}")
            ax.set_xlim(-0.5, len(conditions) - 0.5)
            ax.set_ylim(bottom=0)
            ax.margins(y=0.15)
            if as_percent:
                ax.set_ylim(0, 1.18 if compact_layout and show_values else 1.12)
                ax.set_yticks(np.linspace(0, 1, 5))
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            elif compact_layout and show_values and np.isfinite(tops).any():
                # Headroom for the value text above the highest dot (rows share y).
                ax.set_ylim(0, max(ax.get_ylim()[1], float(np.nanmax(tops)) * 1.18))
    if show_legend:
        if show_fish_identity:
            handles, labels = axes[0, 0].get_legend_handles_labels()
            ncol = min(4, len(fish_ids))
        else:
            handles = [Line2D([], [], marker="o", linestyle="none", markersize=3, color=dot_color, label="Fish"),
                       Patch(color=bar_color, label="Mean")]
            labels, ncol = ["Fish", "Mean"], 2
        placement = (dict(loc="outside lower center") if compact_layout
                     else dict(loc="lower center", bbox_to_anchor=(0.5, -0.07)))
        fig.legend(handles, labels, ncol=ncol, frameon=False, fontsize=legend_fontsize, **placement)
    if show_title:
        # Compact (narrow, per-side) figures wrap long titles to the figure width.
        fig.suptitle(title, wrap=compact_layout)
    fig.canvas.draw()
    return fig, axes


def _plot_phase_recruitment_summary(recruitment, fish_ids, side_conditions, metrics, figsize,
                                    proportion=False, window_label=None, **style):
    """Render selected per-fish recruitment metrics with equal-fish mean bars.

    window_label (str or None) is added to the title, e.g. 'bouts 0-10 s after onset'.
    """
    repetitions = next(iter(recruitment["displays"].values()))["repetitions"]
    cohort_label = "SINGLE-FISH preview" if len(fish_ids) == 1 else f"{len(fish_ids)} fish"
    title = (cohort_label + " | significant activity | repetitions " + ", ".join(map(str, repetitions))
             + (f" | {window_label}" if window_label else "")
             + " | bars: equal-fish means; points: individual fish")
    if proportion:
        title += "\nPercentages calculated per fish; denominators shown on each row"
    return _plot_fish_bar_panels(recruitment["fish_summary"], fish_ids, side_conditions, metrics,
                                 figsize, title, proportion=proportion, **style)


def plot_phase_recruitment_counts(recruitment, fish_ids, side_conditions, figsize=(13, 8), **style):
    """Equal-fish mean count bars and individual fish points for two memberships.

    Optional style keywords (defaults reproduce the original figure): fish_color,
    mean_color (bar color), show_fish_identity (False: single-color dots, no
    lines, Fish/Mean legend), show_legend, legend_fontsize, value_fontsize,
    show_values (bar value labels), show_title, compact_layout (legend inside
    fixed-size canvases, value labels above the fish dots) and window_label
    (title text, e.g. 'bouts 0-10 s after onset').
    """
    metrics = [("n_shared_c1", "Shared with C1 during bout", "Neuron count"),
               ("n_new_after_pre", "New after own preconditioning", "Neuron count")]
    return _plot_phase_recruitment_summary(recruitment, fish_ids, side_conditions, metrics, figsize, **style)


def plot_phase_recruitment_proportions(recruitment, fish_ids, side_conditions, figsize=(13, 8), **style):
    """Plot C1 overlap and new-after-preconditioning fractions in separate rows.

    Args:
        recruitment (dict): build_phase_recruitment_analysis output containing
            per-fish fraction_c1_retained = shared C1/stimulus count / C1 count,
            and fraction_new_after_pre = new-after-own-pre count / retained count.
        fish_ids (sequence): Fish order for individual points and equal-fish means.
        side_conditions (dict): Side to ordered conditions, starting with C1.
        figsize (tuple): Figure dimensions in inches.
        **style: Same optional appearance keywords as plot_phase_recruitment_counts.

    Returns:
        tuple: Figure and axes with shape (2, number of sides). Fractions are
        displayed as percentages. Stimulus-only neurons do not contribute to
        C1 overlap. New-after-pre counts bout-active, own-preconditioning-inactive
        neurons among all retained neurons, regardless of C1 membership.
        Empty C1 pools leave the first row undefined; C1 has no preconditioning
        so its second-row values are N/A. Incomplete classifications stay missing;
        bars average defined fish fractions equally, without pooling neurons.
    """
    metrics = [
        ("fraction_c1_retained", "C1 neurons also active during bout",
         "Shared / C1-responsive\nneurons (%)"),
        ("fraction_new_after_pre", "New after own preconditioning",
         "New after preconditioning /\nall retained neurons (%)")]
    return _plot_phase_recruitment_summary(
        recruitment, fish_ids, side_conditions, metrics, figsize, proportion=True, **style)


def plot_phase_control_comparison_summary(comparison, fish_ids, figsize=(13, 8), **style):
    """Bars for a ``build_phase_control_comparison`` result (e.g. C2 vs C1).

    Row 1: number of test-bout-active neurons per fish. Row 2: percentage of
    those neurons also active during the test's own preconditioning and during
    the reference bout (per fish, then equal-fish mean). Columns are sides.
    Style keywords match plot_phase_recruitment_counts; the default here is
    still the original identified style, so pass show_fish_identity=False,
    fish_color and mean_color for the anonymous publication style. The title
    states the bout window in seconds from ``comparison['bout_bounds']``.
    Returns (figure, axes with shape (2, number of sides)).
    """
    categories = comparison["categories"]
    test_label = next(iter(categories.values()))[0]
    metrics = [dict(metric="n_count", title=f"{test_label}-active neurons", ylabel="Neuron count",
                    conditions={side: names[:1] for side, names in categories.items()}, proportion=False),
               dict(metric="fraction_of_test", title=f"Also active, % of {test_label}-active",
                    ylabel=f"% of {test_label}-active\nneurons",
                    conditions={side: names[1:] for side, names in categories.items()}, proportion=True)]
    repetitions = comparison["repetitions"]
    cohort_label = "SINGLE-FISH preview" if len(fish_ids) == 1 else f"{len(fish_ids)} fish"
    start, stop = comparison["bout_bounds"]
    title = (f"{cohort_label} | significant activity | bouts {start:g}-{stop:g} s after onset | repetitions "
             + ", ".join(map(str, repetitions)) + f" (>= {comparison['min_active_reps']} passing)")
    return _plot_fish_bar_panels(comparison["fish_summary"], fish_ids, categories, metrics,
                                 figsize, title, **style)


def plot_phase_control_shared_nopre_response(response, side, figsize=(70 / 25.4, 110 / 25.4),
                                             reference_color="0.25", test_color="#C2703D",
                                             fish_color="#9AAF9F", mean_color="#385F73",
                                             show_sem=True, show_fish_lines=False, shade_window=True,
                                             shade_bout=True, window_color="0.93", bout_color="#E9DFC9",
                                             show_legend=True, legend_fontsize=None, value_fontsize=None,
                                             show_values=True, show_difference=True, show_title=True,
                                             shade_baseline=True, baseline_color="#D5E1EA"):
    """Time course and paired per-fish mean z-score of shared, test-pre-inactive neurons.

    Draws one side of a ``build_phase_control_shared_nopre_response`` result.
    Top: equal-fish mean bout-aligned z-score of the selected neurons for the
    reference (e.g. C1) and test (e.g. C2) bouts over ``trace_window_s``, with
    optional SEM-across-fish shading, the quantification window
    (``bout_bounds``) and the bout (0 to its duration) shaded. Bottom: per-fish
    window mean z for both bouts; bars are equal-fish means (``mean_color``),
    dots are fish (``fish_color``, no identity), optional thin lines join each
    fish's pair. Fish without selected neurons are missing (not zero).
    ``show_difference`` writes the equal-fish mean reference - test difference
    above the bars; ``show_values`` labels each bar. When the response was
    baseline-corrected (``response['baseline_window_s']`` set), the y labels and
    title say so (e.g. 'Mean z-score − pre-bout') and ``shade_baseline`` shades
    the baseline span in ``baseline_color``; uncorrected figures are unchanged.

    Returns:
        tuple: Figure and a length-2 Axes array (time course, bars). No files
        are written and nothing is displayed.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    traces = response["traces"][side]
    fish = response["fish_summary"].loc[response["fish_summary"].side.eq(side)].set_index("fish_id")
    fish = fish.reindex(response["fish_ids"])
    summary = response["cohort_summary"].set_index("side").loc[side]
    labels = [f"{summary.reference_label} bout", f"{summary.test_label} bout"]
    start, stop = response["bout_bounds"]
    baseline = response.get("baseline_window_s")
    base_name = None if baseline is None else ("pre-bout" if baseline[1] <= 0 else "baseline")
    z_label = "Mean z-score" if baseline is None else f"Mean z-score − {base_name}"
    fig, axes = plt.subplots(2, 1, figsize=figsize, layout="constrained",
                             gridspec_kw=dict(height_ratios=(1.15, 1)))
    ax = axes[0]
    time = traces["time_s"]
    if shade_window:
        ax.axvspan(start, stop, color=window_color, lw=0, zorder=0)
    if baseline is not None and shade_baseline:
        ax.axvspan(*baseline, color=baseline_color, lw=0, zorder=0.5)
    if shade_bout:
        ax.axvspan(0, traces["bout_duration_s"]["reference"], color=bout_color, lw=0, zorder=0.5)
    ax.axhline(0, color="0.6", lw=0.4, zorder=1)
    for key, label, color in (("reference", labels[0], reference_color), ("test", labels[1], test_color)):
        mean, sem = traces[f"{key}_mean"], traces[f"{key}_sem"]
        if show_sem:
            ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.22, lw=0, zorder=2)
        ax.plot(time, mean, color=color, lw=1.0, label=label, zorder=3)
    ax.set(xlim=(time[0], time[-1]), xlabel="Time from bout onset (s)", ylabel=z_label)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    values = fish[["reference_mean_z", "test_mean_z"]].to_numpy(dtype=float)
    means = np.array([summary.reference_mean_z, summary.test_mean_z], dtype=float)
    x = np.arange(2)
    ax.bar(x, np.nan_to_num(means), color=mean_color, width=0.6, zorder=1)
    offsets = (np.arange(len(values)) - (len(values) - 1) / 2) * 0.03
    for offset, pair in zip(offsets, values):
        ax.plot(x + offset, pair, "o", linestyle="-" if show_fish_lines else "none",
                lw=0.4, markersize=2.5, color=fish_color, alpha=0.9, zorder=2)
    ax.axhline(0, color="0.6", lw=0.4, zorder=0)
    finite = np.concatenate([values[np.isfinite(values)], means[np.isfinite(means)], [0.0]])
    low, high = finite.min(), finite.max()
    pad = max((high - low) * 0.18, 0.1)
    ax.set_ylim(low - (pad if low < 0 else 0), high + 1.6 * pad)
    fontsize = value_fontsize or plt.rcParams["font.size"]
    label_gap = 0.05 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for position, mean in enumerate(means):
        if not np.isfinite(mean):
            ax.text(position, 0.03, "N/A", transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=fontsize, color="#555555")
        elif show_values:
            column = values[:, position]
            top = np.nanmax(np.append(column[np.isfinite(column)], mean))
            ax.annotate(f"{mean:.2f}", (position, max(top, 0) + label_gap), xytext=(0, 1), textcoords="offset points",
                        ha="center", va="bottom", fontsize=fontsize, annotation_clip=False)
    if show_difference:
        delta = summary.delta_mean_z
        text = (f"{summary.reference_label} − {summary.test_label} = {delta:+.2f} z"
                if np.isfinite(delta) else f"{summary.reference_label} − {summary.test_label}: N/A")
        ax.set_title(f"{text} (n = {summary.n_fish_defined}/{summary.n_fish} fish)", fontsize=fontsize, pad=3)
    ax.set(xticks=x, xticklabels=labels, xlim=(-0.6, 1.6),
           ylabel=f"{z_label}\n({start:g}-{stop:g} s)")
    ax.spines[["top", "right"]].set_visible(False)
    if show_legend:
        handles = [Line2D([], [], color=reference_color, lw=1, label=labels[0]),
                   Line2D([], [], color=test_color, lw=1, label=labels[1])]
        if shade_window:
            handles.append(Patch(color=window_color, label=f"{start:g}-{stop:g} s window"))
        if shade_bout:
            handles.append(Patch(color=bout_color, label="Bout"))
        if baseline is not None and shade_baseline:
            handles.append(Patch(color=baseline_color, label=f"{base_name.capitalize()} {baseline[0]:g} to {baseline[1]:g} s"))
        handles += [Line2D([], [], marker="o", linestyle="none", markersize=3, color=fish_color, label="Fish"),
                    Patch(color=mean_color, label="Mean")]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
                   fontsize=legend_fontsize, handlelength=1.2, columnspacing=0.9)
    if show_title:
        repetitions = ", ".join(map(str, response["repetitions"]))
        corrected = ("" if baseline is None else
                     f" | minus {base_name} mean ({baseline[0]:g} to {baseline[1]:g} s)")
        fig.suptitle(f"{side.capitalize()} | active in {labels[0]} and {labels[1]}, not in "
                     f"{summary.test_label} pre | {summary.n_selected_total} neurons | "
                     f"repetitions {repetitions}{corrected}", wrap=True)
    fig.canvas.draw()
    return fig, axes


def _summary_axes(figsize, separate, sharey=True, sharex=False):
    """Create a 2-by-2 grid or four independent figures, with matching scales.

    Args:
        figsize (tuple): Grid size, or each separate figure's size, in inches.
        separate (bool): Create four figures instead of one grid.
        sharey (bool or str): True shares all y scales; row shares each pair.
        sharex (bool): Share all x scales.

    Returns:
        tuple: Grid Figure (None when separate) and a (2, 2) axes array.
    """
    if not separate:
        return plt.subplots(2, 2, figsize=figsize, sharey=sharey, sharex=sharex, squeeze=False)
    axes = np.empty((2, 2), dtype=object)
    for row, column in np.ndindex(axes.shape):
        _, axes[row, column] = plt.subplots(figsize=figsize)
        if sharey and (row or column):
            reference = axes[row, 0] if sharey == "row" else axes[0, 0]
            if axes[row, column] is not reference:
                axes[row, column].sharey(reference)
        if sharex and (row or column):
            axes[row, column].sharex(axes[0, 0])
    return None, axes


def _finish_separate_panels(axes, keys, cdf=False):
    """Lay out independently labeled compact panels in row/left-right order.

    Args:
        axes (ndarray): (2, 2) axes, each owned by its own figure.
        keys (sequence): Four stable export keys in row-major order.
        cdf (bool): Reserve space for two-line CDF titles and short x ticks.

    Returns:
        dict: Ordered panel key to (Figure, Axes); no saving or display.
    """
    panels = {}
    for key, ax in zip(keys, axes.ravel()):
        fig = ax.figure
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                   handlelength=1.2, columnspacing=0.8, handletextpad=0.3, borderpad=0.1)
        ax.set_title(ax.get_title(), pad=2)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 1
        ax.tick_params(axis="both", pad=1)
        if np.allclose(ax.get_ylim(), (-0.025, 1.025)) or np.allclose(ax.get_ylim(), (0, 1.025)):
            ax.set_yticks([0, 0.5, 1])
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=2))
        bottom = 0.36 if cdf else (0.51 if "1 = active" in ax.get_xlabel() else 0.46)
        fig.subplots_adjust(left=0.28, right=0.94, bottom=bottom,
                            top=0.76 if cdf else 0.81)
        panels[key] = (fig, ax)
    return panels


def plot_family_lifetime_sparseness(sparseness, population, figsize=(14, 9),
                                   separate=False, individual_style="identified"):
    """Mirror family sparseness distributions for one fixed neuron population.

    Args:
        sparseness (dict): Output of build_family_lifetime_sparseness.
        population (str): all_kept or all_rocking.
        figsize (tuple): Figure size in inches, set beside the notebook call.
        separate (bool): Return four independently labeled figures when True.
        individual_style (str): identified or anonymous_points (gray fish dots).

    Returns:
        tuple: Figure and 2-by-2 axes, rocking/flicker rows and left/right
        columns. Fish CDFs are equally weighted; undefined neurons are excluded
        with counts retained in the bundle. With separate=True, returns an
        ordered dict of population_family_side -> (Figure, Axes), using figsize
        for each panel. No saving or forced display.
    """
    if population not in sparseness["populations"]:
        raise ValueError("Unknown sparseness population.")
    fig, axes = _summary_axes(figsize, separate, sharex=True)
    source = sparseness["tables"]["family_sparseness_cdf"]
    means = sparseness["tables"]["family_sparseness_mean_cdf"]
    for row, family in enumerate(sparseness["families"]):
        for column, side in enumerate(("left", "right")):
            selected = {"population": population, "family": family, "side": side}
            tables = []
            for table in (source, means):
                mask = np.ones(len(table), dtype=bool)
                for key, value in selected.items():
                    mask &= table[key].to_numpy() == value
                tables.append(table.loc[mask])
            plot_specificity.plot_family_sparseness_cdf(
                *tables, sparseness["fish_ids"], axes[row, column],
                f"{side.capitalize()} — {family.capitalize()}", individual_style=individual_style)
            if separate:
                ax = axes[row, column]
                population_title = "All kept" if population == "all_kept" else "All-rocking core"
                ax.set_title(f"{population_title}\n{side.capitalize()} — {family.capitalize()}")
                ax.set_xlabel("Lifetime sparseness")
                ax.set_ylabel("Cumulative\nfraction")
                ax.set_xticks([0, 0.5, 1])
            elif column:
                axes[row, column].set_ylabel("")
    if separate:
        keys = [f"{population}_{family}_{side}" for family in sparseness["families"]
                for side in ("left", "right")]
        return _finish_separate_panels(axes, keys, cdf=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False)
    fig.suptitle(f"Lifetime sparseness — {sparseness['population_labels'][population]}")
    fig.tight_layout(rect=(0, 0.075, 1, 0.96), h_pad=2)
    return fig, axes


def plot_family_sparseness_summary(sparseness, figsize=(14, 9), separate=False,
                                  individual_style="identified"):
    """Compare per-fish mean sparseness within rocking and flicker.

    Args:
        sparseness (dict): Output of build_family_lifetime_sparseness.
        figsize (tuple): Figure size in inches, set beside the notebook call.
        separate (bool): Return four independently labeled figures when True.
        individual_style (str): identified or anonymous_points.

    Returns:
        tuple: Figure and 2-by-2 axes: population rows, left/right columns.
        Individual fish and equal-fish means use defined neurons only, and
        all axes have [0, 1] scales. With separate=True, returns an ordered dict
        of population_side -> (Figure, Axes), sized individually by figsize.
        No saving or forced display.
    """
    source = sparseness["tables"]["family_sparseness_per_fish"]
    specs = []
    for population in sparseness["populations"]:
        table = source.loc[source["population"] == population].rename(columns={"family": "condition"})
        specs.append({"table": table, "value": "mean_sparseness", "order": sparseness["families"],
                      "fraction": True, "title": sparseness["population_labels"][population],
                      "key": population, "short_title": "All kept" if population == "all_kept" else "All-rocking core",
                      "short_ylabel": "Mean\nsparseness", "xlabel": "Stimulus family",
                      "ylabel": "Mean lifetime sparseness\n(defined neurons)"})
    return _mirrored_fish_metric_figure(
        sparseness, specs, "Within-family lifetime sparseness — equal fish weight", figsize,
        separate=separate, individual_style=individual_style)


def plot_response_breadth_summary(breadth_profiles, mode="breadth", figsize=(16, 10),
                                 separate=False, individual_style="identified", denominator="all_kept"):
    """Mirror rocking/flicker membership fractions with paired fish and means.

    Args:
        breadth_profiles (dict): Output of build_response_breadth_profiles.
        mode (str): breadth (0 through family size) or combinations (all exact
            memberships).
        figsize (tuple): Figure size in inches, set beside the notebook call.
        separate (bool): Return four independently labeled figures when True.
        individual_style (str): identified or anonymous_points.
        denominator (str): all_kept (default) or family_responsive. The latter
            uses prepared conditional fractions and excludes none/zero categories.

    Returns:
        tuple: Figure and 2-by-2 axes, family rows and left/right columns, all
        using [0, 1] fraction scales. With separate=True, returns an ordered dict
        of mode_family_side -> (Figure, Axes), sized individually by figsize.
        Exact combinations use binary tick codes with the variant key on x.
        No saving or forced display.
    """
    if mode not in {"breadth", "combinations"}:
        raise ValueError("mode must be breadth or combinations.")
    if denominator not in {"all_kept", "family_responsive"}:
        raise ValueError("denominator must be all_kept or family_responsive.")
    responsive = denominator == "family_responsive"
    fig, axes = _summary_axes(figsize, separate)
    category = "n_active_stimuli" if mode == "breadth" else "membership"
    source = breadth_profiles["tables"][f"response_{mode}" + ("_family_responsive" if responsive else "")]
    value_column = "fraction_family_responsive" if responsive else "fraction_kept"
    for row, family in enumerate(breadth_profiles["families"]):
        order = (list(range(len(breadth_profiles["family_labels"][family]) + 1))
                 if mode == "breadth" else breadth_profiles["combination_orders"][family])
        if responsive:
            order = order[1:]
        for column, side in enumerate(("left", "right")):
            table = source.loc[(source["side"] == side) & (source["family"] == family)]
            table = table.rename(columns={category: "condition"})
            ax = axes[row, column]
            plot_diagnostics.plot_paired_fish_values(
                table, value_column, order, breadth_profiles["fish_ids"], ax,
                ("Fraction of family-\nresponsive neurons" if responsive else "Fraction of all\nkept neurons")
                if column == 0 or separate else "",
                individual_style=individual_style)
            ax.set_title(f"{side.capitalize()} — {family.capitalize()}")
            ax.set_ylim(-0.025, 1.025)
            if separate:
                ax.set_ylabel("Responsive\nfraction" if responsive else "Kept neuron\nfraction")
                ax.set_title(f"{side.capitalize()} — {family.capitalize()} {'breadth' if mode == 'breadth' else 'combinations'}")
            if mode == "breadth":
                ax.set_xlabel("Number of active variants")
                if separate:
                    ax.tick_params(axis="x", labelrotation=0)
                    for label in ax.get_xticklabels():
                        label.set_ha("center")
                    ax.set_xlabel("Active variants (count)")
            elif separate:
                variants = breadth_profiles["family_labels"][family]
                codes = ["".join("1" if variant in label.split(" + ") else "0" for variant in variants)
                         for label in order]
                ax.set_xticks(np.arange(len(order)), codes)
                ax.tick_params(axis="x", labelrotation=45)
                for label in ax.get_xticklabels():
                    label.set_ha("right")
                ax.set_xlabel(" / ".join(variants) + "\n1 = active; 0 = inactive")
            else:
                ax.set_xticks(np.arange(len(order)), [label.replace(" + ", "\n+ ") for label in order])
                # Rotation separates the multiline labels at final column width.
                compact = figsize[0] <= 7.5
                ax.tick_params(axis="x", labelrotation=45 if compact else 0)
                for label in ax.get_xticklabels():
                    label.set_ha("right" if compact else "center")
                ax.set_xlabel("Exact active-stimulus combination")
    if separate:
        keys = [f"{mode}_{family}_{side}" for family in breadth_profiles["families"]
                for side in ("left", "right")]
        return _finish_separate_panels(axes, keys)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False)
    title = "Response breadth" if mode == "breadth" else "Exact stimulus-response memberships"
    fig.suptitle(f"{title} — equal fish weight")
    fig.tight_layout(rect=(0, 0.065, 1, 0.96), h_pad=2.2)
    return fig, axes


def plot_response_profile_panels(breadth_profiles, population, figsize=(14, 19), cmap="RdBu_r", fish_ids=None):
    """Show one mirrored signed-activity panel per fish in a fixed population.

    Args:
        breadth_profiles (dict): Output of build_response_breadth_profiles.
        population (str): all_kept or all_rocking.
        figsize (tuple): Figure size in inches.
        cmap (str): Diverging palette; both population figures share the supplied
            bundle's full-range symmetric color limits. No per-neuron scaling.
        fish_ids (sequence or None): Optional nonempty ordered subset for compact
            figure blocks. None shows the whole cohort. Color limits stay global.

    Returns:
        tuple: Figure and (n_fish, 2) axes. Panel neuron orders are independent
        and preserved in the bundle, not correspondences between sides. No I/O.
    """
    if population not in breadth_profiles["populations"]:
        raise ValueError("Unknown response-profile population.")
    fish_ids = list(breadth_profiles["fish_ids"] if fish_ids is None else fish_ids)
    if not fish_ids or len(set(fish_ids)) != len(fish_ids):
        raise ValueError("fish_ids must be nonempty and contain no duplicates.")
    if any(fid not in breadth_profiles["fish_ids"] for fid in fish_ids):
        raise ValueError("fish_ids must be a subset of the prepared cohort.")
    fig, axes = plt.subplots(len(fish_ids), 2, figsize=figsize, layout="constrained", squeeze=False)
    for row, fid in enumerate(fish_ids):
        for column, side in enumerate(("left", "right")):
            responses = breadth_profiles["profiles"][fid][side][population]["responses"]
            image = plot_specificity.plot_signed_response_profiles(
                responses, axes[row, column], f"{fid} — {side.capitalize()} (n={len(responses)})",
                breadth_profiles["profile_color_limit"], cmap=cmap)
    fig.colorbar(image, ax=axes.ravel().tolist(),
                 label="Signed z-score activity\n(AUC / integration span)", shrink=0.8)
    fig.suptitle(f"{breadth_profiles['population_labels'][population]} — continuous response profiles")
    return fig, axes


def plot_pooled_response_profiles(pooled_profiles, figsize=(3.5, 2.75), cmap="RdBu_r", color_limit=None):
    """Draw separate left/right all-fish profiles with matched rows and color scales.

    Args:
        pooled_profiles (dict): Output of build_pooled_response_profiles; raw signed
            response matrices share identical pooled neuron order and condition order.
        figsize (tuple): Each independent panel's width and height in inches.
        cmap (str): Shared diverging palette, centered at zero.
        color_limit (float or None): Shared absolute display bound; None preserves
            the prepared full range. A smaller bound clips colors only, with colorbar
            extensions indicating clipping. It does not change the response values.

    Returns:
        dict: left/right -> (Figure, Axes). Fonts follow the caller's style. No I/O.
    """
    limit = pooled_profiles["profile_color_limit"] if color_limit is None else color_limit
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("color_limit must be finite and positive.")
    panels = {}
    for side in ("left", "right"):
        responses = pooled_profiles["responses"][side]
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        image = plot_specificity.plot_signed_response_profiles(
            responses, ax, f"All fish — {side.capitalize()} (n={len(responses)})", limit, cmap=cmap)
        ax.set_ylabel("Neurons (shared order)")
        fig.colorbar(image, ax=ax, label="Signed z-score activity\n(AUC / integration span)",
                     fraction=0.055, pad=0.025,
                     extend="both" if limit < pooled_profiles["profile_color_limit"] else "neither")
        panels[side] = (fig, ax)
    return panels


def plot_response_similarity_comparison(similarity, metric, figsize=(14, 12), cmap=None):
    """Compare all kept neurons with the all-rocking core, mirroring left/right.

    Args:
        similarity (dict): Output of build_response_similarity_comparison.
        metric (str): jaccard, pearson, or cosine.
        figsize (tuple): Figure size in inches, set beside the notebook call.
        cmap (str or None): Optional shared metric palette.

    Returns:
        tuple: Figure and 2-by-2 axes: population rows, left/right columns.
        The arithmetic fish mean is displayed; no files are saved or shown.
    """
    titles = {"jaccard": "Jaccard overlap", "pearson": "Pearson response-pattern similarity",
              "cosine": "Cosine response-pattern similarity"}
    if metric not in titles:
        raise ValueError("metric must be jaccard, pearson, or cosine.")
    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained", squeeze=False)
    for row, population in enumerate(similarity["populations"]):
        for column, side in enumerate(("left", "right")):
            image = plot_specificity.plot_stimulus_similarity_matrix(
                similarity["mean_matrices"][population][side][metric], axes[row, column],
                title=f"{side.capitalize()}\n{similarity['population_labels'][population]}",
                metric=metric, cmap=cmap)
    fig.colorbar(image, ax=axes.ravel().tolist(), label=f"{metric.capitalize()} (equal-fish mean)", shrink=0.85)
    fig.suptitle(titles[metric])
    return fig, axes


def _mirrored_fish_metric_figure(analysis, row_specs, title, figsize, separate=False,
                                individual_style="identified"):
    """Arrange paired per-fish measurements with common scales and cohort colors."""
    fig, axes = _summary_axes(figsize, separate, sharey="row")
    for row, spec in enumerate(row_specs):
        for column, side in enumerate(("left", "right")):
            table = spec["table"].loc[spec["table"]["side"] == side]
            if "summary_type" in spec:
                table = table.loc[table["summary_type"] == spec["summary_type"]]
            ax = axes[row, column]
            plot_diagnostics.plot_paired_fish_values(
                table, spec["value"], spec["order"], analysis["fish_ids"], ax, spec["ylabel"],
                individual_style=individual_style)
            ax.set_title(f"{side.capitalize()} — {spec['title']}")
            if spec.get("fraction", False):
                ax.set_ylim(-0.025, 1.025)
            else:
                ax.axhline(0, color="0.7", linewidth=0.7, zorder=0)
            if separate:
                ax.set_title(f"{side.capitalize()} — {spec['short_title']}")
                ax.set_ylabel(spec["short_ylabel"])
                ax.set_xlabel(spec.get("xlabel", "Stimulus"))
            elif column:
                ax.set_ylabel("")
    if separate:
        keys = [f"{spec['key']}_{side}" for spec in row_specs for side in ("left", "right")]
        return _finish_separate_panels(axes, keys)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.075, 1, 0.96), h_pad=2.0)
    return fig, axes


def plot_recruitment_activity_summary(analysis, figsize=(14, 9), separate=False,
                                       individual_style="identified"):
    """Plot mirrored recruitment fractions and signed activity, with one dot per fish.

    Args:
        analysis (dict): Output of build_recruitment_containment_analysis.
        figsize (tuple): Figure size in inches, kept beside the notebook call.
        separate (bool): Return four independently labeled figures when True.
        individual_style (str): identified or anonymous_points.

    Returns:
        tuple: Figure and 2-by-2 axes; rows share y limits across left/right.
        With separate=True, returns an ordered dict of metric_side ->
        (Figure, Axes), using figsize per panel. No saving or forced display.
    """
    table, order = analysis["tables"]["recruitment"], analysis["condition_labels"]
    specs = [
        {"table": table, "value": "active_fraction", "order": order, "fraction": True,
         "key": "recruitment", "short_title": "Recruitment", "short_ylabel": "Active\nfraction",
         "title": "recruitment", "ylabel": "Fraction of kept\nneurons active"},
        {"table": table, "value": "mean_normalized_auc", "order": order,
         "key": "response_window_activity", "short_title": "Response-window activity", "short_ylabel": "Mean\nz-score",
         "title": "response-window activity", "ylabel": "Mean z-score\n(AUC / integration span)"},
    ]
    return _mirrored_fish_metric_figure(
        analysis, specs, "Recruitment and activity — equal fish weight", figsize,
        separate=separate, individual_style=individual_style)


def plot_recruitment_containment_matrices(analysis, figsize=(14, 12), cmap="viridis"):
    """Plot equal-fish directional containment and Jaccard in mirrored columns.

    Args:
        analysis (dict): Output of build_recruitment_containment_analysis.
        figsize (tuple): Figure size in inches.
        cmap (str): Shared [0, 1] fraction color scale; missing cells are gray.

    Returns:
        tuple: Figure and 2-by-2 axes. Containment row A/column B is |A & B|/|A|.
        No files are saved and no interactive display is forced.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained", squeeze=False)
    for row, metric in enumerate(("containment", "jaccard")):
        for column, side in enumerate(("left", "right")):
            image = plot_diagnostics.plot_fraction_matrix(
                analysis["mean_matrices"][side][metric], axes[row, column],
                title=f"{side.capitalize()} — {'directional containment' if row == 0 else 'Jaccard overlap'}",
                xlabel="Target stimulus B" if row == 0 else "Stimulus B",
                ylabel="Source stimulus A" if row == 0 else "Stimulus A", cmap=cmap)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Fraction (equal-fish mean)", shrink=0.85)
    fig.suptitle("Response overlap and containment")
    return fig, axes


def plot_recruitment_containment_summary(analysis, figsize=(14, 9), separate=False,
                                        individual_style="identified"):
    """Plot per-fish containment in control and in the intersection of rocking variants.

    Args:
        analysis (dict): Output of build_recruitment_containment_analysis.
        figsize (tuple): Figure size in inches.
        separate (bool): Return four independently labeled figures when True.
        individual_style (str): identified or anonymous_points.

    Returns:
        tuple: Figure and 2-by-2 axes. Denominators are source-stimulus active
        populations, not the whole cohort. Empty sources leave gaps. With
        separate=True, returns an ordered dict of metric_side -> (Figure, Axes),
        using figsize per panel. No saving or forced display.
    """
    table, labels = analysis["tables"]["containment_summary"], analysis["condition_labels"]
    selection = analysis["side_selections"]["left"]
    n_rocking = len(selection["groups"]["rocking"])
    specs = [
        {"table": table, "value": "fraction_contained", "order": labels[1:], "fraction": True,
         "key": "to_control", "short_title": "Control containment", "short_ylabel": "Contained\nfraction",
         "summary_type": "to_control", "title": "contained in control",
         "ylabel": "Fraction also active\nto control"},
        {"table": table, "value": "fraction_contained", "order": labels[1 + n_rocking:],
         "key": "to_all_rocking", "short_title": "All-rocking containment", "short_ylabel": "Contained\nfraction",
         "fraction": True, "summary_type": "to_all_rocking", "title": "contained in all rocking variants",
         "ylabel": "Fraction also active to\nevery rocking variant"},
    ]
    return _mirrored_fish_metric_figure(
        analysis, specs, "Containment within shared response populations", figsize,
        separate=separate, individual_style=individual_style)


def build_all_fish_raster_figure(
    all_fish_data,
    fish_ids,
    stim_order,
    reference_fish,
    timing,
    raster_settings,
    stimuli_colors,
    stimuli_linestyles,
    figsize=(8, 8),
):
    """Build and order a configured all-fish raster figure.

    Args:
        all_fish_data (dict): Fish ID to aligned trace bundles.
        fish_ids (sequence): Fish IDs in pooled neuron order.
        stim_order (sequence): Stimuli in raster block order.
        reference_fish (dict): Stimulus map, durations, and reference traces.
        timing (dict): Imaging frame rate and prestimulus duration.
        raster_settings (dict): Trace, repetition, and neuron-sort settings.
        stimuli_colors (dict): Stimulus labels to line colors.
        stimuli_linestyles (dict): Stimulus labels to line styles.
        figsize (tuple): Matplotlib figure size in inches.

    Returns:
        dict: Pooled matrix, optional left-right index, displayed neuron order,
        and the figure, axes, and raster image.
    """
    prepared = build_all_fish_raster_inputs(
        all_fish_data, fish_ids, stim_order, reference_fish, timing, raster_settings,
    )
    flat_matrix_all_fish = prepared["flat_matrix_all_fish"]
    raster_neuron_order = prepared["raster_neuron_order"]

    fig, ax, image, neuron_order = plot_all_fish.plot_allfish_flat_raster(
        data=flat_matrix_all_fish,
        trial_aligned_traces=reference_fish["trial_aligned_traces_z_core"],
        stim_order=stim_order,
        stimuli_id_map=reference_fish["stimuli_id_map"],
        stimuli_durations=reference_fish["stimuli_durations"],
        stimuli_colors=stimuli_colors,
        stimuli_linestyles=stimuli_linestyles,
        fps_2p=timing["fps_2p"],
        t_pre_s=timing["t_pre_s"],
        combine_mode=raster_settings["combine_mode"],
        sort_mode=("corravg" if raster_neuron_order is not None else raster_settings["raster_sort_mode"]),
        neuron_order=raster_neuron_order,
        sort_label=prepared["raster_sort_label"],
        is_binary=False,
        show_mean_trace=True,
        mean_ylabel="Mean\nz-score",
        figsize=figsize,
        fish_id=f"all_fish_{slugify_label(raster_settings.get('analysis_label', raster_settings.get('experiment_name', 'analysis')))}",
    )
    if raster_settings["trace_type"] == "zscore":
        image.colorbar.set_label("Z-score")
    return {
        "flat_matrix_all_fish": flat_matrix_all_fish,
        "raster_left_right_index": prepared["raster_left_right_index"],
        "neuron_order": neuron_order,
        "figure": fig,
        "axes": ax,
        "image": image,
    }


def build_all_fish_stimulus_figures(all_fish_data, fish_ids, stim_order, reference_fish,
                                    timing, raster_settings, side_stimuli,
                                    neuron_order=None, z_limits=(0, 10), mean_ylim=None,
                                    raster_figsize=(12, 3.5), mean_figsize=(12, 3.5),
                                    combined_figsize=(12, 5), cmap="Greys"):
    """Build separate and combined stimulus panels for each requested side.

    Input cohort/timing/settings match build_all_fish_raster_figure. side_stimuli
    maps side labels to nonempty stimulus-ID subsets in desired column order.
    All figures reuse one trial-mean z-score display and full neuron permutation;
    a supplied order can be taken directly from the existing raster. Color and
    trace scales match across sides/layouts. Dimensions are inches per figure.

    Returns a dict with display (including original/displayed row metadata),
    figures and axes keyed by side_layout (raster, mean, combined). No file
    writes, forced display, changes to old raster settings, or new filtering.
    """
    prepared = build_stimulus_panel_display(all_fish_data, fish_ids, stim_order,
        reference_fish, timing, raster_settings, neuron_order=neuron_order)
    return plot_all_fish_stimulus_figures(prepared, side_stimuli, z_limits=z_limits,
        mean_ylim=mean_ylim, raster_figsize=raster_figsize, mean_figsize=mean_figsize,
        combined_figsize=combined_figsize, cmap=cmap)


def plot_all_fish_stimulus_figures(prepared, side_stimuli, z_limits=(0, 10),
                                   mean_ylim=None, raster_figsize=(12, 3.5),
                                   mean_figsize=(12, 3.5), combined_figsize=(12, 5),
                                   cmap="Greys", side_order_sources=None,
                                   layouts=("raster", "mean", "combined"),
                                   mean_mode="equal_fish", show_fish_traces=True,
                                   proportional_widths=False, show_legend=True,
                                   legend_fontsize=None, combined_height_ratios=(3, 1.5)):
    """Redraw all side/layout variants from a previously sorted display.

    prepared is the unchanged build_stimulus_panel_display result; side_stimuli
    selects nonempty stimulus-ID subsets in column order. Appearance arguments
    match build_all_fish_stimulus_figures. Return the same display/figures/axes
    bundle, without loading traces, rebuilding trial means, sorting, or mutating
    prepared data. The inexpensive equal-fish mean is drawn from cached traces.
    Call repeatedly for font/size/color/limit edits without rerunning sorting.
    layouts selects raster, mean and/or combined (default: all three).
    mean_mode selects equal_fish or pooled_neurons; show_fish_traces toggles
    individual-fish traces. Both z-score and significant-raster displays work;
    z_limits applies to the selected trace units (use (0, 1) for activity).
    proportional_widths=True ends each column at its own time bounds and sizes
    its width by duration, preserving a common physical seconds scale. Default
    False preserves equal-width columns with shared x limits.
    show_legend/legend_fontsize control the phase legend (None keeps the
    axes-label font size); defaults preserve the existing figure.
    combined_height_ratios sets relative (raster, mean trace) row heights in
    the combined layout; the default (3, 1.5) keeps the existing proportions.

    Optional side_order_sources maps requested sides to cached
    build_left_right_active_overlap_diagnostics results. Reuse their exact
    diagnostic_neuron_order after checking fish/retained/source row identities
    and a complete permutation. Each side then uses its own display, returned
    as side_displays in addition to the existing result keys. No neurons are
    filtered, z-scores/means rescaled, or activity decisions recalculated.
    """
    layouts = tuple(layouts)
    if (not layouts or len(set(layouts)) != len(layouts)
            or not set(layouts) <= {"raster", "mean", "combined"}):
        raise ValueError("layouts must select unique raster, mean, or combined entries.")
    if mean_mode not in {"equal_fish", "pooled_neurons"}:
        raise ValueError("mean_mode must be 'equal_fish' or 'pooled_neurons'.")
    if not side_stimuli or any(not ids or len(set(ids)) != len(ids)
        or not set(ids) <= set(prepared["stimulus_ids"]) for ids in side_stimuli.values()):
        raise ValueError("side_stimuli must contain nonempty unique subsets of stim_order.")
    side_displays = {}
    if side_order_sources is not None:
        if not set(side_stimuli) <= set(side_order_sources):
            raise ValueError("side_order_sources must include every requested side.")
        columns = ["fish_id", "neuron_id", "source_neuron_index"]
        expected_rows = prepared["row_metadata"][columns].to_numpy()
        n_rows = len(expected_rows)
        for side in side_stimuli:
            source = side_order_sources[side]
            rows = source.get("source_row_metadata")
            if (rows is None or not set(columns) <= set(rows.columns)
                    or not np.array_equal(rows[columns].to_numpy(), expected_rows)):
                raise ValueError(f"{side}: cached order source identities differ from stimulus panel rows; rerun preparation.")
            diagnostic_rows = source["active_trace_diagnostic"]["row_metadata"]
            if not np.array_equal(diagnostic_rows[["fish_id", "neuron_id"]].to_numpy(), expected_rows[:, :2]):
                raise ValueError(f"{side}: cached diagnostic rows differ from the source identities.")
            order = np.asarray(source["diagnostic_neuron_order"])
            if (order.shape != (n_rows,) or not np.issubdtype(order.dtype, np.integer)
                    or (order < 0).any() or (order >= n_rows).any()
                    or not (np.bincount(order, minlength=n_rows) == 1).all()):
                raise ValueError(f"{side}: cached order must contain every pooled neuron exactly once.")
            side_displays[side] = {**prepared, "neuron_order": order,
                "displayed_row_metadata": prepared["row_metadata"].iloc[order].reset_index(drop=True),
                "sort_mode": "decision_then_mean"}
    figures, axes = {}, {}
    for side, ids in side_stimuli.items():
        display = side_displays.get(side, prepared)
        sizes = {"raster": raster_figsize, "mean": mean_figsize, "combined": combined_figsize}
        for layout in layouts:
            key = f"{side}_{layout}"
            figures[key], axes[key] = plot_all_fish.plot_stimulus_response_panels(
                display, ids, layout, figsize=sizes[layout], z_limits=z_limits,
                mean_ylim=mean_ylim, cmap=cmap, title=f"{side.capitalize()} stimuli",
                mean_mode=mean_mode, show_fish_traces=show_fish_traces,
                proportional_widths=proportional_widths, show_legend=show_legend,
                legend_fontsize=legend_fontsize, combined_height_ratios=combined_height_ratios)
    result = {"display": prepared, "figures": figures, "axes": axes}
    if side_order_sources is not None:
        result["side_displays"] = side_displays
    return result


def plot_lifetime_sparseness_analysis(
    all_fish_data,
    fish_ids,
    reference_fish,
    timing,
    selected_stimuli,
    lifetime_sparseness_threshold,
    stimuli_colors,
    stimuli_linestyles,
    combine_mode="concat",
    sparseness_figsize=(5, 4),
    raster_figsize=(12, 8),
    analysis_label="",
):
    """Plot lifetime sparseness and a high-sparseness z-score raster.

    Args:
        all_fish_data (dict): Fish ID to aligned trace bundles.
        fish_ids (sequence): Fish IDs in pooled neuron order.
        reference_fish (dict): Stimulus map, durations, and reference traces.
        timing (dict): Imaging frame rate and prestimulus duration.
        selected_stimuli (sequence): Stimulus IDs or names to analyze.
        lifetime_sparseness_threshold (float): Strict high-sparseness cutoff.
        stimuli_colors (dict): Stimulus labels to line colors.
        stimuli_linestyles (dict): Stimulus labels to line styles.
        combine_mode (str): Repetition combination mode for the raster.
        sparseness_figsize (tuple): Scatter figure size in inches.
        raster_figsize (tuple): Raster figure size in inches.
        analysis_label (str): Figure and filename label.

    Returns:
        dict: Summary table, stimulus selection, prepared raster data, and
        sparseness and optional raster figures.
    """
    if combine_mode not in {"mean", "concat"}:
        raise ValueError("combine_mode must be 'mean' or 'concat'.")
    prepared = build_lifetime_sparseness_summary(
        all_fish_data, fish_ids, reference_fish, timing, selected_stimuli,
    )
    selection = prepared["selection"]
    summary_table = prepared["summary_table"]

    fig_sparseness, ax_sparseness = plt.subplots(figsize=sparseness_figsize)
    plot_specificity.plot_stimulus_specificity_sparseness(
        summary_table,
        selected_stimulus_labels=selection["stimulus_labels"],
        analysis_label=analysis_label,
        ax=ax_sparseness,
    )
    if sparseness_figsize[0] <= 3.6:
        ax_sparseness.set_title("Lifetime sparseness\nvs maximum response")
        handles, labels = ax_sparseness.get_legend_handles_labels()
        if ax_sparseness.get_legend() is not None:
            ax_sparseness.get_legend().remove()
        fig_sparseness.legend(handles, labels, title="Preferred stimulus", ncol=2,
                              loc="lower center", frameon=False)
        for collection in ax_sparseness.collections:
            collection.set_sizes([6])
            collection.set_rasterized(True)
        fig_sparseness.tight_layout(rect=(0, 0.40, 1, 1))
    else:
        fig_sparseness.tight_layout()
    plt.show()

    high_sparseness = build_high_sparseness_raster_data(
        all_fish_data=all_fish_data,
        fish_ids=fish_ids,
        summary_table=summary_table,
        stim_order=selection["stimulus_ids"],
        preferred_stimulus_order=selection["stimulus_labels"],
        lifetime_sparseness_threshold=lifetime_sparseness_threshold,
        combine_mode=combine_mode,
        trace_type="zscore",
    )
    if high_sparseness["matrix"].shape[0] == 0:
        print("No neurons exceeded the selected lifetime-sparseness threshold.")
        high_sparseness_figure = None
    else:
        high_sparseness_figure, _, high_sparseness_image, _ = plot_all_fish.plot_allfish_flat_raster(
            data=high_sparseness["matrix"],
            trial_aligned_traces=reference_fish["trial_aligned_traces_z_core"],
            stim_order=selection["stimulus_ids"],
            stimuli_id_map=reference_fish["stimuli_id_map"],
            stimuli_durations=reference_fish["stimuli_durations"],
            stimuli_colors=stimuli_colors,
            stimuli_linestyles=stimuli_linestyles,
            fps_2p=timing["fps_2p"],
            t_pre_s=timing["t_pre_s"],
            combine_mode=combine_mode,
            sort_mode="unsorted",
            neuron_order=high_sparseness["plot_neuron_order"],
            sort_label=f"lifetime sparseness > {lifetime_sparseness_threshold}",
            is_binary=False,
            show_mean_trace=True,
            mean_ylabel="Mean\nz-score",
            figsize=raster_figsize,
            fish_id=f"all_fish_{slugify_label(analysis_label or 'analysis')}_high_lifetime_sparseness_zscore",
            vmax=4,
        )
        if raster_figsize[0] <= 7.5:
            high_sparseness_figure.axes[0].set_title(
                f"High lifetime sparseness (> {lifetime_sparseness_threshold})")
        high_sparseness_image.colorbar.set_label("Z-score")
        plt.show()

    return {
        "summary_table": summary_table,
        "selection": selection,
        "sparseness_figure": fig_sparseness,
        "high_sparseness": high_sparseness,
        "high_sparseness_figure": high_sparseness_figure,
    }


def build_plot_all_fish_mean_zscore_traces(
    all_fish_data,
    fish_ids,
    stim_order,
    reference_fish,
    timing,
    stimuli_colors,
    stimuli_linestyles,
    figsize=(7, 4.5),
    legend_names=None,
):
    """Plot all-fish mean z-score traces in selected stimulus order.

    Args:
        all_fish_data (dict): Fish ID to aligned trace bundles.
        fish_ids (sequence): Fish IDs in pooled mean row order.
        stim_order (sequence): Stimulus IDs or names in plotted order.
        reference_fish (dict): Stimulus map, durations, and reference traces.
        timing (dict): Imaging frame rate and peri-stimulus seconds.
        stimuli_colors (dict): Stimulus labels to line colors.
        stimuli_linestyles (dict): Stimulus labels to line styles.
        figsize (tuple): Matplotlib figure size in inches.
        legend_names (dict, optional): Stimulus label -> legend text.

    Returns:
        dict: Mean traces, resolved stimulus IDs/labels, figure, axes, and colors.
    """
    selection = trial_alignment.resolve_selected_stimuli(
        stim_order,
        stimuli_id_map=reference_fish["stimuli_id_map"],
        available_stimuli=reference_fish["trial_aligned_traces_z_core"].keys(),
    )
    mean_traces = build_pooled_mean_trace_by_stimulus(
        all_fish_data=all_fish_data,
        fish_ids=fish_ids,
        stim_order=selection["stimulus_ids"],
        trace_type="zscore",
        use_kept_neurons=True,
    )
    fig, ax, colors_used, _ = plot_all_fish.plot_stimulus_means(
        mean_traces=mean_traces,
        stimuli_ids=selection["stimulus_ids"],
        stimuli_names=selection["stimulus_labels"],
        title_prefix="",
        fps_2p=timing["fps_2p"],
        t_post_s=timing["t_post_s"],
        t_pre_s=timing["t_pre_s"],
        stimuli_durations=reference_fish["stimuli_durations"],
        plots_path=None,
        prefix=None,
        save=False,
        stimuli_colors=stimuli_colors,
        stimuli_linestyles=stimuli_linestyles,
        close_after=False,
        kept_cells=None,
        comment="all_stimuli",
        figsize=figsize,
        ylabel="Mean z-score",
        legend_names=legend_names,
    )
    return {
        "mean_traces": mean_traces,
        "stimulus_ids": selection["stimulus_ids"],
        "stimulus_labels": selection["stimulus_labels"],
        "figure": fig,
        "axes": ax,
        "colors_used": colors_used,
    }


def plot_left_right_active_overlap_diagnostics(
    all_fish_data,
    fish_ids,
    reference_fish,
    timing,
    side_stimuli,
    show_overlap=True,
    show_significant_raster=True,
    active_fraction_threshold=0.10,
    min_epoch_s=1.0,
    min_active_reps=2,
    expected_reps=4,
    require_expected_reps=True,
    motion_onset_s=8.0,
    tau_s=6.0,
    motion_duration_key="motion_sec",
    overlap_figsize=(5, 4),
    raster_figsize=(12, 7),
):
    """Plot overlap heatmaps and significant-raster diagnostics per side.

    Args:
        all_fish_data (dict): Fish ID to aligned trace bundles.
        fish_ids (sequence): Fish IDs in pooled neuron order.
        reference_fish (dict): Stimulus map, durations, and reference traces.
        timing (dict): Imaging frame rate and prestimulus duration.
        side_stimuli (dict): Left/right sides to ordered stimulus selections.
        show_overlap (bool): Draw the overlap heatmaps.
        show_significant_raster (bool): Draw pooled active-trace diagnostics.
        active_fraction_threshold (float): Minimum active-trial fraction.
        min_epoch_s (float): Minimum active epoch in seconds.
        min_active_reps (int): Minimum active repetitions.
        expected_reps (int): Configured repetition count.
        require_expected_reps (bool): Require the configured repetition count.
        motion_onset_s (float): Motion onset after stimulus start, in seconds.
        tau_s (float): Response-window extension in seconds.
        motion_duration_key (str): Duration field in stimulus metadata.
        overlap_figsize (tuple): Heatmap size in inches.
        raster_figsize (tuple): Active diagnostic size in inches.

    Returns:
        dict: Side name to prepared overlap and trace diagnostic data, plus
        overlap_figure and diagnostic_figure when those figures are drawn.
    """
    results = build_left_right_active_overlap_diagnostics(
        all_fish_data, fish_ids, reference_fish, timing, side_stimuli,
        active_fraction_threshold=active_fraction_threshold, min_epoch_s=min_epoch_s,
        min_active_reps=min_active_reps, expected_reps=expected_reps,
        require_expected_reps=require_expected_reps, motion_onset_s=motion_onset_s,
        tau_s=tau_s, motion_duration_key=motion_duration_key,
    )
    return plot_prepared_left_right_active_overlap_diagnostics(
        results, reference_fish, timing, show_overlap=show_overlap,
        show_significant_raster=show_significant_raster,
        overlap_figsize=overlap_figsize, raster_figsize=raster_figsize,
    )


def plot_prepared_left_right_active_overlap_diagnostics(
    prepared, reference_fish, timing, show_overlap=True,
    show_significant_raster=True, overlap_figsize=(5, 4), raster_figsize=(12, 7),
):
    """Redraw cached Cell 06 overlap/raster diagnostics without preparation.

    prepared is build_left_right_active_overlap_diagnostics output. Timing
    supplies fps_2p/t_pre_s for display; no activity decisions or orders are
    recalculated. Returns side dictionaries with optional figure handles,
    sharing the cached arrays/order vectors but not mutating prepared.
    """
    if set(prepared) != {"left", "right"}:
        raise ValueError("prepared must contain exactly 'left' and 'right'.")
    results = {side: dict(prepared[side]) for side in ("left", "right")}
    for side, diagnostic_data in results.items():
        if show_overlap:
            fig, ax = plt.subplots(figsize=overlap_figsize)
            diagnostic_data["overlap_figure"] = fig
            sns.heatmap(
                diagnostic_data["matrix_to_plot"],
                vmin=0,
                vmax=1,
                square=True,
                annot=True,
                annot_kws={"size": "small"},
                fmt=".2f",
                cmap="viridis",
                cbar_kws={"label": "Jaccard overlap"},
                ax=ax,
            )
            ax.set(title=f"{side.capitalize()} active-neuron overlap", xlabel="", ylabel="")
            plt.tight_layout()
            plt.show()

        if show_significant_raster:
            diagnostic = diagnostic_data["active_trace_diagnostic"]
            if diagnostic["trace_matrix"].shape[0] == 0:
                print(f"No active neurons passed the {side} settings.")
            else:
                diagnostic_figure, _, _ = plot_diagnostics.plot_active_trace_decision_diagnostic(
                    diagnostic,
                    fps_2p=timing["fps_2p"],
                    stimuli_durations=reference_fish["stimuli_durations"],
                    t_pre_s=timing["t_pre_s"],
                    sort_mode=None,
                    neuron_order=diagnostic_data["diagnostic_neuron_order"],
                    trace_cmap="Greys",
                    show_active_count_trace=True,
                    active_count_threshold=0.5,
                    active_count_ylabel="# Active neurons",
                    active_count_color="black",
                    active_count_height_ratio=1.8,
                    figsize=raster_figsize,
                )
                diagnostic_data["diagnostic_figure"] = diagnostic_figure
                plt.show()

    return results


def plot_shared_control_auc(analysis, metric="normalized_auc", figsize=(85 / 25.4, 60 / 25.4)):
    """Plot per-fish control-minus-stimulus differences for pairwise shared neurons.

    analysis is build_shared_control_auc_analysis's result. metric is raw_auc
    (z-score seconds) or normalized_auc (AUC / actual integration span, z-score).
    Return side -> (Figure, Axes), with common y limits, one gray dot per finite
    fish/condition and a black equally weighted fish mean. Empty intersections
    leave gaps; the horizontal zero line separates stronger control from weaker.
    No tests, file writes, reclassification or forced display are performed.
    """
    if metric not in {"raw_auc", "normalized_auc"}:
        raise ValueError("metric must be raw_auc or normalized_auc.")
    table = analysis["tables"]["shared_auc_per_fish"]
    value = f"mean_delta_{metric}"
    finite = table.loc[np.isfinite(table[value]), value].to_numpy()
    low, high = (min(0, finite.min()), max(0, finite.max())) if finite.size else (-1, 1)
    pad = max((high - low) * 0.12, 0.1)
    ylabel = "Control − stimulus\n" + ("AUC (z-score s)" if metric == "raw_auc" else "Normalized AUC (z-score)")
    panels = {}
    for side, selection in analysis["side_selections"].items():
        fig, ax = plt.subplots(figsize=figsize)
        plot_diagnostics.plot_paired_fish_values(table.loc[table.side.eq(side)], value,
            selection["condition_labels"], analysis["fish_ids"], ax, ylabel,
            individual_style="anonymous_points")
        ax.axhline(0, color="0.4", linestyle="--", linewidth=0.5, zorder=0)
        ax.set_ylim(low - pad, high + pad)
        ax.set_title(f"{side.capitalize()}: shared with {selection['control_label']}")
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.60, 0.005),
                   frameon=False, ncol=2, handlelength=1.1, columnspacing=0.8)
        fig.subplots_adjust(left=0.25, right=0.97, bottom=0.30, top=0.86)
        panels[side] = (fig, ax)
    return panels


def _style_fish_and_mean(ax, fish_color, mean_color, fish_marker_size=None):
    """Recolor anonymous fish dots and the Mean line; optionally resize fish dots."""
    for line in ax.lines:
        is_mean = line.get_label() == "Mean"
        line.set_color(mean_color if is_mean else fish_color)
        if fish_marker_size is not None and not is_mean:
            line.set_markersize(fish_marker_size)


def _p_value_stars(p_value):
    """Return the conventional significance mark for one adjusted p-value."""
    if not np.isfinite(p_value):
        return ""
    return "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"


def plot_shared_strength_vs_control(strength, figsize=(85 / 25.4, 55 / 25.4),
                                    fish_color="#9AAF9F", mean_color="#385F73",
                                    label_by_id=None, title="Shared-neuron Δ",
                                    ylabel="Stimulus − control (z)", show_stats=True,
                                    fish_marker_size=None):
    """Plot per-fish stimulus-minus-control strength with Holm-adjusted marks.

    Args:
        strength (dict): test_shared_strength_vs_control output. Positive
            values mean the stimulus drove the shared neurons more than control.
        figsize (tuple): Final size in inches for each side's figure.
        fish_color, mean_color (str): Anonymous fish dots and equal-fish mean.
        label_by_id (dict or None): Optional stimulus ID -> x tick label;
            None keeps the stored condition names. Order never changes.
        title, ylabel (str): Panel title (side is prepended) and y-axis label.
        show_stats (bool): Draw p_holm marks (*, **, ***, ns) above stimuli.
        fish_marker_size (float or None): Fish dot size in points; None keeps 2.

    Returns:
        dict: side -> (Figure, Axes) with common y limits. Missing fish leave
        gaps. No analysis, file writes or forced display are performed.
    """
    per_fish, stats = strength["per_fish"], strength["stats"]
    finite = per_fish.loc[np.isfinite(per_fish["delta"]), "delta"].to_numpy()
    low, high = (min(0, finite.min()), max(0, finite.max())) if finite.size else (-1, 1)
    pad = max((high - low) * 0.12, 0.05)
    top = high + pad * (2.6 if show_stats else 1)
    panels = {}
    for side, selection in strength["side_selections"].items():
        ids = list(selection["stimulus_ids"])
        labels = [label_by_id.get(sid, name) if label_by_id else name
                  for sid, name in zip(ids, selection["condition_labels"])]
        label_of = dict(zip(ids, labels))
        table = per_fish.loc[per_fish.side.eq(side)].assign(
            condition=lambda rows: rows.stimulus_id.map(label_of))
        fig, ax = plt.subplots(figsize=figsize)
        plot_diagnostics.plot_paired_fish_values(table, "delta", labels, strength["fish_ids"],
            ax, ylabel, individual_style="anonymous_points")
        _style_fish_and_mean(ax, fish_color, mean_color, fish_marker_size)
        ax.axhline(0, color="0.6", linestyle="--", linewidth=0.45, zorder=0)
        ax.set_ylim(low - pad, top)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if show_stats:
            side_stats = stats.loc[stats.side.eq(side)].set_index("stimulus_id")
            for x, sid in enumerate(ids):
                mark = _p_value_stars(side_stats.at[sid, "p_holm"])
                ax.text(x, high + pad * 1.3, mark, ha="center", va="bottom",
                        fontsize=plt.rcParams["xtick.labelsize"], color="0.15")
        ax.set_title(f"{side.capitalize()}: {title} vs {selection['control_label']}",
                     loc="left", pad=3)
        handles, legend_labels = ax.get_legend_handles_labels()
        ax.legend(handles, legend_labels, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                  frameon=False, ncol=2, handlelength=1.2, handletextpad=0.4,
                  columnspacing=0.9, borderaxespad=0.1)
        fig.tight_layout(pad=0.4)
        panels[side] = (fig, ax)
    return panels


def plot_recruitment_strength_summary(analysis, shared_auc, figsize=(85 / 25.4, 110 / 25.4),
                                      fish_color="#9AAF9F", mean_color="#385F73",
                                      side_stimuli=None, ylabels=None, show_legend=True,
                                      legend_fontsize=None, show_title=True, title_suffix=None,
                                      control_stats=None, strength_vs_control=None,
                                      fish_marker_size=None):
    """Stack population activity, recruitment and shared-neuron strength per side.

    Args:
        analysis (dict): build_recruitment_containment_analysis output, with
            one recruitment row per fish/side/condition and explicit ID order.
        shared_auc (dict): build_shared_control_auc_analysis output for the same
            fish and controls. Uses mean_delta_normalized_auc, in z-score units.
        figsize (tuple): Final size in inches for each side's three-row figure.
        fish_color, mean_color (str): Anonymous fish dots and equal-fish mean.
        side_stimuli (dict or None): Optional side-to-stimulus-ID permutations
            for display. Include every analyzed condition exactly once on each
            side; labels and all three rows follow IDs without changing data.
        ylabels (sequence or None): Optional three y-axis labels replacing the
            defaults (e.g. window mean z-score wording for phase adapters).
        show_legend (bool), legend_fontsize (float or None): Fish/Mean legend;
            None follows rcParams. show_title (bool): side suptitle.
        title_suffix (str or None): Optional second title line under the side
            title, e.g. the analysed repetitions 'trials 2, 3, 4 (>= 2/3)'.
            None (default) keeps the original '<Side> stimuli' title.
        control_stats (DataFrame or None): test_recruitment_vs_control output;
            draws p_holm marks (*, **, ***, ns) above stimuli in rows 1-2.
        strength_vs_control (dict or None): test_shared_strength_vs_control
            output for shared_auc. Row 3 then shows stimulus - control (positive
            = stimulus stronger) with its p_holm marks; None keeps the original
            control - stimulus row without marks.
        fish_marker_size (float or None): Fish dot size in points; None keeps 2.

    Returns:
        dict: side -> (Figure, length-3 Axes array). Stimuli align by ID, with
        common compact labels only on the bottom row and one Fish/Mean legend.
        The control's undefined self-comparison stays missing in the last row.
        Original measurement windows, populations and NaNs are preserved; y
        scales match across sides. No analysis, file writes or forced display.
    """
    if list(analysis["fish_ids"]) != list(shared_auc["fish_ids"]):
        raise ValueError("Recruitment and shared AUC must use the same fish order.")
    if set(analysis["side_selections"]) != set(shared_auc["side_selections"]):
        raise ValueError("Recruitment and shared AUC must use the same sides.")
    if side_stimuli is not None:
        if set(side_stimuli) != set(analysis["side_selections"]):
            raise ValueError("side_stimuli must include every summary side.")
        for side, selection in analysis["side_selections"].items():
            requested = list(side_stimuli[side])
            if (len(requested) != len(set(requested))
                    or set(requested) != set(selection["stimulus_ids"])):
                raise ValueError(f"{side}: side_stimuli must contain every analyzed stimulus exactly once.")
    recruitment = analysis["tables"]["recruitment"]
    strength = shared_auc["tables"]["shared_auc_per_fish"]
    specs = [("mean_normalized_auc", "Mean z-score", "Population activity"),
             ("active_fraction", "Active fraction", "Recruitment"),
             ("mean_delta_normalized_auc", "Control − stimulus\nNormalized AUC (z-score)",
              "Shared-neuron strength")]
    row_stats = [None, None, None]
    if control_stats is not None:
        row_stats[:2] = [control_stats.loc[control_stats.metric.eq(value)] for value, _, _ in specs[:2]]
    if strength_vs_control is not None:
        if strength_vs_control["side_selections"] is not shared_auc["side_selections"]:
            raise ValueError("strength_vs_control must be computed from shared_auc.")
        strength = strength_vs_control["per_fish"]
        specs[2] = ("delta", "Stimulus − control (z)", "Shared-neuron Δ")
        row_stats[2] = strength_vs_control["stats"]
    if ylabels is not None:
        if len(ylabels) != 3:
            raise ValueError("ylabels must contain three row labels.")
        specs = [(value, label, title) for (value, _, title), label in zip(specs, ylabels)]
    limits, mark_heights = [], []
    for row, (table, (value, _, _)) in enumerate(zip((recruitment, recruitment, strength), specs)):
        finite = table.loc[np.isfinite(table[value]), value].to_numpy()
        low, high = (min(0, finite.min()), max(0, finite.max())) if finite.size else (-1, 1)
        if row == 1:
            low, high = 0.0, 1.0
        pad = max((high - low) * 0.12, 0.1) if row != 1 else 0.025
        stats_pad = (high - low) * 0.22 if row_stats[row] is not None else 0
        limits.append((low - pad, high + pad + stats_pad))
        mark_heights.append(high + pad * 0.5)
    if row_stats[1] is None:
        limits[1] = (-0.025, 1.025)
    panels = {}
    for side, selection in analysis["side_selections"].items():
        shared_selection = shared_auc["side_selections"][side]
        control = shared_selection["control_id"]
        condition_by_id = dict(zip(selection["stimulus_ids"], analysis["condition_labels"]))
        ids = list(selection["stimulus_ids"] if side_stimuli is None else side_stimuli[side])
        order = [condition_by_id[sid] for sid in ids]
        if (selection["groups"]["control"] != [control]
                or set(shared_selection["stimulus_ids"]) != set(ids) - {control}):
            raise ValueError(f"{side}: control/comparison stimulus IDs differ.")
        side_strength = strength.loc[strength.side.eq(side)].copy()
        side_strength["condition"] = side_strength["stimulus_id"].map(condition_by_id)
        side_recruitment = recruitment.loc[recruitment.side.eq(side)]
        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
        for row, (table, (value, ylabel, title)) in enumerate(zip(
                (side_recruitment, side_recruitment, side_strength), specs)):
            if table.duplicated(["fish_id", "condition"]).any():
                raise ValueError(f"{side}: expected one value per fish and condition.")
            ax = axes[row]
            plot_diagnostics.plot_paired_fish_values(table, value, order,
                analysis["fish_ids"], ax, ylabel, individual_style="anonymous_points")
            _style_fish_and_mean(ax, fish_color, mean_color, fish_marker_size)
            ax.set_title(title, loc="left", pad=3)
            ax.set_ylim(*limits[row])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(axis="x", which="both", bottom=row == 2, labelbottom=row == 2)
            ax.axhline(0, color="0.7", linestyle="--" if row == 2 else "-",
                       linewidth=0.45, zorder=0)
            if row_stats[row] is not None:
                p_holm = row_stats[row].loc[row_stats[row].side.eq(side)].set_index("stimulus_id")["p_holm"]
                for x, sid in enumerate(ids):
                    if sid in p_holm.index:
                        ax.text(x, mark_heights[row], _p_value_stars(p_holm[sid]), ha="center",
                                va="bottom", color="0.15", fontsize=plt.rcParams["xtick.labelsize"])
        control_index = ids.index(control)
        axes[-1].text(control_index, 0.06, "n/a", transform=axes[-1].get_xaxis_transform(),
                      ha="center", va="bottom", color="0.5", fontsize=plt.rcParams["xtick.labelsize"])
        if show_legend:
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.995),
                       frameon=False, ncol=2, handlelength=1.2, handletextpad=0.4,
                       columnspacing=0.9, borderaxespad=0, fontsize=legend_fontsize)
        if show_title:
            # A suffix goes on a second line so it never runs into the top-right legend.
            fig.suptitle(f"{side.capitalize()} stimuli" + (f"\n{title_suffix}" if title_suffix else ""),
                         x=0.24, y=0.985, ha="left", linespacing=1.1)
        axes[-1].set_xlabel("Stimulus")
        fig.subplots_adjust(left=0.24, right=0.985, bottom=0.17, top=0.88, hspace=0.52)
        fig.align_ylabels(axes)
        panels[side] = (fig, axes)
    return panels


def plot_motion_active_neuron_counts(
    all_fish_data,
    fish_ids,
    reference_fish,
    timing,
    selected_stimuli,
    stimuli_colors,
    figsize=(10, 4.5),
    active_fraction_threshold=0.10,
    min_epoch_s=1.0,
    min_active_reps=2,
    expected_reps=4,
    require_expected_reps=True,
    motion_onset_s=8.0,
    tau_s=6.0,
    motion_duration_key="motion_sec",
):
    """Plot mean motion-active counts with one point per fish.

    Args:
        all_fish_data (dict): Fish ID to aligned trace bundles.
        fish_ids (sequence): Fish IDs in count-table row order.
        reference_fish (dict): Stimulus map and reference traces.
        timing (dict): Imaging frame rate and prestimulus duration.
        selected_stimuli (sequence): Stimulus IDs or names in plotted order.
        stimuli_colors (dict): Stimulus labels to bar colors.
        figsize (tuple): Matplotlib figure size in inches.
        active_fraction_threshold (float): Minimum active-trial fraction.
        min_epoch_s (float): Minimum active epoch in seconds.
        min_active_reps (int): Minimum active repetitions.
        expected_reps (int): Configured repetition count.
        require_expected_reps (bool): Require the configured repetition count.
        motion_onset_s (float): Motion onset after stimulus start, in seconds.
        tau_s (float): Response-window extension in seconds.
        motion_duration_key (str): Duration field in stimulus metadata.

    Returns:
        dict: Selection, active decisions, fish-by-stimulus count table, and figure.
    """
    selection = trial_alignment.resolve_selected_stimuli(
        selected_stimuli,
        stimuli_id_map=reference_fish["stimuli_id_map"],
        available_stimuli=reference_fish["trial_aligned_traces_raster"].keys(),
    )
    active_matrices = active_neuron_analysis.build_active_neuron_matrices_all_fish(
        all_fish_data=all_fish_data,
        fish_ids=fish_ids,
        stim_order=selection["stimulus_ids"],
        fps_2p=timing["fps_2p"],
        t_pre_s=timing["t_pre_s"],
        motion_onset_s=motion_onset_s,
        active_fraction_threshold=active_fraction_threshold,
        min_epoch_s=min_epoch_s,
        min_active_reps=min_active_reps,
        expected_reps=expected_reps,
        require_expected_reps=require_expected_reps,
        tau_s=tau_s,
        motion_duration_key=motion_duration_key,
    )
    counts = build_motion_active_counts(
        active_matrices, fish_ids, selection["stimulus_ids"], selection["stimulus_labels"],
    )

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(counts.shape[1])
    colors = [stimuli_colors.get(label, f"C{idx}") for idx, label in enumerate(counts.columns)]
    ax.bar(x, counts.mean(axis=0), color=colors, alpha=0.7)
    for offset, fish_id in zip(np.linspace(-0.12, 0.12, len(fish_ids)), fish_ids):
        ax.scatter(x + offset, counts.loc[fish_id], color="black", s=32, zorder=3)
    ax.set(
        xticks=x,
        xticklabels=counts.columns,
        ylabel="Active neurons per fish",
        title="Motion-period active neurons per stimulus",
    )
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=35)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()
    return {"selection": selection, "active_matrices": active_matrices, "counts": counts, "figure": fig, "axes": ax}
