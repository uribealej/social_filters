"""Place analysed neurons in the common reference brain and summarise where they lie.

The registration pipeline (``calcium-imaging-pipeline``,
``registration/batch_roi_to_reference.py``) writes one table per fish with
every suite2p ROI's centre in the reference brain::

    <fish folder>/02_reg/08_2pa-ref/roi_positions/<reference>/<fish_id>_roi_positions_in_ref.csv

This module links the neurons the analysis keeps to those rows:

    kept row i -> kept_neuron_indices[i] (merged dF/F column)
               -> merged map row (plane "planeK", filtered_roi_index = suite2p index)
               -> reference table row (plane K, suite2p_index)

and provides position summaries (smoothed axis profiles). It reads the
merged map that the experiment loader already validated, so the map choice
always matches the analysis. Plotting lives in ``plotting_reference_space``.
"""

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

REFERENCE_ROI_SUBDIR = Path("02_reg") / "08_2pa-ref" / "roi_positions"
POSITION_UM_COLUMNS = ("x_ref_um", "y_ref_um", "z_ref_um")
AXIS_COLUMNS = {"x": "x_ref_um", "y": "y_ref_um", "z": "z_ref_um"}
# Midline frame: ml = medio-lateral (right positive), ap = antero-posterior (anterior positive), z = depth.
FRAME_COLUMNS = {"ml": "ml_um", "ap": "ap_um", "z": "z_ref_um"}
SUPPORTED_NRRD_ENCODINGS = {"raw", "gzip", "gz"}
NRRD_TYPES = {
    "unsigned char": np.uint8, "uchar": np.uint8, "uint8": np.uint8,
    "signed char": np.int8, "int8": np.int8,
    "short": np.int16, "int16": np.int16, "unsigned short": np.uint16, "uint16": np.uint16,
    "int": np.int32, "int32": np.int32, "unsigned int": np.uint32, "uint32": np.uint32,
    "float": np.float32, "double": np.float64,
}


def reference_roi_table_path(fish_folder, fish_id, reference_name):
    """Return a fish's ROI table in reference space.

    Args:
        fish_folder (str or Path): The fish's data folder.
        fish_id (str): Fish identifier, e.g. ``"L433_f02"``.
        reference_name (str): Reference brain name, e.g. ``"ref_L433_f02"``.

    Returns:
        Path: ``<fish>/02_reg/08_2pa-ref/roi_positions/<reference>/<fish_id>_roi_positions_in_ref.csv``.
    """
    table_path = Path(fish_folder) / REFERENCE_ROI_SUBDIR / reference_name / f"{fish_id}_roi_positions_in_ref.csv"
    return table_path


def _parse_nrrd_header(nrrd_file):
    """Read NRRD header fields up to the blank line that precedes the data.

    Args:
        nrrd_file (BinaryIO): File opened in binary mode at its start.

    Returns:
        dict: Field name to raw string value; comments are skipped.
    """
    header = {}
    for raw_line in nrrd_file:
        line = raw_line.decode("ascii", errors="replace").strip()
        if not line:
            break
        if line.startswith("#") or ":" not in line:
            continue
        field, value = line.split(":", 1)
        header[field.strip()] = value.strip()
    return header


def read_nrrd_volume(nrrd_path):
    """Read a 3D NRRD volume (raw or gzip encoding) without ITK.

    Works on non-ASCII paths. Only axis-aligned grids with positive spacing
    are accepted, the layout of the registration pipeline's anatomy files.

    Args:
        nrrd_path (str or Path): NRRD file.

    Returns:
        tuple: ``(volume, spacing_xyz_um, origin_xyz_um)``. ``volume`` has shape
        ``(z, y, x)``; spacing and origin are length-3 float arrays in x, y, z order.

    Raises:
        ValueError: For non-3D volumes, unsupported type/encoding, or rotated axes.
    """
    with Path(nrrd_path).open("rb") as nrrd_file:
        header = _parse_nrrd_header(nrrd_file)
        payload = nrrd_file.read()
    sizes = [int(size) for size in header["sizes"].split()]
    if len(sizes) != 3:
        raise ValueError(f"{nrrd_path}: expected a 3D NRRD, got sizes {sizes}.")
    encoding = header.get("encoding", "raw")
    if encoding not in SUPPORTED_NRRD_ENCODINGS or header.get("type") not in NRRD_TYPES:
        raise ValueError(f"{nrrd_path}: unsupported encoding {encoding!r} or type {header.get('type')!r}.")
    directions = np.array([[float(value) for value in vector.strip("()").split(",")]
                           for vector in header["space directions"].split()])
    spacing = np.diag(directions)
    if not np.allclose(directions, np.diag(spacing)) or np.any(spacing <= 0):
        raise ValueError(f"{nrrd_path}: voxel axes must be aligned with x, y, z and positive.")
    dtype = np.dtype(NRRD_TYPES[header["type"]]).newbyteorder("<" if header.get("endian", "little") == "little" else ">")
    data = gzip.decompress(payload) if encoding in {"gzip", "gz"} else payload
    # NRRD stores x fastest, so the C-ordered array is (z, y, x).
    volume = np.frombuffer(data, dtype=dtype, count=int(np.prod(sizes))).reshape(sizes[::-1])
    origin = np.array([float(value) for value in header.get("space origin", "(0,0,0)").strip("()").split(",")])
    return volume, spacing, origin


def build_kept_neuron_positions(fish_id, kept_neuron_indices, merged_map, reference_table, n_merged_columns):
    """Attach reference-brain positions to one fish's kept neurons, in kept order.

    Args:
        fish_id (str): Fish identifier.
        kept_neuron_indices (array-like): Kept merged dF/F columns, length n_kept;
            row i of every kept-neuron array (rasters, active matrices) is column
            ``kept_neuron_indices[i]``.
        merged_map (DataFrame): The loader's validated merged map, one row per
            merged column in ``global_col`` order, with ``plane`` ("planeK")
            and ``filtered_roi_index`` (the suite2p ROI index).
        reference_table (DataFrame): The fish's reference ROI table, one row per
            suite2p ROI, with ``plane`` (int), ``suite2p_index`` and position columns.
        n_merged_columns (int): Number of merged dF/F columns, to validate the map.

    Returns:
        DataFrame: n_kept rows in kept order: ``fish_id``, ``kept_row``,
        ``merged_column``, ``plane``, ``suite2p_index``, ``is_cell``, and
        ``x/y/z_ref_um`` (micrometres; NaN when the ROI had no registered position).

    Raises:
        ValueError: If the map or kept indices disagree with the merged data, or a
            kept neuron's ROI is absent from the reference table.
    """
    kept = np.asarray(kept_neuron_indices, dtype=int).ravel()
    if len(merged_map) != n_merged_columns:
        raise ValueError(f"{fish_id}: merged map has {len(merged_map)} rows for {n_merged_columns} merged columns.")
    if "global_col" in merged_map.columns and not np.array_equal(merged_map["global_col"].to_numpy(), np.arange(n_merged_columns)):
        raise ValueError(f"{fish_id}: merged map global_col is not 0..N-1 in order.")
    if len(np.unique(kept)) != len(kept) or kept.min() < 0 or kept.max() >= n_merged_columns:
        raise ValueError(f"{fish_id}: kept_neuron_indices must be unique merged columns in 0..{n_merged_columns - 1}.")

    kept_rows = merged_map.iloc[kept]
    keys = pd.DataFrame({
        "fish_id": fish_id,
        "kept_row": np.arange(len(kept)),
        "merged_column": kept,
        "plane": kept_rows["plane"].astype(str).str.removeprefix("plane").astype(int).to_numpy(),
        "suite2p_index": kept_rows["filtered_roi_index"].astype(int).to_numpy(),
    })
    position_columns = ["plane", "suite2p_index", "is_cell", *POSITION_UM_COLUMNS]
    positions = keys.merge(reference_table[position_columns], on=["plane", "suite2p_index"],
                           how="left", validate="one_to_one", indicator=True)
    missing = positions["_merge"] != "both"
    if missing.any():
        examples = positions.loc[missing, ["plane", "suite2p_index"]].head(5).to_dict("records")
        raise ValueError(f"{fish_id}: {int(missing.sum())} kept neurons have no row in the reference ROI table, e.g. {examples}.")
    positions = positions.drop(columns="_merge")
    return positions


def load_cohort_kept_neuron_positions(all_fish_data, fish_ids, main_path, reference_name):
    """Load reference positions for every kept neuron of a loaded cohort.

    Args:
        all_fish_data (dict): Fish ID to bundles from ``load_and_align_2p_experiment``
            (uses ``kept_neuron_indices``, ``dFoF_merged_map``, ``dfof`` and ``meta['paths']``).
        fish_ids (sequence): Fish IDs in pooled row order.
        main_path (str or Path): Imaging data root holding the fish folders.
        reference_name (str): Reference brain name.

    Returns:
        DataFrame: ``build_kept_neuron_positions`` rows of all fish, in fish then
        kept order (the pooled row order of the several-fish analyses).

    Raises:
        FileNotFoundError: If a fish has no reference ROI table.
        ValueError: If a fish lacks its merged map or kept indices, or a join fails.
    """
    fish_tables = []
    for fish_id in fish_ids:
        fish = all_fish_data[fish_id]
        if fish.get("dFoF_merged_map") is None or fish.get("kept_neuron_indices") is None:
            raise ValueError(f"{fish_id}: the loaded bundle has no merged map or kept_neuron_indices.")
        table_path = reference_roi_table_path(Path(main_path) / fish["meta"]["paths"]["fish"], fish_id, reference_name)
        if not table_path.exists():
            raise FileNotFoundError(f"{fish_id}: no reference ROI table at {table_path}.")
        fish_tables.append(build_kept_neuron_positions(
            fish_id, fish["kept_neuron_indices"], fish["dFoF_merged_map"],
            pd.read_csv(table_path), np.asarray(fish["dfof"]).shape[1]))
    positions = pd.concat(fish_tables, ignore_index=True)
    return positions


def add_activity_columns(positions, active_matrices, stimulus_ids, stimulus_labels):
    """Add one boolean column per stimulus: is the kept neuron active for it.

    Args:
        positions (DataFrame): ``load_cohort_kept_neuron_positions`` output.
        active_matrices (dict): Fish ID to kept-neuron by stimulus 0/1 table, rows
            in kept order (``build_active_neuron_matrices_all_fish``), columns
            the stimulus IDs.
        stimulus_ids (sequence): Stimulus IDs to copy, in display order.
        stimulus_labels (sequence): Column names for them (e.g. ``"FL1"``).

    Returns:
        DataFrame: A copy of ``positions`` with one bool column per label.

    Raises:
        ValueError: If a fish's matrix row count differs from its kept neurons.
    """
    if len(stimulus_ids) != len(stimulus_labels):
        raise ValueError("stimulus_ids and stimulus_labels must have the same length.")
    labelled = positions.copy()
    for label in stimulus_labels:
        labelled[label] = False
    for fish_id, fish_rows in positions.groupby("fish_id", sort=False):
        matrix = active_matrices[fish_id]
        if len(matrix) != len(fish_rows):
            raise ValueError(f"{fish_id}: active matrix has {len(matrix)} rows for {len(fish_rows)} kept neurons.")
        for stimulus_id, label in zip(stimulus_ids, stimulus_labels):
            labelled.loc[fish_rows.index, label] = np.asarray(matrix[stimulus_id]).astype(bool)
    return labelled


def midline_frame(anterior_point_um, posterior_point_um, left_point_um):
    """Define brain axes in the reference top view from three hand-picked points.

    The midline runs through the anterior and posterior points (reference x, y
    in micrometres). The antero-posterior (ap) axis points anterior; the
    medio-lateral (ml) axis is perpendicular and points to the fish's right, so
    the left-hemisphere point gets a negative ml. Depth (z) is unchanged.

    Args:
        anterior_point_um (sequence): (x, y) of a midline point at the anterior end.
        posterior_point_um (sequence): (x, y) of a midline point at the posterior end.
        left_point_um (sequence): (x, y) of any point inside the left hemisphere.

    Returns:
        dict: ``origin_xy_um`` (midpoint of the two midline points), ``ap_unit_xy``,
        ``ml_unit_xy`` (unit vectors in reference x, y) and ``rotation_deg``
        (angle of the anterior direction from the reference +x axis).

    Raises:
        ValueError: If the midline points coincide or the left point lies on the midline.
    """
    anterior, posterior, left = (np.asarray(point, dtype=float) for point in (anterior_point_um, posterior_point_um, left_point_um))
    length = np.linalg.norm(anterior - posterior)
    if length == 0:
        raise ValueError("The anterior and posterior midline points must differ.")
    origin = (anterior + posterior) / 2
    ap_unit = (anterior - posterior) / length
    ml_unit = np.array([-ap_unit[1], ap_unit[0]])
    side = float(np.dot(left - origin, ml_unit))
    if side == 0:
        raise ValueError("The left-hemisphere point lies on the midline.")
    if side > 0:  # make the left hemisphere negative
        ml_unit = -ml_unit
    frame = {"origin_xy_um": origin, "ap_unit_xy": ap_unit, "ml_unit_xy": ml_unit,
             "rotation_deg": float(np.degrees(np.arctan2(ap_unit[1], ap_unit[0])))}
    return frame


def mirror_frame_left_right(frame):
    """Swap left and right of a midline frame, for an image that is mirrored.

    The point clicked as "left" then marks the fish's right hemisphere: the
    medio-lateral axis is reversed (``ml_um`` changes sign, hemispheres swap,
    and top views show the fish's true left on the left). The midline itself
    and the antero-posterior axis are unchanged.

    Args:
        frame (dict): ``midline_frame`` output.

    Returns:
        dict: A new frame with ``ml_unit_xy`` reversed and ``mirrored`` toggled.
    """
    mirrored = {**frame, "ml_unit_xy": -np.asarray(frame["ml_unit_xy"]), "mirrored": not frame.get("mirrored", False)}
    return mirrored


def save_midline_points(path, anterior_point_um, posterior_point_um, left_point_um, reference_name, note=""):
    """Save the hand-picked midline points of a reference brain as JSON.

    An existing file is kept as ``<name>_until_<timestamp>.json`` (nothing is deleted).

    Args:
        path (str or Path): JSON file to write.
        anterior_point_um, posterior_point_um, left_point_um (sequence): Reference (x, y) in micrometres.
        reference_name (str): Reference brain name, e.g. ``"ref_L433_f02"``.
        note (str): Optional free text.

    Returns:
        Path: The written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.rename(path.with_name(f"{path.stem}_until_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}"))
    content = {
        "reference_name": reference_name,
        "anterior_point_um": [float(value) for value in anterior_point_um],
        "posterior_point_um": [float(value) for value in posterior_point_um],
        "left_hemisphere_point_um": [float(value) for value in left_point_um],
        "coordinates": "reference anatomy x, y in micrometres (origin 0, as x/y_ref_um)",
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": note,
    }
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")
    return path


def load_midline_points(path, reference_name=None):
    """Load midline points saved by ``save_midline_points``.

    Args:
        path (str or Path): JSON file.
        reference_name (str or None): If given, the file must belong to this reference.

    Returns:
        dict: ``anterior_point_um``, ``posterior_point_um``, ``left_point_um`` (tuples)
        and ``saved`` (timestamp text).

    Raises:
        ValueError: If the file belongs to another reference brain.
    """
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    if reference_name is not None and content["reference_name"] != reference_name:
        raise ValueError(f"{path} holds midline points of {content['reference_name']}, not {reference_name}.")
    points = {"anterior_point_um": tuple(content["anterior_point_um"]),
              "posterior_point_um": tuple(content["posterior_point_um"]),
              "left_point_um": tuple(content["left_hemisphere_point_um"]),
              "saved": content.get("saved", "")}
    return points


def add_midline_coordinates(table, frame):
    """Add brain-axis coordinates and the hemisphere of each neuron.

    Args:
        table (DataFrame): Rows with ``x_ref_um`` and ``y_ref_um``.
        frame (dict): ``midline_frame`` output.

    Returns:
        DataFrame: A copy with ``ap_um`` (anterior positive), ``ml_um`` (right
        positive, 0 on the midline) and ``hemisphere`` ("left"/"right"; NaN
        without a position).
    """
    offsets = table[["x_ref_um", "y_ref_um"]].to_numpy(dtype=float) - frame["origin_xy_um"]
    framed = table.copy()
    framed["ap_um"] = offsets @ frame["ap_unit_xy"]
    framed["ml_um"] = offsets @ frame["ml_unit_xy"]
    framed["hemisphere"] = pd.Series(np.where(framed["ml_um"] < 0, "left", "right"), index=framed.index).where(framed["ml_um"].notna())
    return framed


def resample_reference_to_frame(volume, spacing_xyz_um, frame, ml_range_um, ap_range_um, z_range_um, step_um=1.0):
    """Resample the reference anatomy onto the midline frame (rotation in the top view).

    Args:
        volume (ndarray): Reference anatomy, shape (z, y, x).
        spacing_xyz_um (sequence): Reference voxel size (micrometres), x, y, z.
        frame (dict): ``midline_frame`` output.
        ml_range_um, ap_range_um (tuple): (low, high) extent to sample (micrometres).
        z_range_um (tuple): (low, high) depths to keep (micrometres); slices are not resampled.
        step_um (float): In-plane sampling step (micrometres).

    Returns:
        dict: ``volume`` with shape (z, ap, ml) (ap ascending: posterior first),
        and the sample coordinates ``ml_um``, ``ap_um``, ``z_um`` (1D arrays).
    """
    ml_um = np.arange(ml_range_um[0], ml_range_um[1] + step_um, step_um)
    ap_um = np.arange(ap_range_um[0], ap_range_um[1] + step_um, step_um)
    z_first = max(int(np.floor(z_range_um[0] / spacing_xyz_um[2])), 0)
    z_last = min(int(np.ceil(z_range_um[1] / spacing_xyz_um[2])), volume.shape[0] - 1)
    ap_grid, ml_grid = np.meshgrid(ap_um, ml_um, indexing="ij")
    points_xy = frame["origin_xy_um"] + ap_grid[..., None] * frame["ap_unit_xy"] + ml_grid[..., None] * frame["ml_unit_xy"]
    rows, columns = points_xy[..., 1] / spacing_xyz_um[1], points_xy[..., 0] / spacing_xyz_um[0]
    slices = [map_coordinates(volume[z].astype(np.float32), [rows, columns], order=1, cval=0.0)
              for z in range(z_first, z_last + 1)]
    resampled = {"volume": np.stack(slices), "ml_um": ml_um, "ap_um": ap_um,
                 "z_um": np.arange(z_first, z_last + 1) * spacing_xyz_um[2]}
    return resampled


def add_sparseness_columns(table, sparseness_summary, prefix):
    """Attach per-neuron lifetime sparseness and preferred stimulus to the neuron table.

    Args:
        table (DataFrame): Kept-neuron table with ``fish_id`` and ``merged_column``.
        sparseness_summary (DataFrame): ``several_fish_diagnostics.build_lifetime_sparseness_summary``
            ``summary_table`` (rows: ``fish_id``, ``source_neuron_id`` = merged column,
            ``lifetime_sparseness``, ``preferred_stimulus``, ``max_response``).
        prefix (str): Column prefix, e.g. ``"left"`` for ``left_sparseness``.

    Returns:
        DataFrame: A copy with ``{prefix}_sparseness``, ``{prefix}_preferred`` and
        ``{prefix}_max_response`` (z-score AUC of the preferred stimulus).

    Raises:
        ValueError: If any kept neuron has no sparseness row, or rows repeat.
    """
    columns = {"lifetime_sparseness": f"{prefix}_sparseness", "preferred_stimulus": f"{prefix}_preferred",
               "max_response": f"{prefix}_max_response"}
    values = sparseness_summary[["fish_id", "source_neuron_id", *columns]].rename(
        columns={"source_neuron_id": "merged_column", **columns})
    joined = table.drop(columns=[name for name in columns.values() if name in table.columns]).merge(
        values, on=["fish_id", "merged_column"], how="left", validate="one_to_one", indicator=True)
    if (joined["_merge"] != "both").any():
        raise ValueError(f"{int((joined['_merge'] != 'both').sum())} kept neurons have no lifetime-sparseness row.")
    joined.index = table.index
    return joined.drop(columns="_merge")


def add_selective_columns(table, prefix, labels, threshold, require_active=True, suffix="_selective"):
    """Mark neurons that are selective for one stimulus of a set.

    A neuron is selective for label L when its lifetime sparseness over the set
    is strictly above ``threshold`` and L is its preferred stimulus; with
    ``require_active`` it must also be active for L (the bool column ``L``), so
    tiny noise-level responses with high sparseness are excluded.

    Args:
        table (DataFrame): ``{prefix}_sparseness``, ``{prefix}_preferred`` and, with
            ``require_active``, one bool column per label.
        prefix (str): Prefix used in ``add_sparseness_columns``.
        labels (sequence): Stimuli of the set.
        threshold (float): Strict lifetime-sparseness cutoff (0-1).
        require_active (bool): Also require activity for the preferred stimulus.
        suffix (str): New column name suffix (``"FL1_selective"``).

    Returns:
        DataFrame: A copy with one bool column per label.
    """
    selected = table.copy()
    sparse = selected[f"{prefix}_sparseness"].to_numpy(dtype=float) > threshold  # NaN compares False
    for label in labels:
        is_selective = sparse & (selected[f"{prefix}_preferred"] == label).to_numpy()
        if require_active:
            is_selective &= selected[label].astype(bool).to_numpy()
        selected[f"{label}{suffix}"] = is_selective
    return selected


def add_shared_selective_groups(table, prefix, labels, min_shared_active, threshold, require_active=True,
                                suffix="_selective"):
    """Split the neurons responsive to a stimulus set into shared, selective and partial groups.

    For each neuron, n = number of labels it is active for (bool label columns).

    - shared: n >= ``min_shared_active`` (e.g. active for all four of B1-B4).
    - selective for L: not shared, and selective by ``add_selective_columns``
      (sparseness over the set > ``threshold``, L preferred, and, with
      ``require_active``, active for L).
    - partial: active for at least one label but neither shared nor selective.

    Neurons active for none of the labels belong to no group (unless
    ``require_active=False`` makes them selective).

    Args:
        table (DataFrame): One bool column per label plus ``{prefix}_sparseness``
            and ``{prefix}_preferred`` (``add_sparseness_columns``).
        prefix (str): Group prefix, e.g. ``"left"``.
        labels (sequence): Stimuli of the set (e.g. ``["LeB1", ..., "LeB4"]``).
        min_shared_active (int or None): Labels a neuron must be active for to be shared
            (1..len(labels)); None = all of them.
        threshold (float): Strict lifetime-sparseness cutoff (0-1).
        require_active (bool): Selective neurons must be active for their preferred label.
        suffix (str): Selective column suffix (``"LeB1_selective"``).

    Returns:
        DataFrame: A copy with ``{prefix}_n_active`` (int), ``{prefix}_shared`` (bool),
        one ``{label}{suffix}`` bool per label (shared neurons excluded),
        ``{prefix}_partial`` (bool), ``{prefix}_group`` (``"shared"``, the selective
        label, ``"partial"``, or NaN) and ``{prefix}_partial_active`` (``"k of N"``
        for partial neurons, NaN otherwise).

    Raises:
        ValueError: If ``min_shared_active`` is outside 1..len(labels).
    """
    labels = list(labels)
    min_shared_active = len(labels) if min_shared_active is None else min_shared_active
    if not 1 <= min_shared_active <= len(labels):
        raise ValueError(f"min_shared_active must be between 1 and {len(labels)}, got {min_shared_active}.")
    grouped = add_selective_columns(table, prefix, labels, threshold, require_active=require_active, suffix=suffix)
    n_active = grouped[labels].astype(bool).sum(axis=1)
    shared = n_active >= min_shared_active
    selective_columns = [f"{label}{suffix}" for label in labels]
    grouped[selective_columns] = grouped[selective_columns].astype(bool) & ~shared.to_numpy()[:, None]
    selective_any = grouped[selective_columns].any(axis=1)
    partial = (n_active >= 1) & ~shared & ~selective_any
    group = pd.Series(np.nan, index=grouped.index, dtype=object)
    for label, column in zip(labels, selective_columns):
        group[grouped[column]] = label
    group[shared] = "shared"
    group[partial] = "partial"
    grouped[f"{prefix}_n_active"] = n_active
    grouped[f"{prefix}_shared"] = shared
    grouped[f"{prefix}_partial"] = partial
    grouped[f"{prefix}_group"] = group
    grouped[f"{prefix}_partial_active"] = (n_active.astype(str) + f" of {len(labels)}").where(partial)
    return grouped


def summarize_shared_selective_groups(table, prefix, labels):
    """Count the groups made by ``add_shared_selective_groups``.

    Args:
        table (DataFrame): ``{prefix}_group`` and ``{prefix}_partial_active`` columns.
        prefix (str): Group prefix used there.
        labels (sequence): Stimuli of the set, in display order.

    Returns:
        Series: ``shared``, one count per selective label, ``selective`` (their
        total) and partial neurons by labels active (``"1 of N"`` .. ``"N-1 of N"``).
    """
    labels = list(labels)
    group = table[f"{prefix}_group"]
    counts = {"shared": int((group == "shared").sum())}
    counts.update({label: int((group == label).sum()) for label in labels})
    counts["selective"] = int(group.isin(labels).sum())
    partial = table[f"{prefix}_partial_active"]
    counts.update({f"{k} of {len(labels)}": int((partial == f"{k} of {len(labels)}").sum())
                   for k in range(1, len(labels))})
    return pd.Series(counts)


def exclusive_label_category(table, labels, multiple_label="multiple"):
    """Name each neuron by the single label it is active for.

    Args:
        table (DataFrame): One bool column per label.
        labels (sequence): Labels to combine (e.g. the three flicker positions).
        multiple_label (str): Name for neurons active for two or more labels.

    Returns:
        Series: The label when exactly one is active, ``multiple_label`` when
        several are, and NaN when none is (same index as ``table``).
    """
    active = table[list(labels)].astype(bool)
    n_active = active.sum(axis=1)
    single = active.idxmax(axis=1).where(n_active == 1)
    category = single.mask(n_active >= 2, multiple_label).where(n_active >= 1)
    return category


def hemisphere_summary(table, labels):
    """Count kept and active neurons per fish, hemisphere and label.

    Args:
        table (DataFrame): ``fish_id``, ``hemisphere`` and one bool column per label.
        labels (sequence): Labels to count.

    Returns:
        DataFrame: ``fish_id``, ``hemisphere``, ``label``, ``n_kept``, ``n_active``
        and ``fraction`` (n_active / n_kept; NaN when no kept neuron).
    """
    placed = table.dropna(subset=["hemisphere"])
    rows = []
    for (fish_id, hemisphere), group in placed.groupby(["fish_id", "hemisphere"], sort=False):
        for label in labels:
            n_active = int(group[label].astype(bool).sum())
            rows.append({"fish_id": fish_id, "hemisphere": hemisphere, "label": label, "n_kept": len(group),
                         "n_active": n_active, "fraction": n_active / len(group) if len(group) else np.nan})
    summary = pd.DataFrame(rows)
    return summary


def smoothed_axis_profile(values_um, grid_um, bandwidth_um):
    """Gaussian-smoothed count of neurons along one axis.

    Args:
        values_um (array-like): Neuron positions on the axis (micrometres); NaN ignored.
        grid_um (array-like): Evaluation positions (micrometres).
        bandwidth_um (float): Gaussian kernel standard deviation (micrometres).

    Returns:
        ndarray: Neurons per micrometre at each grid position (integrates to the
        number of finite values when the grid covers them).
    """
    if bandwidth_um <= 0:
        raise ValueError("bandwidth_um must be positive.")
    values = np.asarray(values_um, dtype=float)
    values = values[np.isfinite(values)]
    grid = np.asarray(grid_um, dtype=float)
    distances = (grid[:, None] - values[None, :]) / bandwidth_um
    profile = np.exp(-0.5 * distances ** 2).sum(axis=1) / (bandwidth_um * np.sqrt(2 * np.pi))
    return profile


def build_axis_profiles(table, labels, axes=("x", "y", "z"), grid_step_um=2.0, bandwidth_um=8.0,
                        min_kept_per_um=0.5, axis_columns=None):
    """Position profiles of each label's neurons along each reference axis.

    Two summaries per label and axis: ``density`` (the label's neurons, scaled to
    unit area: where along the axis they lie) and ``fraction`` (label count /
    kept count at each position: which share of the neurons imaged there carry
    the label; NaN where fewer than ``min_kept_per_um`` kept neurons per µm).
    Kept neurons are included under the label ``"kept"``. Neurons are pooled
    across fish.

    Args:
        table (DataFrame): Positions plus one bool column per label.
        labels (sequence): Label columns to summarise.
        axes (sequence): Axis names, keys of ``axis_columns``.
        grid_step_um (float): Grid spacing (micrometres).
        bandwidth_um (float): Gaussian smoothing standard deviation (micrometres).
        min_kept_per_um (float): Smoothed kept density below which ``fraction`` is NaN.
        axis_columns (dict or None): Axis name to column; default reference x, y, z
            (``FRAME_COLUMNS`` gives the midline frame ml, ap, z).

    Returns:
        DataFrame: Long table with ``axis``, ``position_um``, ``label``, ``n_neurons``,
        ``density`` (1/µm) and ``fraction`` (0-1).
    """
    axis_columns = axis_columns or AXIS_COLUMNS
    placed = table.dropna(subset=[axis_columns[axis] for axis in axes])
    rows = []
    for axis in axes:
        column = axis_columns[axis]
        low, high = placed[column].min() - 3 * bandwidth_um, placed[column].max() + 3 * bandwidth_um
        grid = np.arange(low, high + grid_step_um, grid_step_um)
        kept_profile = smoothed_axis_profile(placed[column], grid, bandwidth_um)
        for label in ["kept", *labels]:
            values = placed[column] if label == "kept" else placed.loc[placed[label].astype(bool), column]
            profile = smoothed_axis_profile(values, grid, bandwidth_um)
            density = profile / len(values) if len(values) else np.full(grid.shape, np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                fraction = np.where(kept_profile >= min_kept_per_um, profile / kept_profile, np.nan)
            rows.append(pd.DataFrame({"axis": axis, "position_um": grid, "label": label,
                                      "n_neurons": len(values), "density": density, "fraction": fraction}))
    profiles = pd.concat(rows, ignore_index=True)
    return profiles
