# Active Handoff

Purpose

Record only unfinished work that a future agent must understand before continuing. Completed plans and logs are preserved under `../history/` and are not part of normal startup.

## Current handoff

The repository-wide `src/` refactor is complete through S14; see the [S14 completion record](../history/src-refactor-s14.md).

### Common-space ROI maps: Part B — Exp 1 done (template); other experiments pending

Goal: per experiment, place the neurons the analysis notebooks normally plot (the
filtered/kept neurons) in the common reference brain `ref_L433_f02` and colour them
by labels the notebooks already compute.

**Done 2026-11-27 (uncommitted):** `src/reference_space.py` (positions, activity
columns, axis profiles, NRRD reader), `src/plotting_reference_space.py` (maps, profiles,
3D, per-fish), tests in `tests/analysis/test_reference_space.py`, and the template
`notebooks/calcium/exp_01_flickering/03_reference_space_maps.ipynb` (labels = notebook 01
Cell 06 active decisions; SVGs with optional tag to
`Results/Paper/2p_derived/Exp_1_flickering/plots/registration`). Verified on all 5 Exp 1
fish: every link of the join chain from files (suite2p F vs dF/F r ≈ 0.99; significant
rows = kept order, r = 1.0000), 2682/2682 kept neurons placed, labels identical to Cell 06
neuron by neuron. Pass Cell 06's activity rules explicitly: `build_active_neuron_matrices_all_fish`
defaults (0.30, 2 s) are stricter than Cell 06 (0.10, 1 s).
Brain axes (2026-11-27): three clicked points on the reference (anterior and posterior
midline points, a left-hemisphere point) give ml/ap coordinates and hemispheres. They are
stored once for the reference brain in
`Results/Paper/2p_derived/registration/ref_L433_f02_midline.json` (written by the notebook's
`PICK_MIDLINE` cell, `%matplotlib tk`; Qt is broken in `social_filters_updated`) and loaded
by every experiment notebook. The user saved points on 2026-11-27 (anterior at lower-left,
rotation 139.6°). The reference image is mirrored left-right (user): the notebook cell
`IMAGE_MIRRORED_LEFT_RIGHT = True` applies `mirror_frame_left_right`, so the clicked "L" point
marks the fish's right. Copy that cell into the other experiments' notebooks. With it, Exp 1
responses are contralateral (FL3: 44% of kept neurons active in the right hemisphere vs 12% left).
**Next:** copy the template for Exp 5, 7, 8, 9 (discover each cohort, stimuli and activity
settings from that experiment's notebook 01; Exp 9 uses the reviewed phase cohort loader).
Exp 1 L433_f02's canonical merged map is stale (1773 rows vs 1984 columns); the loader's
timestamped map is correct, so always use the loaded bundle's `dFoF_merged_map`.

**Part A is done (2026-11-27), in the other repo** `calcium-imaging-pipeline`, branch
`add-roi-positions-in-reference` (uncommitted when this note was written). It wrote,
per registered fish, every suite2p ROI's centre in the reference brain:
`Lab/Data/2p/<folder>/02_reg/08_2pa-ref/roi_positions/ref_L433_f02/<fish_id>_roi_positions_in_ref.csv`
(+ `_metadata.json`). Columns: `fish_id`, `plane` (int), `suite2p_index`, `is_cell`,
`cell_probability`, `x/y/z_ref_um`, `x/y/z_ref_vox`, `x/y/z_canonical`. Contract and QC
locations: `calcium-imaging-pipeline/registration/registration_outputs.md`.
Reference anatomy for backgrounds:
`Lab/Data/2p/L433_f02_Exp_1_flickering/02_reg/00_preprocessing/2p_anatomy/L433_f02_Exp_1_flickering_anatomy_2P_GCaMP.nrrd`
(750 × 750 × 176, 0.5505 × 0.5505 × 2 µm, LPS, origin 0). All 36 registered fish of
Exp 1, 5, 7, 8, 9 are mapped (QC r = 0.96–1.00). Not placeable: L978_f08, L742_f08.
**Step 1 caveat, unresolved:** L684_f01 and L733_f01 (Exp 5 cohort) have planes 0 and 1
matched to the same anatomy slice, and L800_f06 has out-of-order plane depths; their
affected planes are misplaced. The user must decide whether to redo step 1 or exclude
those planes before Part B results are trusted.

**Join chain (implemented in `src/reference_space.py`):**
pooled row → (`fish_id`, row position among kept neurons) →
`kept_neuron_indices[pos]` = merged dF/F column (`plots/filtered_neurons_by_stimuli/`) →
`<prefix>_dFoF_merged_map.csv` row `global_col` → (`plane` as `"plane0"`, `filtered_roi_index`) ↔
reference table (`plane` as `0`, `suite2p_index`).
- `roi_index_in_plane` in the merged map is the column inside the plane's *filtered* dF/F, **not** the suite2p index; never join on it.
- `row_metadata` naming differs by owner: in `src/multifish_matrices.py` `neuron_id` = row position and `source_neuron_id` = merged column; in `src/several_fish_diagnostics.py` `neuron_id` is already the merged column. State which one a join uses.

**Notes for the next experiments:** the imaged region is thalamus (not tectum). Stimulus
"left/right" is stimulus side, not anatomical hemisphere. The user keeps the Exp 5 fish
with duplicated plane depths for now and may drop a plane after seeing results.

## Maintenance rule

- Add an entry only when work stops incomplete or a user decision remains unresolved.
- Remove the entry when the issue is resolved.
- Move durable completed context to `../history/` only when it will help later work.
