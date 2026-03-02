# skinned-mesh

Research-oriented replication scaffold for:

> *Fabricating Articulated Characters from Skinned Meshes* (TOG 2012)

This implementation provides a deterministic CLI pipeline:

1. Mesh repair
2. Piecewise-rigid segmentation from LBS max-weight assignment
3. Oriented transition estimation + degeneracy filtering
4. Scale-axis joint center placement via cross-section + Voronoi medial axis
5. Parametric hinge / ball-and-socket optimization (max-min critical area)
6. Collision resolution by iterative strongest-joint reduction and exclusion
7. Joint hull generation with friction bumps
8. Joint mesh generation + manifold CSG carving + boundary closing
9. Multi-format export (OBJ/STL + optional per-part assembly manifest)

## Install

```bash
python3 -m pip install -e .
```

For manifold CSG booleans, install optional extras:

```bash
python3 -m pip install -e '.[csg]'
```

## Run

```bash
skinned-mesh --config configs/example_cube.yaml
```

## Compare DL Backends (RigAnything / UniRig / MagicArticulate)

```bash
skinned-mesh-compare-dl --config configs/example_dl_compare_spiderman.yaml
```

This command:
1. Runs each backend adapter (if available).
2. Converts backend outputs to the project skin JSON format.
3. Runs the fabrication pipeline per backend.
4. Writes a comparison report:
`outputs/.../comparison_summary.json` and `comparison_summary.md`.

If model checkpoints or runtime dependencies are unavailable, adapters can
optionally generate deterministic fallback skinning outputs (configurable via
`fallback_if_unavailable`), so the comparison flow still completes end-to-end.
For large meshes, set `pipeline.sat_grid_steps: 0` in the DL compare config to
enable the fast SAT approximation path.

## Visualize Comparison Output

```bash
skinned-mesh-visualize-compare --compare-dir outputs/dl_compare_spiderman
```

This writes:
- `outputs/dl_compare_spiderman/visualization.html`
- `outputs/dl_compare_spiderman/visualization_assets/*.svg`

## Interactive Parts Viewer (OBJ + Right Control Panel)

```bash
skinned-mesh-view-parts --run-dir outputs/spiderman_autogen
```

This writes:
- `outputs/spiderman_autogen/parts_viewer.html`

The viewer includes:
- 3D OBJ rendering (full mesh + per-part meshes)
- right-side link/part visibility panel
- right-side joint marker panel with focus controls
- stage diagnostics and global optimization diagnostics (if generated)

Outputs are written to `output_dir` from the config:

- `fabricated_mesh.obj` and/or `fabricated_mesh.stl`
- `transitions.json`
- `joints.json`
- `joint_hulls.json`
- `report.json`
- `debug_summary.md`
- `stage_diagnostics.json`
- `global_opt_diagnostics.json` (in `optimizer.mode: global_opt`)
- `parts/*.stl` (when assembly export is enabled)
- `assembly_manifest.json` (when assembly export is enabled)

## Input Formats

### Mesh JSON

```json
{
  "vertices": [[x, y, z], ...],
  "faces": [[i, j, k], ...]
}
```

### Skin JSON

```json
{
  "link_names": ["root", "child", ...],
  "parents": {"root": null, "child": "root"},
  "weights": [[w_link0, w_link1, ...], ...]
}
```

## Config Highlights

- `degeneracy_factor`: transition filter ratio `lambda3/lambda2`
- `target_height_mm` + `height_axis`: normalize input mesh scale to manufacturing units (mm)
- `am_profile.min_clearance_mm`: minimum printable offset `d`
- `am_profile.amin_mm2`: minimum allowed critical joint area
- `defaults`: default joint model and spherical range
- `overrides`: per-transition hinge or ball range constraints
- `optimizer.mode`: `global_opt` (default) or `paper_baseline`
- `optimizer.objective_priority`: `collision_first`, `strength_first`, `coverage_first`
- `motion.source`: `none` or `anytop` (`cond.npy` + `*.npy` motions)
- `material.*`: physical profile used for per-joint learned required area

## Notes

- This repository intentionally isolates geometry backends and keeps core logic dependency-light.
- The normal-map inversion stage runs a sparse weighted-LS solve when a normal map is provided.
- CSG carving uses manifold booleans (`trimesh` + `manifold3d`) or explicit `csg_backend: none`.
