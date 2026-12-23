# Changelog

## Unreleased

Shared simplex geometry. Sites of 2D V networks move by about 1e-12;
everything else is identical to 4.4.0.

### Added

- `geometry.lift_simplices`: corner positions of periodic simplices, each
  simplex in one image.
- `geometry.simplex_measure`: segment lengths, triangle areas (2D or 3D) and
  tetrahedron volumes, signed on request.
- `geometry.power_centers`: power centres of 2D triangles (circumcentres
  when no weights are given). `degenerate` chooses what a collinear triangle
  gets: an error, NaN or its centroid.
- `geometry.SimplexMesh`: lifted corners with cached `centroid`, `measure`
  and `circumcentre`. `SimplexMesh.from_ids` builds one from vertex ids.

All four are also exported from the top-level package.

### Changed

- The 2D V builder computes its circumcentres in one vectorised call (about
  200 times faster on 100,000 triangles). Sites move by about 1e-12, weights
  by under 1e-12 relative and chi by under 1e-13 relative; the sites and
  edges themselves are the same. A triangle whose doubled area is below 1e-12
  of its squared edge lengths now gets its centroid; before, only an exactly
  singular one did.
- The 2D C builder and the 3D tet centroids use the shared lift. Their output
  is identical.

## 4.4.0

A public API for programs that build on wndfc. No numerical change. Arrays and metadata values are identical to 4.3.0.

### New public names

Each is an existing function under a public name. Old underscore names
still work.

- `spectral.reciprocal_lattice`, `spectral_3d.reciprocal_lattice_3d`: the
  reciprocal-lattice vectors of the box with 0 < |k| <= kmax.
- `spectral.shell_bin`: shell means of per-mode values, in `width` or `exact`
  mode. An unknown mode now raises ValueError.
- `network.dedup_points_2d`, `network.voronoi_cells_2d`: point dedup and the
  raw periodic voro++ cells.
- `planar_dual.build_half_edges`, `cyclic_neighbor_lists`, `face_walk`,
  `lift_face_verts`: the half-edge face walk.
- `variance.disk_segment_clip`: length of a segment inside a disk.
- `network_3d.face_rows`, `run_starts`, `delaunay_tets_3d`;
  `volumetric_dual_3d.TET_FACES`, `empty_result`: the 3D cell record walk.
- `moment_weights.triangle_moments`, `ring_assembly`.
- `pipeline.build_once`: one network build and one weight evaluation, with no
  checks.
- `spectral_gpu.import_cupy`.

`reciprocal_lattice`, `reciprocal_lattice_3d`, `shell_bin`, `dedup_points_2d`
and `voronoi_cells_2d` are also exported from the top-level package.

### Added

- `pipeline.build_network_for`: the network alone, with the cell fields a
  weight needs.
- `pipeline.check_tiling`: the tiling and structural check on its own.
  `build_weighted_network` is now `build_network_for`, the weight, then
  `check_tiling`.
- `moment_weights.ring_assembly(..., return_dipoles=True)` also returns the
  per-vertex residual dipoles.
- `spectral_gpu.cupy_available()`.
- `io.save_result(..., extra_arrays=...)`: caller arrays stored beside wndfc's.
  Names wndfc uses itself (`io.RESERVED_ARRAYS`) and object arrays are
  rejected.
- `wndfc.__version__`.
- `streaming.voro_backend(dim)`, and a `voro_backend` metadata key (`stream`
  or `pyvoro`): the voro++ route of the process that wrote the file.
- Command line as a library: `__main__.build_parser()`, `resolve_points(args)`,
  `resolve_network_source(args, src)` and `run(args, source=, build=,
  after_chi=, after_save=)`, with the `Source` record and `CLIError`. The
  `wndfc` command behaves as before.

### Changed

- `spectral.chi_ell_modes` is documented as dimension-free: it accepts a
  `Network3D` with (n_k, 3) k-vectors.
- Result files carry the new `voro_backend` metadata key. Files written by
  earlier versions do not have it.
  