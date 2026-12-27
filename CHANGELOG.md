# Changelog

## Unreleased

A progress bar on the command line, sets of runs with their figures, and
clearer handling of input files and mistakes. Results are unchanged.

### Added

- The `wndfc` command draws a progress bar for the spectral density, the
  direct variance and the pair deposits, with the elapsed time and an
  estimate of the time left. It is drawn on the error stream, only when that
  is a terminal, and erased when the stage ends. `--no-progress` turns it
  off. In Python, `wndfc.progress.enabled = True` turns it on.
- `wndfc run FILE [DIR]` runs every calculation of an experiment file (JSON:
  point patterns or a point file, networks, weights, number of realisations,
  measurements).
  Each calculation is the ordinary command, so the result files are the ones
  that command writes, in the `--out-root` layout.
- `wndfc plot DIR` draws the results under such a directory, or under any
  `--out-root` directory: means over the seeds on the paper's axes, one image
  per measurement. `--compare` chooses what shares a chart: the weights, the
  point patterns or the networks (one or more). It needs matplotlib:
  `pip install "wndfc[plot]"`.
- `wndfc explore` asks for the experiment on the terminal, runs it and draws
  it.
- `wndfc --version`.
- Result files store two more moment sums, `sum_w2l4` and `sum_w2l5` (the
  sums of w^2 ell^4 and w^2 ell^5 over the edges, w the weight per length).
- Comma-separated point files are read (only whitespace-separated ones were,
  whatever the README said). One header row is skipped, with a warning.

### Changed

- `compute_sigma2` and `compute_sigma2_3d` evaluate the windows in 20 slices
  instead of one call, so that the bar can move. The values are the same bit
  for bit.
- `--load-file` needs the box: `-L`, or `--lattice-file`. Without it the box
  side used to be the largest coordinate rounded up, which is silently wrong
  for points that do not start at the origin. Points that span more than a
  square box are refused. `load_points_2d` and `load_points_3d` still guess
  when `box_size` is not given, and now warn.
- A row of a point file that cannot be read, a missing file and a mistyped
  `--weight` each end in one line (the file and line, or the valid names),
  not a traceback.
- The diagnostics of the network builders are warnings (they were printed),
  so `warnings.filterwarnings` silences them. The command line prints each
  as one `WARN:` line on the error stream. The two notes that every 3D run
  with the D weight printed are gone.
- Result files record the package version in `code_version` (it was
  `"release"`).

## 4.7.0

Python 3.14 and 3.15. Results are unchanged, except in the last digit where
NumPy's own routines differ between its versions.

### Changed

- Python 3.10 to 3.15 are supported, with wheels for each on Linux, Windows
  and Apple-silicon macOS. There are no wheels for free-threaded Python.
- NumPy below 3 is accepted (it was below 2.2), so a new install gets the
  current NumPy: 2.2 on Python 3.10, 2.4 on 3.11, 2.5 from 3.12. The pinned
  container (NumPy 1.26.4) is unchanged. Compared with NumPy 2.1, `d2_ring`
  weights and their spectra (on NumPy 2.5) and the moments of
  `sample_pair_deposits` (from NumPy 2.4) differ in the last digit, at most
  1e-15 relative; every other weight, network and spectrum compared is the
  same bit for bit.

## 4.6.0

The package installs as `wndfc` and has wheels on PyPI. pyvoro is optional.
With pyvoro installed, results are identical to 4.5.0. This is the first
release on PyPI; earlier versions are GitHub releases.

### Added

- Wheels on PyPI for Linux, Windows and Apple-silicon macOS, Python 3.10 to
  3.13: `pip install wndfc` needs no compiler.
- `streaming.stream_cells_box_2d`: Voronoi cells in a non-periodic 2D box,
  power cells when radii are given (`streaming.AVAILABLE_BOX_2D`).
- `streaming.voro_backend` returns `"none"` when neither the extension nor
  pyvoro is available.

### Changed

- The distribution is named `wndfc` (it was
  `weighted-network-density-fluctuation-characterization`). The import name
  and both command names are unchanged. Uninstall the old name before
  installing the new one (`pip uninstall
  weighted-network-density-fluctuation-characterization`): both own the
  `wndfc` folder.
- Python 3.10 to 3.13 are supported. Python 3.9 is no longer supported.
- An install from source compiles the streaming extension (`setup.py`); a
  failed compile stops the install. `wndfc/streaming/setup.py` remains for
  building against another voro++ source tree.
- pyvoro is an extra (`pip install "wndfc[pyvoro]"`), no longer a
  requirement. The extra builds on Python 3.10 only.
- Without pyvoro, `voronoi_cells_2d`, `midpt_secondary_voronoi` and
  `voronoi_cells_general` run on the streaming extension. Areas agree with
  pyvoro to rounding error (about 1e-14 relative), neighbour pairs are the
  same. With pyvoro installed they use pyvoro as before.
- Without pyvoro, a 2D `V` network on points the streamed pass cannot
  triangulate (an exact lattice) raises `ImportError` naming pyvoro or a
  small jitter. Any other route that still needs pyvoro raises
  `ImportError` with the install line.

## 4.5.0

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
  and `circumcentre`. `SimplexMesh.from_ids` builds one from vertex ids,
  lifting each corner to its nearest image. `SimplexMesh.from_faces` builds
  one from the faces of a triangulated 2D network, lifted along the face
  walk, and also fills `vid` (the vertex at each corner) and `opp` (the edge
  opposite each corner).
- `planar_dual.face_polygons` returns a new key, `vert_ids`: the network
  vertex at each corner of each face, aligned with `verts`.

The four geometry names are also exported from the top-level package.

### Changed

- `moment_weights.bary_cell_moments` reads corner vertices from `vert_ids`.
  Its output is identical.
- Cells returned by pyvoro are checked to fill the box. `voronoi_cells_2d`,
  `voronoi_cells_general` and the 3D pyvoro pass raise `RuntimeError` when
  the cell areas (or volumes) differ from the box by more than 1e-6
  relative. A pyvoro build compiled on one Linux system returned overlapping
  cells; a sound build is unaffected.
- The 2D V builder computes its circumcentres in one vectorised call (about
  200 times faster on 100,000 triangles). Sites move by about 1e-12, weights
  by under 1e-12 relative and chi by under 1e-13 relative; the sites and
  edges themselves are the same. A triangle whose doubled area is below 1e-12
  of its squared edge lengths now gets its centroid; before, only an exactly
  singular one did.
- The 2D C builder and the 3D tet centroids use the shared lift. Their output
  is identical.

### Removed

- `network_3d._tet_circumcenter_pbc`, `_all_tet_circumcenters_pbc` and
  `_triangle_to_tets`: unused since the 3D V builder began taking its
  vertices from voro++. No public name is affected.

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
  
