from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import numpy as np

from .pbc import min_image_delta, wrap_to_box


@dataclass
class Network3D:
    """Per-edge / per-cell geometry for chi_ell(k) computation under 3D PBC.

    Conventions mirror Network2D but in (x, y, z):
      - Coordinates live in ``[0, L)^3``.
      - ``edges_v1`` is wrapped to ``[0, L)^3``; ``edges_v2 - edges_v1`` is the
        canonical (minimum-image) displacement, with ``edges_v2`` possibly
        outside the box by at most one image so the segment is straight.
      - ``cell_volumes`` is the 3D measure (analog of 2D ``cell_areas``).
      - ``cell_star_lengths`` is sum of incident edge lengths per cell.
      - ``points`` are the network vertices (generators for D/V/G; tet
        centroids for C). ``generators`` always retains the input generators.

    Field name ``cell_volumes`` (not ``cell_areas``) marks the dimensional
    distinction; ``weights_3d.py`` reads this field.
    """

    L: float
    ntype: str
    points: np.ndarray
    edges_v1: np.ndarray
    edges_v2: np.ndarray
    edges_lengths: np.ndarray
    edges_left_cell: np.ndarray
    edges_right_cell: np.ndarray
    cell_volumes: np.ndarray
    cell_star_lengths: np.ndarray
    generators: np.ndarray = None
    edges_dual_area: np.ndarray = None  # area of dual Delaunay triangle per V-edge (3 generators). None = not populated for this ntype.
    # Native 3-cell rho_line_inv (V-tess): per-edge incident generator triple,
    # their primary cell volumes, and the two generator-star definitions.
    edges_gen_triple: np.ndarray = None
    gen_volumes: np.ndarray = None
    gen_star_vedge: np.ndarray = None
    gen_star_delaunay: np.ndarray = None
    # Orphaned: raw voro++ ``cells`` (pyvoro dicts) from the primary pass,
    # kept when ``retain_voropp_cells=True``. No current consumer; held for
    # future face-discovery / cell-shape diagnostics.
    voropp_cells: list = None
    # Per-build integrity diagnostic. Populated by
    # _build_V3: circumcenter-merge / spurious-edge counts that quantify the
    # near-lattice (URL) Voronoi-vertex degeneracy. None for builders that
    # don't emit it (D/G/C).
    build_diag: dict = None
    # Delaunay tets (n_tets, 4) backing C: points[i] = centroid(tets[i]) and
    # edges_left/right_cell index into it. Populated by _build_C3; None else.
    tets: np.ndarray = None

    @property
    def cell_like(self):
        """The periodic cell as the pbc helpers take it: the cubic box side (3D has
        no general cell)."""
        return self.L

    @property
    def V(self) -> float:
        return float(self.L) ** 3

    @property
    def n_edges(self) -> int:
        return int(self.edges_lengths.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.cell_volumes.shape[0])

    @property
    def mean_edge_length(self) -> float:
        return float(self.edges_lengths.mean()) if self.n_edges else 0.0

    @property
    def mean_edge_length_sq(self) -> float:
        return float((self.edges_lengths ** 2).mean()) if self.n_edges else 0.0

    def edge_moment(self, theta: float) -> float:
        """Return ``<ell^theta>`` over PBC edges (0.0 on empty network)."""
        if not self.n_edges:
            return 0.0
        return float((self.edges_lengths ** float(theta)).mean())

    @property
    def edges_midpoints(self) -> np.ndarray:
        return 0.5 * (self.edges_v1 + self.edges_v2)

    @property
    def rho_line(self) -> float:
        """Edge-length density ``n_edges * length / L^3``"""
        return float(self.edges_lengths.sum()) / (self.L ** 3)

    @property
    def rho_b(self) -> float:
        """Edge-count density ``n_edges / L^3`` (a.k.a. bond density)."""
        if self.L <= 0:
            return 0.0
        return float(self.n_edges) / (self.L ** 3)

    @property
    def coordination(self) -> float:
        """Mean vertex coordination ``Z = 2 * n_edges / n_unique_vertices``.

        Vertices are grouped by wrapped (mod L) 3D endpoint coordinates
        rounded to 8 decimals.
        """
        if not self.n_edges:
            return 0.0
        L = float(self.L)
        keys = set()
        v1 = self.edges_v1
        v2 = self.edges_v2
        for ei in range(self.n_edges):
            keys.add((round(float(v1[ei, 0]) % L, 8),
                      round(float(v1[ei, 1]) % L, 8),
                      round(float(v1[ei, 2]) % L, 8)))
            keys.add((round(float(v2[ei, 0]) % L, 8),
                      round(float(v2[ei, 1]) % L, 8),
                      round(float(v2[ei, 2]) % L, 8)))
        n_v = len(keys)
        return 2.0 * self.n_edges / n_v if n_v > 0 else 0.0


@dataclass
class VoroCells3D:
    """Periodic 3D Voronoi tessellation, one record per cell, CSR layout.

    ``verts`` are absolute coordinates in the owning cell's own frame
    (generator + relative vertex): PBC-consistent within one cell, possibly
    outside the box.  ``fv`` holds cell-local vertex indices in voro++
    face-loop order; ``face_nbr`` is the neighbour particle id across each
    face (periodic images carry the original id).  Within a cell the order of
    vertices and faces is the producer's: the same cells from two producers
    agree as sets, not index for index.
    """

    volumes: np.ndarray        # (N,) float64
    vert_ptr: np.ndarray       # (N+1,) int64
    verts: np.ndarray          # (n_verts, 3) float64
    face_ptr: np.ndarray       # (N+1,) int64
    face_nbr: np.ndarray       # (n_faces,) int64
    fv_ptr: np.ndarray         # (n_faces+1,) int64
    fv: np.ndarray             # (n_fv,) int32
    backend: str = "pyvoro"

    @property
    def n_cells(self) -> int:
        return int(self.volumes.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.face_nbr.shape[0])

    @property
    def n_verts(self) -> int:
        return int(self.verts.shape[0])

    def __len__(self) -> int:
        return self.n_cells

    def cell_verts(self, ci: int) -> np.ndarray:
        """(n_i, 3) vertex coordinates of cell ``ci`` (own frame)."""
        return self.verts[self.vert_ptr[ci]:self.vert_ptr[ci + 1]]

    def cell_faces(self, ci: int) -> Iterator[Tuple[int, np.ndarray]]:
        """Yield ``(neighbour_id, local_vertex_loop)`` per face of ``ci``."""
        for f in range(int(self.face_ptr[ci]), int(self.face_ptr[ci + 1])):
            yield int(self.face_nbr[f]), self.fv[self.fv_ptr[f]:self.fv_ptr[f + 1]]

    def cell_of_face(self) -> np.ndarray:
        """Owning cell id per face."""
        return np.repeat(np.arange(self.n_cells, dtype=np.int64), np.diff(self.face_ptr))


def _pyvoro_blocks(n: int, L: float) -> int:
    """voro++ block count per axis as pyvoro derives it from
    ``dispersion = (L^3 / N)^(1/3)``: one block layout for both producers."""
    dispersion = (float(L) ** 3 / max(int(n), 1)) ** (1.0 / 3.0)
    return max(1, int(math.floor(float(L) / dispersion)))


def _cells_from_pyvoro(cells) -> VoroCells3D:
    """pyvoro's list of cell dicts as the CSR record (same content, same order)."""
    N = len(cells)
    nv = np.fromiter((len(c.get("vertices", [])) for c in cells), dtype=np.int64, count=N)
    nf = np.fromiter((len(c.get("faces", [])) for c in cells), dtype=np.int64, count=N)
    vert_ptr = np.zeros(N + 1, dtype=np.int64)
    face_ptr = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(nv, out=vert_ptr[1:])
    np.cumsum(nf, out=face_ptr[1:])
    volumes = np.full(N, np.nan, dtype=float)
    verts = np.empty((int(vert_ptr[-1]), 3), dtype=float)
    face_nbr = np.empty(int(face_ptr[-1]), dtype=np.int64)
    fv_counts = np.empty(int(face_ptr[-1]), dtype=np.int64)
    fv_acc: List[int] = []
    for ci, c in enumerate(cells):
        volumes[ci] = float(c.get("volume", np.nan))
        if nv[ci]:
            verts[vert_ptr[ci]:vert_ptr[ci + 1]] = c["vertices"]
        f = int(face_ptr[ci])
        for face in c.get("faces", []):
            nbr = face.get("adjacent_cell")
            face_nbr[f] = -1 if nbr is None else int(nbr)
            loop = face.get("vertices", [])
            fv_counts[f] = len(loop)
            fv_acc.extend(loop)
            f += 1
    fv_ptr = np.zeros(int(face_ptr[-1]) + 1, dtype=np.int64)
    np.cumsum(fv_counts, out=fv_ptr[1:])
    return VoroCells3D(volumes=volumes, vert_ptr=vert_ptr, verts=verts,
                       face_ptr=face_ptr, face_nbr=face_nbr, fv_ptr=fv_ptr,
                       fv=np.asarray(fv_acc, dtype=np.int32), backend="pyvoro")


def _as_cells(cells) -> VoroCells3D:
    """A ``VoroCells3D`` as is; a pyvoro cell list converted."""
    return cells if isinstance(cells, VoroCells3D) else _cells_from_pyvoro(cells)


def compute_cells_3d(points: np.ndarray, L: float, *,
                     n_blocks: Optional[int] = None,
                     keep_verts: bool = True) -> VoroCells3D:
    """Primary periodic voro++ pass as a ``VoroCells3D`` record.

    The streaming extension when its cell pass is built (``WNDFC_NO_STREAM=1``
    disables it) and computes every cell; else pyvoro, converted once.
    ``backend`` says which.  ``keep_verts=False`` returns the record without
    the vertex coordinates (``verts`` empty), for callers that read only the
    face / neighbour structure.
    """
    pts = np.ascontiguousarray(points, dtype=float)
    N = int(pts.shape[0])
    if N == 0:
        return VoroCells3D(volumes=np.zeros(0), vert_ptr=np.zeros(1, np.int64),
                           verts=np.zeros((0, 3)), face_ptr=np.zeros(1, np.int64),
                           face_nbr=np.zeros(0, np.int64), fv_ptr=np.zeros(1, np.int64),
                           fv=np.zeros(0, np.int32), backend="none")
    try:
        from .streaming import AVAILABLE_CELLS
    except ImportError:
        AVAILABLE_CELLS = False
    out = None
    if AVAILABLE_CELLS:
        from .streaming import stream_cells_periodic_3d
        nb = int(n_blocks) if n_blocks else _pyvoro_blocks(N, L)
        vol, vptr, verts, fptr, fnbr, fvptr, fv, n_done = stream_cells_periodic_3d(pts, L, nb)
        if n_done == N and np.all(np.isfinite(vol)):
            out = VoroCells3D(volumes=vol, vert_ptr=vptr, verts=verts, face_ptr=fptr,
                              face_nbr=fnbr.astype(np.int64, copy=False),
                              fv_ptr=fvptr, fv=fv, backend="stream")
        else:
            print(f"    [wndfc 3D] streamed primary pass incomplete "
                  f"(n_done={n_done}/{N}); using pyvoro")
    if out is None:
        out = _cells_from_pyvoro(_voropp_compute_3d(pts, L))
    if not keep_verts:
        out.verts = np.zeros((0, 3), dtype=float)
    return out


def _voropp_compute_3d(points: np.ndarray, L: float):
    import pyvoro
    from .network import _check_cells_fill

    n = int(points.shape[0])
    dispersion = (L * L * L / max(n, 1)) ** (1.0 / 3.0)
    cells = pyvoro.compute_voronoi(
        points.tolist(),
        limits=[[0.0, float(L)], [0.0, float(L)], [0.0, float(L)]],
        dispersion=float(dispersion),
        periodic=[True, True, True],
    )
    _check_cells_fill(cells, float(L) ** 3)
    return cells


def _voropp_cell_volumes(cells) -> np.ndarray:
    if isinstance(cells, VoroCells3D):
        return cells.volumes.copy()
    return np.asarray([float(c.get("volume", np.nan)) for c in cells], dtype=float)


def _cell_volumes_streaming(points: np.ndarray, L: float) -> np.ndarray:
    n = int(points.shape[0])
    if n == 0:
        return np.zeros(0, dtype=float)
    from .network import _dedup_points_2d
    uniq, inv = _dedup_points_2d(points, L)
    m = int(uniq.shape[0])
    # split a dedup-merged cell's volume across its members (sum rule)
    mult = np.bincount(inv, minlength=m)
    from .streaming import stream_volumes_periodic, AVAILABLE
    if AVAILABLE:
        vols, n_done = stream_volumes_periodic(uniq, L)
        if n_done == m and np.all(np.isfinite(vols)) and np.all(vols > 0.0):
            return (vols / mult)[inv]
    return (_voropp_cell_volumes(_voropp_compute_3d(uniq, L)) / mult)[inv]


def _star_lengths_from_edges(n_cells: int,
                             edges_left: np.ndarray,
                             edges_right: np.ndarray,
                             edges_lengths: np.ndarray) -> np.ndarray:
    star = np.zeros(n_cells, dtype=float)
    np.add.at(star, edges_left, edges_lengths)
    np.add.at(star, edges_right, edges_lengths)
    return star


# --- Combinatorics on the CSR record, vectorized ------------------------------------------
# Face-loop walks run in cell chunks, so their transients do not grow with N
# (~80 face-vertex rows per Poisson cell).
_CHUNK_CELLS = 100_000


def _unique_rows(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Lexicographically sorted unique rows and the index of each row's first
    occurrence in ``arr``."""
    arr = np.ascontiguousarray(arr)
    n = int(arr.shape[0])
    if n == 0:
        return arr, np.zeros(0, dtype=np.int64)
    order = np.lexsort(arr.T[::-1])
    s = arr[order]
    new = np.empty(n, dtype=bool)
    new[0] = True
    np.any(s[1:] != s[:-1], axis=1, out=new[1:])
    return s[new], order[new]


def face_rows(cells: VoroCells3D, c0: int, c1: int):
    """Face-vertex rows of cells ``[c0, c1)`` as flat arrays.

    Returns ``(F0, F1, m, face_of, fvs, pos, cell_of_face)``: the global face
    range, vertices per face ``m`` (nf,), and per row the local face index,
    the cell-local vertex index and the position within the loop;
    ``cell_of_face`` (nf,) is the owning cell.  ``None`` when the range holds
    no rows.
    """
    F0, F1 = int(cells.face_ptr[c0]), int(cells.face_ptr[c1])
    if F1 == F0:
        return None
    J0, J1 = int(cells.fv_ptr[F0]), int(cells.fv_ptr[F1])
    if J1 == J0:
        return None
    fvp = cells.fv_ptr[F0:F1 + 1] - J0
    m = np.diff(fvp)
    face_of = np.repeat(np.arange(F1 - F0, dtype=np.int64), m)
    fvs = cells.fv[J0:J1].astype(np.int64, copy=False)
    pos = np.arange(J1 - J0, dtype=np.int64) - fvp[face_of]
    cell_of_face = np.repeat(np.arange(c0, c1, dtype=np.int64),
                             np.diff(cells.face_ptr[c0:c1 + 1]))
    return F0, F1, m, face_of, fvs, pos, cell_of_face


_chunk_face_rows = face_rows                       # private alias: internal callers


def _pair_keys(cells: VoroCells3D):
    """Per face with a neighbour: the (min, max) cell pair, and the face mask."""
    nbr = cells.face_nbr.astype(np.int64, copy=False)
    cell = cells.cell_of_face()
    ok = nbr >= 0
    return np.stack([np.minimum(cell, nbr)[ok], np.maximum(cell, nbr)[ok]], axis=1), ok


def _unique_cell_pairs_3d(cells) -> Tuple[np.ndarray, np.ndarray]:
    """Unique (min, max) neighbour pairs, lexicographically sorted."""
    keys, _ = _pair_keys(_as_cells(cells))
    if keys.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    uniq, _ = _unique_rows(keys)
    return uniq[:, 0].copy(), uniq[:, 1].copy()


def _face_areas_3d(cells: VoroCells3D) -> np.ndarray:
    """Area of every face: a planar convex polygon given as an ordered vertex
    loop, by a triangle fan from its first vertex (0 below three vertices).
    Translation-invariant, so the owning cell's frame serves."""
    areas = np.zeros(cells.n_faces, dtype=float)
    N = cells.n_cells
    for c0 in range(0, N, _CHUNK_CELLS):
        c1 = min(c0 + _CHUNK_CELLS, N)
        rows = _chunk_face_rows(cells, c0, c1)
        if rows is None:
            continue
        F0, F1, m, face_of, fvs, pos, cell_of_face = rows
        nf = F1 - F0
        V = cells.verts[cells.vert_ptr[cell_of_face][face_of] + fvs]
        first = np.zeros(nf, dtype=np.int64)
        has = m > 0
        first[has] = (cells.fv_ptr[F0:F1] - int(cells.fv_ptr[F0]))[has]
        v0 = V[first]
        idx = np.flatnonzero((pos >= 1) & (pos <= m[face_of] - 2))
        if idx.size:
            f_idx = face_of[idx]
            cr = np.cross(V[idx] - v0[f_idx], V[idx + 1] - v0[f_idx])
            nrm = np.stack([np.bincount(f_idx, weights=cr[:, k], minlength=nf)
                            for k in range(3)], axis=1)
            a = 0.5 * np.sqrt(np.einsum("ij,ij->i", nrm, nrm))
            a[m < 3] = 0.0
            areas[F0:F1] = a
    return areas


def _unique_cell_pairs_area_3d(cells):
    """``_unique_cell_pairs_3d`` plus the Voronoi facet area per cell pair
    (the shared polygon, dual face of the Delaunay edge), read from the first
    face met for the pair in cell-then-face order.  Returns
    ``(left, right, facet_area)``, aligned with the pair-only twin."""
    cells = _as_cells(cells)
    keys, ok = _pair_keys(cells)
    if keys.shape[0] == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=float))
    areas = _face_areas_3d(cells)[ok]
    uniq, first = _unique_rows(keys)
    return uniq[:, 0].copy(), uniq[:, 1].copy(), areas[first]


def _build_D3(points: np.ndarray, L: float,
              *, retain_voropp_cells: bool = False) -> Network3D:
    cells = compute_cells_3d(points, L)
    left, right, facet_areas = _unique_cell_pairs_area_3d(cells)
    cell_volumes = cells.volumes.copy()
    n_cells = cells.n_cells
    n_edges = int(left.shape[0])
    keep_cells = cells if retain_voropp_cells else None
    del cells
    if n_edges == 0:
        zeros3 = np.zeros((0, 3), dtype=float)
        return Network3D(L=L, ntype="D", points=points,
                         edges_v1=zeros3, edges_v2=zeros3,
                         edges_lengths=np.zeros(0),
                         edges_left_cell=left, edges_right_cell=right,
                         cell_volumes=cell_volumes,
                         cell_star_lengths=np.zeros(n_cells),
                         edges_dual_area=np.zeros(0),
                         voropp_cells=keep_cells)
    p_left = points[left]
    p_right = points[right]
    delta = min_image_delta(p_right - p_left, L)
    v2 = p_left + delta
    lengths = np.linalg.norm(delta, axis=1)
    star = _star_lengths_from_edges(n_cells, left, right, lengths)
    return Network3D(L=L, ntype="D", points=points,
                     edges_v1=p_left.copy(), edges_v2=v2,
                     edges_lengths=lengths,
                     edges_left_cell=left, edges_right_cell=right,
                     cell_volumes=cell_volumes, cell_star_lengths=star,
                     edges_dual_area=facet_areas,
                     voropp_cells=keep_cells)


def _gabriel_filter_3d(points: np.ndarray, midpoints: np.ndarray,
                       radii: np.ndarray, L: float) -> np.ndarray:
    """Keep edges whose diametral sphere (shrunk by 1e-9, so its own two
    endpoints stay outside) contains no generator.  Periodic KD-tree."""
    from scipy.spatial import cKDTree

    L = float(L)
    if midpoints.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    pts = np.mod(np.asarray(points, dtype=float), L)
    pts[pts >= L] = 0.0
    mids = np.mod(np.asarray(midpoints, dtype=float), L)
    mids[mids >= L] = 0.0
    r = np.maximum(np.asarray(radii, dtype=float) - 1e-9, 0.0)
    counts = cKDTree(pts, boxsize=L).query_ball_point(mids, r, return_length=True)
    return np.asarray(counts) == 0


def _build_G3(points: np.ndarray, L: float,
              *, retain_voropp_cells: bool = False) -> Network3D:
    base = _build_D3(points, L, retain_voropp_cells=retain_voropp_cells)
    if base.n_edges == 0:
        return Network3D(L=L, ntype="G", **{**base.__dict__, "ntype": "G"})
    midpoints = wrap_to_box(0.5 * (base.edges_v1 + base.edges_v2), L)
    radii = base.edges_lengths / 2.0
    keep = _gabriel_filter_3d(points, midpoints, radii, L)
    sel = np.where(keep)[0]
    star = _star_lengths_from_edges(base.n_cells,
                                    base.edges_left_cell[sel],
                                    base.edges_right_cell[sel],
                                    base.edges_lengths[sel])
    return Network3D(L=L, ntype="G", points=points,
                     edges_v1=base.edges_v1[sel],
                     edges_v2=base.edges_v2[sel],
                     edges_lengths=base.edges_lengths[sel],
                     edges_left_cell=base.edges_left_cell[sel],
                     edges_right_cell=base.edges_right_cell[sel],
                     cell_volumes=base.cell_volumes, cell_star_lengths=star,
                     edges_dual_area=base.edges_dual_area[sel],
                     voropp_cells=base.voropp_cells)


def run_starts(keys: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Group boundaries of already-sorted key columns: ``(starts, counts)``."""
    n = int(keys[0].shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    same = np.ones(n - 1, dtype=bool)
    for k in keys:
        same &= (k[1:] == k[:-1])
    starts = np.flatnonzero(np.concatenate([[True], ~same])).astype(np.int64)
    return starts, np.diff(np.append(starts, n))


_run_starts = run_starts                           # private alias: internal callers


@dataclass
class VoronoiEdges3D:
    """One record per 3D Voronoi edge (see ``_voronoi_edges_3d``)."""
    triples: np.ndarray   # (n, 3) sorted generator ids sharing the edge
    cell: np.ndarray      # (n,) cell whose frame supplies the endpoints
    va: np.ndarray        # (n,) cell-local vertex index of endpoint a
    vb: np.ndarray        # (n,) cell-local vertex index of endpoint b
    nj: np.ndarray        # (n,) the other two cells, as met in ``cell``
    nk: np.ndarray

    @property
    def n_edges(self) -> int:
        return int(self.cell.shape[0])


def _voronoi_edges_3d(cells) -> VoronoiEdges3D:
    """Every 3D Voronoi edge once, keyed by its three incident cells.

    Within a cell a Voronoi edge is a polygon side shared by exactly two of
    the cell's faces; the neighbours across those faces are the other two
    cells.  Sides on a number of faces other than two (degenerate vertices),
    or whose neighbour ids repeat or include the cell itself, are skipped.
    An edge is reported from the lowest-numbered cell that holds it, with the
    endpoint order of that cell's lowest-numbered face containing the side;
    records come in (cell, face, side) order.
    """
    cells = _as_cells(cells)
    face_nbr = cells.face_nbr.astype(np.int64, copy=False)
    N = cells.n_cells
    acc = {k: [] for k in ("tri", "cell", "va", "vb", "nj", "nk")}
    for c0 in range(0, N, _CHUNK_CELLS):
        c1 = min(c0 + _CHUNK_CELLS, N)
        rows = _chunk_face_rows(cells, c0, c1)
        if rows is None:
            continue
        F0, F1, m, face_of, fvs, pos, cell_of_face = rows
        m_of = m[face_of]
        nrow = fvs.shape[0]
        nxt = np.where(pos + 1 < m_of, np.arange(1, nrow + 1, dtype=np.int64),
                       (cells.fv_ptr[F0:F1] - int(cells.fv_ptr[F0]))[face_of])
        va = fvs
        vb = fvs[nxt]
        cell_of = cell_of_face[face_of]
        ok = m_of >= 3
        va, vb, cell_of, face_of = va[ok], vb[ok], cell_of[ok], face_of[ok]
        lo = np.minimum(va, vb)
        hi = np.maximum(va, vb)
        order = np.lexsort((face_of, hi, lo, cell_of))
        cell_s = cell_of[order]
        face_s = face_of[order]
        starts, counts = _run_starts([cell_s, lo[order], hi[order]])
        g = starts[counts == 2]
        if g.size == 0:
            continue
        ci = cell_s[g]
        nj = face_nbr[face_s[g] + F0]
        nk = face_nbr[face_s[g + 1] + F0]
        keep = (nj >= 0) & (nk >= 0) & (nj != nk) & (nj != ci) & (nk != ci)
        sel = order[g][keep]
        ci, nj, nk = ci[keep], nj[keep], nk[keep]
        o2 = np.argsort(sel, kind="stable")           # back to (cell, face, side) order
        ci, nj, nk, sel = ci[o2], nj[o2], nk[o2], sel[o2]
        acc["tri"].append(np.sort(np.stack([ci, nj, nk], axis=1), axis=1))
        acc["cell"].append(ci)
        acc["va"].append(va[sel])
        acc["vb"].append(vb[sel])
        acc["nj"].append(nj)
        acc["nk"].append(nk)
    if not acc["cell"]:
        z = np.zeros(0, dtype=np.int64)
        return VoronoiEdges3D(triples=np.zeros((0, 3), dtype=np.int64),
                              cell=z, va=z, vb=z, nj=z, nk=z)
    tri = np.concatenate(acc["tri"], axis=0)
    cat = {k: np.concatenate(v) for k, v in acc.items() if k != "tri"}
    del acc
    uniq, first = _unique_rows(tri)
    del tri
    perm = np.argsort(first, kind="stable")           # first-met order, not sorted-triple order
    first = first[perm]
    return VoronoiEdges3D(triples=uniq[perm], cell=cat["cell"][first],
                          va=cat["va"][first], vb=cat["vb"][first],
                          nj=cat["nj"][first], nk=cat["nk"][first])


def _triangle_areas_pbc(generators: np.ndarray, triples: np.ndarray,
                        L: float) -> np.ndarray:
    """Areas of the Delaunay triangles ``triples`` (n, 3) under PBC.

    Anchored on the first generator and unwrapped via min-image deltas to the
    other two; area = |(p1 - p0) x (p2 - p0)| / 2.  The dual-face quantity of
    a 3D Voronoi edge (which is shared by exactly 3 cells).
    """
    if triples.shape[0] == 0:
        return np.zeros(0, dtype=float)
    p0 = generators[triples[:, 0]]
    d1 = min_image_delta(generators[triples[:, 1]] - p0, L)
    d2 = min_image_delta(generators[triples[:, 2]] - p0, L)
    c = np.cross(d1, d2)
    return 0.5 * np.sqrt(np.einsum("ij,ij->i", c, c))


def _tet_circumcenter_pbc(generators: np.ndarray, tet: np.ndarray,
                          L: float) -> np.ndarray:
    """Circumcenter of a Delaunay tet under PBC, anchored on its first generator.

    Solves |c - p_i|^2 = |c - p_0|^2 for i = 1..3, which expands to a 3x3
    linear system A c = b where rows of A are 2*(p_i - p_0) and the
    right-hand side is |p_i|^2 - |p_0|^2 (computed in unwrapped coords).
    """
    p0 = generators[tet[0]]
    p_un = np.empty((4, 3), dtype=float)
    p_un[0] = p0
    for k in range(1, 4):
        p_un[k] = p0 + min_image_delta(generators[tet[k]] - p0, L)
    A = 2.0 * (p_un[1:] - p_un[0])
    b = np.einsum("ij,ij->i", p_un[1:], p_un[1:]) - np.dot(p_un[0], p_un[0])
    try:
        c = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        c = p_un.mean(axis=0)
    return c


def _all_tet_circumcenters_pbc(generators: np.ndarray, tets: np.ndarray,
                               L: float) -> np.ndarray:
    if tets.shape[0] == 0:
        return np.zeros((0, 3), dtype=float)
    out = np.empty((tets.shape[0], 3), dtype=float)
    for i, tet in enumerate(tets):
        out[i] = _tet_circumcenter_pbc(generators, tet, L)
    return wrap_to_box(out, L)


def _triangle_to_tets(tets: np.ndarray) -> dict:
    """Map each Delaunay triangle (sorted 3-cell tuple) -> list of incident tets."""
    tri_map: dict = {}
    for ti, tet in enumerate(tets):
        a, b, c, d = (int(tet[0]), int(tet[1]), int(tet[2]), int(tet[3]))
        for face in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)):
            key = tuple(sorted(face))
            tri_map.setdefault(key, []).append(ti)
    return tri_map


def _build_V3(points: np.ndarray, L: float,
              *, compute_cell_volumes: bool = True) -> Network3D:
    """V-tessellation under the net_vor convention.

    Each Voronoi edge in 3D borders 3 generator cells, so the per-generator
    "native" path has no canonical 2-of-3 cell pair for rli-family weights.
    We instead use the *secondary* tessellation that always assigns each
    V-edge a unique 2-cell pair: build a periodic Voronoi on the tet
    circumcenters (= the actual Voronoi vertices), and indexes per-cell
    quantities by tet rather than by generator. Each V-edge then connects
    exactly two tets -- the two sharing the V-edge's dual Delaunay triangle.

    This is the convention-free choice in 3D (the same secondary tessellation
    for all four ntypes).

    The single-source voro++ verts + dedup are the always-on structural
    anti-spike here; residual near-lattice degeneracy fails the pipeline's
    tiling check (TilingError).

    ``compute_cell_volumes``: when False, skip the secondary voro++ pass on
    the tet circumcenters (~5x as many points as ``points``). The resulting
    ``cell_volumes`` is filled with zeros instead. Only safe for downstream
    weights that don't read ``cell_volumes`` -- ``uniform``, ``length_power``,
    ``star_inv``, ``dual_area``. Saves the bulk of the V-build memory at large
    N (the secondary tess is the OOM bottleneck, not the primary).
    """
    cells = compute_cells_3d(points, L)
    build_tag = cells.backend + "_vert"
    n_gen = cells.n_cells

    # --- V-vertices from voro++ verts, single source ---
    # Identity AND geometry both come from the voro++ Voronoi vertices
    # (periodically deduped), never re-solved circumcenters. Re-solving
    # circumcenters from _delaunay_tets_3d + _tet_circumcenter_pbc
    # (np.linalg.solve) returns garbage on the near-flat tets that URL's
    # lattice-derived connectivity yields even at FULL displacement (a=1) ->
    # phase e^{ikr} (circumcenter) and edge-delta (voro++ vert) disagree ->
    # broadband low-k spike that vertex dedup cannot catch (garbage
    # scatters, doesn't collide). Sourcing identity from the voro++ verts
    # too gives geometry==identity, no solve, no _delaunay_tets_3d. Poisson:
    # well-separated verts -> _dedup_points_2d is a no-op (np.unique
    # identity, `inverse` identity) -> bit-identical.
    from .network import _dedup_points_2d

    n_vverts_raw = int(cells.vert_ptr[-1])
    all_verts = wrap_to_box(cells.verts, L)
    # Tight tolerances at the V-vertex site only: near-coincident Voronoi
    # vertices can be ~1e-9·L apart (~5e-8 at L=50), so the global
    # midpoint-tuned defaults (1e-6 Stage-1, 1e-4 Stage-2) would merge them.
    # 1e-10 is above FP coordinate noise (~1e-13·L) yet below that separation.
    uniq_v, flat_to_uv = _dedup_points_2d(all_verts, L,
                                          decimals=10, eps=1e-10)
    del all_verts
    n_uv = int(uniq_v.shape[0])

    ve = _voronoi_edges_3d(cells)
    n_edges = ve.n_edges

    if n_edges == 0 or n_uv == 0:
        zeros3 = np.zeros((0, 3), dtype=float)
        net = Network3D(L=L, ntype="V", points=uniq_v,
                        edges_v1=zeros3, edges_v2=zeros3,
                        edges_lengths=np.zeros(0),
                        edges_left_cell=np.zeros(0, dtype=np.int64),
                        edges_right_cell=np.zeros(0, dtype=np.int64),
                        cell_volumes=np.zeros(n_uv),
                        cell_star_lengths=np.zeros(n_uv),
                        edges_dual_area=np.zeros(0))
        net.build_diag = {
            "build": build_tag,
            "n_vverts_raw": n_vverts_raw, "n_uniq_vverts": n_uv,
            "n_v_edges_raw": 0, "n_v_edges": 0,
            "n_selfloop_dropped": 0,
            "frac_selfloop": 0.0, "frac_zero_len_edges": 0.0,
        }
        return net

    base = cells.vert_ptr[ve.cell]
    raw_v1 = cells.verts[base + ve.va]            # same-cell frame -> PBC-consistent
    raw_v2 = cells.verts[base + ve.vb]
    edge_left_uv = flat_to_uv[base + ve.va].astype(np.int64, copy=False)
    edge_right_uv = flat_to_uv[base + ve.vb].astype(np.int64, copy=False)
    edges_dual_area = _triangle_areas_pbc(points, ve.triples, L)
    edge_gen_triple = ve.triples
    del base, ve, flat_to_uv

    # Native 3-cell rho_line_inv ingredients (primary generator cells; no
    # secondary pass). vedge star = incident V-edge length per generator;
    # delaunay star = generator Delaunay-bond length.
    gen_volumes = cells.volumes.copy()
    gen_star_delaunay = np.zeros(n_gen, dtype=float)
    _gl, _gr = _unique_cell_pairs_3d(cells)
    if _gl.shape[0] > 0:
        _dl = np.linalg.norm(min_image_delta(points[_gr] - points[_gl], L),
                             axis=1)
        np.add.at(gen_star_delaunay, _gl, _dl)
        np.add.at(gen_star_delaunay, _gr, _dl)
    del cells                  # the primary record never coexists with the secondary pass

    edges_v1 = wrap_to_box(raw_v1, L)
    delta = min_image_delta(raw_v2 - raw_v1, L)
    edges_v2 = edges_v1 + delta
    lengths = np.linalg.norm(delta, axis=1)
    del raw_v1, raw_v2, delta

    # Drop spurious edges whose two endpoints deduped onto the SAME global
    # V-vertex (true zero-length / degenerate). Poisson: none -> identity.
    _tol = 1e-9 * max(float(L), 1.0)
    selfloop = (edge_left_uv == edge_right_uv)
    valid = (~selfloop) & (lengths > _tol)
    n_v_edges_raw = int(n_edges)
    if not np.all(valid):
        sel = np.where(valid)[0]
        edges_v1 = edges_v1[sel]
        edges_v2 = edges_v2[sel]
        lengths = lengths[sel]
        edge_left_uv = edge_left_uv[sel]
        edge_right_uv = edge_right_uv[sel]
        edges_dual_area = edges_dual_area[sel]
        edge_gen_triple = edge_gen_triple[sel]

    if compute_cell_volumes:
        v_volumes = _cell_volumes_streaming(uniq_v, L)
    else:
        v_volumes = np.zeros(n_uv, dtype=float)

    star = _star_lengths_from_edges(n_uv, edge_left_uv, edge_right_uv,
                                    lengths)

    gen_star_vedge = np.zeros(n_gen, dtype=float)
    for _c in range(3):
        np.add.at(gen_star_vedge, edge_gen_triple[:, _c], lengths)

    net = Network3D(L=L, ntype="V", points=uniq_v,
                    edges_v1=edges_v1, edges_v2=edges_v2,
                    edges_lengths=lengths,
                    edges_left_cell=edge_left_uv,
                    edges_right_cell=edge_right_uv,
                    cell_volumes=v_volumes,
                    cell_star_lengths=star,
                    edges_dual_area=edges_dual_area,
                    edges_gen_triple=edge_gen_triple,
                    gen_volumes=gen_volumes,
                    gen_star_vedge=gen_star_vedge,
                    gen_star_delaunay=gen_star_delaunay)
    # --- V-build integrity diagnostic (schema v2) ------------------
    # Counts are ~0 on Poisson (single-source build is exact there) and
    # quantify the residual on URL. No circumcenter/tet stage anymore.
    n_v_edges = int(lengths.shape[0])
    n_selfloop = int(selfloop.sum())
    net.build_diag = {
        "build": build_tag,
        "n_vverts_raw": n_vverts_raw,
        "n_uniq_vverts": int(n_uv),
        "n_v_edges_raw": n_v_edges_raw,
        "n_v_edges": n_v_edges,
        "n_selfloop_dropped": n_selfloop,
        "frac_selfloop": float(n_selfloop / max(n_v_edges_raw, 1)),
        "frac_zero_len_edges": (float(np.mean(lengths < _tol))
                                if n_v_edges else 0.0),
    }
    return net


def delaunay_tets_3d(cells, *, diag: dict | None = None) -> np.ndarray:
    """Derive Delaunay tetrahedra from voro++ output.

    Each Voronoi vertex in 3D is generically the meet of 4 cells; equivalently
    every cell-local vertex sits on (typically) 3 faces of that cell, whose
    neighbors give the other 3 generators of one Delaunay tetrahedron.

    ``diag`` (optional out-dict): records ``n_total_vverts`` (cell-local
    vertex incidences scanned) and ``n_degenerate_vverts`` (those on
    != 3 faces and hence skipped -- the cubic 8-cell degeneracy that
    substrate symmetrization removes; 0 on Poisson). Default None keeps
    every existing caller (V/D/G) bit-identical (returned tets unchanged
    either way; the counters only feed the C build_diag).
    """
    cells = _as_cells(cells)
    face_nbr = cells.face_nbr.astype(np.int64, copy=False)
    N = cells.n_cells
    n_total_vv = 0
    n_degen_vv = 0
    quads: List[np.ndarray] = []
    for c0 in range(0, N, _CHUNK_CELLS):
        c1 = min(c0 + _CHUNK_CELLS, N)
        rows = _chunk_face_rows(cells, c0, c1)
        if rows is None:
            continue
        F0, F1, m, face_of, fvs, pos, cell_of_face = rows
        cell_of = cell_of_face[face_of]
        order = np.lexsort((face_of, fvs, cell_of))
        cell_s = cell_of[order]
        face_s = face_of[order] + F0
        starts, counts = _run_starts([cell_s, fvs[order]])
        n_total_vv += int(starts.shape[0])
        n_degen_vv += int(np.count_nonzero(counts != 3))
        g = starts[counts == 3]
        if g.size == 0:
            continue
        quad = np.sort(np.stack([cell_s[g], face_nbr[face_s[g]], face_nbr[face_s[g + 1]],
                                 face_nbr[face_s[g + 2]]], axis=1), axis=1)
        keep = ((quad[:, 0] >= 0) & (quad[:, 0] < quad[:, 1])
                & (quad[:, 1] < quad[:, 2]) & (quad[:, 2] < quad[:, 3]))
        quads.append(quad[keep])
    if diag is not None:
        diag["n_total_vverts"] = int(n_total_vv)
        diag["n_degenerate_vverts"] = int(n_degen_vv)
        diag["frac_degenerate_vverts"] = (
            float(n_degen_vv / n_total_vv) if n_total_vv else 0.0)
    if not quads:
        return np.zeros((0, 4), dtype=np.int64)
    uniq, _ = _unique_rows(np.concatenate(quads, axis=0))
    return uniq


_delaunay_tets_3d = delaunay_tets_3d               # private alias: internal callers


def _tet_centroids_pbc(tets: np.ndarray,
                       points: np.ndarray, L: float) -> np.ndarray:
    if tets.shape[0] == 0:
        return np.zeros((0, 3), dtype=float)
    a = points[tets[:, 0]]
    b = points[tets[:, 1]]
    c = points[tets[:, 2]]
    d = points[tets[:, 3]]
    b_un = a + min_image_delta(b - a, L)
    c_un = a + min_image_delta(c - a, L)
    d_un = a + min_image_delta(d - a, L)
    cents = 0.25 * (a + b_un + c_un + d_un)
    return wrap_to_box(cents, L)


def _tet_adjacency(tets: np.ndarray, *,
                   diag: dict | None = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Two tets are adjacent iff they share 3 of 4 generators (a triangle).

    ``diag`` (optional out-dict): ``n_overshared_tris`` (Delaunay
    triangles in >2 tets -- the cospherical degeneracy) and
    ``n_clique_edges_added`` (pairwise C-edges the clique branch emits
    for them, the spurious-edge count). Both 0 on Poisson; default None
    keeps existing callers bit-identical.
    """
    tets = np.asarray(tets, dtype=np.int64)
    T = int(tets.shape[0])
    if T == 0:
        if diag is not None:
            diag["n_overshared_tris"] = 0
            diag["n_clique_edges_added"] = 0
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    tri = np.sort(np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]],
                                  tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]], axis=0), axis=1)
    tid = np.tile(np.arange(T, dtype=np.int64), 4)
    order = np.lexsort((tid, tri[:, 2], tri[:, 1], tri[:, 0]))
    tri_s = tri[order]
    tid_s = tid[order]
    del tri, tid, order
    starts, counts = _run_starts([tri_s[:, 0], tri_s[:, 1], tri_s[:, 2]])
    two = starts[counts == 2]
    pairs = [np.stack([tid_s[two], tid_s[two + 1]], axis=1)]
    over = np.flatnonzero(counts > 2)
    n_clique_added = 0
    for s0, c in zip(starts[over], counts[over]):
        ids = np.sort(tid_s[s0:s0 + c])
        ii, jj = np.triu_indices(int(c), k=1)
        pairs.append(np.stack([ids[ii], ids[jj]], axis=1))
        n_clique_added += int(c) * (int(c) - 1) // 2
    if diag is not None:
        diag["n_overshared_tris"] = int(over.shape[0])
        diag["n_clique_edges_added"] = int(n_clique_added)
    allp = np.concatenate(pairs, axis=0)
    if allp.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    uniq, _ = _unique_rows(allp)
    return uniq[:, 0].copy(), uniq[:, 1].copy()


def _build_C3(points: np.ndarray, L: float,
              *, compute_cell_volumes: bool = True) -> Network3D:
    # The cospherical / cubic 8-cell Voronoi-vertex degeneracy lives in the
    # combinatorics (_delaunay_tets_3d's != 3-face skip, _tet_adjacency's
    # > 2-tet clique); an input that trips it fails the pipeline's tiling
    # check (TilingError).
    _dtet_diag: dict = {}
    _adj_diag: dict = {}
    cells = compute_cells_3d(points, L, keep_verts=False)
    tets = _delaunay_tets_3d(cells, diag=_dtet_diag)
    del cells                  # the primary record never coexists with the secondary pass
    centroids = _tet_centroids_pbc(tets, points, L)

    left, right = _tet_adjacency(tets, diag=_adj_diag)
    n_edges = int(left.shape[0])

    bdiag = {
        "kind": "C_symdel",
        "n_tets": int(tets.shape[0]),
        "n_c_edges": int(n_edges),
        **_dtet_diag,
        **_adj_diag,
    }

    # The secondary voro++ on the ~d*N tet centroids is the OOM/time
    # bottleneck at large N (the primary pass on the generators is not).
    # ``dual_diamond_planar`` -- and anything not in
    # ``_WEIGHTS_3D_NEED_CELL_VOLUMES`` -- never reads ``cell_volumes``,
    # so ``__main__.py`` passes ``compute_cell_volumes=False`` and this
    # pass is skipped (zeros). Mirrors ``_build_V3``.
    secondary_volumes = np.zeros(centroids.shape[0], dtype=float)
    if compute_cell_volumes and centroids.shape[0] > 0:
        secondary_volumes = _cell_volumes_streaming(centroids, L)

    if n_edges == 0:
        zeros3 = np.zeros((0, 3), dtype=float)
        net = Network3D(L=L, ntype="C", points=centroids,
                        edges_v1=zeros3, edges_v2=zeros3,
                        edges_lengths=np.zeros(0),
                        edges_left_cell=left, edges_right_cell=right,
                        cell_volumes=secondary_volumes,
                        cell_star_lengths=np.zeros(centroids.shape[0]),
                        tets=tets)
        net.build_diag = bdiag
        return net

    p_left = centroids[left]
    p_right = centroids[right]
    delta = min_image_delta(p_right - p_left, L)
    v2 = p_left + delta
    lengths = np.linalg.norm(delta, axis=1)

    star = _star_lengths_from_edges(centroids.shape[0], left, right, lengths)
    net = Network3D(L=L, ntype="C", points=centroids,
                    edges_v1=p_left.copy(), edges_v2=v2,
                    edges_lengths=lengths,
                    edges_left_cell=left, edges_right_cell=right,
                    cell_volumes=secondary_volumes, cell_star_lengths=star,
                    tets=tets)
    net.build_diag = bdiag
    return net


_BUILDERS_3D = {"D": _build_D3, "V": _build_V3, "G": _build_G3, "C": _build_C3}


def build_network_3d(points: np.ndarray, L: float, ntype: str,
                     *, compute_cell_volumes: bool = True,
                     retain_voropp_cells: bool = False) -> Network3D:
    """Construct a Network3D for the requested tessellation type.

    Args:
      points: ``(N, 3)`` array of generator coordinates. Wrapped into ``[0, L)^3``.
      L: side length of the cubic periodic box.
      ntype: one of ``D``, ``V``, ``G``, ``C``.
      compute_cell_volumes: if False, skip the secondary voro++ pass that
        populates ``cell_volumes`` for ntypes that build a secondary tess
        (V on tet circumcenters; C on tet centroids). Set False for runs
        whose weight does not read ``cell_volumes`` (uniform /
        length_power / star_inv / dual_area / dual_diamond_planar) to
        avoid the OOM-prone secondary tess at large N.
      retain_voropp_cells: orphaned. Keeps the raw voro++ ``cells`` output
        on ``Network3D.voropp_cells`` (D/G only). No current consumer.

    Returns:
      Network3D with edge geometry, cell volumes, and star lengths populated.
    """
    if ntype not in _BUILDERS_3D:
        raise ValueError(f"unknown ntype: {ntype!r}; expected one of {sorted(_BUILDERS_3D)}")
    pts = wrap_to_box(np.asarray(points, dtype=float), L)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must be (N, 3); got shape {pts.shape}")
    builder_kwargs = {}
    if ntype in ("V", "C"):
        builder_kwargs["compute_cell_volumes"] = compute_cell_volumes
    if ntype in ("D", "G"):
        builder_kwargs["retain_voropp_cells"] = retain_voropp_cells
    net = _BUILDERS_3D[ntype](pts, float(L), **builder_kwargs)
    net.generators = pts.copy()
    return net
