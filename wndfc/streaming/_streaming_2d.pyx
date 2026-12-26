# distutils: language = c++
# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False

import numpy as np
cimport numpy as np
cimport cython


cdef extern from "streaming_helper_2d.hpp" namespace "wndfc_streaming_2d":
    int compute_network_periodic_2d(
        const double* pts, int N, double L, int n_blocks,
        double* out_areas,
        int*    out_edge_cell,
        int*    out_edge_neighbor,
        double* out_edge_v1x,
        double* out_edge_v1y,
        double* out_edge_v2x,
        double* out_edge_v2y,
        int     cap,
        int*    out_n_edges) except +
    int compute_cells_box_2d(
        const double* pts, const double* radii, int N,
        double ax, double bx, double ay, double by, int n_keep,
        double* out_areas, int* out_cell, int* out_neighbor,
        int cap, int* out_n_records) except +


@cython.boundscheck(False)
@cython.wraparound(False)
def stream_network_periodic_2d(double[:, ::1] points, double L,
                               int n_blocks=0, int initial_capacity=0):
    """Stream a 2D periodic Voronoi tessellation via voro++ 2D.

    Returns
    -------
    areas : (N,) float64
        Per-cell Voronoi area, indexed by generator id.
    edge_cell : (E,) int32
    edge_neighbor : (E,) int32
        Cell ids on either side of each cell-edge record. Each unique
        Voronoi edge appears twice (once per incident cell). Caller
        dedupes by keeping ``edge_cell < edge_neighbor``.
    edge_v1, edge_v2 : (E, 2) float64
        Voronoi vertex coordinates of the edge as seen from cell
        ``edge_cell``. v1 -> v2 follows the cell's own boundary
        traversal order (CCW under voro++ convention); ``v2 - v1`` is
        the absolute displacement (no min-image needed: voro++
        unwraps for the cell's local frame).
    """
    cdef int N = points.shape[0]
    if points.shape[1] != 2:
        raise ValueError("points must be (N, 2)")
    if L <= 0:
        raise ValueError("L must be positive")

    cdef int cap
    if initial_capacity > 0:
        cap = initial_capacity
    else:
        cap = max(64, 14 * N)

    cdef np.ndarray[double, ndim=1] areas = np.full(N, np.nan, dtype=np.float64)
    cdef np.ndarray[int, ndim=1] e_cell
    cdef np.ndarray[int, ndim=1] e_nbr
    cdef np.ndarray[double, ndim=1] v1x
    cdef np.ndarray[double, ndim=1] v1y
    cdef np.ndarray[double, ndim=1] v2x
    cdef np.ndarray[double, ndim=1] v2y

    cdef int n_done = -1
    cdef int n_edges = 0
    cdef int attempt = 0

    while True:
        e_cell = np.empty(cap, dtype=np.int32)
        e_nbr  = np.empty(cap, dtype=np.int32)
        v1x    = np.empty(cap, dtype=np.float64)
        v1y    = np.empty(cap, dtype=np.float64)
        v2x    = np.empty(cap, dtype=np.float64)
        v2y    = np.empty(cap, dtype=np.float64)

        n_done = compute_network_periodic_2d(
            &points[0, 0], N, L, n_blocks,
            &areas[0],
            <int*>     e_cell.data,
            <int*>     e_nbr.data,
            <double*>  v1x.data,
            <double*>  v1y.data,
            <double*>  v2x.data,
            <double*>  v2y.data,
            cap, &n_edges)

        if n_done >= 0:
            break
        attempt += 1
        if attempt > 5:
            raise RuntimeError(
                f"wndfc 2D streaming exceeded capacity 5 times "
                f"(last cap={cap}, n_edges so far={n_edges}); aborting.")
        cap = max(cap * 2, n_edges * 2 + 1024)
        # reset areas for next attempt
        areas[:] = np.nan

    edge_v1 = np.empty((n_edges, 2), dtype=np.float64)
    edge_v2 = np.empty((n_edges, 2), dtype=np.float64)
    edge_v1[:, 0] = v1x[:n_edges]
    edge_v1[:, 1] = v1y[:n_edges]
    edge_v2[:, 0] = v2x[:n_edges]
    edge_v2[:, 1] = v2y[:n_edges]

    return (areas,
            np.ascontiguousarray(e_cell[:n_edges]),
            np.ascontiguousarray(e_nbr[:n_edges]),
            edge_v1, edge_v2, n_done)


@cython.boundscheck(False)
@cython.wraparound(False)
def stream_cells_box_2d(double[:, ::1] points, double ax, double bx, double ay, double by,
                        radii=None, int n_keep=-1):
    """Voronoi cells of ``points`` in the NON-periodic box [ax, bx] x [ay, by]; power
    (radical) cells when ``radii`` is given.

    Returns ``(areas, rec_cell, rec_neighbor, n_done)``: the area of every cell (NaN
    where no cell was computed), and one record per side of the first ``n_keep`` cells
    (all of them by default) with the cell id and the id of the cell across that side,
    negative where the side lies on a wall of the box.  ``n_done`` is the number of
    cells computed: less than N if a point lies outside the box or a power cell is empty.
    """
    cdef int N = points.shape[0]
    if points.shape[1] != 2:
        raise ValueError("points must be (N, 2)")
    if not (bx > ax and by > ay):
        raise ValueError("the box must have positive extent")
    if n_keep < 0 or n_keep > N:
        n_keep = N

    cdef np.ndarray[double, ndim=1] areas = np.full(N, np.nan, dtype=np.float64)
    cdef np.ndarray[int, ndim=1] r_cell = np.empty(0, dtype=np.int32)
    cdef np.ndarray[int, ndim=1] r_nbr = np.empty(0, dtype=np.int32)
    if N == 0:
        return areas, r_cell, r_nbr, 0

    cdef double[::1] rad
    cdef const double* rad_ptr = NULL
    if radii is not None:
        rad = np.ascontiguousarray(radii, dtype=np.float64)
        if rad.shape[0] != N:
            raise ValueError("radii must have one entry per point")
        rad_ptr = &rad[0]

    cdef int cap = max(64, 14 * n_keep)
    cdef int n_done = -1
    cdef int n_rec = 0
    cdef int attempt = 0

    while True:
        r_cell = np.empty(cap, dtype=np.int32)
        r_nbr = np.empty(cap, dtype=np.int32)
        n_done = compute_cells_box_2d(
            &points[0, 0], rad_ptr, N, ax, bx, ay, by, n_keep,
            &areas[0], <int*> r_cell.data, <int*> r_nbr.data, cap, &n_rec)
        if n_done >= 0:
            break
        attempt += 1
        if attempt > 5:
            raise RuntimeError(
                f"wndfc 2D box pass exceeded capacity 5 times (last cap={cap}); aborting.")
        cap = cap * 2
        areas[:] = np.nan

    return (areas,
            np.ascontiguousarray(r_cell[:n_rec]),
            np.ascontiguousarray(r_nbr[:n_rec]),
            n_done)
