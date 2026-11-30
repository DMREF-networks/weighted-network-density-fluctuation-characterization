# distutils: language = c++
# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False

import numpy as np
cimport numpy as np
cimport cython
from libc.stdint cimport int32_t, int64_t
from libc.string cimport memcpy
from libcpp cimport bool as cbool
from libcpp.vector cimport vector


cdef extern from "streaming_helper.hpp" namespace "wndfc_streaming":
    int compute_volumes_periodic(const double* pts, int N, double L,
                                 double* out_volumes, int n_blocks) except +
    int compute_cells_csr_periodic(const double* pts, int N, double L,
                                   int n_blocks,
                                   vector[double]&  volumes,
                                   vector[int64_t]& vert_ptr,
                                   vector[double]&  verts,
                                   vector[int64_t]& face_ptr,
                                   vector[int32_t]& face_nbr,
                                   vector[int64_t]& fv_ptr,
                                   vector[int32_t]& fv) except +


@cython.boundscheck(False)
@cython.wraparound(False)
def stream_volumes_periodic(double[:, ::1] points, double L,
                            int n_blocks=0):
    cdef int N = points.shape[0]
    if points.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    if L <= 0:
        raise ValueError("L must be positive")

    if n_blocks <= 0:
        nb = max(1, int(round((N / 3.0) ** (1.0 / 3.0))))
    else:
        nb = n_blocks

    cdef np.ndarray[double, ndim=1] volumes = np.full(
        N, np.nan, dtype=np.float64)
    cdef double[::1] vols_view = volumes

    cdef int n_done = compute_volumes_periodic(
        &points[0, 0], N, L, &vols_view[0], nb)

    return volumes, n_done


# Copy a C++ buffer into a new array and release the buffer at once, so the
# peak is one buffer above the returned arrays.
cdef np.ndarray _take_f64(vector[double]& v):
    cdef vector[double] empty
    cdef np.ndarray[double, ndim=1] out = np.empty(v.size(), dtype=np.float64)
    if v.size() > 0:
        memcpy(<void*> out.data, <const void*> v.data(), v.size() * sizeof(double))
    v.swap(empty)
    return out


cdef np.ndarray _take_i64(vector[int64_t]& v):
    cdef vector[int64_t] empty
    cdef np.ndarray[np.int64_t, ndim=1] out = np.empty(v.size(), dtype=np.int64)
    if v.size() > 0:
        memcpy(<void*> out.data, <const void*> v.data(), v.size() * sizeof(int64_t))
    v.swap(empty)
    return out


cdef np.ndarray _take_i32(vector[int32_t]& v):
    cdef vector[int32_t] empty
    cdef np.ndarray[np.int32_t, ndim=1] out = np.empty(v.size(), dtype=np.int32)
    if v.size() > 0:
        memcpy(<void*> out.data, <const void*> v.data(), v.size() * sizeof(int32_t))
    v.swap(empty)
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def stream_cells_csr_periodic(double[:, ::1] points, double L, int n_blocks):
    """Full periodic 3D Voronoi tessellation as flat CSR arrays.

    Returns ``(volumes, vert_ptr, verts, face_ptr, face_nbr, fv_ptr, fv,
    n_done)`` in the layout of ``compute_cells_csr_periodic``
    (streaming_helper.hpp); ``verts`` has shape ``(n_verts, 3)``.  ``n_done``
    is the number of cells computed, or -1 when the particles were not visited
    in id order (the caller falls back to another producer).
    """
    cdef int N = points.shape[0]
    if points.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    if L <= 0:
        raise ValueError("L must be positive")
    if n_blocks <= 0:
        raise ValueError("n_blocks must be positive")

    cdef vector[double] volumes
    cdef vector[int64_t] vert_ptr
    cdef vector[double] verts
    cdef vector[int64_t] face_ptr
    cdef vector[int32_t] face_nbr
    cdef vector[int64_t] fv_ptr
    cdef vector[int32_t] fv
    cdef int n_done = 0

    if N == 0:
        return (np.zeros(0, dtype=np.float64), np.zeros(1, dtype=np.int64),
                np.zeros((0, 3), dtype=np.float64), np.zeros(1, dtype=np.int64),
                np.zeros(0, dtype=np.int32), np.zeros(1, dtype=np.int64),
                np.zeros(0, dtype=np.int32), 0)

    n_done = compute_cells_csr_periodic(
        &points[0, 0], N, L, n_blocks,
        volumes, vert_ptr, verts, face_ptr, face_nbr, fv_ptr, fv)

    out_verts = _take_f64(verts)
    return (_take_f64(volumes), _take_i64(vert_ptr),
            out_verts.reshape(-1, 3), _take_i64(face_ptr),
            _take_i32(face_nbr), _take_i64(fv_ptr), _take_i32(fv), n_done)
