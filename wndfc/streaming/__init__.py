from __future__ import annotations
import importlib.util
import os
import numpy as np

# WNDFC_NO_STREAM=1 forces every streaming entry point off so all
# tessellations fall through to the pyvoro path. Diagnostic toggle for
# A/B-testing streaming vs pyvoro on the same input (covers 2D D/G/V/C
# and 3D, since both AVAILABLE flags are gated here).
_NO_STREAM = os.environ.get("WNDFC_NO_STREAM", "").strip() in ("1", "true", "TRUE", "yes")

try:
    from ._streaming import stream_volumes_periodic as _impl3d
    AVAILABLE = True and not _NO_STREAM
except ImportError as _exc:
    _import_error_3d = _exc
    AVAILABLE = False

# Full-cell CSR pass (3D primary).  Its own flag: an extension compiled before
# this entry point existed still serves the volumes.
try:
    from ._streaming import stream_cells_csr_periodic as _impl3d_cells
    AVAILABLE_CELLS = True and not _NO_STREAM
except ImportError as _exc:
    _import_error_3d_cells = _exc
    AVAILABLE_CELLS = False

try:
    from ._streaming_2d import stream_network_periodic_2d as _impl2d
    AVAILABLE_2D = True and not _NO_STREAM
except ImportError as _exc:
    _import_error_2d = _exc
    AVAILABLE_2D = False

# Non-periodic box pass with optional radii (general cells, radical cells).  Its
# own flag: an extension compiled before this entry point existed lacks it.
try:
    from ._streaming_2d import stream_cells_box_2d as _impl2d_box
    AVAILABLE_BOX_2D = True and not _NO_STREAM
except ImportError as _exc:
    _import_error_2d_box = _exc
    AVAILABLE_BOX_2D = False

if _NO_STREAM:
    print("[wndfc.streaming] WNDFC_NO_STREAM=1 -> streaming "
          "disabled (pyvoro fallback for all tess).")


def stream_volumes_periodic(points, L, n_blocks=0):
    if not AVAILABLE:
        raise RuntimeError(
            "wndfc.streaming._streaming not built. Run "
            "`python wndfc/streaming/setup.py build_ext --inplace` "
            "first. Original ImportError: " + repr(_import_error_3d))
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    return _impl3d(pts, float(L), int(n_blocks))


def stream_cells_periodic_3d(points, L, n_blocks):
    """Stream the full periodic 3D Voronoi tessellation as CSR arrays.

    Returns ``(volumes, vert_ptr, verts, face_ptr, face_nbr, fv_ptr, fv,
    n_done)``; layout in ``streaming_helper.hpp``.  ``n_blocks`` is the voro++
    block count per axis.
    """
    if not AVAILABLE_CELLS:
        raise RuntimeError(
            "wndfc.streaming._streaming lacks stream_cells_csr_periodic "
            "(not built, or built from an older source). Run "
            "`python wndfc/streaming/setup.py build_ext --inplace`. "
            "Original ImportError: " + repr(_import_error_3d_cells))
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    return _impl3d_cells(pts, float(L), int(n_blocks))


def stream_network_periodic_2d(points, L, n_blocks=0, initial_capacity=0):
    """Stream the 2D periodic Voronoi tessellation directly from voro++.

    Returns ``(areas, edge_cell, edge_neighbor, edge_v1, edge_v2, n_done)``;
    each unique Voronoi edge appears twice (once per incident cell). See
    ``_streaming_2d.pyx`` for full output semantics.
    """
    if not AVAILABLE_2D:
        raise RuntimeError(
            "wndfc.streaming._streaming_2d not built. Run "
            "`python wndfc/streaming/setup.py build_ext --inplace` "
            "with 2D voro++ source available (wndfc/c_voro/2d/src/ "
            "or VOROPP_2D_SRC). Original ImportError: "
            + repr(_import_error_2d))
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must be (N, 2)")
    return _impl2d(pts, float(L), int(n_blocks), int(initial_capacity))


def stream_cells_box_2d(points, lo, hi, radii=None, n_keep=-1):
    """Voronoi cells of ``points`` in the NON-periodic box with corners ``lo`` and
    ``hi``; power (radical) cells when ``radii`` is given.

    Returns ``(areas, rec_cell, rec_neighbor, n_done)``: every cell's area, and one
    record per side of the first ``n_keep`` cells (all by default) with the cell id and
    the id across that side (negative on a wall of the box).  See ``_streaming_2d.pyx``.
    """
    if not AVAILABLE_BOX_2D:
        raise RuntimeError(
            "wndfc.streaming._streaming_2d has no box pass (not built, or built "
            "from an older source). Run "
            "`python wndfc/streaming/setup.py build_ext --inplace`. "
            "Original ImportError: " + repr(_import_error_2d_box))
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must be (N, 2)")
    return _impl2d_box(pts, float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]),
                       radii, int(n_keep))


def voro_backend(dim: int) -> str:
    """The voro++ route of the primary tessellation pass in this process:
    ``"stream"`` (the compiled streaming extension),
    ``"pyvoro"`` (extension not built, or ``WNDFC_NO_STREAM=1``), or
    ``"none"`` (neither is available).  2D reads ``AVAILABLE_2D``,
    3D ``AVAILABLE_CELLS``.  A streamed 3D pass that comes back incomplete
    falls back to pyvoro for that build with a printed notice; the stamp
    does not record that."""
    if AVAILABLE_CELLS if int(dim) == 3 else AVAILABLE_2D:
        return "stream"
    return "pyvoro" if importlib.util.find_spec("pyvoro") is not None else "none"


__all__ = [
    "voro_backend",
    "stream_volumes_periodic", "AVAILABLE",
    "stream_cells_periodic_3d", "AVAILABLE_CELLS",
    "stream_network_periodic_2d", "AVAILABLE_2D",
    "stream_cells_box_2d", "AVAILABLE_BOX_2D",
]
