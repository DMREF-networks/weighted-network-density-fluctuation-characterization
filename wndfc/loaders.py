from __future__ import annotations

import os
import warnings
from typing import Optional, Tuple

import numpy as np


def _read_table(path: str, delimiter: Optional[str] = None) -> np.ndarray:
    """Rows of numbers from ``.npy`` or a text file (whitespace or comma separated, ``#``
    comments).  One header row is skipped, with a warning; any other row that cannot be
    read is a ValueError naming the file and the line."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    if path.endswith(".npy"):
        return np.atleast_2d(np.load(path))
    with open(path, encoding="utf-8-sig") as f:
        lines = f.read().splitlines()

    def fields(line):
        return line.split("#")[0].split(delimiter)

    def is_number(x):
        try:
            float(x)
        except ValueError:
            return False
        return True

    first = next((i for i, line in enumerate(lines) if line.split("#")[0].strip()), len(lines))
    if first == len(lines):
        raise ValueError(f"{path}: no rows of numbers")
    if delimiter is None and "," in lines[first]:
        delimiter = ","
    if not any(is_number(x) for x in fields(lines[first])):
        warnings.warn(f"{path}: skipped header row {lines[first].strip()!r}")
        first += 1
    try:
        return np.loadtxt(lines[first:], delimiter=delimiter, ndmin=2)
    except ValueError:
        n_cols = None
        for i, line in enumerate(lines[first:], first + 1):
            row = fields(line)
            if not "".join(row).strip():
                continue
            if not all(is_number(x) for x in row):
                raise ValueError(f"{path}, line {i}: cannot read {line.strip()!r} as numbers") from None
            if n_cols not in (None, len(row)):
                raise ValueError(f"{path}, line {i}: {len(row)} columns where the rows above "
                                 f"have {n_cols}") from None
            n_cols = len(row)
        raise


def _read_points(path: str, d: int, delimiter: Optional[str] = None) -> np.ndarray:
    """(N, d) coordinates from a table with columns ``(x..)``, ``(id, x..)`` or more (then
    columns 1..d).  With d + 1 columns the first is an id when it holds non-negative
    integers; otherwise the last is dropped (2D: a z column)."""
    arr = _read_table(path, delimiter)
    n_cols = arr.shape[1]
    if n_cols < d:
        raise ValueError(f"{path}: {n_cols} columns, need at least {d}")
    lead = 0 if n_cols == d else 1
    if n_cols == d + 1:
        lead = int(np.allclose(arr[:, 0], arr[:, 0].astype(int)) and arr[:, 0].min() >= 0)
    return np.ascontiguousarray(arr[:, lead:lead + d], dtype=float)


def _box_side(path: str, pts: np.ndarray, box_size: Optional[float]) -> float:
    """``box_size``, or with a warning the largest coordinate rounded up (points outside
    [0, L) are wrapped into the box by the network builders, so a wrong side folds them)."""
    if box_size is not None:
        return float(box_size)
    L = float(np.ceil(np.max(pts)))
    if L <= 0:
        L = float(np.max(pts)) + 1e-12
    warnings.warn(f"{path}: no box_size given; using L = {L:g}, the largest coordinate rounded up")
    return L


def load_points_2d(path: str,
                   *,
                   box_size: Optional[float] = None,
                   delimiter: Optional[str] = None) -> Tuple[np.ndarray, float]:
    """Load a 2D point pattern from a text file (whitespace/comma) or .npy.

    Column layouts: ``(x, y)``, ``(id, x, y)``, ``(x, y, z)`` (drops z).  Returns the
    points and the box side ``L``: ``box_size``, or a guess from the coordinates
    (see ``_box_side``) -- pass ``box_size``.
    """
    pts = _read_points(path, 2, delimiter)
    return pts, _box_side(path, pts, box_size)


def load_points_3d(path: str,
                   *,
                   box_size: Optional[float] = None,
                   delimiter: Optional[str] = None) -> Tuple[np.ndarray, float]:
    """Load a 3D point pattern from a text file (whitespace/comma) or .npy.

    Column layouts: ``(x, y, z)``, ``(id, x, y, z)``, ``5+ cols`` -> takes columns 1..3.
    """
    pts = _read_points(path, 3, delimiter)
    return pts, _box_side(path, pts, box_size)


# --- General cells, radii, edge lists, packing directories ------------------

def load_lattice(path: str):
    """2 x 2 lattice matrix (rows = lattice vectors) -> ``pbc.Cell``."""
    from .pbc import Cell

    A = np.loadtxt(path, dtype=float)
    if A.shape != (2, 2):
        raise ValueError(f"lattice file must hold a 2 x 2 matrix; got {A.shape}")
    return Cell(A)


def load_radii(path: str) -> np.ndarray:
    r = np.load(path) if path.endswith(".npy") else np.loadtxt(path, dtype=float)
    return np.ascontiguousarray(np.asarray(r, dtype=float).ravel())


def load_edges(path: str) -> np.ndarray:
    """(E, 2) int edge list: ``.npy`` or text with ``i j`` per line (0-based).

    A third column, if present, is ignored (weights / flags of other tools).
    """
    e = np.load(path) if path.endswith(".npy") else np.loadtxt(path)
    e = np.asarray(e)
    if e.ndim == 1:
        e = e.reshape(-1, 2)
    if e.shape[1] < 2:
        raise ValueError("edge list needs two index columns")
    e = e[:, :2]
    if not np.allclose(e, np.round(e)):
        raise ValueError("edge list indices are not integers")
    return np.ascontiguousarray(np.round(e).astype(np.int64))


def load_packing(directory: str, *, edges: Optional[str] = None,
                 edges_search: bool = True) -> dict:
    """A disk-packing directory in the idealPackingLibrary layout:

        positions.dat   N x 2 centres        radii.dat    N radii
        latticeVectors.dat  2 x 2 (columns = lattice vectors)   scalars.dat  key value

    The library stores the lattice vectors as the COLUMNS of latticeVectors.dat;
    the returned ``cell`` holds them as rows (the ``pbc.Cell`` convention), i.e.
    the transpose of the file.

    ``edges``: an explicit edge-list file; with ``edges_search`` the loader also
    looks for ``<name>edges.npy`` / ``<name>edges.txt`` up to four directory
    levels above the packing (the ``Network_Scattering`` layout).  Returns a dict
    with ``points``, ``cell``, ``radii``, ``edges`` (or None), ``phi`` (or None)
    and ``name``.
    """
    from .pbc import Cell

    d = os.path.abspath(directory)
    name = os.path.basename(d.rstrip(os.sep))
    pts = np.loadtxt(os.path.join(d, "positions.dat"), dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"positions.dat must be (N, 2); got {pts.shape}")
    lat = os.path.join(d, "latticeVectors.dat")
    if os.path.exists(lat):
        cell = Cell(load_lattice(lat).A.T)                 # file columns -> Cell rows
    else:
        side = float(np.loadtxt(os.path.join(d, "boxSize.dat")).ravel()[0])
        cell = Cell.square(side)
    radii = None
    if os.path.exists(os.path.join(d, "radii.dat")):
        radii = load_radii(os.path.join(d, "radii.dat"))
    phi = None
    sc = os.path.join(d, "scalars.dat")
    if os.path.exists(sc):
        for line in open(sc, encoding="utf-8"):
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "phi":
                phi = float(parts[1])
    edge_arr = None
    if edges is not None:
        edge_arr = load_edges(edges)
    elif edges_search:
        for up in (1, 2, 3, 4):
            base = d
            for _ in range(up):
                base = os.path.dirname(base)
            for ext in (".npy", ".txt"):
                cand = os.path.join(base, name + "edges" + ext)
                if os.path.exists(cand):
                    edge_arr = load_edges(cand)
                    break
            if edge_arr is not None:
                break
    return {"points": np.ascontiguousarray(pts), "cell": cell, "radii": radii,
            "edges": edge_arr, "phi": phi, "name": name}
