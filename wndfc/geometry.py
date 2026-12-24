import numpy as np
from .pbc import min_image_delta
from dataclasses import dataclass
from typing import Optional
from functools import cached_property


def lift_simplices(points, ids, box):              # (T, k+1) ids -> (T, k+1, d)
    """Corner positions of T simplices in one periodic image each.

    ``points`` (N, d), ``ids`` (T, k+1) indices into ``points``, ``box`` a
    side length or a ``Cell``.  Returns (T, k+1, d): corner 0 as stored,
    the others shifted by a lattice vector to the image nearest corner 0.

    Every simplex edge must be shorter than half the box.
    """
    points = np.asarray(points, dtype=float)
    ids = np.asarray(ids)
    out = np.empty(ids.shape + points.shape[1:], dtype=float)
    p0 = points[ids[:, 0]]
    out[:, 0] = p0
    for j in range(1, ids.shape[1]):               # one corner at a time: lower peak memory
        out[:, j] = p0 + min_image_delta(points[ids[:, j]] - p0, box)
    return out


def simplex_measure(corners, signed=False):
    """Length, area or volume of each of T simplices.

    ``corners`` (T, k+1, d): lifted corner positions of segments (k = 1),
    triangles (k = 2, d = 2 or 3) or tetrahedra (k = 3, d = 3).  Returns (T,).

    ``signed=True`` needs k = d: positive for counter-clockwise triangles
    and right-handed tetrahedra.
    """
    x = np.asarray(corners, dtype=float)
    if x.ndim != 3:
        raise ValueError(f"corners must be (T, k+1, d); got {x.shape}")
    k, d = x.shape[1] - 1, x.shape[2]
    if signed and k != d:
        raise ValueError(f"signed measure needs k = d; got k = {k}, d = {d}")
    e = x[:, 1:] - x[:, :1]                              # (T, k, d) edges from corner 0
    if k == 1:
        return np.linalg.norm(e[:, 0], axis=1)
    if k == 2 and d == 2:
        m = 0.5 * (e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0])
    elif k == 2 and d == 3:
        n = np.cross(e[:, 0], e[:, 1])
        return 0.5 * np.sqrt(np.einsum("ij,ij->i", n, n))
    elif k == 3 and d == 3:
        a, b, c = e[:, 0], e[:, 1], e[:, 2]              # expanded: matches _signed_tet_vol
        m = (a[:, 0] * (b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1])
             - a[:, 1] * (b[:, 0] * c[:, 2] - b[:, 2] * c[:, 0])
             + a[:, 2] * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])) / 6.0
    else:
        raise ValueError(f"no measure for k = {k}, d = {d}")
    return m if signed else np.abs(m)


def power_centers(corners, weights=None, degenerate="raise"):
    """Power centre of each of T triangles: the point c with
    ``|c - x_i|^2 - w_i`` equal over the three corners.

    ``corners`` (T, 3, 2): corner positions, lifted so that no triangle wraps
    around the periodic box.  ``weights`` (T, 3): one weight per corner;
    ``None`` means zero weights, which gives the circumcentres.  Returns (T, 2).

    ``degenerate`` says what a collinear triangle gets: ``"raise"`` a
    ``ValueError``, ``"nan"`` a row of NaN, or ``"centroid"`` its centroid.
    """
    if degenerate not in ("raise", "nan", "centroid"):
        raise ValueError(f"degenerate must be 'raise', 'nan' or 'centroid'; got {degenerate!r}")
    x = np.asarray(corners, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (3, 2):
        raise ValueError(f"corners must be (T, 3, 2); got {x.shape}")
    a, b = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    a2, b2 = (a * a).sum(axis=1), (b * b).sum(axis=1)
    ra, rb = 0.5 * a2, 0.5 * b2
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if w.shape != x.shape[:2]:
            raise ValueError(f"weights must be {x.shape[:2]}; got {w.shape}")
        ra = ra + 0.5 * (w[:, 0] - w[:, 1])
        rb = rb + 0.5 * (w[:, 0] - w[:, 2])
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]          # twice the signed area
    bad = np.abs(det) <= 1e-12 * (a2 + b2)
    if bad.any():
        if degenerate == "raise":
            raise ValueError(f"{int(bad.sum())} degenerate (collinear) triangle(s)")
        det = np.where(bad, 1.0, det)                    # placeholder, overwritten below
    # d = c - x_0 solves a . d = ra, b . d = rb (Cramer's rule)
    d = np.stack([ra * b[:, 1] - rb * a[:, 1], rb * a[:, 0] - ra * b[:, 0]], axis=1)
    c = x[:, 0] + d / det[:, None]
    if bad.any():
        c[bad] = np.nan if degenerate == "nan" else x[bad].mean(axis=1)
    return c

@dataclass(frozen=True)
class SimplexMesh:
    corners: np.ndarray                   # (T, k+1, d), lifted
    vid: Optional[np.ndarray] = None      # (T, k+1) ids into the network's points
    opp: Optional[np.ndarray] = None      # 2D only: network edge opposite each corner

    def __post_init__(self):
        object.__setattr__(self, "corners", np.asarray(self.corners, dtype=float))
        if self.vid is not None:
            object.__setattr__(self, "vid", np.asarray(self.vid))
        c = self.corners
        if c.ndim != 3 or c.shape[1] - 1 > c.shape[2]:
            raise ValueError(f"corners must be (T, k+1, d) with k <= d; got {c.shape}")
        if self.vid is not None and self.vid.shape != c.shape[:2]:
            raise ValueError(f"vid must be {c.shape[:2]}; got {self.vid.shape}")

    @classmethod
    def from_ids(cls, points, ids, box):
        return cls(lift_simplices(points, ids, box), vid=np.asarray(ids))
    @classmethod
    def from_faces(cls, net):
        from .planar_dual import face_polygons        # planar_dual imports network, which imports geometry
        fp = face_polygons(net)
        if fp["is_homology"].any() or any(v is None or v.shape[0] != 3 for v in fp["verts"]):
            raise ValueError("from_faces needs a triangulation (every face a triangle)")
        edges = np.stack(fp["edge_ids"])              # (F, 3): edge from corner i to i+1
        return cls(np.stack(fp["verts"]),             # (F, 3, 2) lifted corners
                vid=np.stack(fp["vert_ids"]),         # (F, 3)
                opp=np.roll(edges, -1, axis=1))       # (F, 3): edge opposite corner i

    @cached_property
    def centroid(self): return self.corners.mean(axis=1)
    @cached_property
    def measure(self): return simplex_measure(self.corners)
    @cached_property
    def circumcentre(self): return power_centers(self.corners)
    def power_centers(self, w): return power_centers(self.corners, w)