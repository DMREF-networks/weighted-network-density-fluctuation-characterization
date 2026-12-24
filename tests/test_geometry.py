"""Simplex helpers: the periodic corner lift, simplex measure, power centres and
the SimplexMesh wrapper, on hand-checked cases and on a small Delaunay network."""
from __future__ import annotations

import os
import sys
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

ROOT = os.environ.get("WNDFC_TEST_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wndfc.geometry import SimplexMesh, lift_simplices, power_centers, simplex_measure  # noqa: E402
from wndfc.generators import poisson_2d                            # noqa: E402
from wndfc.network import build_network                            # noqa: E402
from wndfc.pbc import min_image_distance                           # noqa: E402

L, N, SEED = 10.0, 60, 11
net_points = poisson_2d(N, L, seed=SEED)               # the points behind the ``net`` fixture


@pytest.fixture(scope="module")
def net():
    return build_network(net_points, L, "C")           # C keeps the Delaunay triangle list


# 1. periodic lift: corner 0 as stored, edges unchanged by whole-box shifts of the points
def test_lift_ignores_periodic_images(net):
    pts, tri = net_points, net.triangles
    X = lift_simplices(pts, tri, L)
    assert np.array_equal(X[:, 0], pts[tri[:, 0]])
    rng = np.random.default_rng(1)
    moved = pts + L * rng.integers(-2, 3, size=pts.shape)
    X2 = lift_simplices(moved, tri, L)
    assert np.allclose(X2 - X2[:, :1], X - X[:, :1], atol=1e-12)


# 2. simplex measure: hand-checked lengths, areas and volumes, and the sign convention
def test_simplex_measure_known_values():
    tri = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    tet = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    assert simplex_measure([[[0, 0], [3, 4]]])[0] == 5.0
    assert simplex_measure(tri, signed=True)[0] == 0.5                     # counter-clockwise
    assert simplex_measure(tri[:, [0, 2, 1]], signed=True)[0] == -0.5
    assert simplex_measure(tri[:, [0, 2, 1]])[0] == 0.5
    assert simplex_measure([[[0, 0, 5], [1, 0, 5], [0, 1, 5]]])[0] == 0.5  # a triangle in 3D
    assert simplex_measure(tet, signed=True)[0] == 1.0 / 6.0               # right-handed
    assert simplex_measure(tet[:, [1, 0, 2, 3]], signed=True)[0] == -1.0 / 6.0
    # random tetrahedra: unsigned = |signed|, and a rigid motion changes nothing
    rng = np.random.default_rng(2)
    x = rng.random((100, 4, 3))
    v = simplex_measure(x, signed=True)
    assert np.array_equal(simplex_measure(x), np.abs(v))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    assert np.allclose(simplex_measure(x @ q.T + 7.0), np.abs(v), atol=1e-12)
    assert simplex_measure(np.zeros((0, 3, 2))).shape == (0,)


# 3. lift + measure on a network: the Delaunay triangles tile the box
def test_delaunay_areas_tile_the_box(net):
    area = simplex_measure(lift_simplices(net_points, net.triangles, L))
    assert area.shape == (2 * N,)
    assert abs(area.sum() / L**2 - 1) < 1e-12


# 4. power centres: a hand-checked value, the defining property, and the empty
#    circumcircles of a Delaunay triangulation
def test_power_centers(net):
    assert np.allclose(power_centers([[[0, 0], [2, 0], [0, 2]]]), [[1.0, 1.0]], atol=1e-14)
    rng = np.random.default_rng(4)
    x = rng.random((200, 3, 2)) * 5.0
    w = rng.random((200, 3))
    c = power_centers(x, w)
    power = ((c[:, None, :] - x) ** 2).sum(axis=-1) - w            # (T, 3), one per corner
    assert np.allclose(power, power[:, :1], atol=1e-8)
    assert np.array_equal(power_centers(x), power_centers(x, np.zeros((200, 3))))
    assert np.allclose(power_centers(x, w + 3.0), c, atol=1e-10)   # a constant shift moves nothing
    # the circle through a Delaunay triangle's corners holds no other point
    X = lift_simplices(net_points, net.triangles, L)
    cc = power_centers(X)
    r = np.linalg.norm(cc[:, None, :] - X, axis=2)                 # (T, 3) centre-to-corner
    assert np.allclose(r, r[:, :1], atol=1e-10)
    nearest = np.array([min_image_distance(ci, net_points, L).min() for ci in cc])
    assert (nearest - r[:, 0]).min() > -1e-9


# 5. degenerate triangles follow ``degenerate``; bad arguments raise
def test_power_centers_degenerate():
    rng = np.random.default_rng(5)
    x = rng.random((50, 3, 2)) * 5.0
    ref = power_centers(x)
    bad = x.copy()
    bad[3] = [[0, 0], [1, 1], [2, 2]]                  # collinear
    bad[7] = [[1, 1], [1, 1], [1, 1]]                  # a single point
    good = np.ones(50, dtype=bool)
    good[[3, 7]] = False
    with pytest.raises(ValueError, match="2 degenerate"):
        power_centers(bad)
    c = power_centers(bad, degenerate="nan")
    assert np.isnan(c[~good]).all() and np.array_equal(c[good], ref[good])
    c = power_centers(bad, degenerate="centroid")
    assert np.array_equal(c[~good], bad[~good].mean(axis=1)) and np.array_equal(c[good], ref[good])
    assert power_centers(np.zeros((0, 3, 2)), degenerate="nan").shape == (0, 2)


@pytest.mark.parametrize("call, message", [
    (lambda: power_centers(np.zeros((4, 3, 3))), "corners must be"),
    (lambda: power_centers(np.zeros((4, 3, 2)), np.zeros((4, 2))), "weights must be"),
    (lambda: power_centers(np.zeros((4, 3, 2)), degenerate="skip"), "degenerate must be"),
    (lambda: simplex_measure(np.zeros((4, 3, 3)), signed=True), "signed measure needs"),
    (lambda: simplex_measure(np.zeros((4, 5, 4))), "no measure for"),
])
def test_bad_arguments_raise(call, message):
    with pytest.raises(ValueError, match=message):
        call()


# 6. SimplexMesh: the same numbers as the functions, cached and frozen; from_ids
#    keeps the ids; shapes are checked at construction
def test_simplex_mesh_wraps_the_functions(net):
    X = lift_simplices(net_points, net.triangles, L)
    m = SimplexMesh(X)
    assert np.array_equal(SimplexMesh(X.tolist()).corners, X)
    assert np.array_equal(m.measure, simplex_measure(X))
    assert np.array_equal(m.circumcentre, power_centers(X))
    assert m.centroid is m.centroid                  # cached
    with pytest.raises(FrozenInstanceError):
        m.corners = X
    mi = SimplexMesh.from_ids(net_points, net.triangles, L)
    assert np.array_equal(mi.corners, X) and np.array_equal(mi.vid, net.triangles)
    assert np.array_equal(mi.centroid, X.mean(axis=1))
    with pytest.raises(ValueError, match="corners must be"):
        SimplexMesh(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="vid must be"):
        SimplexMesh(X, vid=np.zeros((5, 3), dtype=int))


# 7. SimplexMesh.from_faces: the faces of a D network as one mesh; corners, vid and
#    opp line up, the triangles are those of from_ids, and a non-triangulation raises
def test_simplex_mesh_from_faces(net):
    d_net = build_network(net_points, L, "D")
    mesh = SimplexMesh.from_faces(d_net)
    assert mesh.vid is not None and mesh.opp is not None
    T = 2 * N                                            # a triangulated torus has 2 faces per vertex

    assert mesh.corners.shape == (T, 3, 2)
    assert mesh.vid.shape == mesh.opp.shape == (T, 3)
    assert np.isclose(mesh.measure.sum(), L * L)

    # each corner is its network point, moved by whole box lengths
    s = (mesh.corners - d_net.points[mesh.vid]) / L
    assert np.allclose(s, np.round(s), atol=1e-12)

    # opp[:, i] is the edge not touching corner i; every edge is opposite two corners
    left, right = d_net.edges_left_cell, d_net.edges_right_cell
    assert np.all((left[mesh.opp] != mesh.vid) & (right[mesh.opp] != mesh.vid))
    assert np.all(np.bincount(mesh.opp.ravel(), minlength=d_net.n_edges) == 2)

    # the same triangles, with the same areas, as the Delaunay list lifted by from_ids
    ref = SimplexMesh.from_ids(net_points, net.triangles, L)
    assert ref.vid is not None
    key, ref_key = np.sort(mesh.vid, axis=1), np.sort(ref.vid, axis=1)
    order, ref_order = np.lexsort(key.T), np.lexsort(ref_key.T)
    assert np.array_equal(key[order], ref_key[ref_order])
    assert np.allclose(mesh.measure[order], ref.measure[ref_order])

    with pytest.raises(ValueError, match="triangulation"):
        SimplexMesh.from_faces(build_network(net_points, L, "G"))