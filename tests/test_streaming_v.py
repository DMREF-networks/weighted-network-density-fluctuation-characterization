"""Streamed V primary pass: the same V network as the pyvoro path.

On a proper triangulation (2N triangles, 3N edge records) both backends give the same
Delaunay triangles, hence the same Voronoi-vertex sites and site areas; the V-edge
endpoints agree to FP noise.  Inputs with k-fold or near-coincident Voronoi vertices
(exact and near-exact lattices) are not proper triangulations in the streamed records
and keep the pyvoro pass.  Skipped where the 2D streaming extension is not built."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.environ.get("WNDFC_TEST_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wndfc.network as network                                     # noqa: E402
from wndfc.network import build_network                             # noqa: E402
from wndfc.generators import hip_2d, poisson_2d, url_2d             # noqa: E402
from wndfc.pbc import wrap_to_box                                   # noqa: E402


def _streaming_available() -> bool:
    try:
        from wndfc.streaming import AVAILABLE_2D
    except ImportError:
        return False
    return bool(AVAILABLE_2D)


pytestmark = pytest.mark.skipif(not _streaming_available(), reason="2D streaming extension not built")


def _both(pts, L, monkeypatch):
    """(streamed, pyvoro) V networks of the same points."""
    streamed = build_network(pts, L, "V")
    monkeypatch.setattr(network, "_stream_v_primary_2d", lambda *a, **k: None)
    return streamed, build_network(pts, L, "V")


def _edge_keys(net):
    """Per edge (site_lo, site_hi), row-sorted, with the sorting permutation."""
    lr = np.sort(np.stack([net.edges_left_cell, net.edges_right_cell], axis=1), axis=1)
    order = np.lexsort((lr[:, 1], lr[:, 0]))
    return lr[order], order


@pytest.mark.pyvoro
@pytest.mark.parametrize("case", ["poisson400", "url_a1", "hip"])
def test_streamed_V_matches_pyvoro(case, monkeypatch):
    L = 20.0
    if case == "poisson400":
        pts = poisson_2d(400, L, seed=11)
    elif case == "url_a1":
        pts = url_2d(20, L, a=1.0, seed=5)
    else:
        pts = hip_2d(60, L, seed=5)
    s, p = _both(pts, L, monkeypatch)
    N = pts.shape[0]
    assert s.n_edges == p.n_edges == 3 * N                  # 3-valent vertices: E = 3N
    assert np.array_equal(s.points, p.points)               # same triangles -> same sites
    assert np.array_equal(s.cell_areas, p.cell_areas)
    ks, o_s = _edge_keys(s)
    kp, o_p = _edge_keys(p)
    assert np.array_equal(ks, kp)
    assert np.allclose(s.edges_lengths[o_s], p.edges_lengths[o_p], rtol=0.0, atol=1e-10 * L)
    assert np.allclose(s.gen_areas, p.gen_areas, rtol=1e-10, atol=0.0)
    assert abs(s.gen_areas.sum() / L ** 2 - 1.0) < 1e-10


def test_generic_input_takes_the_streamed_pass(monkeypatch):
    def no_pyvoro(*a, **k):
        raise AssertionError("pyvoro primary pass used on a generic input")
    monkeypatch.setattr(network, "_pyvoro_v_primary_2d", no_pyvoro)
    net = build_network(poisson_2d(400, 20.0, seed=11), 20.0, "V")
    assert net.n_edges == 1200


def _square_lattice(n: int, L: float, jitter: float = 0.0) -> np.ndarray:
    g = (np.arange(n) + 0.5) * (L / n)
    p = np.array([(x, y) for x in g for y in g], dtype=float)
    if jitter:
        p = p + jitter * L * np.random.default_rng(3).standard_normal(p.shape)
    return p


@pytest.mark.pyvoro_only
@pytest.mark.parametrize("jitter", [0.0, 1e-9])
def test_degenerate_input_keeps_the_pyvoro_pass(jitter, monkeypatch):
    """4-fold (jitter 0) and near-coincident (jitter 1e-9 in a unit box) Voronoi vertices:
    the streamed records are not a proper triangulation, so the network is the pyvoro
    one, array for array."""
    L = 1.0
    pts = wrap_to_box(_square_lattice(20, L, jitter), L)
    streamed = network._stream_v_primary_2d(pts, L)
    assert streamed[4].shape[0] != 2 * pts.shape[0] or streamed[0].shape[0] != 3 * pts.shape[0]
    s, p = _both(pts, L, monkeypatch)
    for name in ("points", "edges_v1", "edges_v2", "edges_lengths", "edges_left_cell",
                 "edges_right_cell", "cell_areas", "cell_star_lengths", "gen_areas"):
        assert np.array_equal(getattr(s, name), getattr(p, name)), name
    assert (s.cell_star_lengths > 0).all()                  # every site carries edges
