"""Public names of the 4.4 hooks: each is the old private function under a public name (the same object), and the contract its docstring stateholds."""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pytest

ROOT = os.environ.get("WNDFC_TEST_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wndfc.generators import poisson_2d, poisson_3d                                     # noqa: E402
from wndfc.network import (_dedup_points_2d, _voropp_compute, build_network,           # noqa: E402
                           dedup_points_2d, voronoi_cells_2d, voronoi_cells_general, Network2D)
from wndfc.network_3d import build_network_3d                                           # noqa: E402
from wndfc.pbc import Cell                                                              # noqa: E402
import wndfc                                                                            # noqa: E402
from wndfc import __main__ as cli                                                       # noqa: E402
from wndfc import io, norms, pipeline, spectral_gpu, streaming                          # noqa: E402
from wndfc.spectral import (_bin, _reciprocal_lattice, chi_ell_modes, compute_chi_ell,  # noqa: E402
                            default_dk, reciprocal_lattice, shell_bin)
from wndfc.spectral_3d import (compute_chi_ell_3d, reciprocal_lattice_3d,               # noqa: E402
                               _reciprocal_lattice_3d)
from wndfc import moment_weights, network_3d, planar_dual, volumetric_dual_3d           # noqa: E402
from wndfc.variance import _disk_segment_clip, disk_segment_clip                        # noqa: E402


def test_reciprocal_lattice_aliases():
    assert reciprocal_lattice is _reciprocal_lattice
    assert reciprocal_lattice_3d is _reciprocal_lattice_3d


def _check_contract(kv, km, kmax, d):
    assert km.size > 0
    assert kv.shape == (km.size, d)
    assert np.all(km > 0) and np.all(km <= kmax)
    assert np.allclose(np.linalg.norm(kv, axis=1), km)


def test_reciprocal_lattice_contract():
    L, kmax = 10.0, 5.0
    kv, km = reciprocal_lattice(L, kmax)
    _check_contract(kv, km, kmax, 2)
    n = np.rint(kv * L / (2 * np.pi)).astype(int)
    assert {tuple(r) for r in n} == {tuple(-r) for r in n}
    kv3, km3 = reciprocal_lattice_3d(4.0, 6.0)
    _check_contract(kv3, km3, 6.0, 3)


def test_reciprocal_lattice_matches_spectrum_modes():
    L, kmax = 10.0, 5.0
    net = build_network(poisson_2d(100, L, seed=1), L, "D")
    chi = compute_chi_ell(net, net.edges_lengths, kmax=kmax)
    assert reciprocal_lattice(L, kmax)[1].size == chi.counts.sum()

    L3, kmax3 = 4.0, 6.0
    net3 = build_network_3d(poisson_3d(64, L3, seed=1), L3, "D")
    chi3 = compute_chi_ell_3d(net3, net3.edges_lengths, kmax=kmax3)
    assert reciprocal_lattice_3d(L3, kmax3)[1].size == chi3.counts.sum()


def test_reciprocal_lattice_cell():
    kv_sq, km_sq = reciprocal_lattice(Cell.square(10.0), 5.0)
    kv_f, km_f = reciprocal_lattice(10.0, 5.0)
    assert np.array_equal(kv_sq, kv_f) and np.array_equal(km_sq, km_f)

    cell = Cell(np.array([[10.0, 0.0], [3.0, 9.0]]))
    kv, km = reciprocal_lattice(cell, 3.0)
    assert km.size > 0
    n = kv @ cell.A.T / (2 * np.pi)
    assert np.allclose(n, np.rint(n))    


def test_shell_bin_alias():
    assert shell_bin is _bin


def test_shell_bin_matches_compute_chi_ell():
    L, kmax = 10.0, 5.0
    net = build_network(poisson_2d(100, L, seed=1), L, "D")
    w = net.edges_lengths
    kv, km = reciprocal_lattice(L, kmax)
    a = chi_ell_modes(net, w, kv)
    per_mode = (a.real ** 2 + a.imag ** 2) / net.V
    for mode in ("width", "exact"):
        chi = compute_chi_ell(net, w, kmax=kmax, shell_mode=mode)
        k, v, counts = shell_bin(km, per_mode, default_dk(L), mode)
        assert np.array_equal(counts, chi.counts)
        assert np.array_equal(k, chi.k)
        assert np.allclose(v, chi.chi_ell, rtol=1e-12, atol=0)


def test_shell_bin_rejects_unknown_mode():
    with pytest.raises(ValueError):
        shell_bin(np.ones(3), np.ones(3), 1.0, "Exact")


def test_network_aliases():
    assert dedup_points_2d is _dedup_points_2d
    assert voronoi_cells_2d is _voropp_compute


def test_dedup_points_2d():
    L = 10.0
    pts = poisson_2d(100, L, seed=1)
    uniq, inverse = dedup_points_2d(pts, L)
    assert np.array_equal(uniq, pts) and np.array_equal(uniq[inverse], pts)

    dup = np.vstack([pts, pts[:5] + np.array([L, 0.0]), pts[:3]])
    uniq, inverse = dedup_points_2d(dup, L)
    assert np.array_equal(uniq, pts)
    assert inverse[100:].tolist() == [0, 1, 2, 3, 4, 0, 1, 2]


def test_voronoi_cells_2d():
    L = 10.0
    pts = poisson_2d(100, L, seed=1)
    cells = voronoi_cells_2d(pts, L)
    areas = np.array([c["volume"] for c in cells])
    assert len(cells) == 100
    assert np.isclose(areas.sum(), L * L)
    # not bit-equal: the streamed build runs voro++ 0.5, voronoi_cells_2d runs 0.4.6
    assert np.allclose(areas, build_network(pts, L, "D").cell_areas, rtol=1e-12, atol=0)


def _one_cell_inflated(compute):
    def broken(*args, **kwargs):
        cells = compute(*args, **kwargs)
        cells[0]["volume"] *= 30.0
        return cells
    return broken


@pytest.mark.pyvoro
def test_pyvoro_cells_that_do_not_fill_the_box_raise(monkeypatch):
    """A miscompiled pyvoro returns overlapping cells; that is an error, not a result."""
    import pyvoro
    pts = poisson_2d(100, 10.0, seed=1)
    assert len(voronoi_cells_2d(pts, 10.0)) == 100                 # a sound build passes
    with monkeypatch.context() as m:
        m.setattr(pyvoro, "compute_2d_voronoi", _one_cell_inflated(pyvoro.compute_2d_voronoi))
        with pytest.raises(RuntimeError, match="pyvoro cells sum to"):
            voronoi_cells_2d(pts, 10.0)
        with pytest.raises(RuntimeError, match="pyvoro cells sum to"):
            voronoi_cells_general(pts, Cell([[10.0, 0.0], [3.0, 8.0]]))
    with monkeypatch.context() as m:
        m.setattr(pyvoro, "compute_voronoi", _one_cell_inflated(pyvoro.compute_voronoi))
        with pytest.raises(RuntimeError, match="pyvoro cells sum to"):
            network_3d._voropp_compute_3d(poisson_3d(64, 4.0, seed=1), 4.0)


def test_missing_pyvoro_says_how_to_get_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvoro", None)        # makes "import pyvoro" raise ImportError
    monkeypatch.setattr(streaming, "AVAILABLE_2D", False)   # and no streamed route to fall back on
    monkeypatch.setattr(streaming, "AVAILABLE_BOX_2D", False)
    with pytest.raises(ImportError, match=r"\[pyvoro\]"):
        voronoi_cells_2d(poisson_2d(20, 5.0, seed=1), 5.0)
    with pytest.raises(ImportError, match=r"\[pyvoro\]"):
        voronoi_cells_general(poisson_2d(20, 5.0, seed=1), 5.0)


needs_stream_2d = pytest.mark.skipif(not streaming.AVAILABLE_2D, reason="2D streaming extension not built")
needs_box_2d = pytest.mark.skipif(not streaming.AVAILABLE_BOX_2D, reason="2D streaming extension has no box pass")


@pytest.mark.pyvoro
@needs_stream_2d
@pytest.mark.parametrize("gen", ["poisson", "url"])
def test_streamed_cells_2d_match_pyvoro(gen, monkeypatch):
    """Without pyvoro, voronoi_cells_2d builds the same dicts from the streamed edge records."""
    L = 10.0
    pts = poisson_2d(200, L, seed=4) if gen == "poisson" else wndfc.url_2d(14, L, a=1.0, seed=4)
    ref, got = wndfc.network._pyvoro_cells_2d(pts, L), wndfc.network._stream_cells_2d(pts, L)
    assert len(got) == len(ref) == pts.shape[0]
    for r, g in zip(ref, got):
        assert set(g) == set(r) and np.allclose(g["original"], r["original"], rtol=0, atol=1e-12)
        assert abs(g["volume"] - r["volume"]) <= 1e-12 * r["volume"]
        vr, vg = np.asarray(r["vertices"]), np.asarray(g["vertices"])
        p = vr.shape[0]
        assert vg.shape == vr.shape
        x, y = vg[:, 0], vg[:, 1]                           # counter-clockwise, and the polygon of that area
        assert abs(0.5 * (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() - g["volume"]) <= 1e-9 * g["volume"]
        k = int(np.argmin(np.linalg.norm(vr - vg[0], axis=1)))     # the same ring, started k corners later
        assert np.allclose(np.roll(vr, -k, axis=0), vg, rtol=0, atol=1e-9)
        to_ref = lambda j: (j + k) % p
        assert ({frozenset(map(to_ref, f["vertices"])): f["adjacent_cell"] for f in g["faces"]}
                == {frozenset(f["vertices"]): f["adjacent_cell"] for f in r["faces"]})
        assert all(set(map(to_ref, g["adjacency"][j])) == set(r["adjacency"][to_ref(j)]) for j in range(p))
    areas_ref, cents_ref = wndfc.network.midpt_secondary_voronoi(pts, L)       # pyvoro cells
    monkeypatch.setitem(sys.modules, "pyvoro", None)
    areas, cents = wndfc.network.midpt_secondary_voronoi(pts, L)               # streamed cells
    assert np.allclose(areas, areas_ref, rtol=1e-12, atol=0) and np.allclose(cents, cents_ref, rtol=0, atol=1e-9)


@needs_stream_2d
def test_voronoi_cells_2d_without_pyvoro(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvoro", None)
    L = 10.0
    pts = poisson_2d(100, L, seed=1)
    cells = voronoi_cells_2d(pts, L)
    areas = np.array([c["volume"] for c in cells])
    assert len(cells) == 100 and np.isclose(areas.sum(), L * L)
    assert np.allclose(areas, build_network(pts, L, "D").cell_areas, rtol=1e-12, atol=0)
    assert all(len(c["vertices"]) == len(c["faces"]) == len(c["adjacency"]) >= 3 for c in cells)


@pytest.mark.pyvoro
@needs_box_2d
@pytest.mark.parametrize("case", ["square", "sheared", "square radii", "sheared radii"])
def test_general_cells_without_pyvoro_match_pyvoro(case, monkeypatch):
    """Without pyvoro, voronoi_cells_general runs on the streamed box pass: the same cells."""
    cell = Cell(np.array([[10.0, 0.0], [3.0, 8.0]])) if "sheared" in case else Cell.square(10.0)
    pts = (poisson_2d(150, 10.0, seed=2) / 10.0) @ cell.A
    radii = np.random.default_rng(3).uniform(0.05, 0.3, 150) if "radii" in case else None
    areas_ref, pairs_ref = voronoi_cells_general(pts, cell, radii)
    monkeypatch.setitem(sys.modules, "pyvoro", None)
    areas, pairs = voronoi_cells_general(pts, cell, radii)
    assert np.isclose(areas.sum(), cell.V)
    assert np.allclose(areas, areas_ref, rtol=1e-11, atol=0) and np.array_equal(pairs, pairs_ref)


@needs_box_2d
def test_stream_cells_box_2d():
    pts = poisson_2d(60, 4.0, seed=5)
    areas, rec_cell, rec_nbr, n_done = streaming.stream_cells_box_2d(pts, (0.0, 0.0), (4.0, 4.0))
    assert n_done == 60 and np.isclose(areas.sum(), 16.0)
    assert set(rec_cell.tolist()) == set(range(60)) and rec_nbr.max() < 60
    assert (rec_nbr < 0).any()                                         # cells on a wall say so
    inner = rec_nbr >= 0                                               # and neighbours are mutual
    assert set(zip(rec_cell[inner].tolist(), rec_nbr[inner].tolist())) == set(zip(rec_nbr[inner].tolist(), rec_cell[inner].tolist()))
    a2, c2, _, n2 = streaming.stream_cells_box_2d(pts, (0.0, 0.0), (4.0, 4.0), radii=np.full(60, 0.2), n_keep=10)
    assert n2 == 60 and np.allclose(a2, areas, rtol=1e-12, atol=0)     # equal radii: the same cells
    assert set(c2.tolist()) == set(range(10))                          # records for the first ten only
    assert streaming.stream_cells_box_2d(pts, (0.0, 0.0), (2.0, 4.0))[3] < 60      # points outside the box are dropped


@needs_stream_2d
def test_degenerate_v_without_pyvoro_says_what_it_needs(monkeypatch):
    """A lattice is not a triangulation on the streamed pass; without pyvoro that is an error."""
    monkeypatch.setitem(sys.modules, "pyvoro", None)
    g = (np.arange(6) + 0.5) * (6.0 / 6)
    lattice = np.array([(x, y) for x in g for y in g], dtype=float)
    with pytest.raises(ImportError, match="jitter"):
        build_network(lattice, 6.0, "V")
    assert build_network(poisson_2d(40, 6.0, seed=1), 6.0, "V").n_edges == 120      # a generic input is fine


def test_planar_dual_aliases():
    for name in ("build_half_edges", "cyclic_neighbor_lists", "face_walk", "lift_face_verts"):
        assert getattr(planar_dual, name) is getattr(planar_dual, "_" + name)


@pytest.mark.parametrize("ntype", ["D", "G", "C", "V"])
def test_half_edge_faces(ntype):
    L = 10.0
    net = build_network(poisson_2d(100, L, seed=1), L, ntype)
    he_tail, he_head, he_shift, he_twin = planar_dual.build_half_edges(net)
    adj = planar_dual.cyclic_neighbor_lists(net, he_tail, he_head)
    face_id, faces = planar_dual.face_walk(he_tail, he_head, he_shift, he_twin, *adj)

    assert he_tail.shape == (2 * net.n_edges,)
    assert np.array_equal(he_twin[he_twin], np.arange(2 * net.n_edges))
    assert net.points.shape[0] - net.n_edges + len(faces) == 0
    assert not any(f["is_homology"] for f in faces)

    areas = []
    for f in faces:
        v = planar_dual.lift_face_verts(net.points, f["half_edges"], he_tail, he_shift, net.cell_like)
        x, y = v[:, 0], v[:, 1]
        areas.append(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    assert np.isclose(sum(areas), L * L)
    assert np.allclose(areas, planar_dual.face_polygons(net)["area"])


@pytest.mark.parametrize("ntype", ["D", "G", "C", "V"])
def test_face_polygons_vert_ids(ntype):
    L = 10.0
    net = build_network(poisson_2d(100, L, seed=1), L, ntype)
    fp = planar_dual.face_polygons(net)
    left, right = net.edges_left_cell, net.edges_right_cell

    assert len(fp["vert_ids"]) == fp["n_faces"]
    for verts, vid, eid in zip(fp["verts"], fp["vert_ids"], fp["edge_ids"]):
        assert vid.shape == eid.shape == (verts.shape[0],)
        # each lifted corner is its network point, moved by whole box lengths
        s = (verts - net.points[vid]) / L
        assert np.allclose(s, np.round(s), atol=1e-12)
        # edge_ids[k] joins corner k and corner k + 1
        ends = np.sort(np.stack([left[eid], right[eid]]), axis=0)
        assert np.array_equal(ends, np.sort(np.stack([vid, np.roll(vid, -1)]), axis=0))


def test_face_polygons_vert_ids_is_the_shared_vertex():
    """On a triangulation, corner k is the vertex shared by edges k - 1 and k
    (how bary_cell_moments used to recover it)."""
    L = 10.0
    net = build_network(poisson_2d(100, L, seed=1), L, "D")
    fp = planar_dual.face_polygons(net)
    E, VID = np.stack(fp["edge_ids"]), np.stack(fp["vert_ids"])
    left, right = net.edges_left_cell, net.edges_right_cell
    for i in range(3):
        lp, rp = left[E[:, i - 1]], right[E[:, i - 1]]
        shared = np.where((lp == left[E[:, i]]) | (lp == right[E[:, i]]), lp, rp)
        assert np.array_equal(shared, VID[:, i])


def test_face_polygons_empty_network_has_the_same_keys():
    L = 10.0
    full = planar_dual.face_polygons(build_network(poisson_2d(100, L, seed=1), L, "D"))
    z, zi = np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
    empty_net = Network2D(L=L, ntype="D", points=np.zeros((3, 2)), edges_v1=z, edges_v2=z,
                          edges_lengths=np.zeros(0),
                          edges_left_cell=zi, edges_right_cell=zi,
                          cell_areas=np.zeros(3), cell_star_lengths=np.zeros(3))
    empty = planar_dual.face_polygons(empty_net)
    assert set(empty) == set(full)
    assert empty["vert_ids"] == []


def test_disk_segment_clip():
    assert disk_segment_clip is _disk_segment_clip
    R = 2.0
    # whole segment inside: its full length
    assert np.isclose(disk_segment_clip(0.0, 0.0, R, -0.5, 0.3, 0.7, -0.4), np.hypot(1.2, 0.7))
    # whole segment outside, and a line that misses the disk
    assert disk_segment_clip(0.0, 0.0, R, 3.0, 3.0, 4.0, 5.0) == 0.0
    assert disk_segment_clip(0.0, 0.0, R, -5.0, 2.5, 5.0, 2.5) == 0.0
    # through the centre: the diameter
    assert np.isclose(disk_segment_clip(0.0, 0.0, R, -5.0, 0.0, 5.0, 0.0), 2 * R)
    # a chord at distance d = 1.2 from an off-origin centre: 2 sqrt(R^2 - d^2)
    assert np.isclose(disk_segment_clip(1.0, -1.0, R, -5.0, 0.2, 5.0, 0.2), 2 * np.sqrt(R ** 2 - 1.2 ** 2))
    # one end at the centre: one radius
    assert np.isclose(disk_segment_clip(0.0, 0.0, R, 0.0, 0.0, 5.0, 0.0), R)


def test_cell_walk_3d_aliases():
    assert network_3d.face_rows is network_3d._chunk_face_rows
    assert network_3d.run_starts is network_3d._run_starts
    assert network_3d.delaunay_tets_3d is network_3d._delaunay_tets_3d
    assert volumetric_dual_3d.TET_FACES is volumetric_dual_3d._TET_FACES_POS
    assert volumetric_dual_3d.empty_result is volumetric_dual_3d._empty_result


def test_cell_walk_3d():
    assert volumetric_dual_3d.TET_FACES == ((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2))
    assert list(volumetric_dual_3d.empty_result()) == [
        "per_edge_weight", "kite_sum", "kite_resid", "n_tets", "n_edges_unmatched", "centroid_mode"]

    cells = network_3d.compute_cells_3d(poisson_3d(64, 4.0, seed=3), 4.0)
    F0, F1, m, face_of, fvs, pos, cell_of_face = network_3d.face_rows(cells, 0, cells.n_cells)
    assert (F0, F1) == (0, cells.n_faces)
    assert m.sum() == fvs.shape[0] == pos.shape[0] == face_of.shape[0]
    assert np.array_equal(cell_of_face, cells.cell_of_face())
    assert (pos < m[face_of]).all()
    assert network_3d.face_rows(cells, 0, 0) is None

    tets = network_3d.delaunay_tets_3d(cells)
    assert tets.dtype == np.int64 and tets.shape[1] == 4
    assert (np.diff(tets, axis=1) > 0).all()
    assert np.array_equal(tets, np.unique(tets, axis=0))

    starts, counts = network_3d.run_starts([np.array([1, 1, 2, 3, 3, 3]), np.array([0, 0, 0, 0, 1, 1])])
    assert starts.tolist() == [0, 2, 3, 4] and counts.tolist() == [2, 1, 1, 2]


def _d2_prior(half_kite):
    def prior(v, es, inc):
        s0 = np.zeros(es.size)
        own = np.isin(es, inc)
        s0[own] = half_kite[es[own]]
        return s0
    return prior


def test_moment_weights_aliases():
    assert moment_weights.triangle_moments is moment_weights._tri_moments
    assert moment_weights.ring_assembly is moment_weights._ring_assembly


def test_triangle_moments():
    a, b = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    A, M1, M2 = moment_weights.triangle_moments(a, b)
    assert np.allclose(A, [0.5])
    assert np.allclose(M1, [[1.0 / 6.0, 1.0 / 6.0]])
    assert np.allclose(M2, [[[1.0 / 12.0, 1.0 / 24.0], [1.0 / 24.0, 1.0 / 12.0]]])
    A_r, M1_r, M2_r = moment_weights.triangle_moments(b, a)          # reversed orientation: all signs flip
    assert np.allclose(A_r, -A) and np.allclose(M1_r, -M1) and np.allclose(M2_r, -M2)


def test_ring_assembly_gives_d2_ring():
    L = 10.0
    net = build_network(poisson_2d(100, L, seed=1), L, "D")
    A, c_rel, M2, half_kite = moment_weights.bary_cell_moments(net)
    W, meta = moment_weights.ring_assembly(net, A, c_rel, M2, _d2_prior(half_kite), extra={})
    assert np.array_equal(W, moment_weights.d2_ring(net))
    assert abs(meta["tiling_resid"]) < 1e-10


@pytest.mark.parametrize("ntype,weight,dim", [("D", "dual_diamond_planar", 2), ("V", "rho_line_inv", 2),
                                             ("D", "length_power", 2), ("V", "rho_line_inv", 3)])
def test_build_once(ntype, weight, dim):
    assert pipeline.build_once is pipeline._build_once
    L = 10.0 if dim == 2 else 4.0
    pts = poisson_2d(100, L, seed=1) if dim == 2 else poisson_3d(64, L, seed=1)
    net, w = pipeline.build_once(pts, L, ntype, weight, dim=dim)
    net_ref, w_ref, info = pipeline.build_weighted_network(pts, L, ntype, weight, dim=dim)
    assert np.array_equal(w, w_ref)
    assert np.array_equal(net.edges_v1, net_ref.edges_v1) and np.array_equal(net.edges_v2, net_ref.edges_v2)
    if info["tiling_resid"] is not None:
        assert abs(w.sum() / L ** dim - 1.0) <= pipeline.TILING_TOL


def test_cupy_probe():
    assert spectral_gpu.import_cupy is spectral_gpu._import_cupy
    if spectral_gpu.cupy_available():
        assert spectral_gpu.import_cupy().__name__ == "cupy"
    else:
        with pytest.raises(RuntimeError, match="backend='cupy' requires"):
            spectral_gpu.import_cupy()


def test_ring_assembly_dipoles():
    L = 10.0
    net = build_network(poisson_2d(100, L, seed=1), L, "D")
    A, c_rel, M2, half_kite = moment_weights.bary_cell_moments(net)
    W, meta, pv = moment_weights.ring_assembly(net, A, c_rel, M2, _d2_prior(half_kite), extra={},
                                               return_dipoles=True)
    assert np.array_equal(W, moment_weights.d2_ring(net))
    assert pv.shape == (net.points.shape[0], 2)
    assert np.isclose(np.sqrt((pv ** 2).sum(1).mean()), meta["pv_rms"], rtol=1e-12, atol=0)
    assert np.isclose(np.abs(pv).max(), meta["pv_max"], rtol=1e-12, atol=0)


def test_chi_ell_modes_3d():
    L, kmax = 4.0, 6.0
    net = build_network_3d(poisson_3d(64, L, seed=1), L, "D")
    w = net.edges_lengths
    kv, km = reciprocal_lattice_3d(L, kmax)
    a = chi_ell_modes(net, w, kv)
    assert a.shape == (km.size,) and np.iscomplexobj(a)
    per_mode = (a.real ** 2 + a.imag ** 2) / net.V
    chi = compute_chi_ell_3d(net, w, kmax=kmax)
    k, v, counts = shell_bin(km, per_mode, default_dk(L))
    assert np.array_equal(counts, chi.counts) and np.array_equal(k, chi.k)
    assert np.allclose(v, chi.chi_ell, rtol=1e-12, atol=0)


@pytest.mark.parametrize("ntype,weight,dim", [("D", "dual_diamond_planar", 2), ("V", "rho_line_inv", 2),
                                             ("D", "length_power", 2), ("V", "rho_line_inv", 3)])
def test_build_network_for_and_check_tiling(ntype, weight, dim):
    L = 10.0 if dim == 2 else 4.0
    pts = poisson_2d(100, L, seed=1) if dim == 2 else poisson_3d(64, L, seed=1)
    net_ref, w_ref, info = pipeline.build_weighted_network(pts, L, ntype, weight, dim=dim)
    tiles = info["tiling_resid"] is not None

    net = pipeline.build_network_for(pts, L, ntype, weight, dim=dim)
    assert np.array_equal(net.edges_v1, net_ref.edges_v1) and np.array_equal(net.edges_v2, net_ref.edges_v2)

    resid = pipeline.check_tiling(net, w_ref, tiles=tiles)
    if tiles:
        assert resid <= pipeline.TILING_TOL
        assert np.isclose(resid, info["tiling_resid"], rtol=0, atol=1e-14)
        assert pipeline.check_tiling(net, w_ref, L ** dim) == info["tiling_resid"]
        with pytest.raises(pipeline.TilingError, match="^my label: tiling or structural check failed"):
            pipeline.check_tiling(net, 1.01 * w_ref, label="my label")
    else:
        assert resid is None
        assert pipeline.check_tiling(net, 1.01 * w_ref, tiles=False) is None

    net.build_diag = {"degenerate": True}                   # D networks carry no build_diag
    with pytest.raises(pipeline.TilingError, match="degenerate=True"):
        pipeline.check_tiling(net, w_ref, tiles=tiles)


def test_version_matches_pyproject():
    path = os.path.join(ROOT, "pyproject.toml")
    if not os.path.exists(path):                            # an installed copy (a wheel): its metadata instead
        from importlib.metadata import version
        assert wndfc.__version__ == version("wndfc")
        return
    text = open(path, encoding="utf-8").read()
    assert wndfc.__version__ == re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)


def _small_result(dim=2):
    L = 10.0 if dim == 2 else 4.0
    if dim == 2:
        net = build_network(poisson_2d(100, L, seed=1), L, "D")
        chi = compute_chi_ell(net, net.edges_lengths, kmax=3.0)
    else:
        net = build_network_3d(poisson_3d(64, L, seed=1), L, "D")
        chi = compute_chi_ell_3d(net, net.edges_lengths, kmax=4.0)
    meta = norms.build_metadata(net=net, w_eff=net.edges_lengths, dim=dim, gen="poisson", tess="D",
                                scheme="theta", theta=1.0, seed=1, ens=None, k_max=3.0, n_bins=chi.n_bins,
                                shell_mode="width", code_version="test", with_wedge=False)
    return net, chi, meta


@pytest.mark.parametrize("dim", [2, 3])
def test_voro_backend_stamp(dim):
    available = streaming.AVAILABLE_CELLS if dim == 3 else streaming.AVAILABLE_2D
    assert streaming.voro_backend(dim) == ("stream" if available else "pyvoro")
    _, _, meta = _small_result(dim)
    assert meta["voro_backend"] == streaming.voro_backend(dim)
    assert "voro_backend" in norms.SCHEMA_IDENTITY


@pytest.mark.parametrize("dim", [2, 3])
def test_voro_backend_with_neither_back_end(monkeypatch, dim):
    monkeypatch.setattr(streaming, "AVAILABLE_2D", False)        # as if the extension were not built
    monkeypatch.setattr(streaming, "AVAILABLE_CELLS", False)
    monkeypatch.setitem(sys.modules, "pyvoro", None)             # as if pyvoro were not installed
    assert streaming.voro_backend(dim) == "none"
    monkeypatch.setattr(streaming, "AVAILABLE_2D", True)
    monkeypatch.setattr(streaming, "AVAILABLE_CELLS", True)
    assert streaming.voro_backend(dim) == "stream"               # the extension wins either way


def test_save_result_extra_arrays(tmp_path):
    net, chi, meta = _small_result()
    side = {"lowk_modes": np.arange(6.0).reshape(3, 2), "tags": np.array(["a", "bc"]), "flags": np.array([1, 0], dtype=np.int8)}

    plain = io.load_result(io.save_result(str(tmp_path / "plain.npz"), chi=chi, net=net,
                                          w_eff=net.edges_lengths, meta=meta))
    out = io.load_result(io.save_result(str(tmp_path / "extra.npz"), chi=chi, net=net,
                                        w_eff=net.edges_lengths, meta=meta, extra_arrays=side))
    assert set(out) == set(plain) | set(side)
    for key in plain:                                        # wndfc's own entries are untouched
        assert (out[key] == plain[key]) if key == "metadata" else np.array_equal(out[key], plain[key])
    for key, val in side.items():
        assert out[key].dtype == val.dtype and np.array_equal(out[key], val)

    for bad in ("chi_ell", "w", "metadata_json", "metadata"):
        with pytest.raises(ValueError, match="wndfc's array names"):
            io.save_result(str(tmp_path / "bad.npz"), chi=chi, net=net, w_eff=net.edges_lengths,
                           meta=meta, extra_arrays={bad: np.zeros(2)})
    with pytest.raises(ValueError, match="object array"):
        io.save_result(str(tmp_path / "bad.npz"), chi=chi, net=net, w_eff=net.edges_lengths,
                       meta=meta, extra_arrays={"ragged": np.array([[1], [1, 2]], dtype=object)})
    assert not (tmp_path / "bad.npz").exists()


CLI_ARGV = ["--poisson", "80", "-L", "9", "--kmax", "6", "--ntype", "D", "--weight", "D"]


def _same_npz(a, b, skip_meta=()):
    ra, rb = io.load_result(a), io.load_result(b)
    assert set(ra) == set(rb)
    for key in ra:
        if key == "metadata":
            ma = {k: v for k, v in ra[key].items() if k not in skip_meta}
            mb = {k: v for k, v in rb[key].items() if k not in skip_meta}
            assert ma == mb
        else:
            assert np.array_equal(ra[key], rb[key])


def test_cli_build_parser():
    parser = cli.build_parser()
    args = parser.parse_args(CLI_ARGV)
    assert vars(args) == vars(cli._parse_args(CLI_ARGV))
    assert args.weight == "dual_diamond_planar" and args.poisson == 80

    parser.add_argument("--my-option", type=int, default=3)                 # an extension's option
    parser.source_group.add_argument("--my-source", type=str, default=None)  # and its point source
    ext = parser.parse_args(["--my-source", "x", "--my-option", "5"])
    assert (ext.my_source, ext.my_option, ext.poisson) == ("x", 5, None)
    with pytest.raises(SystemExit):
        parser.parse_args(["--my-source", "x", "--poisson", "10"])           # still mutually exclusive


def test_cli_resolve_points():
    args = cli.build_parser().parse_args(CLI_ARGV)
    src = cli.resolve_points(args)
    assert np.array_equal(src.points, poisson_2d(80, 9.0, seed=0))
    assert (src.L, src.gen, src.source) == (9.0, "poi", "poisson(N=80,seed=0,dim=2)")
    assert src.edges is None and src.radii is None and src.phi is None and src.network_source is None
    assert cli.resolve_network_source(args, src) == "tessellation"

    with pytest.raises(cli.CLIError, match="--box-size is required") as err:
        cli.resolve_points(cli.build_parser().parse_args(["--poisson", "80"]))
    assert err.value.code == 2
    args.network = "edges"
    with pytest.raises(cli.CLIError, match="--network edges needs --edges-file"):
        cli.resolve_network_source(args, src)


def test_cli_run_is_main(tmp_path):
    a, b = str(tmp_path / "main.npz"), str(tmp_path / "run.npz")
    assert cli.main(CLI_ARGV + ["--out", a]) == 0
    assert cli.run(cli.build_parser().parse_args(CLI_ARGV + ["--out", b])) == 0
    _same_npz(a, b)


def test_cli_run_hooks(tmp_path, capsys):
    ref, out = str(tmp_path / "ref.npz"), str(tmp_path / "hooked.npz")
    assert cli.main(CLI_ARGV + ["--out", ref]) == 0
    calls = []

    def source(args):
        calls.append("source")
        return cli.Source(points=poisson_2d(80, 9.0, seed=0), L=9.0, gen="poi", source="my source")

    def build(args, src, weight_diag):
        calls.append("build")
        assert src.network_source == "tessellation"              # filled in by run
        return pipeline.build_weighted_network(src.points, src.L, args.ntype, args.weight, dim=args.dim,
                                               diag_out=weight_diag)

    def after_chi(args, state):
        calls.append("after_chi")
        assert state.out is None and state.chi.n_bins == state.meta["n_bins"]
        state.meta["my_key"] = {"n_edges": state.net.n_edges}

    def after_save(args, state):
        calls.append("after_save")
        assert state.out == out and os.path.exists(out)
        return 7

    args = cli.build_parser().parse_args(CLI_ARGV + ["--out", out])
    assert cli.run(args, source=source, build=build, after_chi=after_chi, after_save=after_save) == 7
    assert calls == ["source", "build", "after_chi", "after_save"]
    meta = io.load_result(out)["metadata"]
    assert meta["source"] == "my source" and meta["my_key"] == {"n_edges": meta["N_ell"]}
    _same_npz(ref, out, skip_meta=("source", "my_key"))

    def failing(args, src, weight_diag):
        raise cli.CLIError("ERROR: my build said no", 5)

    capsys.readouterr()
    assert cli.run(args, build=failing) == 5
    assert capsys.readouterr().err == "ERROR: my build said no\n"

    def not_tiling(args, src, weight_diag):
        raise pipeline.TilingError("no tiling")

    assert cli.run(args, build=not_tiling) == 3
    assert capsys.readouterr().err == "ERROR: no tiling\n"
