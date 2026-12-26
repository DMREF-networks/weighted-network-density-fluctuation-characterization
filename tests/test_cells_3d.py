"""The flat 3D cell record (VoroCells3D): the pyvoro dicts converted without loss, and
the streamed producer giving the same cells.

Two producers agree cell by cell as sets (volumes, vertices, neighbours, the vertex set
of each face); the order of vertices and faces within a cell is the producer's.  The
streamed tests are skipped where the extension's cell pass is not built."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.environ.get("WNDFC_TEST_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wndfc.streaming as streaming                                              # noqa: E402
from wndfc.generators import poisson_3d, url_3d                                  # noqa: E402
from wndfc.network_3d import (VoroCells3D, _as_cells, _cells_from_pyvoro,        # noqa: E402
                              _voropp_compute_3d, compute_cells_3d)

CASES = {
    "poisson": lambda: (poisson_3d(300, 6.0, seed=3), 6.0),
    "url_a1": lambda: (url_3d(6, 6.0, a=1.0, seed=5), 6.0),
}
needs_stream = pytest.mark.skipif(not streaming.AVAILABLE_CELLS, reason="streamed 3D cell pass not built")
pytestmark = pytest.mark.pyvoro                    # every test here compares against the pyvoro cells


@pytest.mark.parametrize("case", CASES)
def test_record_holds_the_pyvoro_cells(case):
    pts, L = CASES[case]()
    cells = _voropp_compute_3d(pts, L)
    rec = _cells_from_pyvoro(cells)
    assert _as_cells(rec) is rec and len(rec) == len(cells) == pts.shape[0]
    assert rec.vert_ptr[-1] == rec.n_verts and rec.face_ptr[-1] == rec.n_faces
    assert rec.fv_ptr[-1] == rec.fv.shape[0]
    assert np.array_equal(rec.cell_of_face(), np.repeat(np.arange(len(cells)), [len(c["faces"]) for c in cells]))
    for ci, c in enumerate(cells):
        assert rec.volumes[ci] == c["volume"]
        assert np.array_equal(rec.cell_verts(ci), np.asarray(c["vertices"], dtype=float))
        faces = list(rec.cell_faces(ci))
        assert [n for n, _ in faces] == [f["adjacent_cell"] for f in c["faces"]]
        assert all(loop.tolist() == list(f["vertices"]) for (_, loop), f in zip(faces, c["faces"]))


def _face_sets(rec: VoroCells3D, ci: int):
    """{neighbour id: sorted vertex coordinates of that face} for cell ``ci``."""
    v = rec.cell_verts(ci)
    out = {}
    for nbr, loop in rec.cell_faces(ci):
        pts = v[loop]
        out[nbr] = pts[np.lexsort(np.round(pts, 7).T)]
    return out


@needs_stream
@pytest.mark.parametrize("case", CASES)
def test_streamed_cells_match_pyvoro(case):
    pts, L = CASES[case]()
    s = compute_cells_3d(pts, L)
    p = _cells_from_pyvoro(_voropp_compute_3d(pts, L))
    assert s.backend == "stream" and len(s) == len(p)
    assert abs(s.volumes.sum() / L ** 3 - 1.0) < 1e-12
    assert np.allclose(s.volumes, p.volumes, rtol=1e-10, atol=0.0)
    assert np.array_equal(np.diff(s.vert_ptr), np.diff(p.vert_ptr))
    assert np.array_equal(np.diff(s.face_ptr), np.diff(p.face_ptr))
    for ci in range(len(s)):
        fs, fp = _face_sets(s, ci), _face_sets(p, ci)
        assert sorted(fs) == sorted(fp)                                     # same neighbours
        for nbr in fs:
            assert fs[nbr].shape == fp[nbr].shape
            assert np.allclose(fs[nbr], fp[nbr], rtol=0.0, atol=1e-9 * L)   # same face polygon


NET_CASES = dict(CASES, cubic=lambda: (url_3d(6, 6.0, a=0.0, seed=0), 6.0))


@needs_stream
@pytest.mark.parametrize("case", NET_CASES)
@pytest.mark.parametrize("ntype", ["D", "G", "V", "C"])
def test_streamed_network_matches_pyvoro(ntype, case, monkeypatch):
    """The same network from both producers: vertices matched by position, edges by
    their two vertices.  D, G and C edges do not depend on the order inside a cell (sorted
    cell pairs / tets), so their edge arrays are equal bit for bit; V edges agree as a
    set, with lengths to rounding."""
    from scipy.spatial import cKDTree
    from wndfc.network_3d import build_network_3d
    from wndfc.pbc import wrap_to_box
    pts, L = NET_CASES[case]()
    s = build_network_3d(pts, L, ntype)
    monkeypatch.setattr(streaming, "AVAILABLE_CELLS", False)
    p = build_network_3d(pts, L, ntype)
    assert s.points.shape == p.points.shape and s.n_edges == p.n_edges > 0
    if ntype != "V":
        for name in ("edges_v1", "edges_v2", "edges_lengths", "edges_left_cell", "edges_right_cell"):
            assert np.array_equal(getattr(s, name), getattr(p, name)), name
        return
    dist, to_p = cKDTree(wrap_to_box(p.points, L), boxsize=L).query(wrap_to_box(s.points, L))
    assert dist.max() < 1e-9 * L
    assert np.array_equal(np.sort(to_p), np.arange(p.points.shape[0]))          # vertex bijection

    def keyed(net, vmap=None):
        lr = np.stack([net.edges_left_cell, net.edges_right_cell], axis=1)
        lr = np.sort(lr if vmap is None else vmap[lr], axis=1)
        order = np.lexsort((np.round(net.edges_lengths, 9), lr[:, 1], lr[:, 0]))
        return lr[order], net.edges_lengths[order]

    (ks, ls), (kp, lp) = keyed(s, to_p), keyed(p)
    assert np.array_equal(ks, kp)
    assert np.allclose(ls, lp, rtol=0.0, atol=1e-10 * L)


def test_compute_cells_backends(monkeypatch):
    pts, L = CASES["poisson"]()
    monkeypatch.setattr(streaming, "AVAILABLE_CELLS", False)
    rec = compute_cells_3d(pts, L)
    assert rec.backend == "pyvoro" and rec.n_verts > 0
    assert compute_cells_3d(pts, L, keep_verts=False).n_verts == 0
    empty = compute_cells_3d(np.zeros((0, 3)), L)
    assert len(empty) == 0 and empty.backend == "none"
