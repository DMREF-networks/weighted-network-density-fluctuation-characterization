"""The progress bar (wndfc.progress) reports and changes nothing.

  track     silent and transparent when off; when on, draws rising fractions on the
            error stream and erases the line at the end
  results   spectra, variances and pair deposits are the same bit for bit with bars on
  batches   the variance window table built in slices is the table one call returns
  cli       no bar when the error stream is not a terminal; --no-progress parses
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.environ.get("WNDFC_TEST_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wndfc                                                              # noqa: E402
from wndfc import __main__ as cli, progress, variance, variance_3d        # noqa: E402
from wndfc.network import voronoi_cells_general                           # noqa: E402
from wndfc.pbc import Cell                                                # noqa: E402

R2, R3 = np.geomspace(0.3, 2.0, 6), np.geomspace(0.2, 0.9, 5)


def _results():
    """Every loop that carries a bar, on small cells: 2D square and sheared, 3D."""
    net, w, _ = wndfc.build_weighted_network(wndfc.poisson_2d(80, 9.0, seed=3), 9.0, "D", "dual_diamond_planar")
    cell = Cell(np.array([[9.0, 1.2], [-0.5, 9.5]]))
    pts = np.random.default_rng(3).uniform(0, 1, size=(80, 2)) @ cell.A
    sh, w_sh, _ = wndfc.build_weighted_network(pts, cell, "D", "length_power", network_source="edges",
                                               edges=voronoi_cells_general(pts, cell, None)[1])
    net3, w3, _ = wndfc.build_weighted_network(wndfc.poisson_3d(40, 4.0, seed=3), 4.0, "D", "length_power", dim=3)
    dep = wndfc.sample_pair_deposits(net, w, n_samples=4, seed=0, sample_batch=64)
    out = [dep.dep_self, dep.dep_dist, dep.mom_dist,
           wndfc.compute_sigma2(net, w / net.edges_lengths, R2, n_windows=301, seed=1).sigma2,
           wndfc.compute_sigma2(sh, w_sh / sh.edges_lengths, R2, n_windows=301, seed=1).sigma2,
           wndfc.compute_sigma2_3d(net3, w3 / net3.edges_lengths, R3, n_windows=301, seed=1).sigma2]
    for backend in ("numpy", "numba"):
        for chi in (wndfc.compute_chi_ell(net, w, kmax=6.0, backend=backend, chunk_size=50, rows_per_tile=3),
                    wndfc.compute_chi_ell_3d(net3, w3, kmax=5.0, backend=backend, chunk_size=50, rows_per_tile=2)):
            out += [chi.k, chi.chi_ell, chi.chi_self, chi.counts]
    return out


def test_track(monkeypatch, capsys):
    assert list(progress.track(iter("abc"), label="x")) == ["a", "b", "c"]    # off: no total needed
    assert capsys.readouterr().err == ""

    clock = iter(range(100))
    monkeypatch.setattr(progress, "enabled", True)
    monkeypatch.setattr(progress.time, "time", lambda: float(next(clock)))
    assert list(progress.track([3, 1, 4], total=8, label="chi", size=lambda n: n)) == [3, 1, 4]
    err = capsys.readouterr().err
    frames = [f for f in err.split("\r") if "chi:" in f]
    assert [f.split("]")[1].split("%")[0].strip() for f in frames] == ["0", "38", "50"]
    assert "eta --" in frames[0] and "eta" in frames[-1]
    assert err.endswith("\r") and err.split("\r")[-2].strip() == ""          # the line is erased


def test_results_unchanged_with_bars(monkeypatch, capsys):
    ref = _results()
    assert capsys.readouterr().err == ""
    monkeypatch.setattr(progress, "enabled", True)
    on = _results()
    err = capsys.readouterr().err
    assert all(f"  {label}: [" in err for label in ("chi", "sigma2", "h_ell"))
    assert len(ref) == len(on) and all(np.array_equal(a, b) for a, b in zip(ref, on))


@pytest.mark.parametrize("n_windows", [1, 7, 20, 301])
def test_window_batches_are_one_call(n_windows):
    rng = np.random.default_rng(5)
    net, w, _ = wndfc.build_weighted_network(wndfc.poisson_2d(80, 9.0, seed=3), 9.0, "D", "length_power")
    args = (R2, net.edges_v1.astype(float), (net.edges_v2 - net.edges_v1).astype(float), np.ones(net.n_edges), 9.0)
    win = rng.uniform(0.0, 9.0, size=(n_windows, 2))
    kernel = variance._accumulate_window_sums_2d
    assert np.array_equal(variance._window_sums(kernel, win, *args), kernel(win, *args))

    net3, w3, _ = wndfc.build_weighted_network(wndfc.poisson_3d(40, 4.0, seed=3), 4.0, "D", "length_power", dim=3)
    args3 = (R3, net3.edges_v1.astype(float), (net3.edges_v2 - net3.edges_v1).astype(float), np.ones(net3.n_edges), 4.0)
    win3 = rng.uniform(0.0, 4.0, size=(n_windows, 3))
    kernel3 = variance_3d._accumulate_window_sums_3d
    assert np.array_equal(variance._window_sums(kernel3, win3, *args3), kernel3(win3, *args3))


def test_cli_draws_no_bar_off_a_terminal(tmp_path, capsys):
    argv = ["--poisson", "80", "-L", "9", "--kmax", "6", "--with-direct-sigma2", "--save-h-ell",
            "--out", str(tmp_path / "run.npz")]
    assert cli.build_parser().parse_args(argv + ["--no-progress"]).no_progress
    assert cli.main(argv) == 0
    assert not progress.enabled and "[" not in capsys.readouterr().err
