"""Public names of the 4.4 hooks: each is the old private function under a public name (the same object), and the contract its docstring stateholds."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.environ.get("WNDFC_TEST_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wndfc.generators import poisson_2d, poisson_3d                                     # noqa: E402
from wndfc.network import build_network                                                 # noqa: E402
from wndfc.network_3d import build_network_3d                                           # noqa: E402
from wndfc.pbc import Cell                                                              # noqa: E402
from wndfc.spectral import (_bin, _reciprocal_lattice, chi_ell_modes, compute_chi_ell,  # noqa: E402
                            default_dk, reciprocal_lattice, shell_bin)
from wndfc.spectral_3d import (compute_chi_ell_3d, reciprocal_lattice_3d,               # noqa: E402
                               _reciprocal_lattice_3d)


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