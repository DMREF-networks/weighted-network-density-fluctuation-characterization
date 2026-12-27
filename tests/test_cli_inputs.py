"""Input handling of the command line and the loaders.

  box      --load-file needs -L or --lattice-file; points wider than the box are refused,
           points off-centre but no wider run as before
  files    whitespace or comma separated, one header row skipped with a warning; a bad
           row or a ragged row is one line naming the file and the line
  options  --version; a mistyped weight lists the valid ones
  records  result files carry the package version; library diagnostics are warnings,
           one ``WARN:`` line each on the command line
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.environ.get("WNDFC_TEST_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wndfc                                                              # noqa: E402
from wndfc import __main__ as cli                                         # noqa: E402
from wndfc.loaders import _read_points, load_points_2d, load_points_3d    # noqa: E402

PTS = np.random.default_rng(0).uniform(0.0, 10.0, size=(30, 2))


def _file(tmp_path, name, pts=PTS, **kw):
    path = str(tmp_path / name)
    np.save(path, pts) if name.endswith(".npy") else np.savetxt(path, pts, **kw)
    return path


def _main(*argv):
    return cli.main([*argv, "--kmax", "3"])


def test_load_file_needs_the_box(tmp_path, capsys):
    path = _file(tmp_path, "p.txt")
    assert _main("--load-file", path) == 2
    assert capsys.readouterr().err == ("ERROR: --load-file needs the box: -L SIDE, or --lattice-file "
                                       "for a general 2D cell\n")
    assert _main("--load-file", path, "-L", "10", "--out", str(tmp_path / "a.npz")) == 0


def test_points_wider_than_the_box(tmp_path, capsys):
    centred = _file(tmp_path, "centred.txt", PTS - 5.0)
    assert _main("--load-file", centred, "-L", "5") == 2
    assert "more than the box side 5: wrapped into the box they would fold" in capsys.readouterr().err
    a, b = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    assert _main("--load-file", centred, "-L", "10", "--out", a) == 0     # off-centre, same pattern
    assert _main("--load-file", _file(tmp_path, "p.txt"), "-L", "10", "--out", b) == 0
    ra, rb = wndfc.load_result(a), wndfc.load_result(b)
    assert np.allclose(ra["chi_ell"], rb["chi_ell"], rtol=1e-9)


@pytest.mark.parametrize("name, kw", [("p.txt", {}), ("p.csv", {"delimiter": ","}), ("p.npy", {}),
                                      ("hash.txt", {"header": "x y"})])
def test_tables_read_without_a_warning(tmp_path, name, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.array_equal(_read_points(_file(tmp_path, name, **kw), 2), PTS)
        pts, L = load_points_2d(_file(tmp_path, name, **kw), box_size=10.0)
    assert np.array_equal(pts, PTS) and L == 10.0


@pytest.mark.parametrize("kw", [{"delimiter": ",", "header": "x,y"}, {"header": "x y"}])
def test_header_row_is_skipped_with_a_warning(tmp_path, kw, capsys):
    path = _file(tmp_path, "h.csv", comments="", **kw)
    with pytest.warns(UserWarning, match="skipped header row 'x.y'"):
        assert np.array_equal(_read_points(path, 2), PTS)
    assert _main("--load-file", path, "-L", "10", "--out", str(tmp_path / "a.npz")) == 0
    assert f"  WARN: {path}: skipped header row" in capsys.readouterr().err


def test_unreadable_rows_name_the_line(tmp_path, capsys):
    bad, ragged, empty = (str(tmp_path / n) for n in ("bad.csv", "ragged.txt", "empty.txt"))
    open(bad, "w").write("x,y\n1,2\n3,oops\n4,5\n")
    open(ragged, "w").write("1 2\n3 4 5\n6 7\n")
    open(empty, "w").write("# nothing\n")
    with pytest.warns(UserWarning), pytest.raises(ValueError, match=r"bad\.csv, line 3: cannot read '3,oops'"):
        _read_points(bad, 2)
    with pytest.raises(ValueError, match=r"ragged\.txt, line 2: 3 columns where the rows above have 2"):
        _read_points(ragged, 2)
    with pytest.raises(ValueError, match="no rows of numbers"):
        _read_points(empty, 2)
    with pytest.raises(ValueError, match="1 columns, need at least 2"):
        _read_points(_file(tmp_path, "one.txt", PTS[:, :1]), 2)
    assert _main("--load-file", ragged, "-L", "10") == 2
    assert capsys.readouterr().err == f"ERROR: {ragged}, line 2: 3 columns where the rows above have 2\n"
    assert _main("--load-file", str(tmp_path / "none.txt"), "-L", "10") == 2
    assert capsys.readouterr().err.startswith("ERROR: no such file: ")


def test_column_layouts(tmp_path):
    ids, z = np.arange(30.0)[:, None], np.full((30, 1), 0.5)
    for cols in (np.hstack([ids, PTS]), np.hstack([PTS, z]), np.hstack([ids, PTS, z])):
        assert np.array_equal(_read_points(_file(tmp_path, "c.txt", cols), 2), PTS)
    p3 = np.hstack([PTS, z])
    for cols in (p3, np.hstack([ids, p3]), np.hstack([ids, p3, z])):
        assert np.array_equal(_read_points(_file(tmp_path, "c.txt", cols), 3), p3)


def test_loader_warns_when_it_guesses_the_box(tmp_path):
    with pytest.warns(UserWarning, match="no box_size given; using L = 10"):
        assert load_points_2d(_file(tmp_path, "p.txt"))[1] == 10.0
    with pytest.warns(UserWarning, match="no box_size given"):
        load_points_3d(_file(tmp_path, "q.txt", np.hstack([PTS, PTS[:, :1]])))


def test_version_and_mistyped_weight(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out == f"wndfc {wndfc.__version__}\n"
    with pytest.raises(SystemExit) as stop:
        cli.main(["--poisson", "50", "-L", "7", "--weight", "dual_dimond"])
    err = capsys.readouterr().err
    assert stop.value.code == 2 and "unknown weight 'dual_dimond'" in err and "dual_diamond_planar" in err


def test_result_records_the_package_version(tmp_path):
    out = str(tmp_path / "a.npz")
    assert _main("--poisson", "50", "-L", "7", "--out", out) == 0
    assert wndfc.load_result(out)["metadata"]["code_version"] == wndfc.__version__


def test_library_is_silent_on_standard_output(capsys):
    net, w, _ = wndfc.build_weighted_network(wndfc.poisson_3d(64, 4.0, seed=0), 4.0, "D",
                                             "dual_diamond_planar", dim=3)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
