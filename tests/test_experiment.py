"""``wndfc run`` and ``wndfc plot``.

  file     defaults filled in, the paper's symbols accepted; every mistake listed at once
  run      pattern x network x weight x seed calculations; each file equals, array for
           array, the one the same command line writes; the network of the first seed
  plot     ensemble curves on the paper's axes (2D and 3D); one image per measurement in
           each comparison; matplotlib is loaded by the plot command only
  command  ``run`` and ``plot`` as the first argument; a mistake is one line, status 2
  explore  the answers become the experiment, which is run and drawn
  file     a point file as the pattern: one realisation, kmax and r_max in its point spacings
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.environ.get("WNDFC_TEST_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wndfc                                                              # noqa: E402
from wndfc import __main__ as cli                                         # noqa: E402
from wndfc import experiment                                              # noqa: E402

TINY = {"n_side": 6, "ensemble": 2, "kmax": 3.0, "seed": 4, "networks": ["D", "V"],
        "weights": ["theta", "D"], "measurements": ["spectral", "variance", "autocovariance"]}


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """The directory of TINY, run once."""
    out = str(tmp_path_factory.mktemp("exp") / "out")
    assert experiment.run(experiment.load(TINY), out) == 0
    return out


def _file(out, tag, seed):
    return os.path.join(out, tag, f"{tag}_seed{seed}.npz")


# ---- the experiment file ----------------------------------------------------------------

def test_defaults_and_symbols():
    exp = experiment.load({})
    assert exp == experiment.DEFAULTS and exp is not experiment.DEFAULTS
    assert experiment.load({"dim": 3}) == {**exp, "dim": 3, "n_side": 12, "kmax": 10.0}
    assert experiment.load({"dim": 3, "kmax": 20})["kmax"] == 20
    assert experiment.load(TINY)["weights"] == ["length_power", "dual_diamond_planar"]
    assert experiment.load({"wndfc": "4.8.0"}) == experiment.DEFAULTS      # a saved experiment.json reads back


def test_every_mistake_is_listed():
    with pytest.raises(cli.CLIError) as err:
        experiment.load({"dim": 3, "patterns": ["hip", "glass"], "networks": ["G"], "weights": ["D", "D2"],
                         "ensemble": 0, "kmaxx": 5})
    msg = err.value.message
    for part in ("unknown key 'kmaxx'", "'glass' is not one of poi url hip", "hip is 2D only",
                 "ensemble: must be at least 1", "undefined on the 3D G network", "d2_ring is defined on the 2D D"):
        assert part in msg
    with pytest.raises(cli.CLIError, match="unknown weight .lenght_power.; expected one of"):
        experiment.load({"weights": ["lenght_power"]})


def test_calculations():
    calcs = experiment.calculations(experiment.load(TINY))
    assert len(calcs) == 2 * 2 * 2 * 2
    assert calcs[0] == ["--poisson", "36", "-L", "6", "--dim", "2", "--ntype", "D", "--weight", "length_power",
                        "--theta", "1.0", "--kmax", "3.0", "--seed", "4", "--with-direct-sigma2", "--save-h-ell",
                        "--h-ell-r-max", "1.5"]
    assert calcs[-1][:4] == ["--url", "6", "--url-a", "1.0"] and calcs[-1][calcs[-1].index("--seed") + 1] == "5"
    assert experiment.calculations(experiment.load({"dim": 3, "n_side": 4}))[0][:2] == ["--poisson", "64"]


# ---- wndfc run --------------------------------------------------------------------------

def test_run_writes_the_out_root_layout(ran):
    tags = sorted(wndfc.dir_tag(t, p, w, 1.0) for t in "DV" for p in ("poi", "url")
                  for w in ("length_power", "dual_diamond_planar"))
    assert sorted(name for name in os.listdir(ran) if os.path.isdir(os.path.join(ran, name))) == [*tags, "networks"]
    assert sorted(os.listdir(os.path.join(ran, "networks"))) == [f"{tag}.npz" for tag in tags]
    for tag in tags:                                                     # result files only: figure scripts glob these
        assert sorted(os.listdir(os.path.join(ran, tag))) == [f"{tag}_seed4.npz", f"{tag}_seed5.npz"]
    with open(os.path.join(ran, "experiment.json")) as f:
        saved = json.load(f)
    assert saved.pop("wndfc") == wndfc.__version__ and saved == experiment.load(TINY)


def test_run_equals_the_command_line(ran, tmp_path):
    hand = str(tmp_path / "hand.npz")
    argv = ("--url 6 --url-a 1.0 -L 6 --dim 2 --ntype V --weight dual_diamond_planar --kmax 3.0 --seed 5 "
            "--with-direct-sigma2 --save-h-ell --h-ell-r-max 1.5").split()
    assert cli.main([*argv, "--out", hand]) == 0
    a, b = np.load(_file(ran, "V_url_dual_diamond_planar", 5)), np.load(hand)
    assert sorted(a.files) == sorted(b.files)
    for key in a.files:
        assert np.array_equal(a[key], b[key]), key


def test_saved_network(ran):
    z = np.load(os.path.join(ran, "networks", "D_poi_length_power_th1.npz"))
    r = wndfc.load_result(_file(ran, "D_poi_length_power_th1", 4))
    assert z["v1"].shape == z["v2"].shape == (r["metadata"]["N_ell"], 2)
    assert float(z["L"]) == 6.0 and int(z["n_points"]) == 36
    np.testing.assert_allclose(z["w"], 1.0)                              # theta = 1: unit weight per length


# ---- wndfc plot -------------------------------------------------------------------------

def test_groups_in_the_papers_order(ran):
    from wndfc import plotting
    found = plotting.groups(ran, "spectral")
    assert all(len(rs) == 2 for rs in found.values())
    assert list(found)[:4] == [("poi", "D", "theta", 1.0), ("poi", "D", "D", None),
                               ("poi", "V", "theta", 1.0), ("poi", "V", "D", None)]
    assert [key[0] for key in found] == ["poi"] * 4 + ["url"] * 4
    assert plotting.groups(ran, "variance").keys() == found.keys()


def test_curves_on_the_papers_axes(ran, tmp_path):
    from wndfc import plotting
    rs = [wndfc.load_result(_file(ran, "D_url_dual_diamond_planar", 4))]
    m = rs[0]["metadata"]
    lam, w2l = m["N_ell"] / m["V"], m["sum_w2l"] / m["N_ell"]
    (x, ys, _, _), = plotting.curves(rs, "spectral")
    ax, ay = wndfc.axes(m, rs[0]["k"], rs[0]["chi_ell"])
    assert np.array_equal(x, ax) and np.array_equal(ys[0], ay)
    (x, direct, style, _), (_, spectral, _, _) = plotting.curves(rs, "variance")
    assert style == "o"
    np.testing.assert_allclose(x, rs[0]["sigma2_R"] * lam ** 0.5, rtol=1e-14)
    np.testing.assert_allclose(direct[0], rs[0]["sigma2_direct"] * lam ** 0.5 / w2l, rtol=1e-14)
    np.testing.assert_allclose(spectral[0], rs[0]["sigma2_spectral"] * lam ** 0.5 / w2l, rtol=1e-14)
    (x, total, _, _), (_, distinct, _, _) = plotting.curves(rs, "autocovariance")
    c = wndfc.real_space_curves(wndfc.deposits_from_npz(rs[0]), m["V"], m["rho_w_emp"])
    np.testing.assert_allclose(x, c.r * lam ** 0.5, rtol=1e-14)
    np.testing.assert_allclose(total[0] - distinct[0], m["rho_w_emp"] ** 2 * c.f_self / (lam ** 1.5 * w2l), rtol=1e-9)

    out = str(tmp_path / "v3.npz")                                       # 3D: lambda^(1/3) and K_3 = pi / 2
    assert cli.main(["--poisson", "64", "-L", "4", "--dim", "3", "--ntype", "D", "--kmax", "3", "--seed", "0",
                     "--with-direct-sigma2", "--sigma2-n-windows", "200", "--sigma2-n-R", "5", "--out", out]) == 0
    r = wndfc.load_result(out)
    m = r["metadata"]
    lam, w2l = m["N_ell"] / m["V"], m["sum_w2l"] / m["N_ell"]
    (x, direct, _, _), _ = plotting.curves([r], "variance")
    np.testing.assert_allclose(x, r["sigma2_R"] * lam ** (1 / 3), rtol=1e-14)
    np.testing.assert_allclose(direct[0], r["sigma2_direct"] * lam ** (1 / 3) / (np.pi / 2 * w2l), rtol=1e-14)


def test_plot_writes_one_image_per_measurement(ran, capsys):
    pytest.importorskip("matplotlib")
    assert cli.main(["plot", ran]) == 0                                  # the default: weights compared
    assert cli.main(["plot", ran, "--compare", "pattern", "network", "--no-networks"]) == 0
    for by in ("weight", "pattern", "network"):
        for measure in ("spectral", "variance", "autocovariance"):
            assert os.path.getsize(os.path.join(ran, f"{measure}_compare_{by}.png")) > 10_000
    assert capsys.readouterr().out.count("saved:") == 9


def test_plot_without_saved_networks(ran, tmp_path):
    pytest.importorskip("matplotlib")
    from wndfc import plotting
    out = str(tmp_path / "root")                                         # a plain --out-root directory
    assert cli.main(["--poisson", "36", "-L", "6", "--kmax", "3", "--seed", "1", "--out-root", out]) == 0
    for by in ("weight", "pattern", "network"):
        fig = plotting.figure(out, "spectral", by)
        assert len(fig.axes) == 1 and fig.axes[0].get_xscale() == "log"
    assert plotting.figure(out, "variance") is None


# ---- the command ------------------------------------------------------------------------

def test_mistakes_are_one_line(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"patterns": ["glass"]}')
    for argv, text in ((["run", str(tmp_path / "missing.json")], "missing.json"),
                       (["run", str(bad)], "'glass' is not one of"),
                       (["plot", str(tmp_path)], "no result files under"
                       if importlib.util.find_spec("matplotlib") else "needs matplotlib")):
        assert cli.main(argv) == 2
        err = capsys.readouterr().err
        assert text in err and err.startswith("ERROR:") and err.count("\n") == 1


def test_module_entry_point_and_lazy_matplotlib(tmp_path):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (ROOT if os.path.isdir(ROOT) else "",
                                                                    os.environ.get("PYTHONPATH", "")) if p)}
    done = subprocess.run([sys.executable, "-m", "wndfc", "run", str(tmp_path / "missing.json")],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 2 and done.stderr.startswith("ERROR:") and "Traceback" not in done.stderr
    code = "import sys, wndfc, wndfc.experiment, wndfc.__main__; sys.exit('matplotlib' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


# ---- wndfc explore ----------------------------------------------------------------------

def _answer(monkeypatch, answers):
    answers = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))


def test_explore_asks_runs_and_draws(tmp_path, monkeypatch, capsys):
    out = str(tmp_path / "out")
    drawn = importlib.util.find_spec("matplotlib") is not None
    _answer(monkeypatch, ["", "1", "6", "2", "", "3",                    # 2D, Poisson, 6 a side, 2 seeds, kmax 3
                          "d v", "theta d2", "theta d", "", "",          # D2 is not offered with V: asked again
                          *(["weight network", "n"] if drawn else ["none"]), out, ""])
    assert cli.main(["explore"]) == 0
    text = capsys.readouterr().out
    assert "left out: D2" in text and text.count("not understood") == 1
    assert "8 calculations: 1 patterns x 2 networks x 2 weights x 2 seeds" in text
    with open(os.path.join(out, "experiment.json")) as f:
        saved = json.load(f)
    assert saved.pop("wndfc") == wndfc.__version__
    assert saved == experiment.load({"patterns": ["poi"], "n_side": 6, "ensemble": 2, "kmax": 3.0,
                                     "networks": ["D", "V"], "weights": ["theta", "D"]})
    assert os.path.exists(_file(out, "V_poi_dual_diamond_planar", 2))
    for by in ("weight", "network"):
        assert os.path.exists(os.path.join(out, f"spectral_compare_{by}.png")) == drawn


def test_explore_declined_or_without_a_terminal(tmp_path, monkeypatch, capsys):
    out = str(tmp_path / "out")
    _answer(monkeypatch, ["3", "", "4", *[""] * 8, "none", out, "n"])     # 3D, every default, then "n"
    assert cli.main(["explore"]) == 0 and not os.path.exists(out)
    assert "12 calculations: 2 patterns x 1 networks x 2 weights x 3 seeds" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(EOFError()))
    assert cli.main(["explore"]) == 2
    assert "wndfc run" in capsys.readouterr().err


# ---- a point file as the pattern --------------------------------------------------------

def _points(tmp_path):
    """36 points in a box of side 12 (point spacing 2), comma separated with a header row."""
    path = str(tmp_path / "points.csv")
    np.savetxt(path, np.random.default_rng(3).uniform(0.0, 12.0, size=(36, 2)), delimiter=",", header="x,y",
               comments="")
    return path


def test_point_file_runs_once_in_its_own_spacing(tmp_path, capsys):
    path, out = _points(tmp_path), str(tmp_path / "out")
    exp = experiment.load({"patterns": ["load"], "file": path, "box": 12.0, "kmax": 3.0, "ensemble": 5,
                           "weights": ["theta"], "measurements": ["spectral", "autocovariance"]})
    assert exp["file"] == os.path.abspath(path)
    argv, = experiment.calculations(exp)                                # one realisation, whatever the ensemble
    assert argv == ["--load-file", exp["file"], "-L", "12.0", "--dim", "2", "--ntype", "D", "--weight",
                    "length_power", "--theta", "1.0", "--kmax", "1.5", "--seed", "1", "--save-h-ell",
                    "--h-ell-r-max", "3.0"]
    assert experiment.summary(exp) == "1 calculations: 1 patterns x 1 networks x 1 weights x 1 realisation"
    assert "x 5 seeds (the file once)" in experiment.summary({**exp, "patterns": ["poi", "load"]})
    assert experiment.run(exp, out) == 0
    assert "skipped header row" in capsys.readouterr().err               # the command's own WARN line
    hand = str(tmp_path / "hand.npz")
    assert cli.main([*argv, "--out", hand]) == 0
    a, b = np.load(_file(out, "D_load_length_power_th1", 1)), np.load(hand)
    assert all(np.array_equal(a[key], b[key]) for key in a.files) and sorted(a.files) == sorted(b.files)
    z = np.load(os.path.join(out, "networks", "D_load_length_power_th1.npz"))
    assert int(z["n_points"]) == 36 and float(z["L"]) == 12.0
    if importlib.util.find_spec("matplotlib"):
        assert cli.main(["plot", out]) == 0
        assert os.path.exists(os.path.join(out, "spectral_compare_weight.png"))


def test_point_file_mistakes(tmp_path):
    path = _points(tmp_path)
    for given, text in (({"patterns": ["load"]}, "load needs file"),
                        ({"patterns": ["load"], "file": path}, "load needs file"),
                        ({"patterns": ["poi", "load"], "file": str(tmp_path / "none.csv"), "box": 12.0}, "no such file"),
                        ({"patterns": ["load"], "file": path, "box": 12.0, "dim": 3}, "columns"),
                        ({"file": 3}, "file: expected a file name")):
        with pytest.raises(cli.CLIError, match=text):
            experiment.load(given)
    assert cli.main(["run", os.path.join(os.path.dirname(path), "none.json")]) == 2


def test_explore_with_a_point_file(tmp_path, monkeypatch, capsys):
    path, out = _points(tmp_path), str(tmp_path / "out")
    _answer(monkeypatch, ["", "4", "nowhere.csv", path, "12", "3", "", "theta", "", "", "none", out, ""])
    assert cli.main(["explore"]) == 0
    assert "1 calculations: 1 patterns x 1 networks x 1 weights" in capsys.readouterr().out
    assert os.path.exists(_file(out, "D_load_length_power_th1", 1))
