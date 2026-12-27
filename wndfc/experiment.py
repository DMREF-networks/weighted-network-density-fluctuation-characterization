"""``wndfc run FILE [DIR]``: every calculation of an experiment file, each one the ordinary
command line, so each result is the file ``wndfc --poisson ...`` writes.

The file is a JSON object; a missing key takes its default (``wndfc run --help`` lists them):

  dim            2 or 3
  patterns       poi, url, hip (2D), load (the points of ``file``: one realisation)
  file, box      for load: a point file (text, CSV or .npy) and the side of its box
  n_side         n_side^dim points in a box of side n_side (unit number density);
                 50 in 2D, 12 in 3D
  url_a          displacement amplitude of url
  networks       D, V, G, C
  weights        weight tokens or the paper's symbols (V T D D2; theta = length_power)
  theta          exponent of length_power
  ensemble       realisations per pattern; realisation i uses seed + i
  seed
  kmax           largest wavenumber, in units of 1 / point spacing; 30 in 2D, 10 in 3D
  measurements   spectral (always computed), variance, autocovariance (2D)
  r_max          largest distance of the autocovariance, in point spacings (at most n_side / 4)

Results go to ``DIR`` (default ``outputs/<file name>``) in the ``--out-root`` layout, with
the experiment as run in ``experiment.json`` and, for the first seed of each 2D network,
its edges in ``networks/<tag>.npz`` (read by ``wndfc plot``).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import textwrap
import warnings

import numpy as np

from . import __main__ as cli
from . import __version__
from .loaders import _read_points
from .weight_names import resolve_weight

DEFAULTS = {"dim": 2, "patterns": ["poi", "url"], "n_side": 50, "url_a": 1.0, "networks": ["D"],
            "weights": ["length_power", "dual_diamond_planar"], "theta": 1.0, "ensemble": 3,
            "seed": 1, "kmax": 30.0, "measurements": ["spectral"], "r_max": 4.0, "file": "", "box": 0.0}
DEFAULTS_3D = {"n_side": 12, "kmax": 10.0}                 # the cost grows as n_side^6 and kmax^3 there
CHOICES = {"patterns": ("poi", "url", "hip", "load"), "networks": ("D", "V", "G", "C"),
           "measurements": ("spectral", "variance", "autocovariance")}


def pair_problem(dim: int, network: str, weight: str):
    """Why ``weight`` cannot be computed on ``network`` in ``dim`` dimensions, or None."""
    if weight == "d2_ring" and (dim, network) != (2, "D"):
        return f"weight d2_ring is defined on the 2D D network only, not {dim}D {network}"
    if weight == "dual_diamond_planar" and (dim, network) == (3, "G"):
        return "weight dual_diamond_planar is undefined on the 3D G network"
    return None


def _spacing(exp: dict) -> float:
    """The mean point spacing of the loaded file (the generated patterns have spacing 1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                        # each calculation reports the file's warnings
        n_points = len(_read_points(exp["file"], exp["dim"]))
    return float(exp["box"]) / n_points ** (1.0 / exp["dim"])


def load(source) -> dict:
    """The experiment of a JSON file (or of a dict), defaults filled in and weight names
    resolved.  A CLIError lists everything that is wrong with it."""
    given = source
    if not isinstance(source, dict):
        try:
            with open(source) as f:
                given = json.load(f)
        except (OSError, ValueError) as exc:
            raise cli.CLIError(f"ERROR: {source}: {exc}") from exc
    exp = {**DEFAULTS, **{k: v for k, v in given.items() if k != "wndfc"}}
    if exp["dim"] == 3:
        exp.update({k: v for k, v in DEFAULTS_3D.items() if k not in given})
    kinds = {list: (list, "list"), str: (str, "file name")}
    bad = [f"{k}: expected a {name}" for k, v in DEFAULTS.items()
           for kind, name in [kinds.get(type(v), ((int, float), "number"))] if not isinstance(exp[k], kind)]
    if bad:                                                    # the checks below need the right types
        raise cli.CLIError("ERROR: experiment: " + "; ".join(bad))
    bad = [f"unknown key {k!r}" for k in exp if k not in DEFAULTS]
    for key, allowed in CHOICES.items():
        bad += [f"{key}: {v!r} is not one of {' '.join(allowed)}" for v in exp[key] if v not in allowed]
    bad += [f"{key}: empty" for key in ("patterns", "networks", "weights") if not exp[key]]
    bad += [f"{key}: must be at least {low}" for key, low in (("n_side", 2), ("ensemble", 1))
            if int(exp[key]) < low]
    try:
        exp["weights"] = [resolve_weight(w) for w in exp["weights"]]
    except ValueError as exc:
        bad.append(str(exc))
    dim = exp["dim"]
    if dim not in (2, 3):
        bad.append("dim: 2 or 3")
    bad += [f"{name} is 2D only" for key, name in (("patterns", "hip"), ("measurements", "autocovariance"))
            if dim == 3 and name in exp[key]]
    bad += filter(None, (pair_problem(dim, t, w) for t, w in itertools.product(exp["networks"], exp["weights"])))
    if "load" in exp["patterns"] and not (exp["file"] and exp["box"] > 0):
        bad.append("load needs file (a point file) and box (the side of its box)")
    elif "load" in exp["patterns"] and not bad:
        exp["file"] = os.path.abspath(exp["file"])
        try:
            _spacing(exp)
        except (OSError, ValueError) as exc:
            bad.append(f"file: {exc}")
    if bad:
        raise cli.CLIError("ERROR: experiment: " + "; ".join(bad))
    return exp


def calculations(exp: dict) -> list:
    """The command-line arguments of each calculation: pattern x network x weight x seed."""
    dim, n = exp["dim"], int(exp["n_side"])
    source = {"poi": ["--poisson", str(n ** dim)], "hip": ["--hip", str(n ** dim)],
              "url": ["--url", str(n), "--url-a", str(exp["url_a"])], "load": ["--load-file", exp["file"]]}
    form = {p: (n, 1.0, int(exp["ensemble"])) for p in source}        # box side, point spacing, realisations
    if "load" in exp["patterns"]:
        form["load"] = (exp["box"], _spacing(exp), 1)
    out = []
    for p, t, w in itertools.product(exp["patterns"], exp["networks"], exp["weights"]):
        side, spacing, seeds = form[p]
        extra = ["--with-direct-sigma2"] if "variance" in exp["measurements"] else []
        if "autocovariance" in exp["measurements"]:
            extra += ["--save-h-ell", "--h-ell-r-max", str(min(exp["r_max"] * spacing, side / 4))]
        out += [[*source[p], "-L", str(side), "--dim", str(dim), "--ntype", t, "--weight", w,
                 "--theta", str(exp["theta"]), "--kmax", str(exp["kmax"] / spacing),
                 "--seed", str(exp["seed"] + i), *extra] for i in range(seeds)]
    return out


def _save_network(args, state):
    """The edges of a 2D network and their per-length weights, as ``networks/<tag>.npz``."""
    net, (root, tag) = state.net, os.path.split(os.path.dirname(state.out))
    os.makedirs(os.path.join(root, "networks"), exist_ok=True)
    np.savez(os.path.join(root, "networks", f"{tag}.npz"), v1=net.edges_v1, v2=net.edges_v2,
             w=state.w / net.edges_lengths, L=float(net.L), n_points=len(state.src.points))


def summary(exp: dict) -> str:
    sizes = " x ".join(f"{len(exp[key])} {key}" for key in ("patterns", "networks", "weights"))
    seeds = f"{exp['ensemble']} seeds" + (" (the file once)" if "load" in exp["patterns"] else "")
    if exp["patterns"] == ["load"]:
        seeds = "1 realisation"
    return f"{len(calculations(exp))} calculations: {sizes} x {seeds}"


def run(exp: dict, out: str) -> int:
    """Run ``exp`` (from ``load``) into the directory ``out``; the first failing status, or 0."""
    calcs = calculations(exp)
    print(f"{summary(exp)}.  Output directory: {out}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "experiment.json"), "w") as f:
        json.dump({**exp, "wndfc": __version__}, f, indent=2)
    for i, argv in enumerate(calcs, 1):
        print(f"[{i}/{len(calcs)}]")
        args = cli.build_parser().parse_args([*argv, "--out-root", out])
        first = exp["dim"] == 2 and args.seed == exp["seed"]
        status = cli.run(args, after_save=_save_network if first else None)
        if status:
            return status
    return 0


def main(argv) -> int:
    defaults = textwrap.fill(json.dumps(DEFAULTS), 96, initial_indent="  ", subsequent_indent="  ")
    p = argparse.ArgumentParser(prog="wndfc run", description="Run the calculations of an experiment file.",
                                epilog=f"{__doc__.split(chr(10) * 2, 1)[1]}\nDefaults (2D):\n{defaults}",
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("file", help="experiment file (JSON)")
    p.add_argument("out", nargs="?", default=None, help="output directory (default outputs/<file name>)")
    a = p.parse_args(argv)
    return run(load(a.file), a.out or os.path.join("outputs", os.path.splitext(os.path.basename(a.file))[0]))
