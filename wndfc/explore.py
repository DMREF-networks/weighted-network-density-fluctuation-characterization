"""``wndfc explore``: questions on the terminal that make an experiment, run it and draw it.

Enter accepts the value in brackets.  The experiment is saved with its results, so
``wndfc run DIR/experiment.json`` repeats it and ``wndfc plot DIR`` redraws it.
"""
from __future__ import annotations

import argparse
import os

from . import __version__, experiment
from .__main__ import CLIError
from .weight_names import SCHEME

NETWORKS = {"D": "Delaunay", "V": "Voronoi", "G": "Gabriel", "C": "Centroidal"}
WEIGHTS = {"theta": "Edge Power-law", "V": "Vertex-Voronoi", "T": "Midpoint-Voronoi",
           "D": "Network-Geometry", "D2": "Moment-Matched"}
MEASUREMENTS = {"spectral": "spectral density", "variance": "variance in windows of radius R",
                "autocovariance": "autocovariance (2D)"}
COMPARE = {"weight": "one curve per weight; a chart per point pattern and network",
           "pattern": "one curve per point pattern; a chart per weight and network",
           "network": "one curve per network; a chart per point pattern and weight",
           "none": "no figure"}
TOKEN = {symbol: token for token, symbol in SCHEME.items()}


def ask(text: str, default, convert=str, valid=lambda value: True):
    """One answer, converted; the default on Enter; asked again until it is understood."""
    while True:
        raw = input(f"   {text} [{default}] > ").strip()
        try:
            value = convert(raw or str(default))
            if valid(value):
                return value
        except (ValueError, KeyError):
            pass
        print("   not understood; Enter keeps the value in brackets")


def choose(title: str, options: dict, default: str) -> list:
    """Several keys of ``options``, typed with spaces between them (case ignored)."""
    print(f"\n{title}")
    for key, text in options.items():
        print(f"   {key:<{max(map(len, options))}}  {text}")
    keys = {key.lower(): key for key in options}

    def picked(answer):
        return list(dict.fromkeys(keys[x] for x in answer.replace(",", " ").lower().split()))
    return ask("one or more", default, picked, valid=bool)


def questions():
    """Ask for an experiment: ``(experiment, output directory, comparisons to draw, draw networks)``."""
    print(f"wndfc {__version__}: interactive exploration.  Enter accepts the value in brackets.")
    dim = ask("Dimension", 2, int, lambda d: d in (2, 3))
    patterns = [("Poisson", ["poi"]), ("Uniformly randomized lattice (URL)", ["url"]),
                ("Hyperplane intersection process (HIP)", ["hip"]),
                ("Load coordinates from a file", ["load"]), ("Poisson and URL, compared", ["poi", "url"])]
    if dim == 3:
        del patterns[2]
    print("\n1. Point pattern")
    for i, (text, _) in enumerate(patterns, 1):
        print(f"   [{i}] {text}")
    number = ask("number", len(patterns), int, lambda i: 1 <= i <= len(patterns))
    exp = {"dim": dim, "patterns": patterns[number - 1][1]}

    print("\n2. Configuration")
    default = {**experiment.DEFAULTS, **(experiment.DEFAULTS_3D if dim == 3 else {})}
    if exp["patterns"] == ["load"]:
        exp["file"] = ask("Point file (text, CSV or .npy)", "", str, os.path.isfile)
        exp["box"] = ask("Side of its box", "", float, lambda side: side > 0)
    else:
        exp["n_side"] = ask("Points per side", default["n_side"], int, lambda n: n >= 2)
        if "url" in exp["patterns"]:
            exp["url_a"] = ask("URL displacement a", default["url_a"], float, lambda a: a >= 0)
        exp["ensemble"] = ask("Realisations per pattern", default["ensemble"], int, lambda n: n >= 1)
        exp["seed"] = ask("First random seed", default["seed"], int)
    exp["kmax"] = ask("Largest wavenumber kmax, in units of 1 / point spacing", default["kmax"], float,
                      lambda k: k > 0)

    exp["networks"] = choose("3. Networks", NETWORKS, "D")
    fits = {w: text for w, text in WEIGHTS.items()
            if not any(experiment.pair_problem(dim, t, TOKEN[w]) for t in exp["networks"])}
    left_out = [w for w in WEIGHTS if w not in fits]
    if left_out:
        print(f"\n   (not defined on every network chosen, left out: {' '.join(left_out)})")
    exp["weights"] = [TOKEN[w] for w in choose("4. Edge weights", fits, "theta D" if "D" in fits else "theta")]
    if "length_power" in exp["weights"]:
        exp["theta"] = ask("Exponent of the edge length", default["theta"], float)
    measures = {m: text for m, text in MEASUREMENTS.items() if dim == 2 or m != "autocovariance"}
    exp["measurements"] = choose("5. Measurements", measures, "spectral")

    def yes(text):
        return ask(f"{text} (y/n)", "y", str.lower, lambda a: a in ("y", "n")) == "y"
    compare = [c for c in choose("6. Output: curves on the same chart", COMPARE, "weight") if c != "none"]
    networks = dim == 2 and bool(compare) and yes("Draw the networks")
    n = 1
    while os.path.exists(os.path.join("outputs", f"exploration_{n:03d}")):
        n += 1
    out = ask("Output directory", os.path.join("outputs", f"exploration_{n:03d}"))
    exp = experiment.load(exp)
    print(f"\n   {experiment.summary(exp)}")
    if not yes("Proceed"):
        return None
    return exp, out, compare, networks


def main(argv) -> int:
    argparse.ArgumentParser(prog="wndfc explore", description=__doc__.split("\n\n")[0],
                            epilog=__doc__.split("\n\n", 1)[1],
                            formatter_class=argparse.RawTextHelpFormatter).parse_args(argv)
    try:
        answers = questions()
    except EOFError as exc:
        print()
        raise CLIError("ERROR: wndfc explore asks its questions on a terminal; without one, write an "
                       "experiment file and use wndfc run (wndfc run --help)") from exc
    if answers is None:
        return 0
    exp, out, compare, networks = answers
    status = experiment.run(exp, out)
    if status or not compare:
        return status
    from . import plotting
    return plotting.main([out, "--compare", *compare, *([] if networks else ["--no-networks"])])
