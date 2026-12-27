"""``wndfc plot DIR [--by pattern|weight] [--no-networks]``: the results under a directory in the
``--out-root`` layout, averaged over seeds on the paper's scaled axes.  It reads saved
files only, and matplotlib is imported here and nowhere else in the package.

  --by pattern   one column per point pattern: its network on top, a curve per weight below
  --by weight    one row per point pattern: a network panel per weight, edge widths following
                 the weight, and a chart with a curve per weight

One image per measurement found in the files (spectral, variance, autocovariance), written
to ``DIR/<measurement>_by_<layout>.png``.  A band of one standard error is drawn from three
seeds on.  Network panels need the ``networks/`` files that ``wndfc run`` writes (2D).

In the variance image, markers (direct) are sampled windows and lines (spectral)
are the integral of the binned spectrum. Lines from the spectral approach can
sit below the sampled markers, depending on two settings:

  kmax       Modes above kmax are missing from the surface term of the variance
             (the part that grows like the window's boundary). A hyperuniform
             network has only that term, so its line is lower by a constant
             fraction at every R; otherwise the gap is largest at the smallest R
             and fades as R grows. Raise kmax to close the gap.
  box size   The volume term (the part that grows like the window's area or
             volume) comes from the few lowest modes, which the binned spectrum
             resolves poorly. A non-hyperuniform network's line therefore falls
             away as R approaches a quarter of the box; a larger box closes the
             gap at a given R. Hyperuniform networks have no volume term and are
             not affected.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

from .__main__ import CLIError
from .h_ell import deposits_from_npz, real_space_curves
from .io import load_result
from .norms import C_D, axes
from .weight_names import SCHEME

PATTERN = {"poi": "Poisson", "url": "URL", "hip": "HIP", "load": "Loaded", "packing": "Packing"}
SYMBOL = {"V": r"$\mathcal{V}$", "T": r"$\mathcal{T}$", "D": r"$\mathcal{D}$", "D2": r"$\mathcal{D}_2$"}
COLORS = ("#12559A", "#C44716", "#DE9800", "#A274CB", "#2E8B57", "#CE0043", "#5B6770", "#00A3A3")
NEEDS = {"spectral": "chi_ell", "variance": "sigma2_direct", "autocovariance": "h_ell_self"}
YSCALE = {"spectral": "log", "variance": "log", "autocovariance": "linear"}


def _labels(measure: str, d: int):
    """(x label, y label) of a measurement in ``d`` dimensions."""
    p, w2l = f"1/{d}", r"\langle w^2\ell\rangle"
    if measure == "spectral":
        q, K = ("1/2", "") if d == 2 else ("2/3", r"(\pi/2)\,")
        return (rf"$k / (2\pi\,\lambda_\ell^{{{p}}})$",
                rf"$\tilde\chi_{{_{{\ell,w}}}}(k) / ({K}\lambda_\ell^{{{q}}}\,{w2l})$")
    if measure == "variance":
        return (rf"$R\,\lambda_\ell^{{{p}}}$", rf"$\sigma^2_{{_{{\ell,w}}}}(R)\,\lambda_\ell^{{{p}}} / "
                + (w2l if d == 2 else rf"((\pi/2)\,{w2l})") + "$")
    return (r"$r\,\lambda_\ell^{1/2}$", r"$\chi_{_{\ell,w}}(r) / (\lambda_\ell^{3/2}\,\langle w^2\ell\rangle)$")


def groups(directory: str, measure: str) -> dict:
    """``{(pattern, network, scheme, theta): [results]}`` of the result files under
    ``directory`` that hold ``measure``, patterns and weights in the paper's order; each
    result also carries the file of its network (written by ``wndfc run``) as ``network``."""
    def rank(names, name):
        return names.index(name) if name in names else len(names)
    out: dict = {}
    for path in sorted(glob.glob(os.path.join(directory, "*", "*_seed*.npz"))):
        r = load_result(path)
        if NEEDS[measure] in r:
            m = r["metadata"]
            r["network"] = os.path.join(directory, "networks", os.path.basename(os.path.dirname(path)) + ".npz")
            out.setdefault((m["gen"], m["tess"], m["scheme"], m["theta"]), []).append(r)
    return dict(sorted(out.items(), key=lambda kv: (rank(list(PATTERN), kv[0][0]), kv[0][1],
                                                    rank(list(SCHEME.values()), kv[0][2]), kv[0][3] or 0.0)))


def curves(rs: list, measure: str) -> list:
    """``[(x, ys, style, name)]`` for a set of runs: ``ys`` has one row per run, on the scaled
    axes; style ``o`` is drawn as markers; ``name`` tells the curves of one measurement apart."""
    meta = dict(rs[0]["metadata"])
    for key in ("N_ell", "sum_w2l", "sum_w2l_kmax"):          # the stored sums, as ensemble means
        meta[key] = np.mean([r["metadata"][key] for r in rs])
    d = int(meta["d"])
    lam, w2l = meta["N_ell"] / meta["V"], meta["sum_w2l"] / meta["N_ell"]
    if measure == "spectral":
        n = min(r["k"].size for r in rs)
        x = axes(meta, rs[0]["k"][:n], rs[0]["chi_ell"][:n])[0]
        return [(x, np.array([axes(meta, r["k"][:n], r["chi_ell"][:n])[1] for r in rs]), "-", "")]
    if measure == "variance":
        s = lam ** (1.0 / d)
        x, unit = rs[0]["sigma2_R"] * s, s / (C_D[d] * w2l)
        return [(x, np.array([r["sigma2_direct"] for r in rs]) * unit, "o", "sampled windows"),
                (x, np.array([r["sigma2_spectral"] for r in rs]) * unit, "-", "from the spectrum")]
    total, distinct = [], []
    for r in rs:                                               # each run in its own units, as the paper's figure
        m = r["metadata"]
        c = real_space_curves(deposits_from_npz(r), m["V"], m["rho_w_emp"])
        unit = m["rho_w_emp"] ** 2 / ((m["N_ell"] / m["V"]) ** 1.5 * m["sum_w2l"] / m["N_ell"])
        total.append(c.h_total * unit)
        distinct.append(c.h_dist * unit)
    x = c.r * np.sqrt(lam)
    return [(x, np.array(total), "-", "total"), (x, np.array(distinct), "--", "distinct")]


def _chart(ax, series: list, measure: str, d: int, legend: bool = True):
    """Draw ``[(results, colour, label)]`` on one axis: a colour per label, and a line style
    per curve name where a measurement has several."""
    low, named = 0.0, {}
    for rs, color, label in series:
        for x, ys, style, name in curves(rs, measure):
            y = ys.mean(axis=0)
            look = dict(ls="", marker="o", ms=3.5, mfc="none") if style == "o" else dict(ls=style, lw=1.8)
            ax.plot(x, y, color=color, label=label, **look)
            label = None                                       # one legend entry per colour
            if style != "o" and len(ys) >= 3:
                err = ys.std(axis=0, ddof=1) / np.sqrt(len(ys))
                ax.fill_between(x, y - err, y + err, color=color, alpha=0.2, lw=0)
            low = min(low, float(y.min()))
            if name:
                named[name] = look
    for name, look in named.items():
        ax.plot([], [], color="0.35", label=name, **look)
    ax.set(xscale="log", yscale=YSCALE[measure], xlabel=_labels(measure, d)[0])
    if measure == "autocovariance":
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.set_ylim(1.4 * low, -2.0 * low if low < 0 else None)
    if legend:
        ax.legend(frameon=False, loc="upper right" if measure == "autocovariance" else "best")
    ax.grid(color="#E1E6EC", lw=0.6)
    ax.spines[["right", "top"]].set_visible(False)


def _network(ax, path: str, color: str, by_weight: bool):
    """Draw the saved network ``path`` in a window about 8 point spacings wide; edge widths
    follow the per-length weight when ``by_weight``."""
    from matplotlib.collections import LineCollection
    ax.set(xticks=[], yticks=[], aspect="equal")
    if not os.path.exists(path):
        return
    z = np.load(path)
    L = float(z["L"])
    side = min(L, 8.0 * L / np.sqrt(float(z["n_points"])))
    width = 1.6 * np.abs(z["w"]) / np.abs(z["w"]).mean() if by_weight else 0.8
    segments = np.stack([z["v1"], z["v2"]], axis=1)
    for dx in (-L, 0.0, L):                                    # with the images of edges that cross the box
        for dy in (-L, 0.0, L):
            ax.add_collection(LineCollection(segments + (dx, dy), colors=color, linewidths=width,
                                             capstyle="round"))
    ax.set(xlim=(0.5 * (L - side), 0.5 * (L + side)), ylim=(0.5 * (L - side), 0.5 * (L + side)))


def figure(directory: str, measure: str, by: str = "pattern", networks: bool = True):
    """The figure of one measurement, or None when no file under ``directory`` holds it;
    the charts alone with ``networks=False``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    found = groups(directory, measure)
    if not found:
        return None
    patterns = list(dict.fromkeys(key[0] for key in found))
    kinds = list(dict.fromkeys(key[1:] for key in found))      # (network, scheme, theta), in file order
    several = len({kind[0] for kind in kinds}) > 1
    color = {kind: COLORS[i % len(COLORS)] for i, kind in enumerate(kinds)}
    label = {kind: (kind[0] + " " if several else "")
             + (rf"$\zeta = {kind[2]:g}$" if kind[1] == "theta" else SYMBOL.get(kind[1], kind[1]))
             for kind in kinds}
    d = int(next(iter(found.values()))[0]["metadata"]["d"])
    network = {key: rs[0]["network"] for key, rs in found.items()}

    def series(pattern):
        return [(found[(pattern, *kind)], color[kind], label[kind]) for kind in kinds if (pattern, *kind) in found]

    drawn = networks and d == 2 and any(os.path.exists(path) for path in network.values())
    if by == "pattern":
        rows = 2 if drawn else 1
        fig, axs = plt.subplots(rows, len(patterns), figsize=(4.6 * len(patterns), 4.2 * rows), squeeze=False,
                                layout="constrained")
        for j, pattern in enumerate(patterns):
            if drawn:
                first = next(key for key in found if key[0] == pattern)
                _network(axs[0, j], network[first], "0.25", False)
            axs[0, j].set_title(PATTERN.get(pattern, pattern), fontsize=14)
            _chart(axs[-1, j], series(pattern), measure, d, legend=j == len(patterns) - 1)
        limits = [ax.get_ylim() for ax in axs[-1]]
        for ax in axs[-1]:                                     # one y range for the row
            ax.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
            ax.tick_params(labelleft=ax is axs[-1, 0])
        axs[-1, 0].set_ylabel(_labels(measure, d)[1])
    else:
        shown = [kind for kind in kinds if kind[0] == kinds[0][0]] if drawn else []
        fig, axs = plt.subplots(len(patterns), len(shown) + 1, squeeze=False, layout="constrained",
                                figsize=(3.6 * len(shown) + 5.4, 3.9 * len(patterns)),
                                width_ratios=[1] * len(shown) + [1.5])
        for i, pattern in enumerate(patterns):
            for j, kind in enumerate(shown):
                if (pattern, *kind) in network:
                    _network(axs[i, j], network[(pattern, *kind)], color[kind], True)
                axs[i, j].set_title(label[kind], color=color[kind], fontsize=14)
            _chart(axs[i, -1], series(pattern), measure, d)
            axs[i, -1].set_ylabel(_labels(measure, d)[1])
            axs[i, -1].set_title(PATTERN.get(pattern, pattern), fontsize=14)
    return fig


def main(argv) -> int:
    p = argparse.ArgumentParser(prog="wndfc plot", description="Plot the results under a directory.",
                                epilog=__doc__.split("\n\n", 1)[1], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("directory", help="a directory written by wndfc run, or by wndfc --out-root")
    p.add_argument("--by", choices=["pattern", "weight"], default="pattern")
    p.add_argument("--no-networks", action="store_true", help="the charts alone")
    a = p.parse_args(argv)
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise CLIError('ERROR: wndfc plot needs matplotlib: pip install "wndfc[plot]"') from exc
    saved = 0
    for measure in NEEDS:
        fig = figure(a.directory, measure, a.by, not a.no_networks)
        if fig is not None:
            out = os.path.join(a.directory, f"{measure}_by_{a.by}.png")
            fig.savefig(out, dpi=180, facecolor="white")
            print(f"saved: {out}")
            saved += 1
    if not saved:
        raise CLIError(f"ERROR: no result files under {a.directory} (expected <dir>/<tag>/<tag>_seed<S>.npz)")
    return 0
