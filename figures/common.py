"""Shared by the figure scripts: ensemble means of sets of runs on the paper's scaled axes."""
import glob

import numpy as np
import wndfc
from matplotlib.collections import LineCollection

COLOR = {"C": "#DE9800", "D": "#005897", "G": "#A274CB", "V": "#CE0043"}
PATTERN = {"poi": "Poisson", "url": "URL"}
XLABEL = {2: r"$k / (2\pi\,\lambda_\ell^{1/2})$", 3: r"$k / (2\pi\,\lambda_\ell^{1/3})$"}
YLABEL = {2: r"$\tilde\chi_{_{\ell,w}}(k) / (\lambda_\ell^{1/2}\,\langle w^2\ell\rangle)$",
          3: r"$\tilde\chi_{_{\ell,w}}(k) / ((\pi/2)\,\lambda_\ell^{2/3}\,\langle w^2\ell\rangle)$"}


def runs(pattern):
    """The results of the runs matching ``pattern``."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    return [wndfc.load_result(f) for f in files]


def mean_meta(rs):
    """Metadata of the first run, with the stored sums replaced by their ensemble means."""
    meta = dict(rs[0]["metadata"])
    for key in ("N_ell", "sum_w2l", "sum_w2l_kmax"):
        meta[key] = np.mean([r["metadata"][key] for r in rs])
    return meta


def ensemble(pattern, key="chi_ell"):
    """Ensemble mean of a spectrum (``chi_ell`` or ``chi_self``), as (x, y) on the scaled axes."""
    rs = runs(pattern)
    n = min(r["k"].size for r in rs)
    return wndfc.axes(mean_meta(rs), rs[0]["k"][:n], np.mean([r[key][:n] for r in rs], axis=0))


def ensemble_cells(pattern):
    """As ``ensemble`` for runs on different periodic cells, each with its own k grid: every run
    is scaled by its own metadata, then interpolated in log x onto the grid of the first run
    (a grid point just outside a run's own range takes that run's end value)."""
    curves = [wndfc.axes(r["metadata"], r["k"], r["chi_ell"]) for r in runs(pattern)]
    x = curves[0][0]
    return x, np.mean([np.interp(np.log(x), np.log(cx), cy) for cx, cy in curves], axis=0)


def ensemble_variance(pattern, key="sigma2_direct"):
    """Ensemble mean of sigma^2(R) (``sigma2_direct`` or ``sigma2_spectral``) in 2D, as
    (R lambda^(1/2), sigma^2 lambda^(1/2) / <w^2 ell>)."""
    rs = runs(pattern)
    meta = mean_meta(rs)
    s = np.sqrt(meta["N_ell"] / meta["V"])
    return rs[0]["sigma2_R"] * s, np.mean([r[key] for r in rs], axis=0) * s * meta["N_ell"] / meta["sum_w2l"]


def guide(ax, power, x0, x1, y0, **style):
    """A k^power eye guide from x0 to x1 that starts at height y0."""
    x = np.array([x0, x1])
    return ax.plot(x, y0 * (x / x0) ** power, color="0.35", **style)[0]


def draw_network(ax, net, mask=slice(None), **style):
    """Draw the edges ``mask`` of a periodic 2D network, with the images of those that cross the box."""
    edges = np.stack([net.edges_v1[mask], net.edges_v2[mask]], axis=1)
    for dx in (-net.L, 0, net.L):
        for dy in (-net.L, 0, net.L):
            lines = ax.add_collection(LineCollection(edges + (dx, dy), **style))
    return lines
