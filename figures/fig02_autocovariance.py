"""Fig. 2: self part, distinct part and total of the weighted network autocovariance at zeta = 1.

Rows: Poisson, URL (a = 1).  Columns: self, distinct, total.  Curves: C, D, G, V networks.
Markers: sampled pairs.  Lines: the closed form of the self part, lambda <w^2 (ell - r)_+> / (pi r),
and the transform of the distinct spectral density.  Dashes: the distinct part at r = 0.

Data (N = 3600 points, L = 60), for each network T and each seed S:
    wndfc --poisson 3600 -L 60 --ntype T --weight length_power --zeta 1 --kmax 200 \
        --save-h-ell --h-ell-r-max 15 --h-ell-n-bins 400 --save-weights --seed S --out-root DATA
    wndfc --url 60 -L 60 (the same options)

    python figures/fig02_autocovariance.py DATA
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import wndfc
from wndfc.small_r import self_pair_moment

from common import COLOR, PATTERN, runs


def curves(pattern):
    """Ensemble means of (x, sampled self, sampled distinct, self line, distinct line, distinct at 0),
    with x = r lambda^(1/2) and every part in units of lambda^(3/2) <w^2 ell>."""
    out = []
    for run in runs(pattern):
        meta = run["metadata"]
        lam, rho_w = meta["N_ell"] / meta["V"], meta["rho_w_emp"]
        unit = lam ** 1.5 * meta["sum_w2l"] / meta["N_ell"]
        c = wndfc.real_space_curves(wndfc.deposits_from_npz(run), meta["V"], rho_w)
        self_line = lam * self_pair_moment(c.r, run["ell"], run["w"] / run["ell"]) / (np.pi * c.r)
        dist_line = rho_w ** 2 * wndfc.spectral_h_w(run["k"], run["chi_ell"], run["chi_self"], rho_w, c.r)
        dist_zero = meta["vertex_wedge_sum"] / (np.pi * meta["V"]) - rho_w ** 2
        out.append([c.r * np.sqrt(lam), rho_w ** 2 * c.f_self / unit, rho_w ** 2 * c.h_dist / unit,
                    self_line / unit, dist_line / unit, np.full(c.r.size, dist_zero / unit)])
    return np.mean(out, axis=0)


data = sys.argv[1]
fig, axs = plt.subplots(2, 3, sharex=True, figsize=(12, 6), layout="constrained")
for row, gen in enumerate(PATTERN):
    for T in "CDGV":
        x, s, d, s_line, d_line, d_zero = curves(f"{data}/{wndfc.dir_tag(T, gen, 'length_power', 1)}/*.npz")
        for ax, sampled, line in zip(axs[row], (s, d, s + d), (s_line, d_line, s_line + d_line)):
            ax.semilogx(x, sampled, "o", color=COLOR[T], markerfacecolor="none", markevery=0.08)
            ax.semilogx(x, line, color=COLOR[T], label=T)
        axs[row, 1].plot(x[:2] * [1, 3], d_zero[:2], "--", color=COLOR[T])
    axs[row, 0].set_ylabel(PATTERN[gen])
for ax, title in zip(axs[0], ("self", "distinct", "total")):
    ax.set_title(title)
for ax in axs.flat:
    ax.axhline(0, color="k", ls=":", lw=1)
axs[0, 0].legend()
fig.supxlabel(r"$r\,\lambda_\ell^{1/2}$")
fig.supylabel(r"$\chi_{_{\ell,w}}(r) / (\lambda_\ell^{3/2}\,\langle w^2\ell\rangle)$")
fig.savefig("fig02.png", dpi=200, bbox_inches="tight")
