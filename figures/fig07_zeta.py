"""Fig. 7: spectral density of 2D networks weighted by w_e ell_e = ell_e^zeta, zeta = 0, 0.5, ..., 2.5.

Rows: Poisson, URL (a = 1).  Columns: C, D, G, V networks.

Data (N = 10^4 points, L = 100), for each network T, each zeta Z and each seed S:
    wndfc --poisson 10000 -L 100 --ntype T --weight length_power --zeta Z --kmax 20 --seed S --out-root DATA
    wndfc --url 100 -L 100 --ntype T --weight length_power --zeta Z --kmax 20 --seed S --out-root DATA

    python figures/fig07_zeta.py DATA
"""
import sys

import matplotlib.pyplot as plt
import wndfc

from common import PATTERN, XLABEL, YLABEL, ensemble, guide

data = sys.argv[1]
fig, axs = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(12, 6), layout="constrained")
for row, gen in enumerate(PATTERN):
    for col, T in enumerate("CDGV"):
        ax = axs[row, col]
        for zeta in (0, 0.5, 1, 1.5, 2, 2.5):
            x, y = ensemble(f"{data}/{wndfc.dir_tag(T, gen, 'length_power', zeta)}/*.npz")
            ax.loglog(x, y, color=plt.cm.viridis(zeta / 2.5), label=rf"$\zeta = {zeta}$")
        if gen == "url" and T != "G":
            guide(ax, 2, 1e-2, 1e-1, 5e-4, ls=":")
        ax.set_title(f"{T}, {PATTERN[gen]}")
axs[0, 0].legend(fontsize=7)
fig.supxlabel(XLABEL[2])
fig.supylabel(YLABEL[2])
fig.savefig("fig07.png", dpi=200, bbox_inches="tight")
