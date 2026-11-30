"""Fig. 8: spectral density of 2D networks under the V, T and D weighting schemes.

Rows: Poisson, URL (a = 1).  Columns: V, T, D weights.  Curves: C, D, G, V networks.

Data (N = 9 x 10^4 points, L = 300), for each network T, each weight W in
{rho_line_inv, midpt_sec_area, dual_diamond_planar} and each seed S:
    wndfc --poisson 90000 -L 300 --ntype T --weight W --kmax 10 --seed S --out-root DATA
    wndfc --url 300 -L 300 --ntype T --weight W --kmax 10 --seed S --out-root DATA

    python figures/fig08_schemes_2d.py DATA
"""
import sys

import matplotlib.pyplot as plt
import wndfc

from common import COLOR, PATTERN, XLABEL, YLABEL, ensemble

SCHEMES = (("rho_line_inv", r"$\mathcal{V}$"), ("midpt_sec_area", r"$\mathcal{T}$"),
           ("dual_diamond_planar", r"$\mathcal{D}$"))

data = sys.argv[1]
fig, axs = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(10, 6), layout="constrained")
for row, gen in enumerate(PATTERN):
    for col, (weight, label) in enumerate(SCHEMES):
        ax = axs[row, col]
        for T in "CDGV":
            ax.loglog(*ensemble(f"{data}/{wndfc.dir_tag(T, gen, weight)}/*.npz"), color=COLOR[T], label=T)
        ax.set_title(f"{label}, {PATTERN[gen]}")
axs[0, 0].legend()
fig.supxlabel(XLABEL[2])
fig.supylabel(YLABEL[2])
fig.savefig("fig08.png", dpi=200, bbox_inches="tight")
