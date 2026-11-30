"""Fig. 9: spectral density of 3D networks under the V, T and D weighting schemes.

Rows: Poisson, URL (a = 1).  Columns: V, T, D weights.  Curves: C, D, G, V networks
(the D weights are not defined on the G network in 3D).

Data (N = 125000 points, L = 50), for each network T, each weight W in
{rho_line_inv, midpt_sec_area, dual_diamond_planar} and each seed S:
    wndfc --dim 3 --poisson 125000 -L 50 --ntype T --weight W --kmax 10 --seed S --out-root DATA
    wndfc --dim 3 --url 50 -L 50 --ntype T --weight W --kmax 10 --seed S --out-root DATA

    python figures/fig09_schemes_3d.py DATA
"""
import sys

import matplotlib.pyplot as plt
import wndfc

from common import COLOR, PATTERN, XLABEL, YLABEL, ensemble

SCHEMES = (("rho_line_inv", r"$\mathcal{V}$", "CDGV"), ("midpt_sec_area", r"$\mathcal{T}$", "CDGV"),
           ("dual_diamond_planar", r"$\mathcal{D}$", "CDV"))

data = sys.argv[1]
fig, axs = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(10, 6), layout="constrained")
for row, gen in enumerate(PATTERN):
    for col, (weight, label, networks) in enumerate(SCHEMES):
        ax = axs[row, col]
        for T in networks:
            ax.loglog(*ensemble(f"{data}/{wndfc.dir_tag(T, gen, weight)}/*.npz"), color=COLOR[T], label=T)
        ax.set_title(f"{label}, {PATTERN[gen]}")
axs[0, 0].legend()
fig.supxlabel(XLABEL[3])
fig.supylabel(YLABEL[3])
fig.savefig("fig09.png", dpi=200, bbox_inches="tight")
