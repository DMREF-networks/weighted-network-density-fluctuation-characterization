"""Fig. 13: spectral density of D networks of Poisson patterns under zeta = 1, the D weights and the D_2 weights.

Data (N = 9 x 10^4 points, L = 300), for each seed S:
    wndfc --poisson 90000 -L 300 --ntype D --weight length_power --zeta 1 --kmax 10 --seed S --out-root DATA
    wndfc --poisson 90000 -L 300 --ntype D --weight dual_diamond_planar --kmax 10 --seed S --out-root DATA
    wndfc --poisson 90000 -L 300 --ntype D --weight d2_ring --kmax 10 --seed S --out-root DATA

    python figures/fig13_d2.py DATA
"""
import sys

import matplotlib.pyplot as plt
import wndfc

from common import XLABEL, YLABEL, ensemble, guide

CURVES = (("dual_diamond_planar", None, r"$\mathcal{D}$"), ("d2_ring", None, r"$\mathcal{D}_2$"),
          ("length_power", 1, r"$\zeta = 1$"))

data = sys.argv[1]
fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
for weight, zeta, label in CURVES:
    ax.loglog(*ensemble(f"{data}/{wndfc.dir_tag('D', 'poi', weight, zeta)}/*.npz"), label=label)
guide(ax, 4, 2e-3, 2.3e-2, 2e-9, ls="--", label=r"$k^4$")
guide(ax, 6, 1.7e-3, 3.5e-2, 4e-14, ls=(0, (1, 1, 4, 1)), label=r"$k^6$")
ax.legend()
ax.set(xlabel=XLABEL[2], ylabel=YLABEL[2])
fig.savefig("fig13.png", dpi=200, bbox_inches="tight")
