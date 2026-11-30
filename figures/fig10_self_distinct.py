"""Fig. 10: the spectral density of C networks, its self part and the magnitude of its distinct part.

Top row: (a) Poisson, zeta = 1; (b) Poisson, zeta = 2; (c) URL (a = 1), zeta = 0; (d) Poisson, D weights.
Bottom row: the self and distinct parts of (b)-(d) at the smallest wavenumbers, on linear axes.

Data (N = 10^4 points, L = 100), for each seed S:
    wndfc --poisson 10000 -L 100 --ntype C --weight length_power --zeta 1 --kmax 30 --seed S --out-root DATA
    wndfc --poisson 10000 -L 100 --ntype C --weight length_power --zeta 2 --kmax 30 --seed S --out-root DATA
    wndfc --url 100 -L 100 --ntype C --weight length_power --zeta 0 --kmax 30 --seed S --out-root DATA
    wndfc --poisson 10000 -L 100 --ntype C --weight dual_diamond_planar --kmax 30 --seed S --out-root DATA

    python figures/fig10_self_distinct.py DATA
"""
import sys

import matplotlib.pyplot as plt
import wndfc

from common import XLABEL, YLABEL, ensemble, guide

PANELS = (("poi", "length_power", 1, r"Poisson, $\zeta = 1$"),
          ("poi", "length_power", 2, r"Poisson, $\zeta = 2$"),
          ("url", "length_power", 0, r"URL, $\zeta = 0$"),
          ("poi", "dual_diamond_planar", None, r"Poisson, $\mathcal{D}$"))

data = sys.argv[1]
fig, axs = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
for col, (gen, weight, zeta, title) in enumerate(PANELS):
    pattern = f"{data}/{wndfc.dir_tag('C', gen, weight, zeta)}/*.npz"
    x, total = ensemble(pattern)
    _, self_part = ensemble(pattern, "chi_self")
    distinct = abs(total - self_part)
    top, zoom, low = axs[0, col], axs[1, col], x < 0.04
    top.loglog(x, total, color="#DE9800", label="total")
    top.loglog(x, self_part, "k:", label="self")
    top.loglog(x, distinct, color="#56B4E9", label="|distinct|")
    top.set_title(title)
    zoom.plot(x[low], self_part[low], "k:")
    zoom.plot(x[low], distinct[low], color="#56B4E9")
    zoom.set_xlim(0, 0.04)
guide(axs[0, 2], 2, 6e-3, 8e-2, 3e-4, ls=":")
guide(axs[0, 3], 4, 6e-3, 8e-2, 1e-6, ls="--")
axs[0, 0].legend()
axs[1, 0].set_visible(False)
fig.supxlabel(XLABEL[2])
fig.supylabel(YLABEL[2])
fig.savefig("fig10.png", dpi=200, bbox_inches="tight")
