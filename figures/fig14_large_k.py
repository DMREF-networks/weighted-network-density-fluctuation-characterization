"""Fig. 14: large-wavenumber decay of the spectral density at zeta = 1, Poisson patterns in 2D and 3D.

Solid: 2D.  Dashed: 3D.  Curves: C, D, G, V networks.  On these axes both decay as 1 / (pi x).

Data, for each network T and each seed S, in one folder per dimension:
    wndfc --poisson 10000 -L 100 --ntype T --weight length_power --zeta 1 --kmax 600 --seed S --out-root DATA_2D
    wndfc --dim 3 --poisson 216 -L 6 --ntype T --weight length_power --zeta 1 --kmax 300 --seed S --out-root DATA_3D

    python figures/fig14_large_k.py DATA_2D DATA_3D
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import wndfc

from common import COLOR, ensemble

fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
for dim, data, style in ((2, sys.argv[1], "-"), (3, sys.argv[2], "--")):
    for T in "CDGV":
        x, y = ensemble(f"{data}/{wndfc.dir_tag(T, 'poi', 'length_power', 1)}/*.npz")
        ax.loglog(x, y, style, color=COLOR[T], label=f"{T}, {dim}D")
x = np.array([1.0, 30.0])
ax.loglog(x, 1 / (np.pi * x), color="0.35", ls=(0, (4, 1, 1, 1, 1, 1)), label=r"$k^{-1}$")
ax.legend(ncol=2, fontsize=7)
ax.set(xlim=(0.3, 30), ylim=(0.01, 8), xlabel=r"$k / (2\pi\,\lambda_\ell^{1/d})$",
       ylabel=r"$\tilde\chi_{_{\ell,w}}(k) / (\lambda_\ell^{(d-1)/d}\,(\pi/2)^{d-2}\,\langle w^2\ell\rangle)$")
fig.savefig("fig14.png", dpi=200, bbox_inches="tight")
