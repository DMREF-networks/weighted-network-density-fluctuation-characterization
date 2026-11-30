"""Fig. 15: edge-length variance of 2D Poisson networks at zeta = 1 against its small-R law.

Lines: direct window sampling, C, D, G, V networks.  Dashed: sigma^2(R) = (16/3) lambda <w^2 ell> R^3,
which is y = (16/3) x^3 on these axes for every network.

Data: the zeta = 1 runs of Fig. 3 (figures/fig03_variance.py).

    python figures/fig15_small_R.py DATA
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import wndfc

from common import COLOR, ensemble_variance

data = sys.argv[1]
fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
for T in "CDGV":
    x, y = ensemble_variance(f"{data}/{wndfc.dir_tag(T, 'poi', 'length_power', 1)}/*.npz")
    ax.loglog(x, y, color=COLOR[T], label=T)
x = np.array(ax.get_xlim())
ax.loglog(x, 16 / 3 * x ** 3, "k--", label=r"$\frac{16}{3} x^3$")
ax.set(xlim=x, ylim=ax.get_ylim(), xlabel=r"$R\,\lambda_\ell^{1/2}$",
       ylabel=r"$\sigma^2_{_{\ell,w}}(R)\,\lambda_\ell^{1/2} / \langle w^2\ell\rangle$")
ax.legend()
fig.savefig("fig15.png", dpi=200, bbox_inches="tight")
