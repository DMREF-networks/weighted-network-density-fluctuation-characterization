"""Fig. 3: weighted edge-length variance of 2D Poisson networks, (a) zeta = 1 and (b) zeta = 2.

Markers: direct window sampling.  Lines: the integral of the spectral density.  Curves: C, D, G, V networks.

Data (N = 10^4 points, L = 100), for each network T, zeta Z in {1, 2} and each seed S:
    wndfc --poisson 10000 -L 100 --ntype T --weight length_power --zeta Z --kmax 100 \
        --with-direct-sigma2 --sigma2-r-min 0.01 --sigma2-r-max 25 --seed S --out-root DATA

    python figures/fig03_variance.py DATA
"""
import sys

import matplotlib.pyplot as plt
import wndfc

from common import COLOR, ensemble_variance

data = sys.argv[1]
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(5, 7), layout="constrained")
for ax, zeta in zip(axs, (1, 2)):
    for T in "CDGV":
        pattern = f"{data}/{wndfc.dir_tag(T, 'poi', 'length_power', zeta)}/*.npz"
        ax.loglog(*ensemble_variance(pattern, "sigma2_direct"), "o", color=COLOR[T], markerfacecolor="none",
                  markevery=0.1)
        ax.loglog(*ensemble_variance(pattern, "sigma2_spectral"), color=COLOR[T], label=T)
    ax.set_title(rf"$\zeta = {zeta}$")
axs[0].legend()
fig.supxlabel(r"$R\,\lambda_\ell^{1/2}$")
fig.supylabel(r"$\sigma^2_{_{\ell,w}}(R)\,\lambda_\ell^{1/2} / \langle w^2\ell\rangle$")
fig.savefig("fig03.png", dpi=200, bbox_inches="tight")
