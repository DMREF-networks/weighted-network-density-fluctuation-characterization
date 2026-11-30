"""Fig. 6: a C network of a Poisson pattern (N = 100) under the V, T, D and zeta = 2 weights.

Edge colour: the scaled weight w_e ell_e / <w ell>.  No data needed.

    python figures/fig06_weights.py
"""
import matplotlib.pyplot as plt
import wndfc

from common import draw_network

SCHEMES = ((r"$\mathcal{V}$", "rho_line_inv", 1), (r"$\mathcal{T}$", "midpt_sec_area", 1),
           (r"$\mathcal{D}$", "dual_diamond_planar", 1), (r"$\zeta = 2$", "length_power", 2))

L = 10.0
points = wndfc.poisson_2d(100, L, seed=1)
fig, axs = plt.subplots(2, 2, figsize=(7, 8), layout="constrained")
for ax, (label, weight, zeta) in zip(axs.flat, SCHEMES):
    net, w_eff, _ = wndfc.build_weighted_network(points, L, "C", weight, theta=zeta)
    lines = draw_network(ax, net, array=w_eff / w_eff.mean(), cmap="viridis_r", norm=plt.Normalize(0, 3),
                         linewidths=2.5)
    ax.set(xlim=(0, L), ylim=(0, L), aspect="equal", xticks=[], yticks=[], title=label)
fig.colorbar(lines, ax=axs, orientation="horizontal", extend="max", pad=0.03,
             label=r"$w_e \ell_e / \langle w\ell\rangle$")
fig.savefig("fig06.png", dpi=200, bbox_inches="tight")
