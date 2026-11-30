"""Fig. 1: the C, D, G and V networks (top to bottom) of a Poisson pattern (left) and of a URL
pattern with a = 1 (right).

Progenitor points: black dots.  Network edges: white lines.  No data needed.

    python figures/fig01_networks.py
"""
import matplotlib.pyplot as plt
import wndfc

from common import COLOR, draw_network

L = 7.0
patterns = (wndfc.poisson_2d(49, L, seed=3), wndfc.url_2d(7, L, a=1.0, seed=3))
fig, axs = plt.subplots(4, 2, figsize=(6, 12), layout="constrained")
for row, T in enumerate("CDGV"):
    for ax, points in zip(axs[row], patterns):
        draw_network(ax, wndfc.build_network(points, L, T), colors="white", linewidths=2.5)
        ax.plot(*points.T, "ko", markersize=4)
        ax.set(xlim=(0, L), ylim=(0, L), aspect="equal", facecolor=COLOR[T], xticks=[], yticks=[])
fig.savefig("fig01.png", dpi=200, bbox_inches="tight")
