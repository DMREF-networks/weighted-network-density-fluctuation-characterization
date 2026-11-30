"""Fig. 5: the (a) T and (b) V weighting schemes on part of a C network.

Primary embedding: vertices (black dots) and edges (white).  Ancillary embedding (black): the V
network of (a) the edge midpoints (white dots), (b) the vertices.  Purple: (a) the Voronoi cell whose
area is the weight of the edge through its midpoint, (b) the cell whose area is shared among the
edges at its vertex (red).  No data needed.

    python figures/fig05_schemes_T_V.py
"""
import matplotlib.pyplot as plt
import numpy as np
import wndfc

from common import COLOR, draw_network

L = 7.0
net = wndfc.build_network(wndfc.poisson_2d(49, L, seed=3), L, "C")
mids = np.mod((net.edges_v1 + net.edges_v2) / 2, L)
vertices = np.mod(net.points, L)
centre = np.array([L / 2, L / 2])

fig, axs = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
for ax, sites in zip(axs, (mids, vertices)):
    cells = wndfc.build_network(sites, L, "V")
    chosen = np.argmin(np.linalg.norm(sites - centre, axis=1))
    draw_network(ax, net, colors="white", linewidths=3)
    if sites is vertices:
        at_vertex = (net.edges_left_cell == chosen) | (net.edges_right_cell == chosen)
        draw_network(ax, net, at_vertex, colors="#D32F2F", linewidths=3)
    draw_network(ax, cells, colors="k", linewidths=2)
    draw_network(ax, cells, (cells.edges_gen_pair == chosen).any(axis=1), colors="#9C27B0", linewidths=3.5)
    ax.plot(*vertices.T, "ko", markersize=7)
    if sites is mids:
        ax.plot(*mids.T, "o", color="white", markeredgecolor="k", markersize=6)
    ax.set(xlim=(1.5, L - 1.5), ylim=(1.5, L - 1.5), aspect="equal", facecolor=COLOR["C"], xticks=[], yticks=[])
axs[0].set_title(r"(a) $\mathcal{T}$")
axs[1].set_title(r"(b) $\mathcal{V}$")
fig.savefig("fig05.png", dpi=200, bbox_inches="tight")
