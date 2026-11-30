"""Fig. 4: the D weighting scheme on part of a C network.

Primary embedding: vertices (black dots) and edges (white).  Ancillary embedding: the barycentre of
each cell (white dots) joined to the midpoints of its edges (black).  Each edge is assigned the area of
the quadrilateral spanned by its two vertices and the two barycentres beside it (dotted outlines; one
in purple).  No data needed.

    python figures/fig04_scheme_D.py
"""
import matplotlib.pyplot as plt
import numpy as np
import wndfc
from wndfc.planar_dual import face_polygons

from common import COLOR

L = 7.0
net = wndfc.build_network(wndfc.poisson_2d(49, L, seed=3), L, "C")
faces = face_polygons(net)
centre = np.array([L / 2, L / 2])


def near(p, q):
    """The periodic image of ``p`` nearest ``q``."""
    return p + np.round((q - p) / L) * L


fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
for ring, bary in zip(faces["verts"], faces["centroid_lift"]):
    shift = near(bary, centre) - bary
    ring, bary = ring + shift, bary + shift
    ax.fill(*ring.T, color=COLOR["C"])
    for vertex, mid in zip(ring, (ring + np.roll(ring, -1, axis=0)) / 2):
        ax.plot(*zip(bary, vertex), ":", color="0.35", lw=2)
        ax.plot(*zip(bary, mid), "k", lw=2.5)
    ax.plot(*np.vstack([ring, ring[:1]]).T, color="white", lw=3)
    ax.plot(*ring.T, "ko", markersize=7)
    ax.plot(*bary, "o", color="white", markeredgecolor="k", markersize=8)
a, b = net.edges_v1, net.edges_v2
e = np.argmin(np.linalg.norm((a + b) / 2 - centre, axis=1))
left, right = (near(faces["centroid"][f[e]], (a[e] + b[e]) / 2) for f in (faces["edge_face_L"], faces["edge_face_R"]))
ax.plot(*np.array([a[e], left, b[e], right, a[e]]).T, color="#9C27B0", lw=3.5)
ax.plot(*zip(a[e], b[e]), color="white", lw=2)
ax.set(xlim=(1.5, L - 1.5), ylim=(1.5, L - 1.5), aspect="equal")
ax.axis("off")
fig.savefig("fig04.png", dpi=200, bbox_inches="tight")
