"""Fig. 12: the V, T and D weighting schemes on the contact network of ideal glass packings (top),
and on networks of stealthy hyperuniform patterns (middle) and of HIP patterns (bottom).

Data: as for Fig. 11 (figures/fig11_zeta1_systems.py), with --weight W for W in
{rho_line_inv, midpt_sec_area, dual_diamond_planar} in place of --weight length_power --zeta 1.

    python figures/fig12_schemes_systems.py DATA
"""
import sys

import matplotlib.pyplot as plt
import wndfc

from common import COLOR, XLABEL, YLABEL, ensemble, ensemble_cells

SCHEMES = (("rho_line_inv", r"$\mathcal{V}$"), ("midpt_sec_area", r"$\mathcal{T}$"),
           ("dual_diamond_planar", r"$\mathcal{D}$"))

data = sys.argv[1]
fig, axs = plt.subplots(3, 3, figsize=(12, 11), layout="constrained")
for weight, label in SCHEMES:
    axs[0, 0].loglog(*ensemble_cells(f"{data}/{wndfc.dir_tag('D', 'packing', weight)}/*.npz"), label=label)
axs[0, 0].set_title("contact network")
axs[0, 0].legend()
for row, (gen, name) in enumerate((("load", "stealthy"), ("hip", "HIP")), start=1):
    for ax, (weight, label) in zip(axs[row], SCHEMES):
        for T in "CDGV":
            ax.loglog(*ensemble(f"{data}/{wndfc.dir_tag(T, gen, weight)}/*.npz"), color=COLOR[T], label=T)
        ax.set_title(f"{label}, {name}")
axs[1, 0].legend()
axs[0, 1].set_visible(False)
axs[0, 2].set_visible(False)
fig.supxlabel(XLABEL[2])
fig.supylabel(YLABEL[2])
fig.savefig("fig12.png", dpi=200, bbox_inches="tight")
