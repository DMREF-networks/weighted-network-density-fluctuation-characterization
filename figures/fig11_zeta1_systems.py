"""Fig. 11: spectral density at zeta = 1 for (a) the contact network of ideal glass packings,
(b) networks of stealthy hyperuniform patterns and (c) networks of HIP patterns.

Data, with a distinct --seed I per input file so that the outputs keep separate names:
    wndfc --load-packing PACKING --ntype D --weight length_power --zeta 1 --kmax 1000 --seed I --out-root DATA
    wndfc --load-file CONFIG -L 40 --ntype T --weight length_power --zeta 1 --kmax 10 --seed I --out-root DATA
    wndfc --hip 1 --hip-m 780 -L 300 --ntype T --weight length_power --zeta 1 --kmax 10 --seed S --out-root DATA
for each packing (N = 8192 disks), each stealthy configuration (N = 1600, chi = 0.48) and each network T.

    python figures/fig11_zeta1_systems.py DATA
"""
import sys

import matplotlib.pyplot as plt
import wndfc

from common import COLOR, XLABEL, YLABEL, ensemble, ensemble_cells, guide

data = sys.argv[1]
fig, axs = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
axs[0].loglog(*ensemble_cells(f"{data}/{wndfc.dir_tag('D', 'packing', 'length_power', 1)}/*.npz"), color="k")
for ax, gen in zip(axs[1:], ("load", "hip")):
    for T in "CDGV":
        ax.loglog(*ensemble(f"{data}/{wndfc.dir_tag(T, gen, 'length_power', 1)}/*.npz"), color=COLOR[T], label=T)
guide(axs[2], -1, 2e-3, 2e-2, 60, ls=(0, (4, 1, 1, 1, 1, 1)))
for ax, title in zip(axs, ("contact network", "stealthy", "HIP")):
    ax.set_title(title)
axs[1].legend()
fig.supxlabel(XLABEL[2])
axs[0].set_ylabel(YLABEL[2])
fig.savefig("fig11.png", dpi=200, bbox_inches="tight")
