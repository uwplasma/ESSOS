"""Raise the Fourier order of the coils step by step, for the reactor-scale Landreman-Paul QA.

An optimization started from circles at a high order can stop in a poorer minimum than one at a lower order.
``optimize_coils_for_wout`` therefore optimizes at ``start_order`` first and starts each higher order from those coils, so
the objective cannot rise from one order to the next within this run. A run to another ORDER can take another path.
It takes more evaluations, and a start from circles can still do as well.
Once the coils have enough modes their length sets how small B.n/|B| gets: change MAX_LENGTH to see it.
The order-by-order run as a case file: ``examples/input_files/optimize_coils_fourier_order.toml``.
"""
import os
from time import time
import matplotlib.pyplot as plt
from essos.fields import Vmec
from essos.surfaces import SurfaceRZFourier
from essos.objective_functions import optimize_coils_for_wout, print_coil_summary

# Inputs
WOUT = os.path.join(os.path.dirname(__file__), "..", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
MAX_LENGTH = 47.0          # m, per coil, longer coils give a smaller B.n/|B|
ORDER = 12                 # Fourier modes of each coil coordinate
START_ORDER = 4            # first order, each higher one starts from the coils of the order below
COILS_PER_HALF_PERIOD = 4  # repeated by the field periods and stellarator symmetry: 16 coils

vmec = Vmec(WOUT)
surface = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=60)
options = dict(coils_per_half_period=COILS_PER_HALF_PERIOD, order=ORDER, max_length_m=MAX_LENGTH)

fig = plt.figure(figsize=(12, 4))
history_axis = fig.add_subplot(133)
for i, (label, start_order) in enumerate({"from circles": ORDER, "order by order": START_ORDER}.items()):
    start = time()
    coils, summary = optimize_coils_for_wout(vmec, start_order=start_order, **options)
    print(f"\n{label}: {summary['evaluations']} evaluations, {time() - start:.1f} s, {summary['message']}")
    print_coil_summary(summary)
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    coils.plot(ax=ax, show=False)
    surface.plot(ax=ax, show=False)
    ax.set_title(f"{label}: mean |B.n|/|B| {summary['mean_abs_B_dot_n_over_B']:.2e}")
    history_axis.semilogy(summary["history"].sum(axis=1), label=label)
history_axis.set(xlabel="L-BFGS-B iteration", ylabel="objective")
history_axis.legend()
fig.tight_layout()
fig.savefig(os.path.basename(__file__).replace(".py", ".png"), dpi=120)
