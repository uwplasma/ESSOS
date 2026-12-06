"""Coil optimization 1 of 4: the normal field and the coil length.

The stage-two problem: coils whose field is tangent to a given plasma boundary, here the reactor-scale
Landreman-Paul QA (major radius 10 m, two field periods). Minimizes the mean |B.n|/|B| on the boundary plus a
penalty on any coil longer than MAX_LENGTH; without it the coils would grow without bound. The next examples add
the engineering terms. Same physics as ``examples/input_files/optimize_coils_1_normal_field.toml``.
"""
import os
from time import time
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart, Vmec
from essos.surfaces import SurfaceRZFourier, BdotN_over_B
from essos.objective_functions import currents_for_wout, coil_summary, print_coil_summary

# Inputs
WOUT = os.path.join(os.path.dirname(__file__), "..", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
COILS_PER_HALF_PERIOD = 3  # repeated by the field periods and stellarator symmetry: 12 coils
ORDER = 4                  # Fourier modes of each coil coordinate
SEGMENTS = 100             # quadrature points along each coil
MAJOR_RADIUS = 10.0        # m, of the initial circular coils
MINOR_RADIUS = 5.0         # m
MAX_LENGTH = 47.0          # m, per coil
LENGTH_WEIGHT = 10.0
CONDUCTOR_RADIUS = 0.5     # m, only to report the force: it is not optimized here
MAX_EVALUATIONS = 300
# A quadratic penalty leaves a small violation at its optimum: each acts 5% inside its limit so that the limit holds.
INSIDE, OUTSIDE = 0.95, 1.05

vmec = Vmec(WOUT)
surface = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=30, range_torus="half period")
coils = Coils(curves=CreateEquallySpacedCurves(COILS_PER_HALF_PERIOD, ORDER, MAJOR_RADIUS, MINOR_RADIUS,
                                               n_segments=SEGMENTS, nfp=vmec.nfp, stellsym=True),
              currents=[1.0] * COILS_PER_HALF_PERIOD)


def loss(dofs):
    c = coils.with_dofs(dofs)
    normal_field = jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(c))))
    length = jnp.mean(jnp.maximum(c.length / (INSIDE * MAX_LENGTH) - 1, 0) ** 2)  # zero below the maximum
    return normal_field + LENGTH_WEIGHT * length


start = time()
value_and_grad = jax.jit(jax.value_and_grad(loss))
result = minimize(value_and_grad, coils.dofs, jac=True, method="L-BFGS-B", options={"maxfun": MAX_EVALUATIONS})
print(f"loss {loss(coils.dofs):.3e} -> {result.fun:.3e} in {result.nfev} evaluations, {time() - start:.1f} s")

# |B.n|/|B| does not fix the current scale: set it by the on-axis |B| of the equilibrium, then report.
optimized = currents_for_wout(coils.with_dofs(jnp.asarray(result.x)), vmec)
print_coil_summary(coil_summary(optimized, vmec, CONDUCTOR_RADIUS))

ax = plt.figure(figsize=(6, 5)).add_subplot(projection="3d")
optimized.plot(ax=ax, show=False)
surface.plot(ax=ax, show=False)
plt.savefig(os.path.basename(__file__).replace(".py", ".png"), dpi=120)
