"""Coil optimization 2 of 4: example 1 plus curvature, coil-coil and coil-plasma distance.

The standard stage-two objective (Wechsung et al., PNAS 119, e2202084119 (2022); SIMSOPT's
``stage_two_optimization.py``): besides the normal field and length, curvature above MAX_CURVATURE, coils closer
than MIN_COIL_DISTANCE to each other and closer than MIN_SURFACE_DISTANCE to the plasma boundary are penalized.
SIMSOPT's 1 m thresholds (0.1 m, 0.3 m, 5 /m) become 1 m, 3 m and 0.5 /m at this 10 m scale. Each penalty is a
dimensionless squared hinge, zero once met.
Same physics as ``examples/input_files/optimize_coils_2_distances.toml``.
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
from essos.objective_functions import (currents_for_wout, coil_summary, print_coil_summary, loss_coil_curvature,
                                      loss_coil_separation, loss_coil_surface_distance)

# Inputs
WOUT = os.path.join(os.path.dirname(__file__), "..", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
COILS_PER_HALF_PERIOD = 4  # repeated by the field periods and stellarator symmetry: 16 coils
ORDER = 5                  # Fourier modes of each coil coordinate
SEGMENTS = 100             # quadrature points along each coil
MAJOR_RADIUS = 10.0        # m, of the initial circular coils
MINOR_RADIUS = 5.0         # m
MAX_LENGTH = 47.0          # m, per coil
LENGTH_WEIGHT = 10.0
MAX_CURVATURE = 0.5        # 1/m
CURVATURE_WEIGHT = 1.0
MIN_COIL_DISTANCE = 1.0    # m
COIL_DISTANCE_WEIGHT = 100.0
MIN_SURFACE_DISTANCE = 3.0  # m
SURFACE_DISTANCE_WEIGHT = 1000.0  # the penalty averages over the boundary, mostly far from the coils
CONDUCTOR_RADIUS = 0.5     # m, only to report the force: it is not optimized here
MAX_EVALUATIONS = 300
# A quadratic penalty leaves a small violation at its optimum: each acts 5% inside its limit so that the limit holds.
INSIDE, OUTSIDE = 0.95, 1.05

vmec = Vmec(WOUT)
surface = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=30, range_torus="half period")
torus = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=30 * vmec.nfp)  # the distance needs the whole boundary
coils = Coils(curves=CreateEquallySpacedCurves(COILS_PER_HALF_PERIOD, ORDER, MAJOR_RADIUS, MINOR_RADIUS,
                                               n_segments=SEGMENTS, nfp=vmec.nfp, stellsym=True),
              currents=[1.0] * COILS_PER_HALF_PERIOD)


def loss(dofs):
    c = coils.with_dofs(dofs)
    normal_field = jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(c))))
    length = jnp.mean(jnp.maximum(c.length / (INSIDE * MAX_LENGTH) - 1, 0) ** 2)  # zero below the maximum
    # The penalties integrate along the coils (and over the boundary): divide by the scale of a unit violation.
    L, n = jnp.mean(c.length), len(c.length)
    curvature = loss_coil_curvature(c, INSIDE * MAX_CURVATURE) / ((INSIDE * MAX_CURVATURE)**2 * L * n)
    coil_distance = loss_coil_separation(c, OUTSIDE * MIN_COIL_DISTANCE) / (OUTSIDE * MIN_COIL_DISTANCE * L) ** 2
    d = OUTSIDE * MIN_SURFACE_DISTANCE
    surface_distance = loss_coil_surface_distance(c, torus, d) / (d**2 * L)
    return (normal_field + LENGTH_WEIGHT * length + CURVATURE_WEIGHT * curvature
            + COIL_DISTANCE_WEIGHT * coil_distance + SURFACE_DISTANCE_WEIGHT * surface_distance)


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
