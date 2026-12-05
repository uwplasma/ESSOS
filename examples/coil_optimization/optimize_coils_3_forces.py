"""Coil optimization 3 of 4: example 2 plus arclength variation and the force between coils.

The arclength variation (SIMSOPT's ``ArclengthVariation``) keeps the quadrature points evenly spread along each coil,
so the discretized length, curvature and force stay accurate. The force per unit length I t x B on each coil, from
the other coils and its own regularized self field (Hurwitz, Landreman and Antonsen, arXiv:2310.09313; a circular
conductor of radius CONDUCTOR_RADIUS), is penalized above MAX_FORCE, as SIMSOPT's ``LpCurveForce`` with p = 2.
Forces need physical currents: they are scaled in the loss so that the on-axis |B| is the equilibrium's.
Same physics as ``examples/input_files/optimize_coils_3_forces.toml``.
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
                                      loss_coil_separation, loss_coil_surface_distance, loss_arclength_variation,
                                      coil_force_density)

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
ARCLENGTH_WEIGHT = 0.01
MAX_FORCE = 1.2e8          # N/m; up to 2.0e8 without this penalty
FORCE_WEIGHT = 10.0
CONDUCTOR_RADIUS = 0.5     # m, radius of the winding pack, for the self force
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
    arclength = loss_arclength_variation(c) / (L**2 * n)  # the variance of |gamma'| relative to its mean squared
    physical = currents_for_wout(c, vmec)
    f = jnp.linalg.norm(coil_force_density(physical, CONDUCTOR_RADIUS), axis=-1) / (INSIDE * MAX_FORCE)
    dl = jnp.linalg.norm(c.gamma_dash[:f.shape[0]], axis=-1)  # the base coils; the others carry copies of their force
    force = jnp.mean(jnp.mean(jnp.maximum(f - 1, 0) ** 2 * dl, axis=1) / jnp.mean(dl, axis=1))
    return (normal_field + LENGTH_WEIGHT * length + CURVATURE_WEIGHT * curvature
            + COIL_DISTANCE_WEIGHT * coil_distance + SURFACE_DISTANCE_WEIGHT * surface_distance
            + ARCLENGTH_WEIGHT * arclength + FORCE_WEIGHT * force)


start = time()
value_and_grad = jax.jit(jax.value_and_grad(loss))
result = minimize(value_and_grad, coils.dofs, jac=True, method="L-BFGS-B", options={"maxfun": MAX_EVALUATIONS})
print(f"loss {loss(coils.dofs):.3e} -> {result.fun:.3e} in {result.nfev} evaluations, {time() - start:.1f} s")

# The loss does not depend on the current scale: set it by the on-axis |B| of the equilibrium, then report.
optimized = currents_for_wout(coils.with_dofs(jnp.asarray(result.x)), vmec)
print_coil_summary(coil_summary(optimized, vmec, CONDUCTOR_RADIUS))

ax = plt.figure(figsize=(6, 5)).add_subplot(projection="3d")
optimized.plot(ax=ax, show=False)
surface.plot(ax=ax, show=False)
plt.savefig(os.path.basename(__file__).replace(".py", ".png"), dpi=120)
