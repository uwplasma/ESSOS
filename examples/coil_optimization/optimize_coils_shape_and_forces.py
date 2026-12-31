"""Coils with low bending and low forces whose normal field only has to stay below a tolerance.

Three objectives on the reactor-scale Landreman-Paul QA:
- ``loss_BdotN_constraint`` is zero where |B.n|/|B| is below MAX_NORMAL_FIELD, so accuracy is a limit, not a goal,
- ``loss_mean_squared_curvature`` penalizes coils whose mean squared curvature exceeds MAX_MEAN_SQUARED_CURVATURE,
- ``loss_lorentz_force_coils`` penalizes the force per unit length above MAX_FORCE, with the self force of a
  circular conductor of radius CONDUCTOR_RADIUS.
There is no TOML deck for these objectives. For penalties on the largest curvature and force, see
examples/input_files/optimize_coils_3_forces.toml.
"""
import os
from time import time
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart, Vmec
from essos.surfaces import SurfaceRZFourier
from essos.objective_functions import (coil_mean_squared_curvature, coil_summary, currents_for_wout,
                                       loss_BdotN_constraint, loss_coil_length, loss_coil_separation,
                                       loss_lorentz_force_coils, loss_mean_squared_curvature, print_coil_summary)

# Inputs
WOUT = os.path.join(os.path.dirname(__file__), "..", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
COILS_PER_HALF_PERIOD = 4   # repeated by the field periods and stellarator symmetry: 16 coils
ORDER = 5                   # Fourier modes of each coil coordinate
SEGMENTS = 100              # quadrature points along each coil
MAJOR_RADIUS = 10.0         # m, of the initial circular coils
MINOR_RADIUS = 5.0          # m
MAX_NORMAL_FIELD = 5e-3     # |B.n|/|B| allowed at each boundary point
NORMAL_FIELD_WEIGHT = 10.0
MAX_MEAN_SQUARED_CURVATURE = 0.05  # 1/m^2, a circle of radius 5 m has 0.04
CURVATURE_WEIGHT = 1e4
MAX_FORCE = 1.0e8           # N/m
FORCE_WEIGHT = 300.0
CONDUCTOR_RADIUS = 0.5      # m, of the winding pack
TARGET_LENGTH = 47.0        # m, per coil
LENGTH_WEIGHT = 1e-2
MIN_COIL_DISTANCE = 1.2     # m, wider than two conductor radii
COIL_DISTANCE_WEIGHT = 1.0
MAX_EVALUATIONS = 300
GRID = 60                   # poloidal and toroidal points on a half period of the boundary
# A quadratic penalty leaves a small violation, and |B.n| can peak between grid points: each acts 5% inside its limit.
INSIDE = 0.95

vmec = Vmec(WOUT)
surface = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=GRID, nphi=GRID, range_torus="half period")
coils = Coils(curves=CreateEquallySpacedCurves(COILS_PER_HALF_PERIOD, ORDER, MAJOR_RADIUS, MINOR_RADIUS,
                                               n_segments=SEGMENTS, nfp=vmec.nfp, stellsym=True),
              currents=[1.0] * COILS_PER_HALF_PERIOD)


def terms(dofs):
    c = coils.with_dofs(dofs)
    physical = currents_for_wout(c, vmec)  # forces need the currents that give the on-axis |B| of the equilibrium
    normal_field = loss_BdotN_constraint(BiotSavart(c), surface, target_tol=(INSIDE * MAX_NORMAL_FIELD)**2)
    curvature = loss_mean_squared_curvature(c, INSIDE * MAX_MEAN_SQUARED_CURVATURE)
    force = loss_lorentz_force_coils(physical, p=2, threshold=INSIDE * MAX_FORCE, conductor_radius=CONDUCTOR_RADIUS)
    return jnp.stack([NORMAL_FIELD_WEIGHT * normal_field, CURVATURE_WEIGHT * curvature,
                      FORCE_WEIGHT * force / MAX_FORCE**2, LENGTH_WEIGHT * loss_coil_length(c, TARGET_LENGTH),
                      COIL_DISTANCE_WEIGHT * loss_coil_separation(c, MIN_COIL_DISTANCE / INSIDE)])


start = time()
value_and_grad = jax.jit(jax.value_and_grad(lambda dofs: jnp.sum(terms(dofs))))
result = minimize(value_and_grad, coils.dofs, jac=True, method="L-BFGS-B", options={"maxfun": MAX_EVALUATIONS})
print(f"{result.nfev} evaluations, {time() - start:.1f} s")
for name, before, after in zip(("normal field", "mean squared curvature", "force", "length", "coil distance"),
                               terms(coils.dofs), terms(jnp.asarray(result.x))):
    print(f"  {name:<24s}{before:.3e} -> {after:.3e}")

optimized = currents_for_wout(coils.with_dofs(jnp.asarray(result.x)), vmec)
print_coil_summary(coil_summary(optimized, vmec, CONDUCTOR_RADIUS))
print(f"largest mean squared curvature {jnp.max(coil_mean_squared_curvature(optimized)):.4f} 1/m^2")
print(f"limits: |B.n|/|B| {MAX_NORMAL_FIELD:.2e}, force {MAX_FORCE / 1e6:.0f} MN/m, mean squared curvature "
      f"{MAX_MEAN_SQUARED_CURVATURE} 1/m^2, coil-coil distance {MIN_COIL_DISTANCE} m")

fig = plt.figure(figsize=(10, 5))
for i, (label, c) in enumerate({"initial": coils, "optimized": optimized}.items()):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    c.plot(ax=ax, show=False)
    surface.plot(ax=ax, show=False)
    ax.set_title(label)
plt.savefig(os.path.basename(__file__).replace(".py", ".png"), dpi=120)
