"""Fit a circular coil's axial position and current to its magnetic field on axis."""

from pathlib import Path

import jax
import jax.numpy as jnp
from scipy.optimize import minimize

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos.coils import Coils, Curves
from essos.constants import mu_0
from essos.fields import BiotSavart

with Path(__file__).with_suffix(".toml").open("rb") as case_file:
    case = tomllib.load(case_file)
coil_radius = case["coil_radius_m"]
n_segments = case["n_segments"]
initial_coil_current = case["initial_coil_current_a"]
target_coil_current = case["target_coil_current_a"]
target_coil_center_z = case["target_coil_center_z_m"]
axis_z = jnp.array(case["axis_z_m"])
free_dofs = case["free_dofs"]

# Start with a circular loop in the xy plane, x = R cos(t) and y = R sin(t).
coefficients = jnp.array([[[0, 0, coil_radius], [0, coil_radius, 0], [0, 0, 0]]])
curves = Curves(coefficients, n_segments=n_segments, stellsym=False)
coils = Coils(curves, [initial_coil_current])

# Use print(coils.dof_names) to list the selectable variables for this coil set.
# This order-one case has coil[0].xc(0), coil[0].yc(0), and coil[0].zc(0)
# for the center, coil[0].xs(1), coil[0].ys(1), and coil[0].zs(1) for sin(t),
# coil[0].xc(1), coil[0].yc(1), and coil[0].zc(1) for cos(t), and coil[0].current.
# The first x harmonic (x1) splits into xc(1) * cos(t) and xs(1) * sin(t).
# Add either name in the TOML file or uncomment its line here.
# free_dofs = [*free_dofs, "coil[0].xc(1)"]  # Vary the x radius.
# free_dofs = [*free_dofs, "coil[0].xs(1)"]  # Vary the x harmonic's phase and amplitude.

# Give the optimizer only the named variables. The rebuild function inserts
# each trial value into the original coil, preserving all other coefficients.
initial_dofs, rebuild_coils = coils.free_dofs(*free_dofs)

# Compute the target axial field of the displaced loop at each point on the z axis.
axis_points = jnp.stack((jnp.zeros_like(axis_z), jnp.zeros_like(axis_z), axis_z), axis=-1)
axial_distance = axis_z - target_coil_center_z
target_B_z = mu_0 * target_coil_current * coil_radius**2 / (
    2 * (coil_radius**2 + axial_distance**2)**1.5
)


def relative_field_error(free_values):
    # Evaluate the Biot-Savart field at both points and compare its z component.
    field = BiotSavart(rebuild_coils(free_values))
    B_z = jax.vmap(field.B)(axis_points)[:, 2]
    return jnp.mean((B_z / target_B_z - 1)**2)


# Compile the objective and its gradient together for the L-BFGS-B iterations.
value_and_grad = jax.jit(jax.value_and_grad(relative_field_error))
initial_error, _ = value_and_grad(initial_dofs)
result = minimize(value_and_grad, initial_dofs, jac=True, method="L-BFGS-B", options={"gtol": 1e-9})
optimized_coils = rebuild_coils(result.x)

# Check every fixed variable against its starting value and report the fitted coil.
fixed_indices = [i for i, name in enumerate(coils.dof_names) if name not in free_dofs]
assert jnp.array_equal(optimized_coils.dofs[jnp.array(fixed_indices, dtype=int)],
                       coils.dofs[jnp.array(fixed_indices, dtype=int)])
print(f"Optimized {', '.join(free_dofs)}")
print(f"Mean squared relative field error {initial_error:.3e} to {result.fun:.3e}")
print(f"Fitted axial position {optimized_coils.gamma[0, 0, 2]:.6f} m, current {optimized_coils.currents[0]:.2f} A")
