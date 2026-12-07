"""Fit a circular coil's axial position and current to two magnetic field values.

The targets use the axial field of a circular current loop from the
Biot-Savart law. The fit varies only the two named DOFs, leaving the radius
and all other Fourier coefficients at their starting values.
"""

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

CASE_FILE = Path(__file__).resolve().parents[1] / "input_files" / "optimize_selected_coil_dofs.toml"
with CASE_FILE.open("rb") as case_file:
    case = tomllib.load(case_file)
RADIUS = case["radius_m"]
SEGMENTS = case["segments"]
INITIAL_CURRENT = case["initial_current_a"]
TARGET_CURRENT = case["target_current_a"]
TARGET_Z = case["target_z_m"]
PROBE_Z = case["probe_z_m"]
FREE_DOFS = case["free_dofs"]

# Counterclockwise loop in the xy plane: x = R cos(t), y = R sin(t).
coefficients = jnp.array([[[0, 0, RADIUS], [0, RADIUS, 0], [0, 0, 0]]])
coils = Coils(Curves(coefficients, n_segments=SEGMENTS, stellsym=False), [INITIAL_CURRENT])
start, rebuild = coils.free_dofs(*FREE_DOFS)

probe_z = jnp.array(PROBE_Z)
probes = jnp.stack((jnp.zeros_like(probe_z), jnp.zeros_like(probe_z), probe_z), axis=-1)
target_bz = mu_0 * TARGET_CURRENT * RADIUS**2 / (2 * (RADIUS**2 + (probe_z - TARGET_Z)**2)**1.5)


def loss(values):
    field = BiotSavart(rebuild(values))
    bz = jax.vmap(field.B)(probes)[:, 2]
    return jnp.mean((bz / target_bz - 1)**2)


print(f"Optimizing {', '.join(FREE_DOFS)}", flush=True)
value_and_grad = jax.jit(jax.value_and_grad(loss))
initial_loss, _ = value_and_grad(start)
result = minimize(value_and_grad, start, jac=True, method="L-BFGS-B", options={"gtol": 1e-9})
optimized = rebuild(result.x)
print(f"Mean squared relative field error {initial_loss:.3e} to {result.fun:.3e}", flush=True)
print(f"Fitted axial position {optimized.gamma[0, 0, 2]:.6f} m, current {optimized.currents[0]:.2f} A", flush=True)
