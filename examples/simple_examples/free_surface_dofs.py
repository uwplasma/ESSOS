"""Fit the major radius of a torus to a target volume with the minor-radius modes held fixed."""
from pathlib import Path

import jax
import jax.numpy as jnp
from scipy.optimize import minimize

from essos.surfaces import SurfaceRZFourier

jax.config.update("jax_enable_x64", True)

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

with Path(__file__).with_suffix(".toml").open("rb") as stream:
    settings = tomllib.load(stream)
R0, MINOR_RADIUS = settings["major_radius_m"], settings["minor_radius_m"]
TARGET_VOLUME = settings["target_volume_m3"]
FREE_DOFS = settings["free_dofs"]
OUTPUT = Path(__file__).resolve().with_name("free_surface_dofs.vmec")

# Circular torus with rc(1,0) = zs(1,0) = MINOR_RADIUS; only the names in FREE_DOFS change.
surface = SurfaceRZFourier(rc=jnp.array([R0, MINOR_RADIUS]), zs=jnp.array([0., MINOR_RADIUS]),
                           nfp=1, mpol=1, ntor=0, ntheta=32, nphi=32)
print("Surface DOFs:", surface.dof_names)
initial_dofs, rebuild_surface = surface.free_dofs(*FREE_DOFS)


def volume_error(free_values):
    return (rebuild_surface(free_values).volume / TARGET_VOLUME - 1)**2


value_and_grad = jax.jit(jax.value_and_grad(volume_error))
result = minimize(value_and_grad, initial_dofs, jac=True, method="L-BFGS-B", options={"gtol": 1e-14, "ftol": 1e-30})
fitted = rebuild_surface(result.x)
print(f"Optimized {', '.join(FREE_DOFS)}: major radius {R0:.4f} m to {fitted.rc[0]:.4f} m")
print(f"Volume {surface.volume:.5f} m^3 to {fitted.volume:.5f} m^3, target {TARGET_VOLUME:.5f} m^3")
print(f"Frozen rc(1,0) = {fitted.rc[1]:.4f} m, zs(1,0) = {fitted.zs[1]:.4f} m")
fitted.to_vmec(OUTPUT)
print("Wrote", OUTPUT)
