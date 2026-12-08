"""Optimize a winding surface around the Landreman-Paul QA plasma boundary.

The objective favors a broad singular-value spectrum of the sampled normal
field from surface dipoles, together with larger volume and smaller poloidal
Fourier coefficients. The spectrum is a proxy for field controllability. The
operator includes the surface Jacobians, so it is a quadrature of the integral
operator and does not depend on the grid. The summed singular values keep the
operator from weakening while the entropy rises.
The clearance and minimum area-element penalties act on sampled geometry.
Coil fitting, continuous clearance and self-intersections require separate checks.
Set the input and optimizer controls in ``examples/winding_surface_opt.toml``.
"""

from copy import copy
from pathlib import Path

import jax
import jax.numpy as jnp
from scipy.optimize import minimize

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos._winding_surface import dipole_induction_matrix, extend_via_normal_dofs, smooth_minimum_distance
from essos.surfaces import SurfaceRZFourier

CASE_FILE = Path(__file__).with_suffix(".toml")
with CASE_FILE.open("rb") as case_file:
    case = tomllib.load(case_file)
WOUT = CASE_FILE.parent / case["wout"]
PLASMA_NTHETA, PLASMA_NPHI = case["plasma_ntheta"], case["plasma_nphi"]
WINDING_NTHETA, WINDING_NPHI = case["winding_ntheta"], case["winding_nphi"]
SVD_WEIGHT = case["svd_weight"]
STRENGTH_WEIGHT = case["strength_weight"]
VOLUME_WEIGHT = case["volume_weight"]
SPECTRAL_WEIGHT = case["spectral_weight"]
DISTANCE_WEIGHT = case["distance_weight"]
MINIMUM_DISTANCE = case["minimum_distance_m"]
DISTANCE_WALL_SCALE = case["distance_wall_scale_m"]
SHARPNESS = case["sharpness_per_m"]
MAXITER = case["maxiter"]
ACTIVE_MPOL = case["active_mpol"]
ACTIVE_NTOR = case["active_ntor"]
COEFFICIENT_STEP_BOUND = case["coefficient_step_bound"]


def singular_value_objective(singular_values):
    probabilities = singular_values / jnp.sum(singular_values)
    entropy = -jnp.sum(probabilities * jnp.log(jnp.maximum(probabilities, jnp.finfo(probabilities.dtype).tiny)))
    return 1 / jnp.maximum(entropy, 1e-16)


def quadrature_weights(surface):
    """Area weights of the periodic trapezoid rule on the full torus."""
    return surface.area_element.reshape(-1) * (2 * jnp.pi) ** 2 / (surface.ntheta * surface.nphi)


def surface_objectives(winding_surface, plasma_surface):
    # Project the field of each winding-surface dipole onto the plasma normals.
    induction = dipole_induction_matrix(
        winding_surface.gamma.reshape(-1, 3), plasma_surface.gamma.reshape(-1, 3),
        winding_surface.unitnormal.reshape(-1, 3), plasma_surface.unitnormal.reshape(-1, 3),
    )
    induction = jnp.sqrt(quadrature_weights(plasma_surface))[:, None] * induction * jnp.sqrt(quadrature_weights(winding_surface))
    singular_values = jnp.linalg.svd(induction, compute_uv=False)
    # A broad singular-value spectrum lowers inverse entropy and favors a
    # wider range of strong normal-field responses.
    spectrum = singular_value_objective(singular_values)
    strength = jnp.sum(singular_values)
    volume = jnp.abs(winding_surface.volume)
    # Weight higher poloidal harmonics more strongly to favor smooth shapes.
    spectral = jnp.sum((winding_surface.xm * winding_surface.rc)**2
                       + (winding_surface.xm * winding_surface.zs)**2)
    # Estimate clearance from the shortest sampled point-to-point distances.
    clearance = smooth_minimum_distance(plasma_surface, winding_surface, SHARPNESS)
    minimum_area = jnp.min(winding_surface.area_element)
    return spectrum, strength, volume, spectral, clearance, minimum_area


# Load the outermost VMEC flux surface on the plasma sampling grid.
print("Loading QA boundary and fitting a normal offset")
plasma_surface = SurfaceRZFourier.from_wout_file(
    WOUT, s=1, ntheta=PLASMA_NTHETA, nphi=PLASMA_NPHI, close=False)

# Offset the boundary outward by one effective minor radius and fit the
# initial winding surface on its own sampling grid.
winding_surface = copy(plasma_surface)
winding_surface.ntheta, winding_surface.nphi = WINDING_NTHETA, WINDING_NPHI
minor_radius = jnp.sqrt(plasma_surface.mean_cross_sectional_area() / jnp.pi)
winding_surface.dofs = extend_via_normal_dofs(winding_surface, minor_radius)

initial_dofs = winding_surface.dofs
# Vary low-order R and Z harmonics, with toroidal mode limits per field period.
# Keep the constant mode and all higher modes at their initial values.
poloidal_modes, toroidal_modes = winding_surface.xm, winding_surface.xn
active_modes = jnp.where(
    ((poloidal_modes != 0) | (toroidal_modes != 0))
    & (poloidal_modes <= ACTIVE_MPOL)
    & (jnp.abs(toroidal_modes) <= ACTIVE_NTOR * winding_surface.nfp)
)[0]
active_indices = jnp.concatenate((active_modes, active_modes + poloidal_modes.size))
initial_active_dofs = initial_dofs[active_indices]
bounds = [(float(value - COEFFICIENT_STEP_BOUND), float(value + COEFFICIENT_STEP_BOUND))
          for value in initial_active_dofs]
spectrum0, strength0, volume0, spectral0, clearance0, _ = surface_objectives(winding_surface, plasma_surface)
print(f"Optimizing {initial_active_dofs.size} Fourier coefficients. Initial soft clearance {clearance0:.3f} m")


def loss(active_dofs):
    candidate = copy(winding_surface)
    candidate.dofs = initial_dofs.at[active_indices].set(active_dofs)
    spectrum, strength, volume, spectral, clearance, minimum_area = surface_objectives(candidate, plasma_surface)
    # Penalize clearance below the specified minimum and nearly collapsed grid cells.
    clearance_penalty = 1 + jnp.tanh((MINIMUM_DISTANCE - clearance) / DISTANCE_WALL_SCALE)
    area_penalty = jnp.square(jnp.maximum(1e-6 - minimum_area, 0.0)) * 1e14
    # Normalize the spectrum, volume, and spectral terms by their starting values.
    strength_penalty = jnp.square(jnp.maximum(1 - strength / strength0, 0.0))
    return (SVD_WEIGHT * spectrum / spectrum0 + STRENGTH_WEIGHT * strength_penalty - VOLUME_WEIGHT * volume / volume0
            + SPECTRAL_WEIGHT * spectral / jnp.maximum(spectral0, 1e-16)
            + DISTANCE_WEIGHT * clearance_penalty + area_penalty)


# JIT-compile the objective and its gradient for the bounded L-BFGS-B solve.
value_and_grad = jax.jit(jax.value_and_grad(loss))


def report_step(intermediate_result):
    print(f"Accepted objective {intermediate_result.fun:.6e}")


result = minimize(value_and_grad, initial_active_dofs, method="L-BFGS-B", jac=True, bounds=bounds,
                  callback=report_step, options={"maxiter": MAXITER})
# Install the optimized coefficients and compare the final metrics.
winding_surface.dofs = initial_dofs.at[active_indices].set(result.x)
spectrum, strength, volume, _, clearance, _ = surface_objectives(winding_surface, plasma_surface)
print(f"Optimizer after {result.nit} iterations: {result.message}")
print(f"Inverse spectral entropy {spectrum0:.6f} to {spectrum:.6f}")
print(f"Sum of singular values {strength0:.6g} to {strength:.6g}")
print(f"Enclosed volume {volume0:.3f} to {volume:.3f} m³")
print(f"Soft clearance {clearance0:.3f} to {clearance:.3f} m")
