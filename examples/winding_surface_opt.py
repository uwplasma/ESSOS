"""Optimize a winding surface around the Landreman-Paul QA plasma boundary.

The objective favors a broad singular-value spectrum of the sampled normal
field from surface dipoles, together with larger volume and smaller poloidal
Fourier coefficients. The spectrum is a proxy for field controllability.
The clearance and minimum area-element penalties act on sampled geometry.
Coil fitting, continuous clearance and self-intersections require separate checks.
Set the input and optimizer controls in ``examples/input_files/winding_surface_opt.toml``.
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

from essos.constants import mu_0
from essos.surfaces import SurfaceRZFourier

CASE_FILE = Path(__file__).with_name("input_files") / "winding_surface_opt.toml"
with CASE_FILE.open("rb") as case_file:
    case = tomllib.load(case_file)
WOUT = CASE_FILE.parent / case["wout"]
PLASMA_NTHETA, PLASMA_NPHI = case["plasma_ntheta"], case["plasma_nphi"]
WINDING_NTHETA, WINDING_NPHI = case["winding_ntheta"], case["winding_nphi"]
SVD_WEIGHT = case["svd_weight"]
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


def extend_via_normal_dofs(surface, offset):
    """Refit the stellarator-symmetric Fourier modes after a normal offset."""
    # ESSOS normals point inward for the poloidal orientation used here.
    points = surface.gamma - offset * surface.unitnormal
    radius = jnp.linalg.norm(points[..., :2], axis=-1)
    phi = jnp.arctan2(points[..., 1], points[..., 0])
    angles = surface.xm[:, None, None] * surface.theta2d - surface.xn[:, None, None] * phi
    cos_basis = jnp.cos(angles).reshape(surface.xm.size, -1).T
    sine_modes = (surface.xm != 0) | (surface.xn != 0)
    sin_basis = jnp.sin(angles[sine_modes]).reshape(int(sine_modes.sum()), -1).T
    rc = jnp.linalg.lstsq(cos_basis, radius.ravel(), rcond=None)[0]
    zs = jnp.zeros_like(rc).at[sine_modes].set(
        jnp.linalg.lstsq(sin_basis, points[..., 2].ravel(), rcond=None)[0])
    return jnp.concatenate((rc * surface.scaling, zs * surface.scaling))


def dipole_induction_matrix(winding_points, plasma_points, dipole_normals, plasma_normals):
    """Compute sampled plasma-normal fields from unit normal dipoles."""
    difference = winding_points[None, :, :] - plasma_points[:, None, :]
    distance_squared = jnp.sum(difference**2, axis=2)
    diff_dot_dipole = jnp.einsum("ijk,jk->ij", difference, dipole_normals)
    diff_dot_plasma = jnp.einsum("ijk,ik->ij", difference, plasma_normals)
    dipole_dot_plasma = jnp.einsum("jk,ik->ij", dipole_normals, plasma_normals)
    return (mu_0 / (4 * jnp.pi)) * (
        3 * diff_dot_dipole * diff_dot_plasma - distance_squared * dipole_dot_plasma
    ) / distance_squared**2.5


def singular_value_objective(singular_values):
    probabilities = singular_values / jnp.sum(singular_values)
    entropy = -jnp.sum(probabilities * jnp.log(jnp.maximum(probabilities, jnp.finfo(probabilities.dtype).tiny)))
    return 1 / jnp.maximum(entropy, 1e-16)


def smooth_minimum_distance(surface1, surface2, sharpness):
    points1 = surface1.gamma.reshape(-1, 3)
    points2 = surface2.gamma.reshape(-1, 3)
    distances = jnp.linalg.norm(points1[:, None, :] - points2[None, :, :], axis=2).ravel()
    return jnp.sum(jax.nn.softmax(-sharpness * distances) * distances)


def surface_objectives(winding_surface, plasma_surface):
    induction = dipole_induction_matrix(
        winding_surface.gamma.reshape(-1, 3), plasma_surface.gamma.reshape(-1, 3),
        winding_surface.unitnormal.reshape(-1, 3), plasma_surface.unitnormal.reshape(-1, 3),
    )
    spectrum = singular_value_objective(jnp.linalg.svd(induction, compute_uv=False))
    volume = jnp.abs(winding_surface.volume)
    spectral = jnp.sum((winding_surface.xm * winding_surface.rc)**2
                       + (winding_surface.xm * winding_surface.zs)**2)
    clearance = smooth_minimum_distance(plasma_surface, winding_surface, SHARPNESS)
    minimum_area = jnp.min(winding_surface.area_element)
    return spectrum, volume, spectral, clearance, minimum_area


if __name__ == "__main__":
    print("Loading QA boundary and fitting a normal offset", flush=True)
    plasma_surface = SurfaceRZFourier.from_wout_file(
        WOUT, s=1, ntheta=PLASMA_NTHETA, nphi=PLASMA_NPHI, close=False)
    winding_surface = copy(plasma_surface)
    winding_surface.ntheta, winding_surface.nphi = WINDING_NTHETA, WINDING_NPHI
    minor_radius = jnp.sqrt(plasma_surface.mean_cross_sectional_area() / jnp.pi)
    winding_surface.dofs = extend_via_normal_dofs(winding_surface, minor_radius)

    initial_dofs = winding_surface.dofs
    xm, xn = winding_surface.xm, winding_surface.xn
    active_indices = jnp.where(((xm != 0) | (xn != 0)) & (xm <= ACTIVE_MPOL)
                               & (jnp.abs(xn) <= ACTIVE_NTOR * winding_surface.nfp))[0]
    active_indices = jnp.concatenate((active_indices, active_indices + xm.size))
    start = initial_dofs[active_indices]
    bounds = [(float(value - COEFFICIENT_STEP_BOUND), float(value + COEFFICIENT_STEP_BOUND))
              for value in start]
    spectrum0, volume0, spectral0, clearance0, _ = surface_objectives(winding_surface, plasma_surface)
    print(f"Optimizing {start.size} Fourier coefficients. Initial soft clearance {clearance0:.3f} m",
          flush=True)

    def loss(active_dofs):
        candidate = copy(winding_surface)
        candidate.dofs = initial_dofs.at[active_indices].set(active_dofs)
        spectrum, volume, spectral, clearance, minimum_area = surface_objectives(candidate, plasma_surface)
        clearance_penalty = 1 + jnp.tanh((MINIMUM_DISTANCE - clearance) / DISTANCE_WALL_SCALE)
        area_penalty = jnp.square(jnp.maximum(1e-6 - minimum_area, 0.0)) * 1e14
        return (SVD_WEIGHT * spectrum / spectrum0 - VOLUME_WEIGHT * volume / volume0
                + SPECTRAL_WEIGHT * spectral / jnp.maximum(spectral0, 1e-16)
                + DISTANCE_WEIGHT * clearance_penalty + area_penalty)

    value_and_grad = jax.jit(jax.value_and_grad(loss))

    def report_step(intermediate_result):
        print(f"Accepted objective {intermediate_result.fun:.6e}", flush=True)

    result = minimize(value_and_grad, start, method="L-BFGS-B", jac=True, bounds=bounds,
                      callback=report_step, options={"maxiter": MAXITER})
    winding_surface.dofs = initial_dofs.at[active_indices].set(result.x)
    spectrum, volume, _, clearance, _ = surface_objectives(winding_surface, plasma_surface)
    print(f"Optimizer after {result.nit} iterations: {result.message}", flush=True)
    print(f"Inverse spectral entropy {spectrum0:.6f} to {spectrum:.6f}", flush=True)
    print(f"Enclosed volume {volume0:.3f} to {volume:.3f} m³", flush=True)
    print(f"Soft clearance {clearance0:.3f} to {clearance:.3f} m", flush=True)
