"""Geometry and sampled dipole response for winding-surface optimization."""

import jax
import solvax  # noqa: F401  Install CPU hang guards before JAX traces these kernels.
import jax.numpy as jnp

from essos.constants import mu_0


def extend_via_normal_dofs(surface, offset):
    """Refit the stellarator-symmetric Fourier modes after a normal offset."""
    # ESSOS normals point inward for the poloidal orientation used here.
    points = surface.gamma - offset * surface.unitnormal
    radius = jnp.linalg.norm(points[..., :2], axis=-1)
    phi = jnp.arctan2(points[..., 1], points[..., 0])
    # The offset changes the geometric toroidal angle. Refit R and Z at
    # those angles in the original Fourier basis.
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


def smooth_minimum_distance(surface1, surface2, sharpness):
    points1 = surface1.gamma.reshape(-1, 3)
    points2 = surface2.gamma.reshape(-1, 3)
    distances = jnp.linalg.norm(points1[:, None, :] - points2[None, :, :], axis=2).ravel()
    return jnp.sum(jax.nn.softmax(-sharpness * distances) * distances)
