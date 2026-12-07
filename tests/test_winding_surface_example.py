import jax.numpy as jnp
import numpy as np

from essos._winding_surface import dipole_induction_matrix, extend_via_normal_dofs, smooth_minimum_distance
from essos.constants import mu_0
from essos.surfaces import SurfaceRZFourier


def test_winding_surface_normal_offset_and_dipole_proxy():
    major_radius, minor_radius, offset = 2.0, 0.3, 0.15
    plasma = SurfaceRZFourier(jnp.array([major_radius, minor_radius]), jnp.array([0.0, minor_radius]),
                              nfp=1, mpol=1, ntor=0, ntheta=8, nphi=8, close=False)
    winding = SurfaceRZFourier(plasma.rc, plasma.zs, nfp=1, mpol=1, ntor=0, ntheta=8, nphi=8, close=False)
    winding.dofs = extend_via_normal_dofs(plasma, offset)

    # Parallel circular tori differ only in the minor radius.
    np.testing.assert_allclose(winding.rc, [major_radius, minor_radius + offset], atol=1e-6)
    np.testing.assert_allclose(winding.zs, [0.0, minor_radius + offset], atol=1e-6)
    np.testing.assert_allclose(smooth_minimum_distance(plasma, winding, sharpness=300.0), offset, atol=1e-6)

    # Along its axis, a unit dipole gives B = mu_0 / (2 pi r^3).
    normal = jnp.array([[0.0, 0.0, 1.0]])
    induction = dipole_induction_matrix(offset * normal, jnp.zeros_like(normal), normal, normal)
    np.testing.assert_allclose(induction[0, 0], mu_0 / (2 * np.pi * offset**3), rtol=1e-6)
