import runpy
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from essos.constants import mu_0
from essos.surfaces import SurfaceRZFourier


def test_winding_surface_normal_offset_and_dipole_proxy():
    example = Path(__file__).resolve().parents[1] / "examples" / "winding_surface_opt.py"
    case = runpy.run_path(str(example))
    major_radius, minor_radius, offset = 2.0, 0.3, 0.15
    plasma = SurfaceRZFourier(jnp.array([major_radius, minor_radius]), jnp.array([0.0, minor_radius]),
                              nfp=1, mpol=1, ntor=0, ntheta=8, nphi=8, close=False)
    winding = SurfaceRZFourier(plasma.rc, plasma.zs, nfp=1, mpol=1, ntor=0, ntheta=8, nphi=8, close=False)
    winding.dofs = case["extend_via_normal_dofs"](plasma, offset)

    # Parallel circular tori differ only in the minor radius.
    np.testing.assert_allclose(winding.rc, [major_radius, minor_radius + offset], atol=1e-6)
    np.testing.assert_allclose(winding.zs, [0.0, minor_radius + offset], atol=1e-6)
    np.testing.assert_allclose(case["smooth_minimum_distance"](plasma, winding, case["SHARPNESS"]),
                               offset, atol=1e-6)

    # Along its axis, a unit dipole gives B = mu_0 / (2 pi r^3).
    normal = jnp.array([[0.0, 0.0, 1.0]])
    induction = case["dipole_induction_matrix"](offset * normal, jnp.zeros_like(normal), normal, normal)
    np.testing.assert_allclose(induction[0, 0], mu_0 / (2 * np.pi * offset**3), rtol=1e-6)
