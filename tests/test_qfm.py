"""qfm_surface recovers the exact flux surface of an axisymmetric field whose surfaces are circles."""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from essos.surfaces import SurfaceRZFourier, qfm_surface

jax.config.update("jax_enable_x64", True)

R0, MINOR = 1.5, 0.3
NFP = 2


class CircleField(eqx.Module):
    """B = B0 R0 / R e_phi + poloidal field along the circles (R - R0)^2 + Z^2 = const about (R0, 0)."""
    def B(self, xyz):
        R = jnp.hypot(xyz[0], xyz[1])
        c, s = xyz[0] / R, xyz[1] / R
        B_R, B_Z, B_phi = -0.4 * xyz[2] / R, 0.4 * (R - R0) / R, 2.0 * R0 / R
        return jnp.array([B_R * c - B_phi * s, B_R * s + B_phi * c, B_Z])


def start_surface():
    # modes (m, n) in order (0,0), (0,1), (1,-1), (1,0), (1,1), (2,-1), (2,0), (2,1); ntor=1, mpol=2
    rc = jnp.array([R0 + 0.05, 0.02, 0.01, MINOR * 1.1, -0.015, 0.012, 0.02, 0.01])
    zs = jnp.array([0.0, 0.01, -0.012, MINOR * 0.9, 0.015, 0.01, -0.02, 0.01])
    return SurfaceRZFourier(rc, zs, nfp=NFP, mpol=2, ntor=1, ntheta=16, nphi=16, close=False)


def test_qfm_recovers_circle():
    surface = start_surface()
    target = 2 * np.pi**2 * R0 * MINOR**2
    flux0 = qfm_surface(CircleField(), surface, volume=target, maxiter=0)[1].quadratic_flux
    result_surface, result = qfm_surface(CircleField(), surface, volume=target)
    assert flux0 > 1e-4
    assert result.quadratic_flux < 1e-20 and result.message == "converged"
    assert result.volume_error < 1e-8
    # the starting surface is untouched
    assert float(surface.rc[0]) == R0 + 0.05
    # Fit a circle to the section at phi = 0 (first grid row) and compare with the analytic one.
    R, Z = np.asarray(result_surface.gamma[0, :, 0]), np.asarray(result_surface.gamma[0, :, 2])
    a, b, c = np.linalg.lstsq(np.stack([2 * R, 2 * Z, np.ones_like(R)], 1), R**2 + Z**2, rcond=None)[0]
    radius = np.sqrt(c + a**2 + b**2)
    assert abs(a - R0) < 1e-9 and abs(b) < 1e-9
    assert abs(radius - MINOR) < 1e-9


def test_qfm_needs_float64():
    import pytest
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="float64"):
            qfm_surface(CircleField(), start_surface())
    finally:
        jax.config.update("jax_enable_x64", True)
