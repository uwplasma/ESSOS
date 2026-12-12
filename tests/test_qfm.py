"""qfm_surface recovers exact flux surfaces: circles of an axisymmetric field, and circles about a helically shifted axis."""
import equinox as eqx
import pytest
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

    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="float64"):
            qfm_surface(CircleField(), start_surface())
    finally:
        jax.config.update("jax_enable_x64", True)


class ShiftedAxisField(eqx.Module):
    """A field tangent to the level sets of psi = (R - R0 - d cos(nfp phi))^2 + Z^2, circles about an axis that moves
    in R with the toroidal angle: R = R0 + d cos(nfp phi) + a cos(theta), Z = a sin(theta) is a flux surface for every
    a, exactly representable with the (m, n) = (0, 1), (1, 0) modes. B is a toroidal plus poloidal vector projected
    onto the surface; the quadratic flux only needs B.n = 0 there, not div B = 0."""
    nfp: int
    d: float = 0.08

    def B(self, xyz):
        R, phi = jnp.hypot(xyz[0], xyz[1]), jnp.arctan2(xyz[1], xyz[0])
        x = R - R0 - self.d * jnp.cos(self.nfp * phi)
        grad = jnp.array([2 * x, 2 * x * self.d * self.nfp * jnp.sin(self.nfp * phi) / R, 2 * xyz[2]])  # (R, phi, Z)
        v = jnp.array([-0.4 * xyz[2], 2.0, 0.4 * x])
        b = v - jnp.dot(v, grad) / jnp.dot(grad, grad) * grad
        c, s = xyz[0] / R, xyz[1] / R
        return jnp.array([b[0] * c - b[1] * s, b[0] * s + b[1] * c, b[2]])


@pytest.mark.parametrize("nfp", [1, 3])
def test_qfm_recovers_a_non_axisymmetric_flux_surface(nfp):
    """The toroidal (n != 0) modes enter the residual, its Jacobian and the volume scaling. The enclosed volume of the
    shifted circles is 2 pi^2 R0 a^2, as for the axisymmetric ones; every recovered grid point must lie on psi = a^2."""
    field = ShiftedAxisField(nfp)
    # modes (m, n) in order (0,0), (0,1), (1,-1), (1,0), (1,1), (2,-1), (2,0), (2,1), (3,-1), (3,0), (3,1). With mpol = 2
    # nfp = 1 ends slowly: a change of the poloidal angle is then not representable and the steps creep along it
    # (quadratic flux 3e-16 and the surface within 1.4e-7 m after 100 steps); mpol = 3 converges in about 20.
    rc = jnp.array([R0 + 0.03, field.d - 0.03, 0.015, MINOR * 1.1, -0.02, 0.01, 0.015, -0.01, 0.005, -0.004, 0.003])
    zs = jnp.array([0.0, 0.02, -0.01, MINOR * 0.9, 0.02, 0.01, -0.015, 0.01, -0.003, 0.004, 0.002])
    start = SurfaceRZFourier(rc, zs, nfp=nfp, mpol=3, ntor=1, ntheta=16, nphi=16, close=False)
    target = 2 * np.pi**2 * R0 * MINOR**2
    surface, result = qfm_surface(field, start, volume=target)
    assert result.quadratic_flux < 1e-20 and result.message == "converged"
    assert result.volume_error < 1e-8
    xyz = np.asarray(surface.gamma).reshape(-1, 3)
    R, phi = np.hypot(xyz[:, 0], xyz[:, 1]), np.arctan2(xyz[:, 1], xyz[:, 0])
    radius = np.hypot(R - R0 - field.d * np.cos(nfp * phi), xyz[:, 2])
    assert np.abs(radius - MINOR).max() < 1e-9
    # Each section is a circle centred on the shifted axis. (Single coefficients are not compared: a change of the
    # poloidal angle moves them at second order without moving the surface.)
    for section in np.asarray(surface.gamma):
        R, Z, phi = np.hypot(section[:, 0], section[:, 1]), section[:, 2], np.arctan2(section[0, 1], section[0, 0])
        centre_R, centre_Z, c = np.linalg.lstsq(np.stack([2 * R, 2 * Z, np.ones_like(R)], 1), R**2 + Z**2, rcond=None)[0]
        assert abs(centre_R - R0 - field.d * np.cos(nfp * phi)) < 1e-9 and abs(centre_Z) < 1e-9


def test_qfm_reports_each_step_and_how_it_stopped():
    calls = []
    _, result = qfm_surface(CircleField(), start_surface(), maxiter=3, callback=lambda *a: calls.append(a))
    assert result.message == "maximum iterations" and [c[0] for c in calls] == [1, 2, 3] and not result.success
    _, result = qfm_surface(CircleField(), start_surface(), ftol=0.999)  # any step lowering by less than 99.9%
    assert result.message == "no further decrease" and result.success
    circle = SurfaceRZFourier(jnp.array([R0, 0, 0, MINOR, 0, 0, 0, 0.0]), jnp.array([0, 0, 0, MINOR, 0, 0, 0, 0.0]),
                              nfp=NFP, mpol=2, ntor=1, ntheta=16, nphi=16, close=False)
    _, result = qfm_surface(CircleField(), circle, tol=0.0, ftol=0.0, maxiter=200)  # at round-off, no step lowers it
    assert result.message == "no step lowers the objective" and not result.success
