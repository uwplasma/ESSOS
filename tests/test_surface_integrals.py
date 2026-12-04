import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from essos.surfaces import SurfaceRZFourier

RC = jnp.array([1., .05, .01, .02, .03, .3, .04, -.02])
ZS = jnp.array([0., .04, .01, -.01, .02, .3, .03, .01])


@pytest.mark.parametrize("close", [False, True])
def test_circular_torus_volume_and_area(close):
    R0, a = 1.0, 0.3
    s = SurfaceRZFourier(jnp.array([R0, a]), jnp.array([0.0, a]), nfp=1, mpol=1, ntor=0,
                         ntheta=32, nphi=32, close=close)
    np.testing.assert_allclose(s.volume, 2 * np.pi**2 * R0 * a**2, rtol=1e-12)
    np.testing.assert_allclose(s.area, 4 * np.pi**2 * R0 * a, rtol=1e-12)


@pytest.mark.parametrize("range_torus,close", [("full torus", False), ("full torus", True),
                                               ("half period", True), ("half period", False)])
def test_shaped_surface_integrals_do_not_depend_on_the_grid(range_torus, close):
    # Volume from fine constant-phi sections integrated over phi.
    nfp = 3
    s = SurfaceRZFourier(RC, ZS, nfp=nfp, mpol=1, ntor=2, ntheta=32, nphi=32, close=close,
                         range_torus=range_torus)
    xm, xn = np.asarray(s.xm), np.asarray(s.xn)
    theta = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    phis = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    volume = 0.0
    for phi in phis:
        angle = xm[:, None] * theta - xn[:, None] * phi
        R = np.asarray(RC) @ np.cos(angle)
        dZ_dtheta = (np.asarray(ZS) * xm) @ np.cos(angle)
        # Per section: dV = (integral R dA) dphi = (1/2) oint R^2 dZ dphi
        volume += abs(np.mean(0.5 * R**2 * dZ_dtheta)) * 2 * np.pi * (2 * np.pi / phis.size)
    np.testing.assert_allclose(s.volume, volume, rtol=1e-8)
    fine = SurfaceRZFourier(RC, ZS, nfp=nfp, mpol=1, ntor=2, ntheta=128, nphi=256, close=False)
    np.testing.assert_allclose(s.area, fine.area, rtol=1e-10)


@pytest.mark.parametrize("definition", ["local", "quadratic flux", "normalized"])
def test_squared_flux_does_not_count_duplicated_end_points(definition):
    import equinox as eqx
    from essos.surfaces import SquaredFlux

    class Field(eqx.Module):  # stellarator-symmetric: toroidal plus vertical
        def B(self, x):
            return jnp.array([-x[1], x[0], 0.]) / (x[0]**2 + x[1]**2) + jnp.array([0., 0., .3])

    flux = [SquaredFlux(SurfaceRZFourier(RC, ZS, nfp=3, mpol=1, ntor=2, ntheta=32, nphi=n, close=close,
                                         range_torus=r), Field(), definition)
            for r, n, close in [("full torus", 96, False), ("full torus", 97, True),
                                ("half period", 48, False), ("half period", 49, True)]]
    np.testing.assert_allclose(flux[1:], flux[0], rtol=1e-6)


@pytest.mark.parametrize("close", [False, True])
def test_half_period_integrals_converge_spectrally(close):
    # Ellipse (a, b) whose centre moves as R0 + d cos(nfp phi): volume 2 pi^2 R0 a b.
    # A left-endpoint half-period grid gave errors 5e-2, 2.5e-2, 1.3e-2 here.
    R0, d, a, b = 1.0, 0.1, 0.3, 0.2
    surface = lambda nphi: SurfaceRZFourier(jnp.array([R0, d, 0, a, 0]), jnp.array([0, 0, 0, b, 0]), nfp=3, mpol=1,
                                            ntor=1, ntheta=32, nphi=nphi, close=close, range_torus="half period")
    for nphi in (3, 5, 9):
        np.testing.assert_allclose(surface(nphi).volume, 2 * np.pi**2 * R0 * a * b, rtol=1e-13)
        np.testing.assert_allclose(surface(nphi + 6).area, surface(64).area, rtol=1e-8)


def test_field_on_surface_in_chunks_and_over_devices_matches_one_vmap(monkeypatch):
    # Chunks of 7 points (the last one shorter), split over two devices, in value and in reverse mode.
    import essos.surfaces as surfaces
    from jax.sharding import Mesh
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart
    s = SurfaceRZFourier(RC, ZS, nfp=3, mpol=1, ntor=2, ntheta=9, nphi=6)
    coils = Coils(curves=CreateEquallySpacedCurves(2, 2, 1.0, 0.6, n_segments=24, nfp=3, stellsym=True), currents=[1e6, 8e5])
    direct = lambda d: jax.vmap(BiotSavart(coils.with_dofs(d)).B)(s.gamma.reshape(-1, 3)).reshape(6, 9, 3)
    loss = lambda B: jnp.sum(jnp.sum(B * s.unitnormal, axis=2) ** 2 / jnp.sum(B**2, axis=2))
    ref, gref = direct(coils.dofs), jax.grad(lambda d: loss(direct(d)))(coils.dofs)
    meshes = [None] + [Mesh(np.asarray(jax.devices()[:2]), ("points",))] * (len(jax.devices()) > 1)
    for mesh in meshes:
        monkeypatch.setattr(surfaces, "_accelerator_mesh", lambda: mesh)
        surfaces.B_on_surface.clear_cache()
        for chunk in (None, 7):
            got = lambda d: surfaces.B_on_surface(s, BiotSavart(coils.with_dofs(d)), chunk)
            np.testing.assert_allclose(got(coils.dofs), ref, rtol=1e-13, atol=1e-13 * float(jnp.abs(ref).max()))
            np.testing.assert_allclose(jax.grad(lambda d: loss(got(d)))(coils.dofs), gref, rtol=1e-10,
                                       atol=1e-12 * float(jnp.abs(gref).max()))


def test_points_per_chunk_override_coil_free_fields_and_equal_chunks(monkeypatch):
    from types import SimpleNamespace
    import essos.surfaces as surfaces
    coils = SimpleNamespace(coils=SimpleNamespace(gamma=np.zeros((64, 200, 3))))
    monkeypatch.setenv("ESSOS_SURFACE_CHUNK", "100")
    assert surfaces._points_per_chunk(coils, 1000) == 100
    monkeypatch.setenv("ESSOS_SURFACE_CHUNK", "0")
    assert surfaces._points_per_chunk(coils, 1000) == 1000
    monkeypatch.delenv("ESSOS_SURFACE_CHUNK")
    assert surfaces._points_per_chunk(SimpleNamespace(), 1000) == 1000  # no coils: one map
    chunk = surfaces._points_per_chunk(coils, 10**6)
    assert 1 <= chunk <= 2**30 // (200 * 64 * 200) + 1
    assert -(-10**6 // chunk) * chunk - 10**6 < -(-10**6 // chunk)  # equal chunks: less than one point of padding each
