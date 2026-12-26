import os
import subprocess
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from essos.surfaces import SurfaceRZFourier

RC = jnp.array([1., .05, .01, .02, .03, .3, .04, -.02])
ZS = jnp.array([0., .04, .01, -.01, .02, .3, .03, .01])


@pytest.mark.parametrize("name", ["mpol", "ntor"])
@pytest.mark.parametrize("value", [2.9, 2.0, True, np.bool_(False)])
def test_surface_mode_limits_reject_nonintegers(name, value):
    modes = {"mpol": 0, "ntor": 0, name: value}
    with pytest.raises(TypeError, match=rf"{name} must be a non-negative integer"):
        SurfaceRZFourier(jnp.array([1.0]), jnp.array([0.0]), nfp=1, **modes)


def test_surface_mode_limits_accept_integer_scalars():
    surface = SurfaceRZFourier(RC, ZS, nfp=3, mpol=np.int64(1), ntor=jnp.int32(2))
    assert type(surface.mpol) is int and surface.mpol == 1
    assert type(surface.ntor) is int and surface.ntor == 2

@pytest.mark.parametrize("close", [False, True])
def test_circular_torus_volume_and_area(close):
    R0, a = 1.0, 0.3
    s = SurfaceRZFourier(jnp.array([R0, a]), jnp.array([0.0, a]), nfp=1, mpol=1, ntor=0,
                         ntheta=32, nphi=32, close=close)
    np.testing.assert_allclose(s.volume, 2 * np.pi**2 * R0 * a**2, rtol=1e-12)
    np.testing.assert_allclose(s.area, 4 * np.pi**2 * R0 * a, rtol=1e-12)
    # B = B0 z: B.n = B0 sin(theta), dS = a (R0 + a cos(theta)) dtheta dphi.
    import equinox as eqx
    from essos.surfaces import SquaredFlux
    B0 = 0.7

    class Uniform(eqx.Module):
        def B(self, x):
            return jnp.array([0., 0., B0])

    field = Uniform()
    for definition, expected in (("quadratic flux", np.pi**2 * R0 * a * B0**2), ("local", np.pi**2 * R0 * a),
                                 ("normalized", 0.25)):
        np.testing.assert_allclose(SquaredFlux(s, field, definition), expected, rtol=1e-12)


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


class _UniformField:
    """B = B0 e_z with vector potential A = B0/2 (-y, x, 0); a pytree with no leaves so it can enter jit."""
    def __init__(self, B0=2.0):
        self.B0 = B0

    def B(self, x):
        return jnp.array([0.0, 0.0, self.B0])

    def AbsB(self, x):
        return jnp.asarray(self.B0)

    def A(self, x):
        return 0.5 * self.B0 * jnp.array([-x[1], x[0], 0.0])


jax.tree_util.register_pytree_node(_UniformField, lambda f: ((), f.B0), lambda b0, _: _UniformField(b0))


def test_circular_torus_squared_flux_definitions_and_boundary_flux():
    """Uniform B0 e_z on a circular torus: n_z = sin(theta), |n| = a (R + a cos theta).

    mean(sin^2 theta |n|) = a R / 2 and the torus has (2 pi)^2 of parameter measure, so the quadratic flux is
    (2 pi)^2 B0^2 a R / 4, the local one (2 pi)^2 a R / 4 and the normalised one 1/4 (the share of B^2 crossing the surface); B.n/|B| = n_z.
    Stokes: the loop integral of A over a poloidal or toroidal circle equals B through its disc.
    """
    from essos.surfaces import (BdotN, BdotN_over_B, B_on_surface, SquaredFlux, poloidal_flux,
                                toroidal_flux)
    R, a, B0, n = 3.0, 0.4, 2.0, 64
    s = SurfaceRZFourier(jnp.array([R, a]), jnp.array([0.0, a]), nfp=1, mpol=1, ntor=0,
                         ntheta=n, nphi=n, close=False)
    field = _UniformField(B0)
    np.testing.assert_allclose(B_on_surface(s, field)[..., 2], B0)
    nz = s.unitnormal[..., 2]
    np.testing.assert_allclose(BdotN(s, field), B0 * nz, atol=1e-13)
    np.testing.assert_allclose(BdotN_over_B(s, field), nz, atol=1e-13)
    np.testing.assert_allclose(SquaredFlux(s, field, "quadratic flux"), (2 * np.pi) ** 2 * B0 ** 2 * a * R / 4, rtol=1e-12)
    np.testing.assert_allclose(SquaredFlux(s, field), (2 * np.pi) ** 2 * a * R / 4, rtol=1e-12)
    np.testing.assert_allclose(SquaredFlux(s, field, "normalized"), 0.25, rtol=1e-12)
    with pytest.raises(ValueError, match="Unknown definition"):
        SquaredFlux(s, field, "bogus")
    disc = lambda r: np.pi * r ** 2  # the periodic tangent quadrature integrates the circle exactly
    # the toroidal circle at theta index 0 has radius R + a; the poloidal circle has radius a (field is axial)
    np.testing.assert_allclose(abs(poloidal_flux(s, field, 0)), B0 * disc(R + a), rtol=1e-12)
    np.testing.assert_allclose(toroidal_flux(s, field, 0), 0.0, atol=1e-12)  # B has no component through a phi = const disc


def test_surface_setters_validation_exports_and_signed_distance(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from essos.surfaces import (SurfaceRZFourier,
                                signed_distance_from_surface_jax, surfacerzfourier_from_boundary)
    R, a = 1.0, 0.3
    s = SurfaceRZFourier(jnp.array([R, a]), jnp.array([0.0, a]), nfp=1, mpol=1, ntor=0, ntheta=24, nphi=24, close=False)
    # setters invalidate the geometry; partner tables must keep the shape of rc
    area = s.area
    s.rc = jnp.array([R, 2 * a])
    s.zs = jnp.array([0.0, 2 * a])
    np.testing.assert_allclose(s.area, 4 * np.pi ** 2 * R * 2 * a, rtol=1e-12)
    assert s.area > area
    s.rs = jnp.zeros(2)
    s.zc = jnp.zeros(2)
    for name in ("rs", "zc"):
        with pytest.raises(ValueError, match="must match rc.shape"):
            setattr(s, name, jnp.zeros(3))
    s.rs = None
    s.zc = None
    s.ntheta, s.nphi, s.close, s.range_torus = 16, 20, True, "full torus"
    assert s.gamma.shape == (20, 16, 3)
    s.scaling_type, s.scaling_factor = "L1", 0.2
    assert s.scaling_type == 1
    with pytest.raises(ValueError):
        SurfaceRZFourier(jnp.ones(2), jnp.ones(2), nfp=1, mpol=1, ntor=0, rs=jnp.ones(3))
    with pytest.raises(NotImplementedError):
        s.plot(close=True)
    # nested lists with None holes (VMEC namelist style) become a zero padded array
    with pytest.raises(ValueError, match="equal shape"):
        surfacerzfourier_from_boundary(jnp.zeros((3, 2)), jnp.zeros((5, 2)), 1)
    with pytest.raises(ValueError, match="must match rbc.shape"):
        surfacerzfourier_from_boundary(jnp.zeros((3, 2)), jnp.zeros((3, 2)), 1, rbs=jnp.zeros((5, 2)))

    # plot and VTK export (with and without a field's B.n/|B| and |B|)
    s.plot(show=False)
    s.plot(show=False, axis_equal=False)
    plt.close("all")
    s.to_vtk(str(tmp_path / "plain"))
    s.to_vtk(str(tmp_path / "with_field"), extra_data={"w": np.zeros((1, 20, 16))}, field=_UniformField())

    # signed distance to a circular torus: +(a - d) inside, -(d - a) outside, with the plane approximation
    t = SurfaceRZFourier(jnp.array([R, a]), jnp.array([0.0, a]), nfp=1, mpol=1, ntor=0, ntheta=64, nphi=64, close=False)
    pts = jnp.array([[R, 0.0, 0.0], [R + 2 * a, 0.0, 0.0], [R + 0.5 * a, 0.0, 0.0]])
    expected = np.array([a, -a, 0.5 * a])
    for fun in (signed_distance_from_surface_jax,):  # one point per call
        got = np.concatenate([np.asarray(fun(p, t)) for p in pts])
        np.testing.assert_allclose(got, expected, atol=2e-3)
        np.testing.assert_allclose(fun(pts, t), expected, atol=2e-3)  # a batch of points gives one distance each


# SIMSOPT 1.10.7 and 1.11.1, full torus, 32 x 32 points: SquaredFlux(surface, BiotSavart(coils_via_symmetries(...)),
# definition).J(), dJ along v_k = sin(1 + k) over the base-curve dofs, dJ/dI of the four base currents, and dJ of
# the first three curve dofs, for the coils and boundary loaded below.
SIMSOPT_SQUARED_FLUX = {
    "quadratic flux": (0.0015371102024469593, 0.025811703742100622,
                       [7.033698235984576e-09, 7.905091637519413e-09, 8.05956941991598e-09, 7.74384475763028e-09],
                       [0.014905299530073012, 0.0007880556289943546, -0.01159790034524593]),
    "normalized": (0.0018731053549893475, 0.031188615579313406,
                   [-1.7573492886413003e-09, -1.6618587392015578e-10, 8.431671898501097e-10, 1.0803679728743138e-09],
                   [0.0178805393325929, 0.0009361300783638725, -0.013893719972785306]),
    "local": (0.015014254138214476, 0.2541949351457553,
              [-3.922300928810166e-08, -1.280132289116158e-08, 1.5622662526605715e-08, 3.6401669656417646e-08],
              [0.14040513999761287, 0.006853630040430432, -0.10711978406610913]),
}


@pytest.mark.parametrize("definition", list(SIMSOPT_SQUARED_FLUX))
def test_squared_flux_and_its_coil_derivatives_match_simsopt(definition):
    from pathlib import Path
    from essos.coils import Coils
    from essos.fields import BiotSavart
    from essos.surfaces import SquaredFlux
    inputs = Path(__file__).resolve().parents[1] / "examples" / "input_files"
    coils = Coils.from_json(inputs / "ESSOS_biot_savart_LandremanPaulQA.json")
    surface = SurfaceRZFourier.from_input_file(inputs / "input.LandremanPaul2021_QA_beta0p5_bootstrap",
                                               ntheta=32, nphi=32, close=False)
    value, grad = jax.value_and_grad(lambda dofs: SquaredFlux(surface, BiotSavart(coils.with_dofs(dofs)), definition))(
        coils.dofs)
    n = coils.dofs_curves.size
    j, dj_direction, dj_currents, dj_first = SIMSOPT_SQUARED_FLUX[definition]
    np.testing.assert_allclose(float(value), j, rtol=1e-10)
    np.testing.assert_allclose(float(grad[:n] @ np.sin(1.0 + np.arange(n))), dj_direction, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(grad[:3]), dj_first, rtol=1e-10)
    # ESSOS optimizes the currents divided by currents_scale, SIMSOPT the currents in A.
    np.testing.assert_allclose(np.asarray(grad[n:]) / coils.currents_scale, dj_currents, rtol=1e-9,
                               atol=1e-10 * np.max(np.abs(dj_currents)))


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
        monkeypatch.setattr(surfaces, "_device_mesh", lambda: mesh)
        surfaces.B_on_surface.clear_cache()
        for chunk in (None, np.int64(7), jnp.int32(7)):
            got = lambda d: surfaces.B_on_surface(s, BiotSavart(coils.with_dofs(d)), chunk)
            np.testing.assert_allclose(got(coils.dofs), ref, rtol=1e-13, atol=1e-13 * float(jnp.abs(ref).max()))
            np.testing.assert_allclose(jax.grad(lambda d: loss(got(d)))(coils.dofs), gref, rtol=1e-10,
                                       atol=1e-12 * float(jnp.abs(gref).max()))
        for chunk in (2.9, 7.0, True, np.bool_(False)):
            with pytest.raises(TypeError, match="chunk_size must be a non-negative integer"):
                surfaces.B_on_surface(s, BiotSavart(coils), chunk)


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


MODULE_FIELD_ON_DEVICES = """
import jax, jax.numpy as jnp, numpy as np, equinox as eqx
jax.config.update("jax_enable_x64", True)
from essos.fields import evaluate
from essos.surfaces import SurfaceRZFourier, B_on_surface
assert len(jax.devices()) == 2

class Field(eqx.Module):  # array leaves, so the field is not hashable under jit
    a: jax.Array
    def B(self, x):
        return self.a * jnp.array([x[1], x[0] ** 2, jnp.sin(self.a * x[2])])

surface = SurfaceRZFourier(jnp.array([3., 1.]), jnp.array([0., 1.]), nfp=1, mpol=1, ntor=0, ntheta=6, nphi=5)
points = surface.gamma.reshape(-1, 3)
reference = lambda a: jnp.sum(jax.vmap(Field(a).B)(points) ** 2)
for total in (lambda a: jnp.sum(B_on_surface(surface, Field(a), chunk_size=4) ** 2),
              lambda a: jnp.sum(evaluate(Field(a), points, chunk_size=4) ** 2)):
    np.testing.assert_allclose(jax.jit(total)(0.7), reference(0.7), rtol=1e-12)
    h = 1e-6
    np.testing.assert_allclose(jax.grad(total)(0.7), (total(0.7 + h) - total(0.7 - h)) / (2 * h), rtol=1e-7)
print("ok")
"""


def test_module_field_with_array_leaves_on_several_devices():
    env = os.environ | {"ESSOS_CPU_DEVICES": "2", "JAX_PLATFORMS": "cpu"}
    env.pop("XLA_FLAGS", None)
    out = subprocess.run([sys.executable, "-c", MODULE_FIELD_ON_DEVICES], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0 and out.stdout.split()[-1] == "ok", out.stderr[-2000:]


def test_surface_free_dofs_hold_frozen_modes_and_match_the_torus_volume_gradient():
    R0, a = 1.5, 0.3
    surface = SurfaceRZFourier(rc=jnp.array([R0, a]), zs=jnp.array([0., a]), nfp=1, mpol=1, ntor=0)
    assert surface.dof_names == ("rc(0,0)", "rc(1,0)", "zs(0,0)", "zs(1,0)")
    start, rebuild = surface.free_dofs("rc(0,0)", "rc(1,0)")
    np.testing.assert_array_equal(start, [R0, a])
    moved = rebuild(start + jnp.array([0.1, 0.2]))
    np.testing.assert_allclose(moved.rc, [R0 + 0.1, a + 0.2])
    np.testing.assert_array_equal(moved.zs, [0., a])
    np.testing.assert_array_equal(surface.rc, [R0, a])
    # A torus with an elliptical section of half axes rc(1,0) and zs(1,0) has the volume 2 pi^2 R0 rc(1,0) zs(1,0).
    grad = jax.grad(lambda values: rebuild(values).volume)(start)
    np.testing.assert_allclose(grad, [2 * np.pi**2 * a**2, 2 * np.pi**2 * R0 * a], rtol=1e-10)
    with pytest.raises(ValueError, match="unknown surface DOF"):
        surface.free_dofs("rc(2,0)")
    with pytest.raises(ValueError, match="must be unique"):
        surface.free_dofs("rc(0,0)", "rc(0,0)")


def test_every_surface_dof_name_moves_the_mode_it_names():
    nfp, factor, step = 3, 0.3, 0.1
    modes = 5  # (0,0), (0,1), (1,-1), (1,0), (1,1)
    rc, zs, rs, zc = 0.01 * np.random.default_rng(0).normal(size=(4, modes)) + np.eye(4, modes) * [[2.], [0.], [0.], [0.]]
    surface = SurfaceRZFourier(rc=jnp.array(rc), zs=jnp.array(zs), rs=jnp.array(rs), zc=jnp.array(zc), nfp=nfp, mpol=1, ntor=1,
                               ntheta=7, nphi=8, scaling_factor=factor)
    theta, phi = np.meshgrid(np.linspace(0, 2 * np.pi, 7), np.linspace(0, 2 * np.pi, 8))
    radius_height = lambda s: np.stack([np.hypot(s.gamma[..., 0], s.gamma[..., 1]), s.gamma[..., 2]])
    before = radius_height(surface)
    assert len(set(surface.dof_names)) == 4 * modes
    for name in surface.dof_names:
        start, rebuild = surface.free_dofs(name)
        m, n = map(int, name[3:-1].split(","))
        wave = (np.cos if name[1] == "c" else np.sin)(m * theta - nfp * n * phi)
        expected = np.zeros_like(before)
        expected["rz".index(name[0])] = step * np.exp(-factor * np.hypot(m, nfp * n)) * wave
        np.testing.assert_allclose(radius_height(rebuild(start + step)) - before, expected, atol=1e-13, err_msg=name)


def test_free_surface_dofs_example(tmp_path):
    import runpy
    from pathlib import Path
    example = Path(__file__).resolve().parents[1] / "examples" / "simple_examples" / "free_surface_dofs.py"
    script = tmp_path / example.name
    for suffix in (".py", ".toml"):
        script.with_suffix(suffix).write_bytes(example.with_suffix(suffix).read_bytes())
    case = runpy.run_path(str(script))
    np.testing.assert_allclose(case["fitted"].rc, [1.8, 0.3], rtol=1e-6)
    np.testing.assert_allclose(case["fitted"].zs, [0., 0.3])
    assert case["OUTPUT"].is_file()
