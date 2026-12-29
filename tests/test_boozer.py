"""Boozer-coordinate guiding-centre tracing and Monte Carlo collisions."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import equinox as eqx
from solvax import piecewise_cubic_evaluate

from essos.background_species import BackgroundSpecies, coulomb_logarithm
from essos.boozer import (AXIS_PIECES, BoozerField, BoozerTrace, _rk_step, _spline, collision_kick,
                          guiding_center_rhs, trace_boozer)
from essos.constants import (ALPHA_PARTICLE_CHARGE as Q, ALPHA_PARTICLE_MASS as M, ELECTRON_MASS,
                             ELEMENTARY_CHARGE, EPSILON_0, FUSION_ALPHA_PARTICLE_ENERGY, PROTON_MASS)

B0, EPS, IOTA, G, PSI0 = 5.0, 0.25, 0.4, 40.0, 40.0
V0 = float(np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / M))
# One per stepping loop: dopri8/dopri5 and adaptive8/adaptive differ only in the tableau.
BOOKKEEPING_METHODS = ["rk4", "dopri5", "adaptive"]


def tokamak(nfp=1):
    """|B| = B0 (1 - EPS r cos theta), constant iota and G, I = 0 (axisymmetric)."""
    s = np.linspace(0.005, 0.995, 50)
    bmnc = np.stack([np.full_like(s, B0), -B0 * EPS * np.sqrt(s)])
    return BoozerField.from_booz(s, bmnc, [0, 1], [0, 0], np.full_like(s, IOTA),
                                 np.full_like(s, G), np.zeros_like(s), dpsi_ds=-PSI0, nfp=nfp, angle_grid=None)


def test_radial_spline_is_the_not_a_knot_cubic():
    """Not-a-knot conditions (de Boor 2001, ch. IV): a cubic is reproduced exactly, and
    on general data the pieces, values and slopes are those of SciPy's CubicSpline."""
    from scipy.interpolate import CubicSpline

    x = np.array([0.0, 0.1, 0.25, 0.3, 0.55, 0.8, 1.0])
    y = np.stack([np.sin(3 * x) + x**2, np.exp(-x), 1 - 2 * x**3 + x], axis=1)
    points = np.array([-0.05, 0.0, 0.07, 0.25, 0.42, 0.99, 1.0, 1.1])
    knots, coef = _spline(x, y)
    reference = CubicSpline(x, y, axis=0)
    scale = np.abs(reference.c).max()
    np.testing.assert_allclose(np.asarray(coef), reference.c, rtol=0, atol=1e-12 * scale)
    value, slope = piecewise_cubic_evaluate(knots, coef, jnp.asarray(points), derivative=(0, 1))
    np.testing.assert_allclose(value, reference(points), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(slope, reference(points, 1), rtol=1e-12, atol=1e-14)
    cubic, dcubic = 1 - 2 * points**3 + points, 1 - 6 * points**2
    np.testing.assert_allclose(value[:, 2], cubic, rtol=0, atol=1e-13)
    np.testing.assert_allclose(slope[:, 2], dcubic, rtol=0, atol=1e-12)


def test_field_is_differentiable_in_the_tabulated_spectrum():
    """d|B|/d bmnc at a point, through the radial fit, equals central differences of fresh fits.

    |B| is linear in the table, so the difference quotient is exact up to rounding."""
    s = np.linspace(0.005, 0.995, 20)
    table = np.stack([np.full_like(s, B0), -B0 * EPS * np.sqrt(s) * (1 + s)])
    base = tokamak()
    r, theta, zeta = 0.47, 0.8, 0.0

    def modB(t):
        knots, coef = _spline(np.sqrt(s), jnp.stack([t[0], t[1] / np.sqrt(s)], axis=1))
        return eqx.tree_at(lambda f: (f.r_knots, f.b_coef), base, (knots, coef)).modB_derivatives(r, theta, zeta)[0]

    grad = np.asarray(jax.grad(modB)(jnp.asarray(table)))
    k, h = (1, 9), 1e-3
    step = np.zeros_like(table)
    step[k] = h
    fd = (float(modB(jnp.asarray(table + step))) - float(modB(jnp.asarray(table - step)))) / (2 * h)
    assert abs(grad[k] - fd) <= 1e-9 * abs(fd)
    assert grad[k] != 0.0


def test_field_reproduces_the_spectrum_and_is_regular_on_the_axis():
    field = tokamak()
    for s, theta in ((0.3, 0.7), (0.9, 2.5), (1e-12, 1.0)):
        assert float(field.modB(s, theta, 0.3)) == pytest.approx(B0 * (1 - EPS * np.sqrt(s) * np.cos(theta)), rel=1e-10)
    iota, G_s, I_s = (float(x) for x in field.profiles(0.0)[0])
    assert (iota, G_s, I_s) == pytest.approx((IOTA, G, 0.0))


def test_angle_table_matches_the_mode_sum():
    s = np.linspace(0.005, 0.995, 50)
    bmnc = np.stack([np.full_like(s, B0), -B0 * EPS * np.sqrt(s), 0.1 * s, 0.05 * s])
    args = (s, bmnc, [0, 1, 0, 2], [0, 0, 4, -8], np.full_like(s, IOTA), np.full_like(s, G),
            0.1 * s)
    flux = dict(dpsi_ds=-PSI0, nfp=4)
    table = BoozerField.from_booz(*args, **flux, bmns=0.5 * bmnc, angle_grid=(16, 16))
    assert BoozerField.from_booz(*args, **flux).table is None  # four modes: summed directly
    exact = BoozerField.from_booz(*args, **flux, bmns=0.5 * bmnc, angle_grid=None)
    assert table.table.shape[1:3] == (22, 21)
    points = np.random.default_rng(0).uniform(-7, 7, (3, 20))
    points[0] = np.abs(points[0]) / 7
    np.testing.assert_allclose(jax.vmap(table.modB_derivatives)(*points),
                               jax.vmap(exact.modB_derivatives)(*points), atol=1e-4 * B0)


def test_angle_table_preserves_radial_polynomial_across_knots():
    # Constant angles isolate the cubic radial spline.
    r = np.array([.07, .135, .24, .37, .49, .61, .74, .88, .96])
    s = r**2
    polynomial = lambda x: np.pi + .23*x - .31*x**2 + .071*x**3
    field = BoozerField.from_booz(
        s, polynomial(r)[None, :], [0], [0], np.full_like(s, .43),
        np.ones_like(s), np.zeros_like(s), dpsi_ds=-1., nfp=2, angle_grid=(16, 16))
    points = np.stack([r[1:-1]-1e-11, r[1:-1]+1e-11], axis=1)

    def evaluate(x):
        value, slope = field.modB_derivatives(x, .381, .197)[:2]
        curvature = jax.grad(lambda t: field.modB_derivatives(t, .381, .197)[1])(x)
        return jnp.array([value, slope, curvature])

    actual = np.asarray(jax.jit(jax.vmap(jax.vmap(evaluate)))(jnp.asarray(points)))
    expected = np.stack([polynomial(points), .23-.62*points+.213*points**2,
                         -.62+.426*points], axis=-1)
    for derivative, tolerance in enumerate([2e-12, 2e-11, 2e-10]):
        np.testing.assert_allclose(actual[..., derivative], expected[..., derivative],
                                   rtol=0, atol=tolerance)
        # Remove the known smooth variation to measure each knot jump.
        jump = np.diff(actual[..., derivative]-expected[..., derivative], axis=1)
        np.testing.assert_allclose(jump, 0., rtol=0, atol=tolerance)


def test_angle_table_orbit_conserves_analytic_energy_across_radial_knots():
    from diffrax import Dopri8, ODETerm, PIDController, SaveAt, diffeqsolve

    r = np.linspace(.08, .95, 49)
    s, nfp = r**2, 2
    bmnc = np.stack([1.7+.11*r**2, .06*r*(1+.13*r**2), .017*r, .008*r**2])
    bmns = np.stack([np.zeros_like(r), .011*r, np.zeros_like(r), .003*r**2])
    field = BoozerField.from_booz(
        s, bmnc, [0, 1, 1, 2], [0, 0, nfp, nfp], np.full_like(s, .43),
        np.ones_like(s), np.zeros_like(s), dpsi_ds=-1., nfp=nfp, bmns=bmns, angle_grid=(64, 64))
    mu = .23
    initial = jnp.array([.55*np.cos(.7), .55*np.sin(.7), .13, .9])
    sol = diffeqsolve(
        ODETerm(lambda t, y, args: guiding_center_rhs(field, y, mu, 1., 1.)),
        Dopri8(), t0=0., t1=30., dt0=.01, y0=initial,
        saveat=SaveAt(ts=jnp.linspace(0., 30., 1001)),
        stepsize_controller=PIDController(rtol=1e-11, atol=1e-13), max_steps=10000)
    y = np.asarray(sol.ys)
    radius = np.hypot(y[:, 0], y[:, 1])
    theta, zeta = np.arctan2(y[:, 1], y[:, 0]), y[:, 2]
    assert np.count_nonzero(np.diff(np.searchsorted(r, radius))) >= 10
    # Closed Fourier polynomial, independent of the table's value routine.
    B = (1.7+.11*radius**2 + .06*radius*(1+.13*radius**2)*np.cos(theta)
         + .017*radius*np.cos(theta-nfp*zeta) + .008*radius**2*np.cos(2*theta-nfp*zeta)
         + .011*radius*np.sin(theta) + .003*radius**2*np.sin(2*theta-nfp*zeta))
    analytic_energy = .5*y[:, 3]**2+mu*B
    table_B = np.asarray(jax.vmap(field.modB)(jnp.asarray(radius**2),
                                           jnp.asarray(theta), jnp.asarray(zeta)))
    table_energy = .5*y[:, 3]**2+mu*table_B
    # Check the independent analytic energy and continuity of the table energy.
    errors = [np.max(np.abs(h/h[0]-1)) for h in (analytic_energy, table_energy)]
    assert max(errors) < 1e-9, errors


def test_vmec_flux_sign_sets_the_analytic_radial_drift():
    """For B=B0(1-eps*r*cos theta), positive ions at theta=pi/2 drift outward."""
    field = _from_tokamak_arrays(PSI0)
    r = np.sqrt(0.3)
    y = jnp.array([0.0, r, 0.0, 0.0])
    mu = V0**2 / (2 * B0)
    dy = guiding_center_rhs(field, y, mu, M, Q)
    sdot = 2 * r * float(dy[1])
    expected = EPS * r * M * V0**2 / (2 * Q * PSI0)
    assert field.psi0 == pytest.approx(-PSI0)
    assert sdot == pytest.approx(expected, rel=1e-12)


def _tokamak_arrays():
    """The ``tokamak()`` tables as ``from_arrays`` arguments."""
    s = jnp.linspace(0.005, 0.995, 50)
    bmnc = jnp.stack([jnp.full_like(s, B0), -B0 * EPS * jnp.sqrt(s)])
    return (s, bmnc, jnp.array([0, 1]), jnp.array([0, 0]), jnp.full_like(s, IOTA),
            jnp.full_like(s, G), jnp.zeros_like(s))


def _from_tokamak_arrays(dpsi_ds, **kwargs):
    """``tokamak()`` through ``from_arrays`` with the signed psi' = Phi_edge / 2 pi."""
    return BoozerField.from_arrays(*_tokamak_arrays(), dpsi_ds=dpsi_ds, nfp=1, **kwargs)


@pytest.mark.parametrize("signgs", [-1, 1])
@pytest.mark.parametrize("sign", [1, -1])
def test_from_arrays_takes_the_signed_flux_factor(sign, signgs):
    """psi' of either sign and either handedness: same |B|, G, I; ds/dt = -m mu dB/dtheta / (q signgs psi')."""
    field = _from_tokamak_arrays(sign * PSI0, signgs=signgs)
    assert field.psi0 == pytest.approx(signgs * sign * PSI0)
    r = np.sqrt(0.3)
    point = (r, 0.7, 0.2)
    np.testing.assert_allclose(field.modB_derivatives(*point), tokamak().modB_derivatives(*point), rtol=1e-12)
    np.testing.assert_allclose(field.profiles(0.3), tokamak().profiles(0.3), rtol=1e-12, atol=1e-12)
    dy = guiding_center_rhs(field, jnp.array([0.0, r, 0.0, 0.0]), V0**2 / (2 * B0), M, Q)
    expected = -M * V0**2 / (2 * B0) * B0 * EPS * r / (Q * signgs * sign * PSI0)
    assert 2 * r * float(dy[1]) == pytest.approx(expected, rel=1e-12)


def test_from_arrays_rejects_a_handedness_other_than_plus_or_minus_one():
    with pytest.raises(ValueError, match="signgs"):
        _from_tokamak_arrays(PSI0, signgs=0)


def test_constructors_refuse_the_old_positional_or_psi0_flux():
    """An old call must not change the sign of the flux silently."""
    arrays = tuple(np.asarray(a) for a in _tokamak_arrays())
    from types import SimpleNamespace
    booz = SimpleNamespace(s_b=arrays[0], bmnc_b=arrays[1], xm_b=arrays[2], xn_b=arrays[3], iota=arrays[4],
                           Boozer_G=arrays[5], Boozer_I=arrays[6], nfp=1)
    for constructor in (BoozerField.from_arrays, BoozerField.from_booz):
        with pytest.raises(TypeError):
            constructor(*arrays, PSI0, 1)
        with pytest.raises(TypeError, match="psi0"):
            constructor(*arrays, psi0=PSI0, nfp=1)
    with pytest.raises(TypeError):
        BoozerField.from_booz_xform(booz, PSI0)
    with pytest.raises(TypeError, match="psi0"):
        BoozerField.from_booz_xform(booz, psi0=PSI0)


@pytest.mark.parametrize("s", [[0.1, 0.3, 0.3, 0.6, 0.9], [0.1, 0.6, 0.3, 0.8, 0.9], [0.0, 0.3, 0.6, 0.8, 0.9]])
def test_from_arrays_rejects_repeated_unsorted_or_axis_knots(s):
    s = jnp.array(s)
    args = (s, jnp.ones((1, 5)), [0], [0], jnp.ones(5), jnp.ones(5), jnp.zeros(5))
    with pytest.raises(Exception, match="strictly increasing"):
        jax.block_until_ready(BoozerField.from_arrays(*args, dpsi_ds=1.0, nfp=1).b_coef)


def test_alfvex_geometry_record_gives_the_first_principles_radial_drift():
    """ALFVEX ``circular_torus`` through ``from_arrays``; the record has no psi', so the test supplies it."""
    pytest.importorskip("alfvex")
    from alfvex.geometry import circular_torus
    geo = circular_torus(epsilon_B=0.2)
    k, theta, mu = 8, np.pi / 2, V0**2 / (2 * 2.7)
    s, xm = float(geo.s[k]), np.asarray(geo.xm)
    B = float(np.sum(geo.bmnc[k] * np.cos(xm * theta)))
    dB_dtheta = float(-np.sum(xm * geo.bmnc[k] * np.sin(xm * theta)))
    y = jnp.array([0.0, np.sqrt(s), 0.0, 0.0])
    for dpsi_ds in (0.5, -0.5):
        field = BoozerField.from_arrays(geo.s, geo.bmnc.T, geo.xm, geo.xn, geo.iota, geo.G, geo.I, dpsi_ds=dpsi_ds,
                                        nfp=geo.nfp, bmns=geo.bmns.T)
        assert float(field.modB(s, theta, 0.0)) == pytest.approx(B, rel=1e-13)
        sdot = 2 * np.sqrt(s) * float(guiding_center_rhs(field, y, mu, M, Q)[1])
        assert sdot == pytest.approx(-M * mu * dB_dtheta / (Q * -dpsi_ds), rel=1e-12)


def test_from_arrays_derivatives_in_the_flux_and_a_harmonic_match_finite_differences():
    args = _tokamak_arrays()
    y, w = jnp.array([0.3, 0.4, 0.7, V0 / 3]), jnp.array([1.0, 2.0, 3.0, 1e-7])

    def quantity(dpsi_ds, amplitude):
        bmnc = args[1].at[1].multiply(amplitude)
        field = BoozerField.from_arrays(args[0], bmnc, *args[2:], dpsi_ds=dpsi_ds, nfp=1)
        return jnp.vdot(guiding_center_rhs(field, y, V0**2 / (4 * B0), M, Q), w)

    gradient = jax.jit(jax.grad(quantity, argnums=(0, 1)))(PSI0, 1.0)
    for i, h in ((0, 1e-5 * PSI0), (1, 1e-5)):
        step = np.eye(2)[i] * h
        fd = (quantity(PSI0 + step[0], 1.0 + step[1]) - quantity(PSI0 - step[0], 1.0 - step[1])) / (2 * h)
        assert abs(gradient[i]) > 0
        np.testing.assert_allclose(gradient[i], fd, rtol=1e-7)


@pytest.mark.parametrize("surfaces", [2, 3, 8])
def test_traced_spline_matches_the_host_spline(surfaces):
    from scipy.interpolate import CubicSpline
    s = jnp.linspace(0.02, 0.98, surfaces)
    y = jnp.stack((jnp.exp(s), jnp.sin(3 * s), s**3), axis=1)
    expected = CubicSpline(np.asarray(s), np.asarray(y), axis=0).c
    np.testing.assert_allclose(_spline(s, y)[1], expected, atol=2e-12, rtol=2e-11)


@pytest.mark.parametrize("position", [1, 3, 4, 5, 6])
def test_from_arrays_rejects_misaligned_tables(position):
    args = list(_tokamak_arrays())
    args[position] = jnp.ones(3)
    with pytest.raises(ValueError, match="shape"):
        BoozerField.from_arrays(*args, dpsi_ds=PSI0, nfp=1)


@pytest.mark.parametrize("method", ["rk4", pytest.param("dopri8", marks=pytest.mark.slow), "dopri5", "adaptive", pytest.param("adaptive8", marks=pytest.mark.slow)])
def test_orbits_conserve_energy_and_toroidal_canonical_momentum(method):
    """Axisymmetry: E and P_zeta = m v_par G / B - q iota psi0 s are invariants (White 2014)."""
    field = tokamak()
    n = 16
    pitch = jnp.linspace(-0.95, 0.95, n)
    theta = jnp.linspace(0, 2 * np.pi, n, endpoint=False)
    out = trace_boozer(field, jnp.full(n, 0.3), theta, jnp.zeros(n), pitch, speed=V0, mass=M,
                       charge=Q, tmax=2e-4, timestep=2e-8, n_save=5,
                       devices=jax.devices()[:1], method=method, tolerance=1e-11)
    assert not out.lost.any() and np.all(out.energy_error < 1e-8)
    s, th, ze, vpar, v = np.moveaxis(out.states, -1, 0)
    B = B0 * (1 - EPS * np.sqrt(s) * np.cos(th))
    p_zeta = M * vpar * G / B - Q * IOTA * PSI0 * s
    np.testing.assert_allclose(p_zeta - p_zeta[:, :1], 0.0, atol=1e-7 * np.abs(p_zeta).max())


@pytest.mark.parametrize("method", ["adaptive", "adaptive8"])
def test_embedded_step_reuses_the_last_stage_of_the_previous_step(method):
    """Both pairs are FSAL: the last stage is rhs(y1), the first stage of the next step. Handing it back as k1 skips one of
    the 7 (Dopri5) or 14 (Dopri8) evaluations of a step and changes nothing else."""
    from essos.boozer import _embedded_step

    calls = []

    def rhs(y):
        calls.append(1)
        return jnp.array([y[1], -y[0] - 0.1 * y[1] ** 3])

    y, scale = jnp.array([1.0, 0.3]), jnp.full(2, 1e-8)
    y1, norm, k_last = _embedded_step(rhs, y, 0.05, scale, method)
    stages = len(calls)
    calls.clear()
    first = rhs(y)
    z1, znorm, z_last = _embedded_step(rhs, y, 0.05, scale, method, first)
    assert stages == {"adaptive": 7, "adaptive8": 14}[method] and len(calls) == stages  # the given k1 and stages - 1
    for a, b in zip((z1, znorm, z_last), (y1, norm, k_last)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(k_last, rhs(y1), rtol=0, atol=1e-15)


@pytest.mark.parametrize("method", ["dopri8", "dopri5"])
def test_tableau_matches_diffrax_and_preserves_derivatives(method):
    from diffrax import Dopri5, Dopri8, ODETerm

    rhs = lambda y: jnp.array([y[1], -y[0]])
    y, dt = jnp.array([1.0, 0.3]), 0.1 if method == "dopri8" else 0.01
    term = ODETerm(lambda t, y, args: rhs(y))
    solver = {"dopri8": Dopri8, "dopri5": Dopri5}[method]()
    reference, *_ = solver.step(term, 0.0, dt, y, None,
                                solver.init(term, 0.0, dt, y, None), False)
    step = lambda y: _rk_step(rhs, y, dt, method)
    np.testing.assert_allclose(jax.jit(step)(y), reference, rtol=1e-14, atol=1e-14)
    rotation = [[np.cos(dt), np.sin(dt)], [-np.sin(dt), np.cos(dt)]]
    np.testing.assert_allclose(jax.jacfwd(step)(y), rotation, rtol=1e-11, atol=1e-11)


def test_loss_fraction_accepts_finite_drift_and_excludes_failed_orbits():
    out = BoozerTrace(np.array([0.0, 1.0]), np.ones((2, 2, 5)),
                      np.array([0.5, -1.0]), np.full(2, -1.0), np.array([0.002, 0.0]))
    np.testing.assert_array_equal(out.loss_fractions(), [0.0, 0.5])
    # Over the orbits resolved at each time (SIMPLE's confined_fraction.dat).
    failed = dataclasses.replace(out, failed_times=np.array([-1.0, 1.0]))
    np.testing.assert_array_equal(failed.loss_fractions(), [0.0, 1.0])
    with pytest.raises(RuntimeError, match="failed_times is missing"):
        dataclasses.replace(out, energy_error=np.array([np.nan, 0.0])).loss_fractions()


def test_nonfinite_step_is_reported_as_failed_not_confined():
    """The last finite state alone cannot reveal a failed RK step."""
    singular = eqx.tree_at(lambda f: f.psi0, tokamak(), 0.0)
    out = trace_boozer(singular, [0.3], [0.0], [0.0], [0.2], speed=V0,
                       mass=M, charge=Q, tmax=1e-6, timestep=1e-7, n_save=3)
    assert out.failed[0] and not out.lost[0]
    assert out.failed_times[0] == pytest.approx(1e-7)
    assert np.isfinite(out.states).all()  # frozen at the previous, finite state
    assert np.isinf(out.energy_error[0])
    assert np.isnan(out.loss_fractions()[-1])  # no orbit is resolved after the failure
    with pytest.raises(RuntimeError, match="failed_times is missing"):
        dataclasses.replace(out, failed_times=None).loss_fractions()


@pytest.mark.parametrize("method", ["rk4", "dopri5"])
def test_crossing_with_invalid_field_is_failed_not_lost(method):
    """A finite LCFS crossing cannot hide an invalid outside-field evaluation."""
    base = eqx.tree_at(lambda f: f.psi0, tokamak(), -PSI0)

    class BadOutside(eqx.Module):
        base: BoozerField
        psi0: float

        def modB(self, s, theta, zeta):
            return self.modB_derivatives(jnp.sqrt(s), theta, zeta)[0]

        def modB_derivatives(self, r, theta, zeta):
            B, br, bt, bz = self.base.modB_derivatives(r, theta, zeta)
            return jnp.where(r * r >= 1, -1.0, B), br, bt, bz

        def profiles(self, s):
            return self.base.profiles(s)

    args = ([0.999], [np.pi / 2], [0.0], [0.0])
    kw = dict(speed=V0, mass=M, charge=Q, tmax=1e-7, timestep=1e-7, n_save=2, method=method)
    assert trace_boozer(base, *args, **kw).lost[0]
    out = trace_boozer(BadOutside(base, -PSI0), *args, **kw)
    assert not out.lost[0] and out.failed[0]
    assert out.failed_times[0] == pytest.approx(1e-7)
    assert np.isfinite(out.states).all() and np.isinf(out.energy_error[0])
    np.testing.assert_array_equal(out.loss_fractions(), [0.0, np.nan])  # nothing resolved after the failure


def test_invalid_births_and_steps_are_rejected_before_tracing():
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=1e-6, timestep=1e-7, n_save=3)
    for args, override in (
        (([], [], [], []), {}),
        (([1.0], [0.0], [0.0], [0.0]), {}),
        (([0.3], [np.nan], [0.0], [0.0]), {}),
        (([0.3], [0.0], [0.0], [1.2]), {}),
        (([[0.3]], [[0.0]], [[0.0]], [[0.0]]), {}),
        (([0.3], [0.0], [0.0], [0.0]), {"timestep": 0.0}),
        (([0.3], [0.0], [0.0], [0.0]), {"n_save": 1}),
        (([0.3], [0.0], [0.0], [0.0]), {"n_save": 2.5}),
        (([0.3], [0.0], [0.0], [0.0]), {"speed": 0.0}),
        (([0.3], [0.0], [0.0], [0.0]), {"mass": 0.0}),
        (([0.3], [0.0], [0.0], [0.0]), {"charge": 0.0}),
        (([0.3], [0.0], [0.0], [0.0]), {"method": "unknown"}),
    ):
        with pytest.raises(ValueError):
            trace_boozer(tokamak(), *args, **(kwargs | override))
    for coefficients in (jnp.zeros_like(tokamak().b_coef),
                         -jnp.abs(tokamak().b_coef),
                         jnp.full_like(tokamak().b_coef, jnp.nan)):
        bad_field = eqx.tree_at(lambda f: f.b_coef, tokamak(), coefficients)
        with pytest.raises(ValueError, match="birth.*B"):
            trace_boozer(bad_field, [0.3], [0.0], [0.0], [0.0], **kwargs)


def test_repeated_traces_use_current_field_coefficients():
    """A compiled trace must not retain coefficients from the previous field."""
    s = np.linspace(0.005, 0.995, 50)
    stronger_ripple = BoozerField.from_booz(
        s, np.stack([np.full_like(s, B0), -2 * B0 * EPS * np.sqrt(s)]),
        [0, 1], [0, 0], np.full_like(s, IOTA), np.full_like(s, G),
        np.zeros_like(s), dpsi_ds=-PSI0, nfp=1)
    args = (jnp.full(4, 0.3), jnp.linspace(0, 3, 4),
            jnp.zeros(4), jnp.linspace(-0.6, 0.6, 4))
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=1e-5, timestep=1e-7, n_save=3)
    original = trace_boozer(tokamak(), *args, **kwargs)
    changed = trace_boozer(stronger_ripple, *args, **kwargs)
    repeated = trace_boozer(tokamak(), *args, **kwargs)
    assert np.max(np.abs(original.states - changed.states)) > 1e-4
    np.testing.assert_array_equal(original.states, repeated.states)


def electron_background(n=1e20, T=1.0e4):
    return BackgroundSpecies(1, jnp.array([ELECTRON_MASS / PROTON_MASS]), jnp.array([-1.0]),
                             jnp.array([n]), jnp.array([T]))


def test_zero_density_kick_and_lcfs_crossing_are_finite():
    species = BackgroundSpecies(
        2, jnp.array([ELECTRON_MASS / PROTON_MASS, 1.]), jnp.array([-1., 1.]),
        jnp.array([[1e19, 0.], [1e19, 0.]]), jnp.array([[1e3, 10.], [1e3, 10.]]),
        radial_grid=jnp.array([0., 1.]))
    velocity, pitch = collision_kick(species, M, Q, V0, .4, jnp.array([1., 0., 0.]),
                                     1e-7, jnp.array([1., -1., 0.5, -0.3, 0.2]))
    assert velocity == V0 and pitch == .4
    field = eqx.tree_at(lambda f: f.psi0, tokamak(), -PSI0)
    out = trace_boozer(field, [.999], [np.pi / 2], [0.], [0.], speed=V0,
                       mass=M, charge=Q, tmax=1e-7, timestep=1e-7, n_save=2, species=species)
    assert out.lost[0] and not out.failed[0]
    assert out.loss_fractions()[-1] == 1


@pytest.mark.parametrize("x", [1e-3, 1e-5, 1e-7])
def test_speed_kick_from_near_rest_matches_isotropic_velocity_diffusion(x):
    """As v -> 0, nu_D -> nu_par and D = v^2 nu_par / 2 -> D0 = gamma n G'(0) / v_tb with G'(0) = 2 / (3 sqrt(pi))
    (Helander and Sigmar 2002, ch. 3), so collisions are isotropic diffusion in velocity and the mean of v^2 grows
    by 6 D0 dt, the 3D Brownian rate, while friction contributes O(x^2). One kick from v = x v_tb reproduces it. The
    mean over the speed normals is taken with the two-point Gauss-Hermite rule (xi = +-1 in each), exact for v^2,
    which is quadratic in them."""
    from essos.background_species import gamma_ab, nu_D_ab, nu_par_ab, nu_s_ab

    species, point = electron_background(T=1e3), jnp.array([0.5, 0.0, 0.0])
    v_tb = float(species.get_v_thermal(0, point))
    D0 = float(gamma_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, 1e-7 * v_tb, point, species)) * 1e20 \
        * 2 / (3 * np.sqrt(np.pi)) / v_tb
    dt = 0.005 / float(nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v_tb, point, species))
    v = x * v_tb
    rates = [float(nu(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v, point, species)) for nu in (nu_D_ab, nu_par_ab)]
    assert rates[0] == pytest.approx(rates[1], rel=2 * x * x)
    signs = jnp.array([[a, 0.0, b, c, 0.0] for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)])
    kick = jax.vmap(lambda n: collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, v, 0.3, point, dt, n)[0])
    v_new = kick(signs)
    assert float(jnp.mean(v_new**2)) == pytest.approx(v * v + 6 * D0 * dt, rel=1e-5)
    assert float(jnp.max(v_new)) < 0.2 * v_tb  # sqrt(6 D0 dt) = 0.16 v_tb; the speed step gave 1 / x times this


def test_kicks_without_a_thermal_cutoff_relax_slow_electrons_to_the_bath_maxwellian():
    """Electrons in a 1 keV electron bath, started at 0.01 v_tb and kicked for 10 / nu_s(v_tb) with no thermal stop,
    reach the bath Maxwellian, <v^2> = 3 T / m = 1.5 v_tb^2 (the Einstein relation of the operator). The tolerance is
    four standard errors of the mean of 2000 samples, sqrt(1.5 / 2000) v_tb^2 each."""
    from essos.background_species import nu_s_ab

    species, point, n = electron_background(T=1e3), jnp.array([0.5, 0.0, 0.0]), 2000
    v_tb = float(species.get_v_thermal(0, point))
    dt = 0.005 / float(nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v_tb, point, species))

    def step(carry, k):
        noise = jax.random.normal(jax.random.fold_in(jax.random.key(1), k), (n, 5))
        return jax.vmap(lambda v, l, x: collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, v, l, point, dt, x))(
            *carry, noise), None

    v = jax.lax.scan(step, (jnp.full(n, 0.01 * v_tb), jnp.linspace(-0.9, 0.9, n)), jnp.arange(2000))[0][0]
    assert float(jnp.mean(v**2)) / v_tb**2 == pytest.approx(1.5, abs=4 * np.sqrt(1.5 / n))


def test_kicks_keep_the_maxwellian_speed_distribution_down_to_the_lowest_speeds():
    """The bath Maxwellian is stationary: 200000 electrons drawn from it and kicked for 2 / nu_s(v_tb) at
    nu_s dt = 0.01 keep the Maxwell speed distribution, P(v < x v_tb) = erf(x) - 2 x exp(-x^2) / sqrt(pi), in 31
    bins of 0.1 v_tb up to 3 v_tb. Pearson's chi^2 stays below its 1e-6 tail point for 30 degrees of freedom (82): the
    first-order bias of the step adds to its expected 30, and over 20 seeds it ranged from 28 to 61, while the abs(u)
    reflection gave 111 to 238. The count in [0, 0.1 v_tb), 150 expected, is within three Poisson standard deviations
    (0.81 to 1.18 of it over those seeds; 1.7 to 2.1 with the reflection)."""
    from scipy.special import erf
    from scipy.stats import chi2
    from essos.background_species import nu_s_ab

    species, point, n = electron_background(T=1e3), jnp.array([0.5, 0.0, 0.0]), 200000
    v_tb = float(species.get_v_thermal(0, point))
    dt = 0.01 / float(nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v_tb, point, species))

    def step(carry, k):
        noise = jax.random.normal(jax.random.fold_in(jax.random.key(5), k), (n, 5))
        return jax.vmap(lambda v, l, x: collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, v, l, point, dt, x))(
            *carry, noise), None

    v0 = jnp.linalg.norm(jax.random.normal(jax.random.key(3), (n, 3)), axis=1) * v_tb / np.sqrt(2)
    v = jax.jit(lambda c: jax.lax.scan(step, c, jnp.arange(200))[0])((v0, jnp.zeros(n)))[0]
    edges = np.r_[np.arange(0, 3.01, 0.1), np.inf]
    cdf = erf(np.minimum(edges, 50)) - 2 * np.minimum(edges, 50) / np.sqrt(np.pi) * np.exp(-np.minimum(edges, 50) ** 2)
    expected = n * np.diff(cdf)
    observed = np.histogram(np.asarray(v) / v_tb, edges)[0]
    assert np.sum((observed - expected) ** 2 / expected) < chi2.isf(1e-6, len(expected) - 1)
    assert abs(observed[0] - expected[0]) < 3 * np.sqrt(expected[0])


@pytest.mark.parametrize("shape", [(4,), (3, 5)])
def test_collision_kick_rejects_noise_that_is_not_five_normals(shape):
    """One kick needs exactly five normals; a batch or the four-normal layout raises instead of reading row 0."""
    species = electron_background(T=1e3)
    with pytest.raises(ValueError, match="5 standard normals"):
        collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, 1e6, 0.3, jnp.array([0.5, 0.0, 0.0]), 1e-8,
                       jnp.zeros(shape))


def test_speed_kick_near_rest_has_finite_difference_derivatives():
    """d v_new / d v of one kick from 1e-4 v_tb by jax.grad, jvp and vjp agrees with a central difference."""
    species, point = electron_background(T=1e3), jnp.array([0.5, 0.0, 0.0])
    v_tb = float(species.get_v_thermal(0, point))
    dt, noise = 1e-8, jnp.array([0.7, -0.4, 1.1, -0.2, 0.3])

    def speed(v):
        return collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, v, 0.3, point, dt, noise)[0]

    v, h = 1e-4 * v_tb, 1e-7 * v_tb
    grad = float(jax.grad(speed)(v))
    assert np.isfinite(grad)
    assert grad == pytest.approx(float((speed(v + h) - speed(v - h)) / (2 * h)), rel=1e-6)
    # forward and reverse mode round differently in D = v^2 nu_par / 2, a product of v^2 and a rate of order 1 / v^2
    assert float(jax.jvp(speed, (v,), (1.0,))[1]) == pytest.approx(grad, rel=1e-8)
    assert float(jax.vjp(speed, v)[1](1.0)[0]) == pytest.approx(grad, rel=1e-8)


def _pitch_kicks(s, pitch, n=400000, seed=0):
    """Pitches after one kick with nu_D dt = s, for an electron at 2e7 m/s in a 1 keV electron bath."""
    from essos.boozer import _collision_rates
    species, point, v = electron_background(T=1e3), jnp.array([0.5, 0.0, 0.0]), 2e7
    dt = s / float(_collision_rates(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, v, point)[0])
    noise = jax.random.normal(jax.random.key(seed), (n, 5))
    return jax.vmap(lambda l, x: collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, v, l, point, dt, x)[1])(
        jnp.broadcast_to(pitch, (n,)), noise)


@pytest.mark.parametrize("s", [1e-3, 0.1, 1.0, 10.0, 1e3])
def test_pitch_kick_decays_the_mean_pitch_at_the_lorentz_rate_for_any_step(s):
    """The Lorentz operator (nu_D/2) d/dlambda (1 - lambda^2) d/dlambda has the Legendre polynomials as eigenfunctions,
    with eigenvalues -l(l+1) nu_D/2 (Helander and Sigmar 2002, ch. 3), so <lambda(t)> = lambda_0 exp(-nu_D t) exactly.
    One kick of any nu_D dt reproduces it within four standard errors of 400000 samples."""
    lam = _pitch_kicks(s, 0.6)
    assert jnp.all(jnp.abs(lam) <= 1)
    assert float(jnp.mean(lam)) == pytest.approx(0.6 * np.exp(-s), abs=4 * float(jnp.std(lam)) / np.sqrt(lam.size))


def test_pitch_kick_matches_the_ito_moments_for_small_steps():
    """For nu_D dt = 1e-3 the change has mean -lambda nu_D dt and variance (1 - lambda^2) nu_D dt to O(dt^2)."""
    lam = _pitch_kicks(1e-3, 0.6) - 0.6
    assert float(jnp.mean(lam)) == pytest.approx(-0.6e-3, abs=4 * float(jnp.std(lam)) / np.sqrt(lam.size))
    assert float(jnp.mean(lam**2)) == pytest.approx(0.64e-3, rel=0.01)


def test_pitch_kick_with_strong_scattering_gives_a_uniform_pitch():
    """For nu_D dt >> 1 every Legendre mode above l = 0 has decayed, so lambda is uniform in [-1, 1] whatever its start:
    Pearson chi^2 of 400000 kicks with nu_D dt = 20 in 40 equal bins stays below its 1e-3 tail point, and so does a
    uniform start kicked with nu_D dt = 0.3, which must stay uniform."""
    from scipy.stats import chi2
    edges = np.linspace(-1, 1, 41)
    uniform = jax.random.uniform(jax.random.key(1), (400000,), minval=-1.0, maxval=1.0)
    for lam in (_pitch_kicks(20.0, 0.9), _pitch_kicks(0.3, uniform)):
        observed = np.histogram(np.asarray(lam), edges)[0]
        expected = lam.size / 40
        assert np.sum((observed - expected) ** 2 / expected) < chi2.isf(1e-3, 39)


@pytest.mark.parametrize("s", [1e-3, 1.0, 5.0])
def test_pitch_kick_has_finite_difference_derivatives(s):
    """d lambda_new / d(lambda, v, dt) by jax.grad, jvp and vjp agree with central differences, through the Newton
    solve for kappa, at weak, moderate and strong scattering."""
    from essos.boozer import _collision_rates
    species, point, v0 = electron_background(T=1e3), jnp.array([0.5, 0.0, 0.0]), 2e7
    dt0 = s / float(_collision_rates(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, v0, point)[0])
    noise = jnp.array([0.3, -0.8, 0.1, 0.5, 0.4])

    def pitch(p):
        return collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, p[1] * v0, p[0], point, p[2] * dt0, noise)[1]

    p = jnp.array([0.35, 1.0, 1.0])
    grad = jax.grad(pitch)(p)
    central = np.array([(pitch(p.at[i].add(1e-6)) - pitch(p.at[i].add(-1e-6))) / 2e-6 for i in range(3)])
    np.testing.assert_allclose(grad, central, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(jax.jacfwd(pitch)(p), grad, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(jax.vjp(pitch, p)[1](1.0)[0], grad, rtol=1e-10, atol=1e-14)


def _kick_and_jacobian(species, v, pitch, dt, noise):
    def f(p):
        return jnp.stack(collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, p[0], p[1], jnp.array([0.5, 0.0, 0.0]),
                                        p[2], p[3:]))
    p = jnp.concatenate([jnp.array([v, pitch, dt]), noise])
    return f(p), jax.jacfwd(f)(p), jax.jacrev(f)(p)


def test_kick_from_rest_is_the_isotropic_gaussian_step():
    """At v = 0 the step is a 3D Gaussian of variance 2 D0 dt per direction, D0 = gamma n G'(0)/v_tb with
    G'(0) = 2/(3 sqrt(pi)): v_new^2 = 2 D0 dt (xi_0^2 + xi_2^2 + xi_3^2), and the new direction is uniform, so
    lambda_new is uniform in [-1, 1] for any starting pitch (chi^2 of 40000 kicks in 20 bins below its 1e-3 tail
    point). Value and both Jacobians are finite."""
    from essos.background_species import gamma_ab
    from scipy.stats import chi2
    species, dt = electron_background(T=1e3), 1e-7
    point = jnp.array([0.5, 0.0, 0.0])
    D0 = float(gamma_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, 0.0, point, species)) * 1e20 * 2 / (3 * np.sqrt(np.pi)) \
        / float(species.get_v_thermal(0, point))
    noise = jnp.array([0.7, -0.4, 1.1, -0.2, 0.3])
    value, forward, reverse = _kick_and_jacobian(species, 0.0, 0.3, dt, noise)
    assert float(value[0]) == pytest.approx(np.sqrt(2 * D0 * dt * (0.49 + 1.21 + 0.04)), rel=1e-12)
    lam = jax.vmap(lambda x: collision_kick(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, 0.0, 0.9, point, dt, x)[1])(
        jax.random.normal(jax.random.key(2), (40000, 5)))
    observed = np.histogram(np.asarray(lam), np.linspace(-1, 1, 21))[0]
    assert np.sum((observed - 2000) ** 2 / 2000) < chi2.isf(1e-3, 19)
    assert jnp.isfinite(forward).all() and jnp.isfinite(reverse).all()
    np.testing.assert_allclose(forward, reverse, rtol=1e-10, atol=1e-12 * float(jnp.abs(forward).max()))


def test_kick_without_collisions_keeps_the_state_with_unit_jacobian():
    """Zero density: no drift, no diffusion and no deflection, so (v, lambda) is unchanged and its Jacobian with respect
    to (v, lambda) is the identity, with zero sensitivity to dt and the noise."""
    vacuum = electron_background(n=0.0, T=1e3)
    value, forward, reverse = _kick_and_jacobian(vacuum, 1e6, 0.3, 1e-7, jnp.array([0.7, -0.4, 1.1, -0.2, 0.3]))
    np.testing.assert_array_equal(value, jnp.array([1e6, 0.3]))
    expected = np.zeros((2, 8))
    expected[0, 0] = expected[1, 1] = 1.0
    np.testing.assert_array_equal(forward, expected)
    np.testing.assert_array_equal(reverse, expected)


def test_kick_that_lands_at_rest_has_a_finite_jacobian():
    """u_new = 0 when the parallel Gaussian cancels v + (-nu_s v + D') dt and xi_2 = xi_3 = 0: v_new = 0, and the
    derivative of v_new = |w| there is taken as zero, as for jnp.abs, instead of an infinite one."""
    from essos.boozer import _kick_coefficients
    species, point, v, dt = electron_background(T=1e3), jnp.array([0.5, 0.0, 0.0]), 1e5, 1e-7
    D, dD, nu_s, _ = _kick_coefficients(species, ELECTRON_MASS, -ELEMENTARY_CHARGE, v, point)
    xi0 = -(v + (-nu_s * v + dD) * dt) / jnp.sqrt(2 * D * dt)
    value, forward, reverse = _kick_and_jacobian(species, v, 0.3, dt, jnp.array([xi0, -0.4, 0.0, 0.0, 0.3]))
    assert float(value[0]) == pytest.approx(0.0, abs=1e-9 * v)
    assert jnp.isfinite(forward).all() and jnp.isfinite(reverse).all()


@pytest.mark.parametrize("density", [0., 1e20, -1., np.nan])
def test_coulomb_logarithm_preserves_positive_and_invalid_densities(density):
    value = float(coulomb_logarithm(M, Q, 0, V0, jnp.zeros(3), electron_background(density)))
    if density == 0:
        assert np.isfinite(value)
    elif density > 0:
        assert value == pytest.approx(24 - np.log((density * 1e-6) ** 0.5 / 1e4), rel=1e-14)
    else:
        assert np.isnan(value)





def kicks(species, v, pitch, t, steps, seed=0):
    dt = t / steps
    point = jnp.array([0.5, 0.0, 0.0])

    def step(carry, k):
        v, lam = carry
        noise = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(seed), k), (v.size, 5))
        return jax.vmap(lambda v, l, x: collision_kick(species, M, Q, v, l, point, dt, x))(v, lam, noise), None

    return jax.lax.scan(step, (v, pitch), jnp.arange(steps))[0]


def stix_rate(species, n_e=1e20, T_e=1.0e4 * ELEMENTARY_CHARGE):
    """Electron drag rate on a fast alpha: 1/tau_se (Stix 1972) times the exact G(x)/G_small(x)."""
    from scipy.special import erf

    lnL = float(coulomb_logarithm(M, Q, 0, V0, jnp.zeros(3), species))
    tau = 3 * (2 * np.pi) ** 1.5 * EPSILON_0**2 * M * T_e**1.5 / (n_e * Q**2 * ELEMENTARY_CHARGE**2 * ELECTRON_MASS**0.5 * lnL)
    x = V0 / np.sqrt(2 * T_e / ELECTRON_MASS)
    chandrasekhar = (erf(x) - 2 * x / np.sqrt(np.pi) * np.exp(-x * x)) / (2 * x * x)
    return chandrasekhar / (2 * x / (3 * np.sqrt(np.pi))) / tau


@pytest.mark.parametrize("method", ["dopri8", pytest.param("adaptive8", marks=pytest.mark.slow)])
def test_collisional_orbits_slow_down_at_the_drag_rate(method):
    """Drift plus collisions in one trace: the mean speed of confined alphas decays at the drag rate."""
    species = electron_background()
    rate = stix_rate(species)
    n, t = 64, 0.05 / rate
    out = trace_boozer(tokamak(), jnp.full(n, 0.3), jnp.linspace(0, 6, n), jnp.zeros(n),
                       jnp.linspace(-0.9, 0.9, n), speed=V0, mass=M, charge=Q, tmax=t,
                       timestep=t / 20000, n_save=3, species=species, devices=jax.devices()[:1],
                       method=method)
    assert not out.lost.any() and not (out.thermalized_times >= 0).any()
    assert np.mean(out.states[:, -1, 4]) / V0 == pytest.approx(np.exp(-0.05), rel=2e-3)


def _batch_case(method):
    n = 4
    births = (np.full(2 * n, 0.3), np.linspace(0, 6, 2 * n), np.zeros(2 * n), np.linspace(-0.9, 0.9, 2 * n))
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=2e-5, timestep=2e-8, n_save=3, seed=5, method=method,
                  species=electron_background(), devices=jax.devices()[:1], progress=False, compact=False)
    return n, births, kwargs


@pytest.mark.parametrize("method", ["dopri8", "adaptive8"])
def test_collisional_marker_does_not_depend_on_its_batch(method):
    """A marker's trace is the same in runs of N and 2N markers. For dopri8 this is a guard: JAX's partitionable
    threefry already made split(key, 2N)[:N] equal split(key, N). For adaptive8 the kick index counted accepted
    steps, so roundoff from a batch of another size changed the steps and then the noise."""
    n, births, kwargs = _batch_case(method)
    small = trace_boozer(tokamak(), *(b[:n] for b in births), **kwargs)
    large = trace_boozer(tokamak(), *births, **kwargs)
    # Batches of another size round differently: 1.1e-13 seen. Another marker's noise gives differences above 1e-3.
    np.testing.assert_allclose(large.states[:n], small.states, rtol=1e-12, atol=0)


@pytest.mark.parametrize("method", ["dopri8", "adaptive8"])
def test_collisional_marker_does_not_depend_on_the_batch_order(method):
    """With keys fold_in(key, marker_id), markers named by marker_ids keep their noise in any order."""
    n, births, kwargs = _batch_case(method)
    large = trace_boozer(tokamak(), *births, **kwargs)
    order = np.arange(2 * n)[::-1]
    reversed_ = trace_boozer(tokamak(), *(b[order] for b in births), marker_ids=order, **kwargs)
    np.testing.assert_allclose(reversed_.states[::-1], large.states, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(trace_boozer(tokamak(), *births, marker_ids=np.arange(2 * n), **kwargs).states,
                                  large.states)


@pytest.mark.parametrize("ids", [[0, 0], [-1, 1], [0, 2**32], [0.0, 1.0], [0]])
def test_marker_ids_are_validated(ids):
    """fold_in takes 32-bit data: ids 3 and 2**32 + 3 would share their noise."""
    with pytest.raises(ValueError, match="marker_ids"):
        trace_boozer(tokamak(), [0.3, 0.3], [0.0, 1.0], [0.0, 0.0], [0.2, 0.3], speed=V0, mass=M, charge=Q,
                     tmax=1e-7, timestep=1e-7, n_save=2, species=electron_background(), marker_ids=ids,
                     progress=False)


@pytest.mark.slow
def test_paired_runs_share_their_collisional_noise():
    """With kicks on a fixed collision clock, a perturbed field (the wave switched on) changes the adaptive orbit
    steps but not the noise: the variance of the paired difference in deposited energy is at least 10 times below
    that with independent noise."""
    n = 16
    s = np.linspace(0.005, 0.995, 50)
    wave = BoozerField.from_booz(s, np.stack([np.full_like(s, B0), -B0 * EPS * np.sqrt(s), 1e-3 * B0 * s]),
                                 [0, 1, 1], [0, 0, 20], np.full_like(s, IOTA), np.full_like(s, G),
                                 np.zeros_like(s), dpsi_ds=-PSI0, nfp=1, angle_grid=None)
    births = (np.full(n, 0.3), np.linspace(0, 6, n), np.zeros(n), np.linspace(-0.9, 0.9, n))
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=2e-4, timestep=2e-7, n_save=3, method="adaptive8",
                  species=electron_background(), devices=jax.devices()[:1], progress=False)
    deposit = lambda out: V0**2 - out.states[:, -1, 4] ** 2
    off = deposit(trace_boozer(tokamak(), *births, seed=1, **kwargs))
    paired = deposit(trace_boozer(wave, *births, seed=1, **kwargs))
    independent = deposit(trace_boozer(wave, *births, seed=2, **kwargs))
    assert np.var(independent - off) >= 10 * np.var(paired - off)


def uniform_field():
    """|B| = B0 everywhere: no drift and no mirror force, so the pitch changes only by collisions."""
    s = np.linspace(0.005, 0.995, 50)
    return BoozerField.from_booz(s, np.full((1, s.size), B0), [0], [0], np.full_like(s, IOTA), np.full_like(s, G),
                                 np.zeros_like(s), dpsi_ds=-PSI0, nfp=1, angle_grid=None)


@pytest.mark.parametrize("method", ["rk4", "adaptive8"])
def test_traced_pitch_scattering_decays_the_legendre_moments(method):
    """Lorentz scattering on cold heavy ions: <P_l(xi)> = P_l(xi0) exp(-l (l + 1) nu_D t / 2) for l = 1, 2, in a
    trace whose adaptive steps cross many clock ticks (each kick then spans the ticks its step crossed)."""
    species = BackgroundSpecies(1, jnp.array([1e4]), jnp.array([1.0]), jnp.array([1e26]), jnp.array([1.0e4]))
    ln = float(coulomb_logarithm(M, Q, 0, V0, jnp.zeros(3), species))
    nu = 1e26 * Q**2 * ELEMENTARY_CHARGE**2 * ln / (4 * np.pi * EPSILON_0**2 * M**2 * V0**3)
    n, t = 4000, 0.5 / nu
    out = trace_boozer(uniform_field(), np.full(n, 0.3), np.zeros(n), np.zeros(n), np.full(n, 0.6), speed=V0,
                       mass=M, charge=Q, tmax=t, timestep=t / 400, n_save=21, species=species,
                       devices=jax.devices()[:1], progress=False, method=method)
    xi = out.states[:, -1, 3] / out.states[:, -1, 4]
    assert np.mean(xi) == pytest.approx(0.6 * np.exp(-0.5), abs=4 * np.std(xi) / np.sqrt(n) + 5e-3)
    p2, p2_0 = 1.5 * xi**2 - 0.5, 1.5 * 0.36 - 0.5
    assert np.mean(p2) == pytest.approx(p2_0 * np.exp(-1.5), abs=4 * np.std(p2) / np.sqrt(n) + 5e-3)


def test_long_adaptive_steps_keep_the_collision_operator_accurate():
    """One save interval of 1 / nu_D: free Dopri8 steps in a uniform field would span ~nu_D^-1 and bias the
    collision kick; steps are held to nu dt <= MAX_COLLISIONAL_STEP, so <P1> = 0.6 exp(-nu_D t) holds."""
    species = BackgroundSpecies(1, jnp.array([1e4]), jnp.array([1.0]), jnp.array([1e26]), jnp.array([1.0e4]))
    ln = float(coulomb_logarithm(M, Q, 0, V0, jnp.zeros(3), species))
    nu = 1e26 * Q**2 * ELEMENTARY_CHARGE**2 * ln / (4 * np.pi * EPSILON_0**2 * M**2 * V0**3)
    n, t = 16000, 1 / nu
    out = trace_boozer(uniform_field(), np.full(n, 0.3), np.zeros(n), np.zeros(n), np.full(n, 0.6), speed=V0,
                       mass=M, charge=Q, tmax=t, timestep=t / 400, n_save=2, species=species,
                       devices=jax.devices()[:1], progress=False, method="adaptive8")
    xi = out.states[:, -1, 3] / out.states[:, -1, 4]
    assert np.mean(xi) == pytest.approx(0.6 * np.exp(-1), abs=4 * np.std(xi) / np.sqrt(n))


def test_fixed_steps_keep_the_clock_tick_after_many_steps():
    """After ~1e6 fixed steps the summed time is off its tick by ~1e-11 of it; the kick still draws the tick's
    noise, so a trace started a roundoff below the tick equals one started on it."""
    from essos.boozer import _advance, _start
    field, species, n, dt = tokamak(), electron_background(), 2, 1e-9
    keys = jax.vmap(jax.random.fold_in, (None, 0))(jax.random.PRNGKey(3), jnp.arange(n))
    r, theta, pitch = jnp.sqrt(0.3), jnp.array([0.0, 2.0]), jnp.array([0.3, -0.4])
    y0 = jnp.stack([r * jnp.cos(theta), r * jnp.sin(theta), jnp.zeros(n), pitch * V0], axis=1)
    B = jax.vmap(field.modB)(jnp.full(n, 0.3), theta, jnp.zeros(n))
    carry, _ = _start(field, y0, V0**2 * (1 - pitch**2) / (2 * B))
    ends = [_advance(field, dt, 1, M, Q, species, 1.5, carry[:2] + (jnp.full(n, t),) + carry[3:], keys, 0, 1,
                     "rk4")[1][:, -1] for t in (1e6 * dt, 1e6 * dt * (1 - 1e-11))]
    np.testing.assert_allclose(ends[0], ends[1], rtol=1e-12)


def test_adaptive_and_fixed_steps_follow_one_brownian_path():
    """The noise is a Brownian path on the clock: adaptive8 and fine rk4 steps driven by it end close together
    (strong agreement), far closer than two independent paths do."""
    species = electron_background()
    n = 16
    births = (np.full(n, 0.3), np.linspace(0, 6, n), np.zeros(n), np.linspace(-0.9, 0.9, n))
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=2e-4, timestep=2e-8, n_save=3, species=species,
                  devices=jax.devices()[:1], progress=False)
    a = trace_boozer(tokamak(), *births, method="adaptive8", seed=1, **kwargs).states[:, -1]
    b = trace_boozer(tokamak(), *births, method="rk4", seed=1, **kwargs).states[:, -1]
    c = trace_boozer(tokamak(), *births, method="rk4", seed=2, **kwargs).states[:, -1]
    assert np.var(a[:, 4] - b[:, 4]) * 100 <= np.var(c[:, 4] - b[:, 4])


@pytest.mark.parametrize("method", ["rk4", pytest.param("adaptive8", marks=pytest.mark.slow)])
def test_collisional_trace_has_finite_difference_tangents(method):
    """Under jit and vmap, the forward tangent of the end parallel velocity with respect to the birth pitch matches a central
    difference with the same noise."""
    from essos.boozer import _advance, _start
    field, species, n, dt, n_sub = tokamak(), electron_background(), 4, 2e-8, 500
    keys = jax.vmap(jax.random.fold_in, (None, 0))(jax.random.PRNGKey(3), jnp.arange(n))

    def end_speed(pitch):
        r, theta = jnp.sqrt(0.3), jnp.linspace(0, 6, n)
        y0 = jnp.stack([r * jnp.cos(theta), r * jnp.sin(theta), jnp.zeros(n), pitch * V0], axis=1)
        B = jax.vmap(field.modB)(jnp.full(n, 0.3), theta, jnp.zeros(n))
        carry, _ = _start(field, y0, V0**2 * (1 - pitch**2) / (2 * B))
        _, states = _advance(field, dt, n_sub, M, Q, species, 1.5, carry, keys, 0, 1, method, 1e-10)
        return states[:, -1, 3] / V0

    # Adaptive: a step decision that flips inside the difference stencil jumps the trace, so the stencil is narrow.
    pitch, eps = jnp.linspace(-0.5, 0.5, n), 1e-5 if method == "rk4" else 1e-8
    tangent = jax.jvp(end_speed, (pitch,), (jnp.ones(n),))[1]
    difference = (end_speed(pitch + eps) - end_speed(pitch - eps)) / (2 * eps)
    np.testing.assert_allclose(tangent, difference, rtol=1e-3, atol=1e-6)


def test_slowing_down_on_electrons_follows_the_spitzer_time():
    """<v>(t) = v0 exp(-t / tau_se), tau_se = 3 (2 pi)^1.5 eps0^2 m_a T_e^1.5 / (n_e Z^2 e^4 m_e^0.5 lnL)
    (Stix 1972), the x = v / v_te -> 0 limit; at x = 0.22 the exact G(x) lowers the rate by 3 %."""
    species = electron_background()
    rate = stix_rate(species)
    n = 2000
    v, _ = kicks(species, jnp.full(n, V0), jnp.zeros(n), 0.2 / rate, 200)
    assert float(jnp.mean(v)) / V0 == pytest.approx(np.exp(-0.2), rel=2e-3)


def test_pitch_angle_scattering_decays_the_mean_pitch_at_nu_D():
    """Mean pitch decays at the independent cold-heavy-ion Rutherford rate."""
    species = BackgroundSpecies(1, jnp.array([1e4]), jnp.array([1.0]), jnp.array([1e20]), jnp.array([1.0e4]))
    ln = float(coulomb_logarithm(M, Q, 0, V0, jnp.zeros(3), species))
    nu = 1e20 * Q**2 * ELEMENTARY_CHARGE**2 * ln / (4 * np.pi * EPSILON_0**2 * M**2 * V0**3)
    n, t = 20000, 0.5 / nu
    v, lam = kicks(species, jnp.full(n, V0), jnp.full(n, 0.6), t, 400)
    assert float(jnp.mean(v)) == pytest.approx(V0, rel=5e-2)
    assert float(jnp.mean(lam)) == pytest.approx(0.6 * np.exp(-0.5), abs=4 * 0.8 / np.sqrt(n) + 1e-2)


@pytest.mark.parametrize("method", BOOKKEEPING_METHODS)
def test_progress_chunks_reproduce_the_unchunked_trace(method, monkeypatch, capsys):
    """Host-side chunks for progress carry the whole state: the trace is bit-identical."""
    field, n = tokamak(), 6
    # One device: sharded over many CPU devices, the chunked and whole programs round differently in the last bit.
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=1e-4, timestep=2e-8, n_save=23,
                  species=electron_background(), seed=3, method=method, devices=jax.devices()[:1])
    args = (jnp.full(n, 0.5), jnp.linspace(0, 6, n), jnp.zeros(n), jnp.linspace(-0.9, 0.9, n))
    calls = []
    chunked = trace_boozer(field, *args, **kwargs, progress=lambda d, t: calls.append((d, t)))
    whole = trace_boozer(field, *args, **kwargs, progress=False)
    assert calls == [(k, 22) for k in (3, 6, 9, 12, 15, 18, 21, 22)]
    monkeypatch.delenv("ESSOS_PROGRESS")
    np.testing.assert_array_equal(trace_boozer(field, *args, **kwargs).states, whole.states)
    assert "22/22" in capsys.readouterr().err
    for name in ("states", "loss_times", "thermalized_times", "energy_error"):
        np.testing.assert_array_equal(getattr(chunked, name), getattr(whole, name))


def test_default_timestep_is_tied_to_the_field_period():
    args = ([0.3], [0.0], [0.0], [0.2])
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=4e-6, n_save=3, progress=False)
    dt = 0.5 * G / B0 / (2 * V0)
    np.testing.assert_array_equal(trace_boozer(tokamak(2), *args, **kwargs).states,
                                  trace_boozer(tokamak(2), *args, **kwargs, timestep=dt).states)


@pytest.mark.parametrize("edge_births,n_save,collisions", [
    (0, 3, False), (4, 3, False), (6, 3, False),
    (4, 2, False), (4, 23, True),
])
@pytest.mark.parametrize("with_progress", [False, True])
@pytest.mark.parametrize("method", BOOKKEEPING_METHODS)
def test_survivor_compaction_preserves_outputs(edge_births, n_save, collisions, with_progress, method):
    field = eqx.tree_at(lambda f: f.psi0, tokamak(), -PSI0)
    s = np.array([0.999] * edge_births + [0.3] * (6 - edge_births))
    args = (s, np.full(6, np.pi / 2), np.zeros(6), np.zeros(6))
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=(n_save - 1) * 1e-7,
                  timestep=1e-7, n_save=n_save, seed=3,
                  species=electron_background() if collisions else None, method=method)
    callbacks = [[], []]
    whole = trace_boozer(field, *args, **kwargs, compact=False, **(
        {"progress": lambda d, t: callbacks[0].append((d, t))} if with_progress else {}))
    compacted = trace_boozer(field, *args, **kwargs, **(
        {"progress": lambda d, t: callbacks[1].append((d, t))} if with_progress else {}))
    assert callbacks[0] == callbacks[1]
    for name in ("times", "loss_times", "thermalized_times", "failed_times"):
        np.testing.assert_array_equal(getattr(compacted, name), getattr(whole, name))
    # States and energy error are rounded in a batch of another size: equal to an ulp.
    np.testing.assert_allclose(compacted.states, whole.states, rtol=1e-15, atol=0)
    np.testing.assert_allclose(compacted.energy_error, whole.energy_error, rtol=0, atol=1e-15)


@pytest.mark.parametrize("method", BOOKKEEPING_METHODS)
def test_survivor_compaction_preserves_failures(method):
    singular = eqx.tree_at(lambda f: f.psi0, tokamak(), 0.0)
    args = ([0.3] * 4, [0.0] * 4, [0.0] * 4, [0.2] * 4)
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=2e-7, timestep=1e-7, n_save=3, method=method)
    whole = trace_boozer(singular, *args, compact=False, **kwargs)
    compacted = trace_boozer(singular, *args, **kwargs)
    assert whole.failed.all() and not whole.lost.any()
    for name in ("states", "loss_times", "thermalized_times", "failed_times", "energy_error"):
        np.testing.assert_array_equal(getattr(compacted, name), getattr(whole, name))



@pytest.mark.parametrize("loss_times", [[1.0, 0.5, 0.5, -1.0, 2.0, 0.0],
                                       [-1.0] * 6, [0.0] * 6])
def test_loss_fractions_count_ties_and_preserve_requested_time_order(loss_times):
    times = np.array([1.0, 0.5, 0.0, 0.5, 2.0])
    losses = np.array(loss_times)
    out = BoozerTrace(times, np.zeros((6, 5, 5)), losses, np.full(6, -1.0), np.zeros(6))
    expected = np.array([np.count_nonzero((losses >= 0) & (losses <= t))
                         for t in times]) / losses.size
    np.testing.assert_array_equal(out.loss_fractions(), expected)


def test_sine_spectrum_derivatives_cutoff_and_axis():
    s = np.linspace(0.005, 0.995, 50)
    cos = np.stack([np.full_like(s, B0), np.zeros_like(s), np.zeros_like(s)])
    sine = np.stack([np.zeros_like(s), 0.2 * np.sqrt(s), np.full_like(s, 0.1)])
    args = (s, cos, [0, 1, 0], [0, 3, 2], np.full_like(s, IOTA),
            np.full_like(s, G), np.zeros_like(s))
    flux = dict(dpsi_ds=-PSI0, nfp=3)
    field = BoozerField.from_booz(*args, **flux, bmns=sine, mode_tolerance=1e-4, angle_grid=None)
    assert field.xm.size == 3  # Retain sine-only modes.
    from types import SimpleNamespace
    booz = SimpleNamespace(s_b=s, bmnc_b=cos, bmns_b=sine, xm_b=args[2], xn_b=args[3],
                           iota=args[4], Boozer_G=args[5], Boozer_I=args[6], nfp=3, asym=True)
    converted = BoozerField.from_booz_xform(booz, dpsi_ds=-PSI0, angle_grid=None)
    np.testing.assert_array_equal(converted.modB_derivatives(0.4, 0.7, 0.2),
                                  field.modB_derivatives(0.4, 0.7, 0.2))
    for r in (0.0, 0.4):
        theta, zeta = 0.7, 0.2
        angle = theta - 3 * zeta
        expected = (B0 + 0.2*r*np.sin(angle) - 0.1*np.sin(2*zeta),
                    0.2*np.sin(angle), 0.2*np.cos(angle),
                    -0.6*r*np.cos(angle) - 0.2*np.cos(2*zeta))
        np.testing.assert_allclose(field.modB_derivatives(r, theta, zeta), expected, atol=1e-12)
    assert np.isfinite(guiding_center_rhs(field, jnp.array([0., 0., 0.2, V0/2]), 1., M, Q)).all()
    symmetric = BoozerField.from_booz(*args, **flux)
    zero_sine = BoozerField.from_booz(*args, **flux, bmns=np.zeros_like(sine))
    assert zero_sine.sine_coef is None
    np.testing.assert_array_equal(symmetric.modB_derivatives(0.4, 0.7, 0.2),
                                  zero_sine.modB_derivatives(0.4, 0.7, 0.2))
    for invalid in (sine[:, :-1], np.full_like(sine, np.nan)):
        with pytest.raises(ValueError, match="bmns"):
            BoozerField.from_booz(*args, **flux, bmns=invalid)


@pytest.mark.slow
def test_sine_orbits_match_rotated_cosine_field():
    s, shift = np.linspace(0.005, 0.995, 50), 0.7
    bmnc = np.stack([np.full_like(s, B0), -B0*EPS*np.sqrt(s)*np.cos(shift)])
    bmns = np.stack([np.zeros_like(s), -B0*EPS*np.sqrt(s)*np.sin(shift)])
    field = BoozerField.from_booz(s, bmnc, [0, 1], [0, 0], np.full_like(s, IOTA),
                                 np.full_like(s, G), np.zeros_like(s), dpsi_ds=-PSI0, nfp=1, bmns=bmns, angle_grid=None)
    def value(amplitude):
        live = eqx.tree_at(lambda f: f.sine_coef, field, amplitude * field.sine_coef)
        return live.modB(0.3, 0.9, 0.0)
    expected = -B0 * EPS * np.sqrt(0.3) * np.sin(shift) * np.sin(0.9)
    derivative = jax.jit(jax.grad(value))
    for amplitude in (0.0, 1.0):
        assert float(derivative(amplitude)) == pytest.approx(expected, rel=1e-12)
    theta, pitch = np.linspace(0, 6, 8), np.linspace(-0.9, 0.9, 8)
    kwargs = dict(speed=V0, mass=M, charge=Q, tmax=2e-5, timestep=2e-8, n_save=7)
    reference = trace_boozer(tokamak(), np.full(8, 0.3), theta, np.zeros(8), pitch, **kwargs)
    rotated = trace_boozer(field, np.full(8, 0.3), theta+shift, np.zeros(8), pitch, **kwargs)
    np.testing.assert_allclose(rotated.states[..., [0, 2, 3, 4]],
                                reference.states[..., [0, 2, 3, 4]], rtol=1e-9, atol=1e-7)
    np.testing.assert_array_equal(rotated.lost, reference.lost)
    assert np.max(rotated.energy_error) < 1e-8


@pytest.mark.parametrize("collisions", [False, True])
@pytest.mark.parametrize("method", ["rk4", "dopri5"])
def test_substep_counts_reuse_compilation_and_preserve_static_outputs(collisions, method):
    from essos.boozer import _advance, _start

    field = eqx.tree_at(lambda f: f.psi0, tokamak(), -PSI0)
    s = jnp.array([0.99999, 0.99999, 0.3, 0.4])
    theta = jnp.full(4, np.pi / 2)
    y0 = jnp.stack([jnp.sqrt(s) * jnp.cos(theta), jnp.sqrt(s) * jnp.sin(theta),
                    jnp.zeros(4), jnp.zeros(4)], axis=1)
    mu = V0**2 / (2 * jax.vmap(field.modB)(s, theta, jnp.zeros(4)))
    carry = _start(field, y0, mu)[0]
    keys = jax.random.split(jax.random.PRNGKey(17), 4)
    species = electron_background() if collisions else None
    dynamic = jax.jit(lambda *args: _advance.__wrapped__(*args), static_argnums=(5, 10, 11))
    static = jax.jit(lambda *args: _advance.__wrapped__(*args), static_argnums=(2, 5, 10, 11))
    for n_sub in (2, 5):
        args = (field, 1e-7, n_sub, M, Q, species, 1.5, carry, keys, 0, 3, method)
        a, b = static(*args), dynamic(*args)
        for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
            np.testing.assert_array_equal(x, y)
        assert np.count_nonzero(np.asarray(b[0][4]) >= 0) == 2
    assert static._cache_size() == 2 and dynamic._cache_size() == 1


def _bundled_wout_field():
    """Boozer-like field from the bundled n3are WOUT's half-mesh |B| spectrum.

    VMEC angles are not Boozer angles, but the tables have the shape and
    scale of a real device, which is all the loss bookkeeping needs.
    """
    from pathlib import Path
    from essos.fields import open_wout_dataset
    wout = Path(__file__).parents[1] / "examples" / "input_files" / "wout_n3are_R7.75B5.7.nc"
    with open_wout_dataset(wout) as d:
        v = {k: np.asarray(d.variables[k][:]) for k in
             ("bmnc", "xm_nyq", "xn_nyq", "iotas", "bvco", "buco", "phi", "nfp")}
    ns = v["iotas"].size
    s = (np.arange(1, ns) - 0.5) / (ns - 1)
    keep = (v["xm_nyq"] <= 6) & (np.abs(v["xn_nyq"]) <= 6 * v["nfp"])
    return BoozerField.from_booz(s, v["bmnc"][1:, keep].T, v["xm_nyq"][keep], v["xn_nyq"][keep],
                                 v["iotas"][1:], v["bvco"][1:], v["buco"][1:],
                                 dpsi_ds=float(v["phi"][-1]) / (2 * np.pi), nfp=int(v["nfp"]))


def test_unrun_booz_xform_takes_the_batched_pass_and_matches_the_host_run():
    """``from_booz_xform`` on a transform that has only read the wout equals the host ``run()`` field."""
    pytest.importorskip("booz_xform_jax")
    from pathlib import Path
    from booz_xform_jax import Booz_xform

    from essos.fields import wout_nc_path
    wout = Path(__file__).parents[1] / "examples" / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    fields = []
    with wout_nc_path(wout) as nc_path:
        for run in (lambda booz: booz.run(), lambda booz: None):
            booz = Booz_xform(verbose=0, mboz=8, nboz=8)
            booz.read_wout(str(nc_path), flux=False)
            run(booz)
            fields.append(BoozerField.from_booz_xform(booz, dpsi_ds=-PSI0, angle_grid=None))
    host, batched = fields
    assert batched.xm.shape == host.xm.shape and np.array_equal(batched.xn, host.xn)
    for point in ((0.3, 0.7, 0.2), (0.9, 2.0, 1.1)):
        np.testing.assert_allclose(batched.modB_derivatives(*point), host.modB_derivatives(*point), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(batched.profiles(0.5)[0], host.profiles(0.5)[0], rtol=1e-12)


def test_from_arrays_equals_the_field_from_the_wout_file():
    """The QA reactor wout through ``from_booz_xform`` and through ``from_arrays`` on the same tables."""
    pytest.importorskip("booz_xform_jax")
    from pathlib import Path
    from booz_xform_jax import Booz_xform
    from essos.fields import open_wout_dataset, wout_nc_path

    wout = Path(__file__).parents[1] / "examples" / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    with open_wout_dataset(wout) as d:
        phi_edge = float(d.variables["phi"][-1])
    booz = Booz_xform(verbose=0, mboz=8, nboz=8)
    with wout_nc_path(wout) as nc_path:
        booz.read_wout(str(nc_path), flux=False)
    booz.run()
    host = BoozerField.from_booz_xform(booz, dpsi_ds=phi_edge / (2 * np.pi), mode_tolerance=0.0, angle_grid=None)
    live = BoozerField.from_arrays(booz.s_b, booz.bmnc_b, booz.xm_b, booz.xn_b, booz.iota, booz.Boozer_G,
                                   booz.Boozer_I, dpsi_ds=phi_edge / (2 * np.pi), nfp=int(booz.nfp))
    assert live.psi0 == host.psi0
    r1 = float(host.r_knots[AXIS_PIECES])
    for point in ((0.3, 0.7, 0.2), (0.9, 2.0, 1.1), (0.05, 4.0, 0.4), (0.5 * r1, 1.0, 0.3), (0.0, 2.5, 0.7)):
        np.testing.assert_allclose(live.modB_derivatives(*point), host.modB_derivatives(*point),
                                   rtol=1e-11, atol=1e-11)
        y = jnp.array([point[0] * np.cos(point[1]), point[0] * np.sin(point[1]), point[2], V0 / 2])
        np.testing.assert_allclose(guiding_center_rhs(live, y, V0**2 / (4 * 5.0), M, Q),
                                   guiding_center_rhs(host, y, V0**2 / (4 * 5.0), M, Q), rtol=1e-10)
    np.testing.assert_allclose(live.profiles(0.5), host.profiles(0.5), rtol=1e-11, atol=1e-11)


def test_unrun_booz_xform_takes_the_magnetic_only_pass(monkeypatch):
    """With ``booz_xform_jax >= 0.5.2`` the batched pass computes only the magnetic quantities and agrees with ``run()``."""
    pytest.importorskip("booz_xform_jax")
    import functools
    import inspect
    from pathlib import Path
    from booz_xform_jax import Booz_xform

    if "magnetic_only" not in inspect.signature(Booz_xform.run_jax).parameters:
        pytest.skip("booz_xform_jax < 0.5.2")
    wout = Path(__file__).parents[1] / "examples" / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    calls = []
    run_jax = Booz_xform.run_jax

    @functools.wraps(run_jax)
    def spy(self, **kw):
        calls.append(kw)
        return run_jax(self, **kw)

    monkeypatch.setattr(Booz_xform, "run_jax", spy)
    from essos.fields import wout_nc_path
    batched, host = (Booz_xform(verbose=0, mboz=8, nboz=8) for _ in range(2))
    with wout_nc_path(wout) as nc_path:
        for booz in (batched, host):
            booz.read_wout(str(nc_path), flux=False)
    host.run()
    magnetic = BoozerField.from_booz_xform(batched, dpsi_ds=-PSI0, angle_grid=None)
    assert calls == [{"magnetic_only": True}]
    reference = BoozerField.from_booz_xform(host, dpsi_ds=-PSI0, angle_grid=None)
    # The passes contract modes in a different order (harmonics agree to ~10 ulp of |B|); d|B|/dr of the spline amplifies that.
    for point in ((0.3, 0.7, 0.2), (0.9, 2.0, 1.1)):
        np.testing.assert_allclose(magnetic.modB_derivatives(*point), reference.modB_derivatives(*point), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(magnetic.profiles(0.5)[0], reference.profiles(0.5)[0], rtol=1e-13)


@pytest.mark.parametrize("compact", [True, False])
def test_lost_orbits_keep_exterior_terminal_diagnostics_apart(compact):
    """Issue #115: coarse steps that leave the tables must not pollute interior diagnostics."""
    field = _bundled_wout_field()
    n = 16
    rng = np.random.default_rng(0)
    out = trace_boozer(field, np.full(n, .5), rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n),
                       rng.uniform(-1, 1, n), speed=V0, mass=300 * M, charge=Q, tmax=1e-6,
                       timestep=1e-7, n_save=11, compact=compact)
    lost = out.lost
    assert lost.any() and lost.sum() + out.failed.sum() + (~lost & ~out.failed).sum() == n
    assert not (lost & out.failed).any()
    # Saved states stay inside the plasma and finite, including after the loss.
    assert np.all(out.states[~out.failed, :, 0] < 1)
    assert np.isfinite(out.states).all()
    # The exterior extrapolation is reported separately, only for lost orbits.
    assert out.terminal_states.shape == (n, 5)
    assert np.all(out.terminal_states[lost, 0] >= 1)
    assert np.isnan(out.terminal_states[~lost]).all() and np.isnan(out.terminal_energy_error[~lost]).all()
    assert np.nanmax(out.terminal_energy_error[lost]) > 1  # the extrapolated step is garbage...
    assert np.all(out.energy_error[lost] < 0.5)  # ...and stays out of the interior error
    # The held state is the start of the crossing step: its energy matches the birth energy.
    v_end = out.states[lost, -1, 4]
    np.testing.assert_allclose(v_end / V0, 1, atol=0.3)


@pytest.mark.parametrize("method", ["adaptive", "adaptive8"])
def test_adaptive_error_follows_the_tolerance(method):
    """A tighter tolerance gives a smaller energy error, whatever the first trial step."""
    field, n = tokamak(), 8
    args = (jnp.full(n, 0.3), jnp.linspace(0, 6, n), jnp.zeros(n), jnp.linspace(-0.9, 0.9, n))
    errors = []
    for tolerance, first in ((1e-6, 1e-9), (1e-9, 1e-6), (1e-11, 1e-8)):
        out = trace_boozer(field, *args, speed=V0, mass=M, charge=Q, tmax=1e-4, timestep=first,
                           n_save=5, method=method, tolerance=tolerance, devices=jax.devices()[:1])
        assert not out.lost.any() and not out.failed.any()
        errors.append(out.energy_error.max())
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-8


def test_adaptive_tolerance_is_validated():
    with pytest.raises(ValueError, match="tolerance"):
        trace_boozer(tokamak(), [0.3], [0.0], [0.0], [0.2], speed=V0, mass=M, charge=Q,
                     tmax=1e-6, timestep=1e-8, method="adaptive", tolerance=0.0)



# The axis patch: inside the first surface r1 each harmonic is x^m (C0 + C1 x^2 + C2 x^4), x = r / r1, the form an
# analytic |B| has near the axis (Landreman and Sengupta 2019, J. Plasma Phys. 85, 815850601, eqs. 2.10 to 2.12),
# stored as AXIS_PIECES cubic pieces of the radial spline in front of the first surface.

def _analytic_axis_field(angle_grid=None):
    """|B| = 5 + 0.3 r cos(theta) + 0.1 r^2 cos(2 theta - 2 zeta) + 0.05 r^3 cos(3 theta) + 0.02 s on the half mesh."""
    s = (np.arange(1, 50) - 0.5) / 49
    r = np.sqrt(s)
    bmnc = np.stack([5 + 0.02 * s, 0.3 * r, 0.1 * s, 0.05 * r**3])
    return BoozerField.from_booz(s, bmnc, [0, 1, 2, 3], [0, 0, 2, 0], np.full_like(s, IOTA), np.full_like(s, G),
                                 np.zeros_like(s), dpsi_ds=-PSI0, nfp=1, angle_grid=angle_grid)


def test_axis_patch_reproduces_an_analytic_field_inside_the_first_surface():
    field = _analytic_axis_field()
    r1 = float(field.r_knots[AXIS_PIECES])
    for r, theta, zeta in ((0.0, 0.4, 0.1), (1e-6, 2.0, 0.3), (0.3 * r1, 4.0, 1.0), (0.99 * r1, 1.0, 2.0)):
        c = np.cos(np.array([theta, 2 * theta - 2 * zeta, 3 * theta]))
        sn = np.sin(np.array([theta, 2 * theta - 2 * zeta, 3 * theta]))
        expected = (5 + 0.02 * r**2 + 0.3 * r * c[0] + 0.1 * r**2 * c[1] + 0.05 * r**3 * c[2],
                    0.04 * r + 0.3 * c[0] + 0.2 * r * c[1] + 0.15 * r**2 * c[2],
                    -(0.3 * sn[0] + 0.2 * r * sn[1] + 0.15 * r**2 * sn[2]),
                    0.2 * r**2 * sn[1])
        np.testing.assert_allclose(field.modB_derivatives(r, theta, zeta), expected, rtol=0, atol=1e-10)


@functools.lru_cache
def _qa_boozer_field():
    """QA reactor wout through booz_xform_jax (mboz = nboz = 32); 207 modes above 1e-6, so the angle table is used."""
    from pathlib import Path
    from essos.fields import open_wout_dataset, wout_nc_path
    booz_xform_jax = pytest.importorskip("booz_xform_jax")
    wout = Path(__file__).parents[1] / "examples" / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    booz = booz_xform_jax.Booz_xform(verbose=0, mboz=32, nboz=32)
    with wout_nc_path(wout) as nc_path:
        booz.read_wout(str(nc_path), flux=False)
    with open_wout_dataset(wout) as d:
        dpsi_ds = float(d.variables["phi"][-1]) / (2 * np.pi)
    return BoozerField.from_booz_xform(booz, dpsi_ds=dpsi_ds)


def _velocity_jump(field, r):
    """|v(theta = 0) - v(theta = pi)| of the (u, w) velocity over its mean size, worst of three zeta and two pitches."""
    jumps = []
    for zeta in (0.0, 0.7, 2.1):
        for pitch in (0.3, -0.9):
            v = []
            for u in (r, -r):
                B = field.modB_derivatives(r, 0.0 if u > 0 else np.pi, zeta)[0]
                rhs = guiding_center_rhs(field, jnp.array([u, 0.0, zeta, pitch * V0]), V0**2 * (1 - pitch**2) / (2 * B), M, Q)
                v.append(np.asarray(rhs[:2]))
            jumps.append(np.linalg.norm(v[0] - v[1]) / (0.5 * (np.linalg.norm(v[0]) + np.linalg.norm(v[1]))))
    return max(jumps)


def test_axis_patch_makes_the_qa_guiding_centre_velocity_continuous_on_the_axis():
    """Without the patch the (u, w) velocity jumped by 0.35 between theta = 0 and pi at r = 1e-6 and at 1e-4; a field
    that is C1 on the axis gives a jump linear in r."""
    field = _qa_boozer_field()
    assert field.table is not None and float(field.r_knots[0]) == 0.0
    small, large = _velocity_jump(field, 1e-6), _velocity_jump(field, 1e-4)
    assert small < 1e-4
    assert large / small == pytest.approx(100, rel=0.1)


def test_axis_patch_leaves_the_qa_field_unchanged_outside_the_first_surface():
    field = _qa_boozer_field()
    plain = dataclasses.replace(field, r_knots=field.r_knots[AXIS_PIECES:], b_coef=field.b_coef[:, AXIS_PIECES:],
                                table=field.table[AXIS_PIECES:])
    r1 = float(plain.r_knots[0])
    rng = np.random.default_rng(3)
    for r in np.r_[r1, r1 * (1 + 1e-9), rng.uniform(r1, 1, 6)]:
        theta, zeta = rng.uniform(0, 2 * np.pi, 2)
        np.testing.assert_array_equal(field.modB_derivatives(r, theta, zeta), plain.modB_derivatives(r, theta, zeta))
    for theta, zeta in rng.uniform(0, 2 * np.pi, (4, 2)):  # value and slope are continuous at r1
        np.testing.assert_allclose(field.modB_derivatives(r1 * (1 - 1e-12), theta, zeta),
                                   field.modB_derivatives(r1, theta, zeta), rtol=0, atol=1e-10)
    inside = field.modB_derivatives(0.5 * r1, 1.0, 0.5)[0]
    assert inside != plain.modB_derivatives(0.5 * r1, 1.0, 0.5)[0]


def test_tabulated_axis_patch_matches_the_mode_sum():
    """Inside r1 the angle table equals the direct sum over the 207 modes to the table's interpolation error, which is
    up to 8e-7 in the angular derivatives at mid radius."""
    field = _qa_boozer_field()
    direct = dataclasses.replace(field, table=None)
    r1 = float(field.r_knots[AXIS_PIECES])
    rng = np.random.default_rng(5)
    for r in np.r_[0.0, 1e-6, rng.uniform(0, r1, 6)]:
        theta, zeta = rng.uniform(0, 2 * np.pi, 2)
        a, b = np.array(field.modB_derivatives(r, theta, zeta)), np.array(direct.modB_derivatives(r, theta, zeta))
        np.testing.assert_allclose(a[0], b[0], rtol=0, atol=1e-8)
        np.testing.assert_allclose(a[1:], b[1:], rtol=0, atol=1e-6)


def test_axis_patch_qa_energy_near_the_axis():
    """Fixed-step Dopri8 at the default step, 3.5 MeV alphas born at s = 1e-10, 20 us: without the patch the
    right-hand side is discontinuous on the axis and the energy error is about 4e-5."""
    field = _qa_boozer_field()
    n = 6
    out = trace_boozer(field, np.full(n, 1e-10), np.linspace(0, 2 * np.pi, n, endpoint=False), np.zeros(n),
                       np.linspace(-0.9, 0.9, n), speed=V0, mass=M, charge=Q, tmax=2e-5, n_save=3,
                       devices=jax.devices()[:1], progress=False)
    assert not out.lost.any() and not out.failed.any()
    assert np.max(out.energy_error) < 1e-8


def test_trace_started_on_the_axis_differentiates_in_both_modes():
    """d(final s)/d(scale of the m = 1 harmonic) through 40 RK4 steps from r = 0 is finite in forward and reverse
    mode and equal to central differences; forward mode was NaN from the chart (u, w) -> (r, theta) at r = 0."""
    field = _analytic_axis_field()
    mu = V0**2 * 0.91 / (2 * B0)

    def final_s(eps):
        scaled = eqx.tree_at(lambda f: f.b_coef, field, field.b_coef * jnp.ones(field.xm.size).at[1].add(eps))
        step = lambda y, _: (_rk_step(lambda y: guiding_center_rhs(scaled, y, mu, M, Q), y, 2e-8, "rk4"), None)
        y = jax.lax.scan(step, jnp.array([0.0, 0.0, 0.0, 0.3 * V0]), length=40)[0]
        return y[0]**2 + y[1]**2

    value_and_grad = jax.jit(jax.value_and_grad(final_s))
    forward, reverse = jax.jit(jax.jacfwd(final_s))(0.0), value_and_grad(0.0)[1]
    central = (value_and_grad(1e-5)[0] - value_and_grad(-1e-5)[0]) / 2e-5
    assert np.isfinite(forward) and np.isfinite(reverse)
    np.testing.assert_allclose([forward, reverse], central, rtol=1e-4)


def tokamak_with_K(k1=0.05 * G / PSI0, **kwargs):
    """The tokamak above with K = k1 sqrt(s) sin(theta), so dK/dpsi != 0."""
    s = np.linspace(0.005, 0.995, 50)
    bmnc = np.stack([np.full_like(s, B0), -B0 * EPS * np.sqrt(s)])
    k = (np.zeros((2, s.size)), np.stack([0 * s, k1 * np.sqrt(s)]))
    return BoozerField.from_booz(s, bmnc, [0, 1], [0, 0], np.full_like(s, IOTA), np.full_like(s, G),
                                 np.zeros_like(s), dpsi_ds=-PSI0, nfp=1, angle_grid=None, k=k, **kwargs)


def test_zero_K_is_dropped_and_leaves_the_rhs_unchanged():
    assert tokamak().K is None and tokamak_with_K(0.0).K is None
    y, mu = jnp.array([0.3, 0.2, 0.1, 1e6]), V0**2 / (2 * B0)
    np.testing.assert_array_equal(guiding_center_rhs(tokamak_with_K(0.0), y, mu, M, Q),
                                  guiding_center_rhs(tokamak(), y, mu, M, Q))
    assert not np.allclose(guiding_center_rhs(tokamak_with_K(), y, mu, M, Q), guiding_center_rhs(tokamak(), y, mu, M, Q))


@pytest.mark.parametrize("method", ["rk4", "dopri5"])
def test_K_orbits_conserve_energy_and_toroidal_canonical_momentum(method):
    """Axisymmetry with K != 0 (and dK/dpsi != 0): P_zeta = m v_par G / B - q iota psi0 s is exact."""
    n = 16
    args = (jnp.full(n, 0.3), jnp.linspace(0, 2 * np.pi, n, endpoint=False), jnp.zeros(n), jnp.linspace(-0.95, 0.95, n))
    kw = dict(speed=V0, mass=M, charge=Q, tmax=2e-4, timestep=2e-8, n_save=5, devices=jax.devices()[:1], method=method)
    out = trace_boozer(tokamak_with_K(), *args, **kw)
    assert not out.lost.any() and np.all(out.energy_error < 1e-8)
    s, th, ze, vpar, v = np.moveaxis(out.states, -1, 0)
    p_zeta = M * vpar * G / (B0 * (1 - EPS * np.sqrt(s) * np.cos(th))) - Q * IOTA * PSI0 * s
    np.testing.assert_allclose(p_zeta - p_zeta[:, :1], 0.0, atol=1e-7 * np.abs(p_zeta).max())
    assert np.abs(out.states[..., 1] - trace_boozer(tokamak(), *args, **kw).states[..., 1]).max() > 1e-3


@pytest.mark.parametrize("delta", [0.0, 0.7])
def test_k_harmonics_of_shifted_circles_match_the_analytic_K(delta):
    """R = R0 + d s + a sqrt(s) cos(theta + delta), Z = a sqrt(s) sin(theta + delta), |B| = B0:
    g_{s theta} = -d a sqrt(s) sin(theta + delta), g_{s zeta} = 0; delta != 0 needs the cosine path."""
    import types
    from essos.boozer import k_harmonics

    s = np.linspace(0.005, 0.995, 50)
    R0, a, d = 6.0, 1.0, 0.3
    r, z = np.sqrt(s), np.zeros_like(s)
    booz = types.SimpleNamespace(
        xm_b=[0, 1], xn_b=[0, 0], nfp=1, s_b=s, asym=delta != 0, iota=np.full_like(s, IOTA),
        Boozer_G=np.full_like(s, G), Boozer_I=z, bmnc_b=np.stack([np.full_like(s, B0), z]),
        rmnc_b=np.stack([R0 + d * s, a * r * np.cos(delta)]), rmns_b=np.stack([z, -a * r * np.sin(delta)]),
        zmnc_b=np.stack([z, a * r * np.sin(delta)]), zmns_b=np.stack([z, a * r * np.cos(delta)]))
    kc, ks = k_harmonics(booz, PSI0)
    k = -IOTA * d * a * r * B0**2 / (G * PSI0)  # K = k sin(theta + delta)
    np.testing.assert_allclose(kc[1], k * np.sin(delta), rtol=1e-6, atol=1e-15)
    np.testing.assert_allclose(ks[1], k * np.cos(delta), rtol=1e-6)
    assert np.abs(kc[0]).max() < 1e-12 * np.abs(k).max() and not ks[0].any()
    field = BoozerField.from_arrays(s, np.stack([B0 + 0 * s, z]), [0, 1], [0, 0], np.full_like(s, IOTA),
                                    np.full_like(s, G), z, dpsi_ds=PSI0, nfp=1, k=(kc, ks))
    for r_ in (0.05, 0.6):  # on the axis pieces and on the splines
        np.testing.assert_allclose(field.K.modB_derivatives(r_, 0.4, 0.0)[0],
                                   r_ * np.sin(0.4 + delta) * k[0] / r[0], rtol=1e-5)


# SIMSOPT 1.10 gc / gc_nok (BoozerRadialInterpolant, order 3, mpol = ntor = 8; InterpolatedBoozerField
# 15 x 30 x 30; tol 1e-10) final s at 8e-5 s for 3.5 MeV alphas started at s = 0.3, theta = linspace(.3, 5, 6),
# zeta = 0, pitch = linspace(-.8, .8, 6) in the bundled finite-beta QH wout. SIMSOPT takes psi0 = +Phi_edge/2pi,
# the tracer's -psi0, so ESSOS traces the opposite charge.
SIMSOPT_GC = [0.327336, 0.282700, 0.246333, 0.341531, 0.338090, 0.321825]
SIMSOPT_GC_NOK = [0.327461, 0.282655, 0.246292, 0.341323, 0.337739, 0.321620]


@pytest.mark.parametrize("with_K, reference", [(True, SIMSOPT_GC), (False, SIMSOPT_GC_NOK)])
def test_orbits_match_simsopt_boozer_guiding_centre_at_finite_beta(with_K, reference):
    pytest.importorskip("booz_xform_jax")
    from pathlib import Path
    from booz_xform_jax import Booz_xform
    from essos.fields import open_wout_dataset, wout_nc_path

    wout = str(Path(__file__).parents[1] / "examples" / "input_files" / "wout_QH_simple_finite_scaled.nc")
    booz = Booz_xform(verbose=0, mboz=8, nboz=8)
    with wout_nc_path(wout) as nc_path:
        booz.read_wout(str(nc_path), flux=False)
    with open_wout_dataset(wout) as d:
        field = BoozerField.from_booz_xform(booz, dpsi_ds=float(d["phi"][-1]) / (2 * np.pi), with_K=with_K)
    assert (field.K is not None) == with_K
    mass = 6.69509884346e-27  # SIMSOPT's alpha mass, 0.75% above essos.constants
    v = float(np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / mass))
    out = trace_boozer(field, np.full(6, 0.3), np.linspace(0.3, 5, 6), np.zeros(6), np.linspace(-0.8, 0.8, 6),
                       speed=v, mass=mass, charge=-Q, tmax=8e-5, timestep=4e-8, n_save=2, devices=jax.devices()[:1])
    # K moves the final s by up to 3.5e-4 here; SIMSOPT interpolation limits the agreement to ~3e-5.
    np.testing.assert_allclose(out.states[:, -1, 0], reference, atol=5e-5)


def test_finite_beta_K_satisfies_the_magnetic_differential_equation():
    """Radial force balance in Boozer coordinates, (d/dzeta + iota d/dtheta) K = mu0 p'(psi) (G + iota I) / B^2
    + G' + iota I', gives K_mn = mu0 p' (G + iota I) (1/B^2)_mn / (iota m - n): K from geometry must match."""
    pytest.importorskip("booz_xform_jax")
    from pathlib import Path
    from booz_xform_jax import Booz_xform
    from scipy.interpolate import CubicSpline
    from essos.boozer import k_harmonics
    from essos.fields import open_wout_dataset, wout_nc_path

    wout = str(Path(__file__).parents[1] / "examples" / "input_files" / "wout_QH_simple_finite_scaled.nc")
    booz = Booz_xform(verbose=0, mboz=8, nboz=8)
    with wout_nc_path(wout) as nc_path:
        booz.read_wout(str(nc_path), flux=False)
    booz.run()
    with open_wout_dataset(wout) as d:
        psi0, presf = -float(d["phi"][-1]) / (2 * np.pi), np.asarray(d["presf"][:])
    kc, ks = k_harmonics(booz, psi0)
    s, xm, xn = np.asarray(booz.s_b), np.asarray(booz.xm_b), np.asarray(booz.xn_b)
    j = np.argmin(np.abs(s - 0.5))
    iota, G, I = booz.iota[j], booz.Boozer_G[j], booz.Boozer_I[j]
    dp_dpsi = CubicSpline(np.linspace(0, 1, presf.size), presf)(s[j], 1) / psi0
    theta, zeta = np.meshgrid(np.linspace(0, 2 * np.pi, 64, endpoint=False),
                              np.linspace(0, 2 * np.pi / booz.nfp, 64, endpoint=False), indexing="ij")
    cos = np.cos(xm[:, None, None] * theta - xn[:, None, None] * zeta)
    inv_b2 = np.tensordot(cos, np.tensordot(np.asarray(booz.bmnc_b)[:, j], cos, 1) ** -2, 2) * 2 / theta.size
    resonance = iota * xm - xn
    expected = 4e-7 * np.pi * dp_dpsi * (G + iota * I) * inv_b2 / np.where(resonance == 0, 1, resonance)
    big = np.abs(ks[:, j]) > 0.05 * np.abs(ks[:, j]).max()
    assert not kc.any() and big.sum() >= 2
    np.testing.assert_allclose(ks[big, j], expected[big], rtol=5e-3)


def _single_harmonics(modes, mode_tolerance=1e-6):
    """|B| = B0 (1 + sum_j a_j r^m_j cos(m_j theta - k_j zeta)), constant iota and G, I = 0."""
    s = np.linspace(0.005, 0.995, 50)
    bmnc = np.stack([np.full_like(s, B0)] + [B0 * a * np.sqrt(s)**m for m, _, a in modes])
    return BoozerField.from_booz(s, bmnc, [0] + [m for m, _, _ in modes], [0] + [k for _, k, _ in modes],
                                 np.full_like(s, IOTA), np.full_like(s, G), np.zeros_like(s), dpsi_ds=-PSI0, nfp=1,
                                 mode_tolerance=mode_tolerance, angle_grid=None)


def _trace_at(field, theta, pitch, tmax, dt, n_save, method="dopri8", speed=V0):
    n = len(pitch)
    return trace_boozer(field, jnp.full(n, 0.3), jnp.asarray(theta, float), jnp.zeros(n), jnp.asarray(pitch, float),
                        speed=speed, mass=M, charge=Q, tmax=tmax, timestep=dt, n_save=n_save,
                        devices=jax.devices()[:1], method=method, progress=False)


@pytest.mark.slow
def test_bounce_period_of_a_trapped_orbit_is_the_pendulum_period():
    """|B| = B0 (1 - eps r cos theta), I = 0: with theta' = iota v_par B / G and
    v_par' = -iota mu B dB/dtheta / G (``guiding_center_rhs``) the bounce motion is a pendulum of
    frequency w0 = iota B0 sqrt(mu B0 eps r) / G and amplitude sin^2(theta_b / 2) = v_par0^2 / (4 mu B0 eps r),
    period T = 4 K(sin^2(theta_b / 2)) / w0. The pendulum drops B / B0 - 1 = O(eps r) from theta' and from the
    energy, so it is the leading order only: T_pendulum is 0.76 eps r short (measured below). The same system is
    one-dimensional, with v_par^2 / 2 + mu B conserved, so its period is the exact quadrature
    T = 4 int_0^theta_b dtheta / (iota B v_par / G), with v_par from the energy. Only the radial excursion, which a speed
    of V0 / 20 makes small, is left out of it: |T / T_exact - 1| < 1e-3 (measured 1e-4 to 4e-4), against
    |T / T_pendulum - 1| < 1.5 eps r. Births at theta = 0 with theta_b = 1 rad for eps = 0.04 and 0.01."""
    from scipy.integrate import quad
    from scipy.special import ellipk
    r, speed = np.sqrt(0.3), V0 / 20
    for eps in (0.04, 0.01):
        er = eps * r
        a = 2 * er * np.sin(0.5)**2 / (1 - er)
        pitch = np.sqrt(a / (1 + a))
        mu = speed**2 * (1 - pitch**2) / (2 * B0 * (1 - er))
        k2 = (pitch * speed)**2 / (4 * mu * B0 * er)
        period = 4 * ellipk(k2) / (IOTA * B0 * np.sqrt(mu * B0 * er) / G)
        B = lambda theta: B0 * (1 - er * np.cos(theta))
        energy = (pitch * speed)**2 / 2 + mu * B(0.0)
        theta_b = np.arccos((1 - energy / (mu * B0)) / er)
        # theta = theta_b sin(phi) removes the inverse-square-root singularity at the turning point
        integrand = lambda phi: theta_b * np.cos(phi) / (IOTA / G * B(theta_b * np.sin(phi))
                                                         * np.sqrt(2 * (energy - mu * B(theta_b * np.sin(phi)))))
        exact = 4 * quad(integrand, 0, np.pi / 2 - 1e-9, epsabs=0, epsrel=1e-12)[0]
        out = _trace_at(_single_harmonics([(1, 0, -eps)]), [0.0], [pitch], 3 * period, period / 2000, 601, speed=speed)
        t, v = out.times, out.states[0, :, 3]
        i = np.flatnonzero(np.sign(v[1:]) != np.sign(v[:-1]))
        crossings = t[i] - v[i] * (t[i + 1] - t[i]) / (v[i + 1] - v[i])
        assert crossings.size >= 5
        measured = 2 * np.mean(np.diff(crossings))
        assert abs(measured / exact - 1) < 1e-3, (eps, np.diff(crossings) / exact)
        assert abs(measured / period - 1) < 1.5 * er, (eps, np.diff(crossings) / period)


@pytest.mark.slow
def test_helical_momentum_is_exact_for_one_helicity_and_broken_linearly_by_a_second():
    """|B| = B0 (1 - 0.1 r cos(theta - 2 zeta)): J = 2 P_theta + P_zeta is conserved to the Dopri5
    error at dt = 4e-8 s (bound 1e-9 of q psi0 s, measured 3.6e-10; Dopri8 gives 2e-14) while P_zeta alone moves by 2-6 %. Adding
    delta r cos(theta - zeta) breaks the symmetry; dJ/dt = -dH/d(angle) is first order in delta, so the
    drift of J over the same time scales as delta^1: exponent from delta = 1e-3 and 4e-3 in [0.9, 1.1]."""
    theta, pitch = [0.0, 1.0, 2.0, 3.0], [0.9, 0.3, -0.5, 0.1]
    drifts = []
    for delta in (0.0, 1e-3, 4e-3):
        f = _single_harmonics([(1, 2, -0.1), (1, 1, delta)], mode_tolerance=-1)  # keep the zero mode: one compilation
        out = _trace_at(f, theta, pitch, 1e-4, 4e-8, 21, "dopri5")
        assert not out.lost.any()
        s, th, ze, vpar = (out.states[..., i] for i in range(4))
        B = np.asarray(jax.vmap(f.modB)(s.ravel(), th.ravel(), ze.ravel())).reshape(s.shape)
        p_theta, p_zeta = Q * PSI0 * s, M * vpar * G / B - Q * IOTA * PSI0 * s  # White 2014, eq. 4.25, I = 0
        drift = lambda p: np.abs(p - p[:, :1]).max(axis=1) / (Q * PSI0 * 0.3)
        drifts.append(drift(2 * p_theta + p_zeta))
        if not delta:
            assert drifts[0].max() < 1e-9 and drift(p_zeta).min() > 1e-2
    exponent = np.log(drifts[2] / drifts[1]) / np.log(4.0)
    assert np.all((exponent > 0.9) & (exponent < 1.1)), exponent


@pytest.mark.slow
def test_aries_cs_alpha_losses_match_vmex():
    """1000 collisionless 3.5 MeV alphas from s = 0.25 of the ARIES-CS wout over 10 ms: VMEX loses 13.6 +- 1.1%.

    Births follow sqrt(g) on the surface (``sample_births``); the bound is three standard errors of the difference
    of two binomial samples. About 5 min on 8 CPU cores, 80 s on four A100s.
    """
    pytest.importorskip("booz_xform_jax")
    from pathlib import Path
    from booz_xform_jax import Booz_xform
    from essos.dynamics import sample_births
    from essos.fields import open_wout_dataset, wout_nc_path

    wout = Path(__file__).parents[1] / "examples" / "input_files" / "wout_n3are_R7.75B5.7.nc"
    booz = Booz_xform(verbose=0, mboz=32, nboz=32)
    with wout_nc_path(wout) as nc_path:
        booz.read_wout(str(nc_path), flux=False)
    with open_wout_dataset(wout) as d:
        field = BoozerField.from_booz_xform(booz, dpsi_ds=float(d["phi"][-1]) / (2 * np.pi))
    n, speed = 1000, np.sqrt(2 * 3.5e6 * ELEMENTARY_CHARGE / M)
    births = np.asarray(sample_births(field, n, jax.random.key(0), s=0.25))
    result = trace_boozer(field, *births.T, speed=speed, mass=M, charge=Q, tmax=1e-2, progress=False)
    sigma = np.hypot(np.sqrt(0.136 * 0.864 / n), 0.011)
    assert abs(result.lost.mean() - 0.136) < 3 * sigma
    assert 0 < result.energy_loss_fraction() <= result.lost.mean() + 1e-9  # collisionless: energy ratio 1 to roundoff


def test_matched_fates_use_first_physical_crossing_or_failure(monkeypatch):
    monkeypatch.setenv("BENCHMARK_WORKER", "library")
    from examples.cross_code_benchmark.benchmark import _desc_fates

    times = np.linspace(0, 1, 4)
    radius = [[0.5, 0.8, 1.05, np.inf], [0.5, 0.6, np.inf, np.inf],
              [0.5, 0.6, np.nan, 1.1], [0.5, 0.7, 0.8, 0.9], [0.5, 0.6, 0.8, 0.9]]
    x = np.zeros((5, 4, 3))
    x[..., 0] = radius
    v = np.ones((5, 4, 1))
    v[4, 1, 0] = np.nan
    completed = np.array([False, False, False, True, False])
    events = np.array([True, True, False, False, False])
    loss, failed, interior = _desc_fates(x, v, times, completed, events)
    np.testing.assert_array_equal(loss, [times[2], times[2], np.inf, np.inf, np.inf])
    np.testing.assert_array_equal(failed, [False, False, True, False, True])
    np.testing.assert_array_equal(interior.sum(axis=1), [2, 2, 2, 4, 1])


def test_fixed_batch_reverse_mode_with_collisions():
    field = eqx.tree_at(lambda f: f.psi0, tokamak(), -PSI0)
    args = dict(speed=V0, mass=M, charge=Q, tmax=4e-7, timestep=2e-8, n_save=3,
                species=electron_background(), method="rk4", progress=False)

    def trace(p, differentiable=True):
        return trace_boozer(field, [.3, .999], [0., np.pi / 2], [0., 0.], jnp.stack([p, -p]),
                            differentiable=differentiable, **args)

    ref = trace(.3, False)
    out = jax.jit(trace)(.3)
    np.testing.assert_array_equal(out.lost, [False, True])
    np.testing.assert_allclose(out.states, ref.states, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(out.energy_loss_fraction(), ref.energy_loss_fraction())

    def observable(p):
        r = trace(p)
        return r.states[0, -1, 3] / V0 + r.loss_times[1] / args["tmax"] + r.energy_loss_fraction()

    h = 1e-5
    fd = (observable(.3 + h) - observable(.3 - h)) / (2 * h)
    assert abs(fd) > .1
    np.testing.assert_allclose(jax.jit(jax.grad(observable))(.3), fd, rtol=1e-6)
    bad = trace(1.2)
    assert bad.failed.all() and jnp.isnan(bad.energy_loss_fraction())
    with pytest.raises(ValueError, match="fixed steps"):
        trace_boozer(field, [.3], [0.], [0.], [.3], differentiable=True, **dict(args, method="adaptive"))
