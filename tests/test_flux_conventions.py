"""VMEC and Boozer flux and sign conventions, each checked against a number derived independently.

Pitfalls in other codes this guards against: booz_xform issue #24 (phi and chi are not divided by 2 pi,
phip is), simsopt #664 (sign of the VMEC edge flux in the Boozer chart), GKX #635 (signgs ignored).
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from essos.background_species import BackgroundSpecies
from essos.boozer import collision_kick
from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec, open_wout_dataset, wout_nc_path

WOUTS = sorted((Path(__file__).parents[1] / "examples" / "input_files").glob("wout_*.nc.xz"))
QA, QH = (next(w for w in WOUTS if key in w.name) for key in ("QA_reactorScale", "QH_simple_scaled"))


@pytest.mark.parametrize("wout", WOUTS, ids=lambda w: w.stem)
def test_wout_flux_profiles_follow_the_vmec_conventions(wout):
    """phi and chi are fluxes (not per radian), phips = signgs phipf / 2 pi, chi' = signgs iota phi'."""
    with open_wout_dataset(wout) as d:
        keys = ("signgs", "phi", "phipf", "phips", "chi", "iotaf")
        signgs, phi, phipf, phips, chi, iotaf = (np.asarray(d[k][:]) for k in keys)
    s = np.linspace(0, 1, phi.size)
    assert signgs == -1
    np.testing.assert_allclose(phi[-1], np.trapezoid(phipf, s), rtol=1e-12)
    np.testing.assert_allclose(phips[1:], signgs * phipf[1:] / (2 * np.pi), rtol=1e-10)
    np.testing.assert_allclose(chi[-1], signgs * np.trapezoid(iotaf * phipf, s), rtol=2e-3)


@pytest.mark.parametrize("wout", [w if w == QA else pytest.param(w, marks=pytest.mark.slow) for w in WOUTS],
                         ids=lambda w: w.stem)
def test_cross_section_flux_equals_the_wout_edge_flux(wout):
    """B . phi_hat integrated over the R-Z cross-section at phi = 0 is +phi(1) (right-handed R, phi, Z)."""
    vmec = Vmec(str(wout), ntheta=8, nphi=8)
    n = 48
    s, theta = np.meshgrid((np.arange(n) + 0.5) / n, np.arange(n) * 2 * np.pi / n, indexing="ij")
    points = jnp.stack([s.ravel(), theta.ravel(), 0 * s.ravel()], axis=1)
    jac = jax.vmap(jax.jacfwd(vmec.to_xyz))(points)  # at phi = 0, R = x and Z = z
    area = jac[:, 0, 0] * jac[:, 2, 1] - jac[:, 0, 1] * jac[:, 2, 0]
    flux = float(jnp.sum(jax.vmap(vmec.B)(points)[:, 1] * area)) * 2 * np.pi / n**2
    with open_wout_dataset(wout) as d:
        assert flux == pytest.approx(float(d["phi"][-1]), rel=3e-6)


@pytest.mark.parametrize("wout", [QA, QH], ids=lambda w: w.stem)
def test_iota_from_the_geometric_winding_of_a_field_line(wout):
    """A line followed for 20 toroidal turns at s = 0.5 winds around the axis, counter-clockwise in (R, Z)
    for positive phi, at iotaf(0.5): sign exact, size to the 1/turns bias of the geometric angle."""
    vmec, s0, turns, steps = Vmec(str(wout), ntheta=8, nphi=8), 0.5, 20, 20000
    h = 2 * np.pi * turns / steps

    def rhs(theta, phi):
        b = vmec.B_contravariant(jnp.array([s0, theta, phi]))
        return b[1] / b[2]

    def step(theta, phi):
        k1 = rhs(theta, phi)
        k2 = rhs(theta + h / 2 * k1, phi + h / 2)
        k3 = rhs(theta + h / 2 * k2, phi + h / 2)
        theta = theta + h / 6 * (k1 + 2 * k2 + 2 * k3 + rhs(theta + h * k3, phi + h))
        return theta, theta

    phi = jnp.arange(steps + 1) * h
    theta = jnp.concatenate([jnp.zeros(1), jax.lax.scan(step, 0.0, phi[:-1])[1]])
    line = jax.vmap(vmec.to_xyz)(jnp.stack([jnp.full_like(phi, s0), theta, phi], axis=1))
    axis = jax.vmap(vmec.to_xyz)(jnp.stack([0 * phi, 0 * phi, phi], axis=1))
    angle = np.unwrap(np.arctan2(np.asarray(line[:, 2] - axis[:, 2]),
                                 np.asarray(jnp.hypot(line[:, 0], line[:, 1]) - jnp.hypot(axis[:, 0], axis[:, 1]))))
    with open_wout_dataset(wout) as d:
        iotaf = np.asarray(d["iotaf"][:])
    iota = np.interp(s0, np.linspace(0, 1, iotaf.size), iotaf)
    assert (angle[-1] - angle[0]) / float(phi[-1]) == pytest.approx(iota, rel=2e-2)
    assert float(theta[-1] / phi[-1]) == pytest.approx(iota, rel=5e-3)  # VMEC theta: lambda bias


def test_booz_xform_keeps_phi_as_a_flux_and_phip_per_radian_with_signgs():
    """booz_xform issue #24: phi as in the wout, phip = phips = signgs phi' / 2 pi."""
    booz_xform_jax = pytest.importorskip("booz_xform_jax")
    booz = booz_xform_jax.Booz_xform(verbose=0)
    with wout_nc_path(QH) as qh_nc:
        booz.read_wout(str(qh_nc), flux=True)
    with open_wout_dataset(QH) as d:
        np.testing.assert_allclose(np.asarray(booz.phi)[-1], float(d["phi"][-1]), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(booz.phip)[-1], -float(d["phi"][-1]) / (2 * np.pi), rtol=1e-10)


def test_boozer_pitch_kick_keeps_the_speed_and_the_pitch_in_range():
    """The pitch noise does not change v, and |lambda| <= 1 even for nu_D dt >> 1."""
    species = BackgroundSpecies(1, jnp.array([1.0]), jnp.array([1.0]), jnp.array([1e22]), jnp.array([1e2]))
    point, v, dt = jnp.array([0.5, 0.0, 0.0]), 1e6, 1e-3
    noise = jax.random.normal(jax.random.key(0), (2000, 5)) * 3
    kick = jax.vmap(lambda pitch, x: collision_kick(species, PROTON_MASS, ELEMENTARY_CHARGE, v, pitch, point, dt, x))
    pitch = jnp.linspace(-1, 1, 2000)
    v1, lam1 = kick(pitch, noise)
    v2, _ = kick(pitch, noise.at[:, 1].multiply(-1))
    np.testing.assert_array_equal(v1, v2)
    assert jnp.all(jnp.abs(lam1) <= 1) and jnp.all(jnp.isfinite(lam1))


def test_cartesian_lorentz_noise_is_orthogonal_to_v_up_to_energy_scattering():
    """Without energy scattering (nu_par ~ 0, nu_s = 0) the Stratonovich noise and its drift are perpendicular to v,
    so pitch-angle scattering keeps |v| exactly."""
    from essos import dynamics
    species = BackgroundSpecies(1, jnp.array([1.0]), jnp.array([1.0]), jnp.array([1e20]), jnp.array([1e3]))
    particles = Particles(initial_xyz=jnp.ones((1, 3)), mass=PROTON_MASS, charge=ELEMENTARY_CHARGE)
    diffusion = dynamics.LorentzCollisionsDiffusion.__wrapped__
    drift = dynamics.LorentzCollisionsDrift.__wrapped__
    shapes = dynamics._maxwellian_shapes

    def deflection_only(t):  # c = G(x)/x = 0 removes nu_par and nu_s; j = (3c - e)/t keeps its definition
        _, e, _ = shapes(t)
        return 0.0 * t, e, -e / t

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dynamics, "_maxwellian_shapes", deflection_only)
        mp.setattr(dynamics, "LorentzCollisionsDiffusion", diffusion)
        field = type("Zero", (), {"B_contravariant": staticmethod(lambda x: jnp.zeros(3))})()
        for k in range(5):
            v = 1e6 * jax.random.normal(jax.random.key(k), (3,))
            state = jnp.concatenate([jnp.array([1.0, 0.0, 0.0]), v])
            sigma = diffusion(0.0, state, (field, particles, species))[3:, 3:]
            dv = drift(0.0, state, (field, particles, species))[3:]
            assert jnp.linalg.norm(sigma) > 0
            assert float(jnp.linalg.norm(v @ sigma)) < 1e-12 * float(jnp.linalg.norm(v)) * float(jnp.linalg.norm(sigma))
            assert abs(float(v @ dv)) < 1e-12 * float(jnp.linalg.norm(sigma)) ** 2  # natural scale sigma^2 / v, times v


@pytest.mark.slow
def test_collisional_guiding_centre_keeps_the_pitch_in_range():
    """xi = v_par / v starts at 0.999 under strong scattering (nu_D dt ~ 0.1) and stays in [-1, 1]."""
    species = BackgroundSpecies(number_species=2, mass_array=jnp.array([ELECTRON_MASS / PROTON_MASS, 2.0]),
                                charge_array=jnp.array([-1.0, 1.0]), n_array=jnp.array([1e21, 1e21]),
                                T_array=jnp.array([1e3, 1e3]))
    particles = Particles(initial_xyz=jnp.tile(jnp.array([0.3, 0.1, 0.0]), (16, 1)),
                          initial_vparallel_over_v=jnp.full(16, 0.999), energy=3e3 * ELEMENTARY_CHARGE,
                          mass=2 * PROTON_MASS, charge=ELEMENTARY_CHARGE)
    trace = Tracing(field=Vmec(str(QA), ntheta=8, nphi=8), model="GuidingCenterCollisions", particles=particles,
                    species=species, maxtime=1e-4, timestep=1e-7, times_to_trace=200).trajectories
    assert jnp.isfinite(trace).all() and jnp.all(trace[..., 3] > 0)
    assert jnp.all(jnp.abs(trace[..., 4]) <= 1) and float(trace[..., 4].min()) < 0
