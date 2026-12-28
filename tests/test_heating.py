import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from essos.background_species import BackgroundSpecies, coulomb_logarithm
from essos.constants import ATOMIC_MASS_UNIT, ELECTRON_MASS, ELEMENTARY_CHARGE as E, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.fields import TimeDependentField, Vmec
from essos.heating import charge_exchange_cross_section, fast_ion_power, power_to_species

WOUT_QA = "examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc"


class _UniformField:
    coordinates = "cartesian"
    B = B_covariant = B_contravariant = lambda self, x: jnp.array([0.0, 0.0, 1.0])
    AbsB = sqrtg = lambda self, x: 1.0
    dAbsB_by_dX = curl_b = kappa = lambda self, x: jnp.zeros(3)
    to_xyz = lambda self, x: x


def _plasma(density=2.5e19, Te=337.0, Ti=20.0):
    return BackgroundSpecies(2, jnp.array([ELECTRON_MASS / PROTON_MASS, 1.0]), jnp.array([-1.0, 1.0]),
                             jnp.full(2, density), jnp.array([Te, Ti]))


def _trace(n, energy_eV, plasma, maxtime, saves, timestep):
    particles = Particles(initial_xyz=jnp.tile(jnp.array([1.0, 0.0, 0.0]), (n, 1)), mass=PROTON_MASS, charge=E,
                          energy=energy_eV * E, initial_vparallel_over_v=jnp.full(n, 0.9))
    return Tracing(field=_UniformField(), model="GuidingCenterCollisions", particles=particles, species=plasma,
                   maxtime=maxtime, timestep=timestep, times_to_trace=saves, tag_gc=0.0, progress=False)


def _closure(balance):
    power = balance["power_W"]
    return sum(float(jnp.sum(p)) for p in power.values()) / float(balance["source_W"]) - 1


def test_a_maxwellian_at_the_bath_temperature_exchanges_no_energy():
    plasma, x = _plasma(Te=300.0, Ti=300.0), jnp.zeros(3)
    v = jnp.linspace(1e-3, 8.0, 4001) * jnp.sqrt(2 * 300.0 * E / PROTON_MASS)
    f = v**2 * jnp.exp(-PROTON_MASS * v**2 / (2 * 300.0 * E))
    power = jax.vmap(lambda u: power_to_species(PROTON_MASS, E, u, x, plasma))(v)
    net, gross = f @ power, f @ jnp.abs(power)
    np.testing.assert_allclose(net / gross, 0.0, atol=1e-3)


def test_slowing_down_closes_the_balance_and_splits_the_energy_as_stix():
    ne, Te, E0, n = 2.5e19, 337.0, 20e3, 256
    mass, charge = np.array([ELECTRON_MASS / PROTON_MASS, 1.0, 12.0]), np.array([-1.0, 1.0, 6.0])
    density = ne * np.array([1.0, 0.8, 0.2 / 6])  # Z_eff = 2 with fully stripped carbon
    plasma = BackgroundSpecies(3, jnp.array(mass), jnp.array(charge), jnp.array(density), jnp.array([Te, 20.0, 20.0]))
    v0 = np.sqrt(2 * E0 * E / PROTON_MASS)
    logs = np.array([float(coulomb_logarithm(PROTON_MASS, E, b, v0, jnp.zeros(3), plasma)) for b in range(3)])
    vte = np.sqrt(2 * Te * E / ELECTRON_MASS)
    drag = density * charge**2 * logs / mass  # friction on slow heavy species is proportional to n Z^2 log / m
    vc3 = 0.75 * np.sqrt(np.pi) * vte**3 * drag[1:].sum() / drag[0]
    x = E0 / (0.5 * PROTON_MASS * vc3 ** (2 / 3) / E)  # birth energy over the critical energy
    y = np.linspace(0, x, 20001)
    to_ions = np.trapezoid(1 / (1 + y**1.5), y) / x  # T. H. Stix, Plasma Phys. 14, 367 (1972)

    trace, rates = _trace(n, E0, plasma, 0.02, 401, 2e-6), jnp.full(n, 150e3 / (E0 * E) / n)
    balance = fast_ion_power(trace, rates, thermal_factor=10)
    power, error, source = balance["power_W"], balance["standard_error_W"], float(balance["source_W"])
    electrons, protons, carbon = map(float, power["species"])
    np.testing.assert_allclose(source, 150e3, rtol=1e-12)
    assert power["inventory"] == 0 and power["escape"] == 0 and power["unresolved"] == 0
    # The residual is what the booked channels miss of the injected power.
    np.testing.assert_allclose(electrons + protons + carbon + float(power["thermal"]), source, rtol=0.03)
    assert abs(power["residual"]) < 4 * error["residual"]
    np.testing.assert_allclose((protons + carbon + float(power["thermal"])) / source, to_ions, atol=0.02)
    np.testing.assert_allclose(carbon / protons, drag[2] / drag[1], rtol=0.05)
    # Ten times above the ion temperature a thermal ion is not taken for a fast one, so the saves can be twice as far apart.
    trace.times, trace.trajectories = trace.times[::2], trace.trajectories[:, ::2]
    coarse = fast_ion_power(trace, rates, thermal_factor=10)
    np.testing.assert_allclose(coarse["power_W"]["residual"], power["residual"], rtol=0, atol=0.005 * source)


def test_charge_exchange_at_a_constant_rate_removes_the_exponential_share():
    speed = lambda E_eV: jnp.sqrt(2 * E_eV * E / ATOMIC_MASS_UNIT)
    balance = fast_ion_power(_trace(2, 20e3, _plasma(density=1e8), 1e-3, 21, 1e-5), jnp.array([1e18, 3e18]),
                             neutral_density=lambda s: 1e16, cross_section=lambda e: 1e-13 / speed(e),
                             shine_through_W=5.0)
    power = balance["power_W"]
    born = 4e18 * 20e3 * E
    np.testing.assert_allclose(power["charge_exchange"], born * -np.expm1(-1.0), rtol=1e-6)
    np.testing.assert_allclose(power["inventory"], born * np.exp(-1.0), rtol=1e-6)
    np.testing.assert_allclose(balance["source_W"], born + 5.0, rtol=1e-12)


def test_charge_exchange_cross_section_matches_the_tabulated_value():
    # Janev & Smith, IAEA vol. 4 (1993), p. 78, reaction 2.3.1. cm^2 to m^2.
    energies = jnp.array([1., 2., 5., 10., 20., 50.]) * 1e3
    table = np.array([1.71e-15, 1.44e-15, 1.10e-15, 7.75e-16, 4.45e-16, 9.93e-17])
    np.testing.assert_allclose(jax.jit(charge_exchange_cross_section)(energies), table * 1e-4, rtol=0.04)


def test_charge_exchange_fit_between_rows_and_at_the_limits():
    sigma = charge_exchange_cross_section
    np.testing.assert_allclose(sigma(28e3), 3.04849164e-20, rtol=1e-8)
    assert jax.grad(sigma)(28e3) < 0
    np.testing.assert_allclose(sigma(0.), 4.68720338e-19, rtol=1e-8)
    assert 0 < sigma(2e7) < sigma(1e7)
    # Exception to the quoted 5.4% maximum deviation on p. 78.
    np.testing.assert_allclose(sigma(200e3) / 6.09e-23, 0.89188, atol=1e-5)


def test_default_charge_exchange_uses_energy_per_atomic_mass_unit():
    # Nearly collisionless hydrogen. The 20 keV/amu fit value fixes the attenuation.
    energy = 2e4 * PROTON_MASS / ATOMIC_MASS_UNIT
    trace = _trace(2, energy, _plasma(density=1e8), 1e-3, 21, 1e-5)
    power = fast_ion_power(trace, jnp.ones(2), neutral_density=lambda s: 1e16)["power_W"]
    depth = 1e16 * 4.501090502e-20 * np.sqrt(2 * 2e4 * E / ATOMIC_MASS_UNIT) * 1e-3
    np.testing.assert_allclose(power["charge_exchange"], 2 * energy * E * -np.expm1(-depth), rtol=1e-6)


@pytest.mark.parametrize("mass", [1.007276, 2.013553], ids=["H+", "D+"])
def test_protons_and_deuterons_take_the_default_charge_exchange_cross_section(mass):
    trace = _trace(1, 20e3, _plasma(), 2e-8, 3, 1e-8)
    trace.particles.mass = mass * ATOMIC_MASS_UNIT
    power = lambda **options: fast_ion_power(trace, jnp.ones(1), neutral_density=lambda s: 1e16,
                                             **options)["power_W"]["charge_exchange"]
    assert power() == power(cross_section=charge_exchange_cross_section) > 0


def test_other_ions_need_an_explicit_charge_exchange_cross_section():
    trace = _trace(1, 20e3, _plasma(), 2e-8, 3, 1e-8)
    power = lambda **options: fast_ion_power(trace, jnp.ones(1), **options)["power_W"]["charge_exchange"]
    neutrals = dict(neutral_density=lambda s: 1e16)
    # T+ and 3He+, then 4He+: the mass alone rejects them. H- and a double charge at the mass of D+: the charge alone.
    for charge, mass in [(1, 3.015501), (1, 3.015481), (1, 4.002055), (-1, 1.008374), (2, 2.013553), (2, 4.001506),
                         (1, 0.0), (1, -1.007276)]:
        trace.particles.charge, trace.particles.mass = charge * E, mass * ATOMIC_MASS_UNIT
        with pytest.raises(ValueError, match="give cross_section"):
            power(**neutrals)
    trace.particles.charge, trace.particles.mass = 2 * E, 4.001506 * ATOMIC_MASS_UNIT
    assert power() == 0
    assert power(**neutrals, cross_section=charge_exchange_cross_section) > 0


def test_vmec_orbits_book_escape_and_profile():
    field = Vmec(WOUT_QA, ntheta=8, nphi=8)
    s = jnp.array([0.3, 0.6, 0.97, 0.99])
    particles = Particles(initial_xyz=jnp.stack([s, jnp.zeros(4), jnp.zeros(4)], 1), mass=4 * PROTON_MASS, charge=2 * E,
                          energy=3.5e6 * E, initial_vparallel_over_v=jnp.array([0.9, 0.5, 0.1, -0.1]))
    tracing = Tracing(field=field, model="GuidingCenterCollisions", particles=particles, species=_plasma(1e20, 1e4, 1e4),
                      maxtime=1e-4, timestep=5e-8, times_to_trace=201, progress=False)
    # The hydrogen fit stands in for the cross section of alphas: only the bookkeeping is tested.
    balance = fast_ion_power(tracing, jnp.full(4, 1e15), neutral_density=lambda s: 1e15 * s,
                             cross_section=charge_exchange_cross_section)
    power, profile = balance["power_W"], balance["profile_W"]
    crossed = np.isfinite(tracing.lcfs_times)
    assert 0 < crossed.sum() < 4
    np.testing.assert_allclose(power["escape"], 1e15 * np.sum(np.asarray(tracing.lcfs_energies)[crossed]), rtol=1e-2)
    np.testing.assert_allclose(profile.sum(1), jnp.append(power["species"], power["charge_exchange"]), rtol=1e-12)
    assert abs(_closure(balance)) < 1e-12


class _ConstantE:
    E_covariant = lambda self, x: jnp.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("options, message", [
    (dict(electric_field=_ConstantE()), "kinetic energy only"),
    (dict(field=TimeDependentField(Vmec(WOUT_QA, ntheta=8, nphi=8), lambda t: 1.0, inductive=False)), "kinetic energy only"),
    (dict(condition=lambda t, y, args, **kwargs: y[0] < 0.1), "last closed surface"),
    (dict(model="GuidingCenter", species=None), "collisional"),
])
def test_traces_with_work_or_stops_it_cannot_book_are_rejected(options, message):
    particles = Particles(initial_xyz=jnp.array([[0.3, 0.0, 0.0]]), mass=PROTON_MASS, charge=E, energy=2e4 * E,
                          initial_vparallel_over_v=jnp.array([0.9]))
    tracing = Tracing(**(dict(field=Vmec(WOUT_QA, ntheta=8, nphi=8), model="GuidingCenterCollisions", particles=particles,
                              species=_plasma(), maxtime=2e-8, timestep=1e-8, times_to_trace=3, progress=False) | options))
    with pytest.raises(ValueError, match=message):
        fast_ion_power(tracing, jnp.ones(1))


def test_power_requires_one_rate_per_orbit_and_no_exterior_tracking():
    trace = _trace(2, 20e3, _plasma(), 2e-8, 3, 1e-8)
    with pytest.raises(ValueError, match="one rate per orbit"):
        fast_ion_power(trace, jnp.ones(1))
    trace.exterior_field = _UniformField()
    with pytest.raises(ValueError, match="outside the last closed surface"):
        fast_ion_power(trace, jnp.ones(2))
