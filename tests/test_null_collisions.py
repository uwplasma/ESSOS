"""Monte Carlo null-collision electrons in a neutral gas (Vahedi & Surendra 1995, Comput. Phys. Commun. 87, 179)."""
import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos.background_species import BackgroundSpecies, electron_collisions, read_lxcat
from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS
from essos.dynamics import Particles, Tracing, _null_candidate, _null_collide

E = np.array([0.0, 1e4])
MODEL = [("elastic", 0, E, [2e-20, 2e-20]), ("excitation", 10.0, [10.0, 1e4], [1e-20, 1e-20]),
         ("ionization", 15.0, [15.0, 1e4], [3e-20, 3e-20])]
N_GAS, SAMPLES = 1e22, 200_000


def gas(channels, mass=39.948, temperature=0.0, density=N_GAS):
    return BackgroundSpecies(1, jnp.array([mass]), jnp.array([0.0]), jnp.array([density]), jnp.array([temperature]),
                             cross_sections=[electron_collisions(channels)])


def collide(species, energy_ev, seed=0):
    v = jnp.array([0.0, 0.0, np.sqrt(2 * energy_ev * ELEMENTARY_CHARGE / ELECTRON_MASS)])
    keys = jax.random.split(jax.random.key(seed), SAMPLES)
    out, channel = jax.vmap(lambda k: _null_candidate(v, k, ELECTRON_MASS, species, 0))(keys)
    return np.asarray(v), np.asarray(out), np.asarray(channel)


def test_each_channel_conserves_energy_and_momentum():
    """In a cold gas, the electron energy, the recoil energy from momentum conservation and the channel's loss add up to
    the initial energy. Ionisation leaves this electron half of the centre-of-mass energy above the threshold."""
    species = gas(MODEL)
    v0, v, channel = collide(species, 50.0)
    m, mb = ELECTRON_MASS, float(species.mass[0])
    kinetic = lambda u, mass: 0.5 * mass * np.sum(u**2, -1) / ELEMENTARY_CHARGE
    recoil = m / mb * (v0 - v)
    after = kinetic(v, m) + kinetic(recoil, mb)
    assert set(channel) == {0, 1, 2, 3}
    np.testing.assert_allclose(after[channel == 0], 50.0, rtol=1e-12)
    np.testing.assert_allclose(after[channel == 1], 40.0, rtol=1e-12)
    np.testing.assert_array_equal(v[channel == 3], np.broadcast_to(v0, v[channel == 3].shape))
    v_cm = m * v0 / (m + mb)
    e_cm = 0.5 * m * mb / (m + mb) * v0 @ v0 / ELEMENTARY_CHARGE
    left = kinetic((v - v_cm)[channel == 2] * (m + mb) / mb, m * mb / (m + mb))
    np.testing.assert_allclose(left, (e_cm - 15.0) / 2, rtol=1e-12)


@pytest.mark.parametrize("energy", [5.0, 12.0, 50.0])
def test_collision_frequencies_and_isotropy(energy):
    """Channel counts follow nu_k / nu_max, with closed channels empty, and the scattered
    directions have the first and second moments of the uniform sphere. Bounds are 4.5 standard errors."""
    species = gas(MODEL)
    v0, v, channel = collide(species, energy, seed=int(energy))
    speed = np.linalg.norm(v0)
    open_sigma = np.array([2e-20, 1e-20 * (energy > 10), 3e-20 * (energy > 15)])
    p = open_sigma * speed / (6e-20 * np.sqrt(2 * 1e4 * ELEMENTARY_CHARGE / ELECTRON_MASS))
    counts = np.array([np.sum(channel == k) for k in range(3)])
    assert np.all(np.abs(counts - SAMPLES * p) <= 4.5 * np.sqrt(SAMPLES * p * (1 - p)))
    n = v[channel < 3]
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    assert np.all(np.abs(n.mean(0)) < 4.5 / np.sqrt(3 * len(n)) + 1e-4)
    assert np.all(np.abs(n.T @ n / len(n) - np.eye(3) / 3) < 4.5 * np.sqrt(4 / 45 / len(n)) + 1e-4)


def test_collision_free_fraction_is_exponential():
    """After a time t the fraction of electrons without a collision is exp(-nu t), also when nu_max t is 1."""
    species = gas([(kind, w, [w, 50.0], s) for kind, w, _, s in MODEL])
    speed = np.sqrt(2 * 30.0 * ELEMENTARY_CHARGE / ELECTRON_MASS)
    dt = 1 / (N_GAS * 6e-20 * np.sqrt(2 * 50.0 * ELEMENTARY_CHARGE / ELECTRON_MASS))
    v = jnp.array([0.0, speed, 0.0])
    out, _ = jax.vmap(lambda k: _null_collide(v, k, dt, ELECTRON_MASS, species, 0))(jax.random.split(jax.random.key(5), SAMPLES))
    p = np.exp(-N_GAS * 6e-20 * speed * dt)
    assert np.mean(np.all(np.asarray(out == v), 1)) == pytest.approx(p, abs=4.5 * np.sqrt(p * (1 - p) / SAMPLES))


def test_elastic_collisions_keep_a_maxwellian_at_the_gas_temperature():
    """Elastic scattering off a thermal gas keeps the gas-temperature Maxwellian. A light gas of twice the electron mass
    exchanges energy in a few collisions, so an error in the recoil or in the sampled atoms would show."""
    species = gas([("elastic", 0, [0.0, 5.0], [1e-19, 1e-19])], mass=2 * ELECTRON_MASS / PROTON_MASS, temperature=0.1)
    n, sd = 50_000, np.sqrt(0.1 * ELEMENTARY_CHARGE / ELECTRON_MASS)
    v = sd * jax.random.normal(jax.random.key(1), (n, 3))

    def step(v, key):
        return jax.vmap(lambda u, k: _null_collide(u, k, 5e-10, ELECTRON_MASS, species, 0)[0])(v, jax.random.split(key, n)), None
    v = np.asarray(jax.lax.scan(step, v, jax.random.split(jax.random.key(2), 200))[0]) / sd
    assert np.mean(v**2) == pytest.approx(1.0, abs=4.5 * np.sqrt(2 / (3 * n)))
    assert np.mean(np.sum(v**2, 1) ** 2) == pytest.approx(15.0, abs=4.5 * np.sqrt((945 - 225) / n))


def test_null_rate_bounds_every_energy():
    """sigma sqrt(E) of a piecewise-linear sigma can peak between two energies: for sigma = 1 - E it does at E = 1/3."""
    table = electron_collisions([("elastic", 0, [0.0, 1.0], [1.0, 0.0])])
    e = np.linspace(0, 1, 10_001)
    assert table.max_rate() == pytest.approx(np.sqrt(2 * ELEMENTARY_CHARGE / 3) * 2 / 3, rel=1e-12)
    assert table.max_rate() >= np.max((1 - e) * np.sqrt(2 * ELEMENTARY_CHARGE * e)) * (1 - 1e-12)


def test_lxcat_reader_and_invalid_inputs(tmp_path):
    """A made-up gas in the LXCat text layout: elastic is effective less the inelastic channels."""
    rule = "-" * 29
    text = f"""header
EFFECTIVE
X
 1.4e-5 / mass ratio
COMMENT: made up
{rule}
 0.0 5.0e-20
 20.0 5.0e-20
{rule}
EXCITATION
X -> X*
 8.0
{rule}
 8.0 0.0
 20.0 1.2e-20
{rule}
"""
    path = tmp_path / "gas.txt"
    path.write_text(text)
    table = read_lxcat(path)
    np.testing.assert_allclose(table.loss, [0.0, 8.0])
    np.testing.assert_allclose(table.sigma.sum(0), 5e-20)
    assert table.sigma[0, -1] == pytest.approx(3.8e-20)
    path.write_text(text.replace("X -> X*", "Y -> Y*"))
    with pytest.raises(ValueError, match="one gas"):
        read_lxcat(path)
    path.write_text(text.replace("EXCITATION", "ATTACHMENT"))
    with pytest.raises(ValueError, match="attachment"):
        read_lxcat(path)
    for bad, match in [([("other", 0, E, E)], "Unknown"), (MODEL[1:], "exactly one"),
                       ([("elastic", 0, E, [-1.0, 1.0])], "Each channel")]:
        with pytest.raises(ValueError, match=match):
            electron_collisions(bad)


class UniformField:
    B = B_contravariant = lambda self, xyz: jnp.array([0.0, 0.0, 1e-9])

    def to_xyz(self, xyz):
        return xyz


def electrons(n, energy_ev, mass=ELECTRON_MASS):
    v = jax.random.normal(jax.random.key(3), (n, 3))
    v = v / jnp.linalg.norm(v, axis=1, keepdims=True) * np.sqrt(2 * energy_ev * ELEMENTARY_CHARGE / mass)
    return Particles(jnp.zeros((n, 3)), initial_xyz_fullorbit=jnp.zeros((n, 3)), initial_vxvyvz=v, mass=mass,
                     charge=-ELEMENTARY_CHARGE, energy=energy_ev * ELEMENTARY_CHARGE)


def test_monte_carlo_gas_needs_electrons_and_full_orbits():
    for mass, model in [(PROTON_MASS, "FullOrbitCollisions"), (ELECTRON_MASS, "GuidingCenterCollisions")]:
        with pytest.raises(ValueError, match="need electrons"):
            Tracing(field=UniformField(), particles=electrons(2, 1.0, mass), species=gas(MODEL), model=model)
    with pytest.raises(ValueError, match="nu_max"):
        Tracing(field=UniformField(), particles=electrons(2, 1.0), species=gas(MODEL), model="FullOrbitCollisions", timestep=1e-9)


def swarm(species, field, n, maxtime, timestep, energy_ev, saves):
    from essos.electric_field import ElectricField
    trace = Tracing(field=UniformField(), electric_field=ElectricField(field=jnp.array([0.0, 0.0, -field])),
                    particles=electrons(n, energy_ev), species=species, model="FullOrbitCollisions", maxtime=maxtime,
                    timestep=timestep, times_to_trace=saves, progress=False)
    y = np.asarray(trace.trajectories)
    return np.asarray(trace.times), y[..., 2], 0.5 * ELECTRON_MASS * np.sum(y[..., 3:] ** 2, -1) / ELEMENTARY_CHARGE


def test_elastic_swarm_has_the_druyvesteyn_energy_and_drift():
    """Electrons with a constant mean free path l in a cold gas under a field F have f0 ~ exp(-(E / E0)^2) with
    E0 = e F l sqrt(M / 3 m), and drift at 2 e F l <1/v> / 3 m (Druyvesteyn & Penning 1940, Rev. Mod. Phys. 12, 87).
    With M = 100 m the relaxation takes tens of collisions and the neglected terms are of order m / M."""
    mean_free_path, force = 1e-3, 300.0
    species = gas([("elastic", 0, [0.0, 15.0], [1e-19, 1e-19])], mass=100 * ELECTRON_MASS / PROTON_MASS)
    t, z, energy = swarm(species, force, 3000, 6e-7, 1.5e-10, 1.3, 25)
    e = np.linspace(0, 15, 20_001)[1:]
    f = np.sqrt(e) * np.exp(-(e / (force * mean_free_path * np.sqrt(100 / 3))) ** 2)
    inverse_speed = np.sum(f / np.sqrt(2 * e * ELEMENTARY_CHARGE / ELECTRON_MASS)) / f.sum()
    drift = 2 / 3 * ELEMENTARY_CHARGE * force * mean_free_path / ELECTRON_MASS * inverse_speed
    assert np.mean(energy[:, 10:]) == pytest.approx(np.sum(e * f) / f.sum(), rel=0.03)
    assert np.mean(z[:, -1] - z[:, 10]) / (t[-1] - t[10]) == pytest.approx(drift, rel=0.05)


def test_inelastic_swarm_balances_the_field_work():
    """With all channels open, the work of the field equals the kinetic energy gained plus the mean loss rate of the
    sampled energies: 2 m / M E elastic, the threshold for excitation, and (E + threshold) / 2 for ionisation."""
    top = 100.0
    channels = [(kind, w, [w, top], s) for kind, w, _, s in MODEL]
    t, z, energy = swarm(gas(channels), 3000.0, 1500, 3e-7, 1e-10, 5.0, 301)
    rate = lambda sigma: N_GAS * sigma * np.sqrt(2 * energy * ELEMENTARY_CHARGE / ELECTRON_MASS)
    loss = (rate(2e-20) * 2 * ELECTRON_MASS / (39.948 * PROTON_MASS) * energy + rate(1e-20) * 10.0 * (energy > 10)
            + rate(3e-20) * (energy + 15.0) / 2 * (energy > 15))
    work = 3000.0 * np.mean(z[:, -1] - z[:, 100])
    lost = np.mean(loss[:, 100:]) * (t[-1] - t[100])
    assert work == pytest.approx(lost + np.mean(energy[:, -1] - energy[:, 100]), rel=0.04)


def test_trace_differentiates_inside_jit():
    """The timestep guard preserves the gradient of a valid trace under JIT."""
    from essos.electric_field import ElectricField

    species = gas(MODEL)

    def final_height(field):
        trace = Tracing(field=UniformField(), electric_field=ElectricField(field=jnp.array([0.0, 0.0, -field])),
                        particles=electrons(4, 5.0), species=species, model="FullOrbitCollisions", maxtime=2e-9,
                        timestep=5e-11, times_to_trace=3, progress=False)
        return jnp.mean(trace.trajectories[:, -1, 2])
    gradient = jax.grad(final_height)(3000.0)
    assert gradient > 0
    np.testing.assert_allclose(jax.jit(jax.grad(final_height))(3000.0), gradient, rtol=1e-10)


def test_jitted_trace_rejects_an_excessive_collision_step():
    species = gas(MODEL)

    @jax.jit
    def final_position():
        trace = Tracing(field=UniformField(), particles=electrons(2, 1.0), species=species,
                        model="FullOrbitCollisions", timestep=1e-9, maxtime=2e-9, times_to_trace=3, progress=False)
        return trace.trajectories[:, -1, :3]

    with pytest.raises((ValueError, RuntimeError), match="nu_max"):
        final_position().block_until_ready()


def test_default_timestep_resolves_single_collisions():
    """Without a step the trace takes min(1e-8 s, 0.15 / nu_max) with single collisions, 1e-8 s with another gas model."""
    def step(species, **kwargs):
        return Tracing(field=UniformField(), particles=electrons(2, 1.0), species=species, model="FullOrbitCollisions",
                       maxtime=1e-10, times_to_trace=2, progress=False, **kwargs).timestep
    dense, thin = gas(MODEL), gas(MODEL, density=1e16)
    default = 0.15 * np.sqrt(ELECTRON_MASS) / (N_GAS * dense.monte_carlo[0].max_rate())
    assert step(dense) == pytest.approx(default, rel=1e-12) and default < 1e-8
    assert step(thin) == 1e-8 and step(dense, timestep=2e-12) == 2e-12
    elastic = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([1e16]), jnp.array([0.026]),
                                cross_sections=["Ar"])
    assert step(elastic) == 1e-8
    assert float(jax.jit(lambda: jnp.asarray(step(dense)))()) == pytest.approx(default, rel=1e-6)

    def traced_density(density, **kwargs):
        species = copy.copy(thin)
        species.density = density
        return jnp.asarray(step(species, **kwargs))
    with pytest.raises(ValueError, match="give timestep"):
        jax.jit(traced_density)(jnp.array([1e16]))
    assert float(jax.jit(lambda n: traced_density(n, timestep=1e-11))(jnp.array([1e16]))) == pytest.approx(1e-11, rel=1e-6)


@pytest.mark.filterwarnings("error")
def test_default_timestep_skips_gases_without_collisions():
    """A gas of zero density or zero cross section leaves the step alone; a negative or nonfinite rate is refused."""
    zero = [("elastic", 0, E, [0.0, 0.0])]
    def step(densities, *channels):
        n = len(densities)
        species = BackgroundSpecies(n, jnp.full(n, 39.948), jnp.zeros(n), jnp.array(densities), jnp.zeros(n),
                                    cross_sections=[electron_collisions(c) for c in channels])
        return Tracing(field=UniformField(), particles=electrons(2, 1.0), species=species, model="FullOrbitCollisions",
                       maxtime=1e-12, times_to_trace=2, progress=False).timestep
    alone = step([N_GAS], MODEL)
    assert alone < 1e-8 and step([0.0], MODEL) == step([N_GAS], zero) == 1e-8
    assert step([0.0, N_GAS], MODEL, MODEL) == step([N_GAS, N_GAS], MODEL, zero) == alone
    for density in (-N_GAS, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and >= 0"):
            step([density], MODEL)
