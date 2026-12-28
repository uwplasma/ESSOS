"""Power balance of fast ions traced with collisions in a VMEC equilibrium or a Cartesian field.

The mean energy exchange with each background species and the charge-exchange
loss are integrated along the saved states of a ``Tracing`` run, with the
collision rates of the trace. Nothing is added to the integrator.
"""

import jax
import jax.numpy as jnp

from essos.background_species import d_nu_par_ab, nu_par_ab, nu_s_ab
from essos.constants import ATOMIC_MASS_UNIT, ELEMENTARY_CHARGE
from essos.electric_field import Electric_field_zero
from essos.fields import TimeDependentField, Vmec

_MODELS = ("GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed", "GuidingCenterCollisionsMuAdaptative")


def charge_exchange_cross_section(energy_eV_amu):
    """H+ + H(1s) electron capture into all final states [m^2], at energy in eV/amu.

    Janev and Smith (1993), IAEA Atomic and Plasma-Material Interaction Data
    for Fusion 4, reaction 2.3.1, p. 78. Use their analytic fit from 0.12 eV/amu
    to 10 MeV/amu, holding its low endpoint below that range and extrapolating
    above it. At 200 keV/amu the fit is 10.8% below the table on the same page.
    """
    E = jnp.maximum(jnp.asarray(energy_eV_amu), 0.12) * 1e-3  # keV/amu
    return 3.2345e-20 * jnp.log(235.88 / E + 2.3713) / (
        1 + 0.038371 * E + 3.8068e-6 * E**3.5 + 1.1832e-10 * E**5.4)


def power_to_species(mass, charge, speed, point, species):
    """Mean power [W] that one test ion of the given speed gives to each background species.

    It is minus the mean rate of change of m v^2 / 2 under friction, energy diffusion and its gradient,
    m v^2 (nu_s - 5 nu_par / 2 - v nu_par' / 2), and averages to zero over a Maxwellian at the species temperature."""
    rate = lambda f: jax.vmap(f, (None, None, 0, None, None, None))(
        mass, charge, species.species_indeces, speed, point, species)
    return mass * speed**2 * (rate(nu_s_ab) - 2.5 * rate(nu_par_ab) - 0.5 * speed * rate(d_nu_par_ab))


def fast_ion_power(tracing, source_rates, *, neutral_density=None, cross_section=None,
                   shine_through_W=0.0, bins=20, thermal_factor=1.5):
    """Steady-state power balance [W] of a source of fast ions followed by a collisional ``Tracing``.

    ``source_rates`` [ions/s] has one entry per orbit. ``neutral_density(s)`` [m^-3], a function of the first
    coordinate of the orbit, removes ions by charge exchange on cold hydrogen at ``cross_section`` [m^2] of the
    energy in eV/amu. Without it, protons and deuterons, told by their charge and mass, take
    :func:`charge_exchange_cross_section`; other ions raise an error. Give that fit explicitly for tritons, whose charge
    and mass are too close to those of 3He+. H2+ passes for a deuteron: give its own cross section. The fast neutral leaves with the current energy of the ion; it is not followed or reionized.
    ``shine_through_W`` comes from the beam source and only enters the total.

    An ion is thermal at its first saved energy below ``thermal_factor`` times the hottest local ion temperature.
    A later save can find a thermal ion above the threshold again and book its power, in proportion to the spacing of
    the saves. A collision step too long for thermal ions heats them and makes this several times larger. Where the
    birth energy is far above the temperature, a factor of 10 avoids both and leaves little energy in ``thermal``.
    Otherwise keep the step below 0.03 over the collision rate at the ion temperature, and compare two spacings.
    An orbit that crosses the last closed surface escapes there: ``escape`` is the power through that surface, an
    upper bound of the wall load. Traces with an exterior field are not accepted.

    Returns a dict. ``power_W`` has the channels ``shine_through``, ``species`` (one entry per background species),
    ``charge_exchange``, ``escape``, ``thermal`` (energy left on thermalization), ``inventory`` (energy of the ions
    still fast at the end of the trace), ``unresolved`` (failed orbits) and ``residual``, which closes the total.
    The residual holds the sampling noise of the energy diffusion and the quadrature error of the saved times.
    ``orbit_W`` holds the same channels per orbit, for resampling or paired comparisons, and ``standard_error_W``
    treats orbits as independent samples. ``profile_W`` has shape (species + 1, bins) on equal
    bins of s, the last row being charge exchange, or is None without flux coordinates. ``stored_J`` is the energy
    of the fast ions present in steady state, for a trace long enough to leave no inventory.
    """
    if tracing.model not in _MODELS or tracing.species is None:
        raise ValueError(f"fast_ion_power needs a collisional guiding-center trace, one of {', '.join(_MODELS)}")
    if tracing.exterior_field is not None:
        raise ValueError("fast_ion_power does not follow orbits outside the last closed surface")
    if not isinstance(tracing.electric_field, Electric_field_zero) or isinstance(tracing.field, TimeDependentField):
        raise ValueError("fast_ion_power books kinetic energy only: no electric or time-dependent magnetic field")
    flux = isinstance(tracing.field, Vmec)
    if (not hasattr(tracing, "lcfs_times")) if flux else bool(jnp.any(tracing.stopped)):
        raise ValueError("fast_ion_power books only orbits stopped at the last closed surface of a VMEC field")
    species, m, q, times = tracing.species, tracing.particles.mass, tracing.particles.charge, tracing.times
    if cross_section is None:
        # Protons and deuterons only: at charge 1 and mass 3 a triton cannot be told from 3He+.
        if neutral_density is not None and not (
                abs(q / ELEMENTARY_CHARGE - 1) < 0.01 and 0.5 < m / ATOMIC_MASS_UNIT < 2.5):
            raise ValueError("the default charge-exchange cross section is for protons and deuterons: give cross_section "
                             "(charge_exchange_cross_section for tritons) for an "
                             f"ion of charge {float(q / ELEMENTARY_CHARGE):.3g} e and mass {float(m / ATOMIC_MASS_UNIT):.3g} amu")
        cross_section = charge_exchange_cross_section
    states = jnp.asarray(tracing.trajectories)
    n, nt = states.shape[:2]
    rates = jnp.asarray(source_rates, dtype=float)
    if rates.shape != (n,):
        raise ValueError("source_rates needs one rate per orbit")

    seen = jnp.isfinite(states).all(-1)
    safe = jnp.where(seen[..., None], states, jnp.where(jnp.isfinite(states[:, :1]), states[:, :1], 0.5))
    energy = tracing.energy(safe)
    birth = jnp.broadcast_to(jnp.asarray(tracing.particles.energy, dtype=float), (n,))
    ions = species.charge > 0

    def sample(args):
        x, E = args
        v = jnp.sqrt(2 * E / m)
        T = jnp.where(ions, jax.vmap(species.get_temperature, (0, None))(species.species_indeces, x), 0.0).max()
        nu = 0.0 if neutral_density is None else (
            neutral_density(x[0]) * cross_section(E / ELEMENTARY_CHARGE * ATOMIC_MASS_UNIT / m) * v)
        return power_to_species(m, q, v, x, species), nu, E < thermal_factor * T * ELEMENTARY_CHARGE

    power, nu, cold = jax.lax.map(sample, (safe[..., :3].reshape(-1, 3), energy.reshape(-1)), batch_size=4096)
    power, nu, cold = power.reshape(n, nt, -1), nu.reshape(n, nt), cold.reshape(n, nt) & seen

    # The last interval of an escaping orbit ends at its crossing time; one that thermalizes ends at that save.
    lost_t = jnp.asarray(tracing.lcfs_times) if flux else jnp.full(n, jnp.inf)
    failed = jnp.asarray(tracing.failed)
    fast = jnp.cumsum(cold, axis=1) == 0
    both = seen[:, :-1] & seen[:, 1:] & fast[:, :-1]
    tail = seen[:, :-1] & ~seen[:, 1:] & fast[:, :-1] & ~failed[:, None]
    dt = jnp.where(both, jnp.diff(times), jnp.where(tail, jnp.clip(lost_t[:, None] - times[:-1], 0, jnp.diff(times)), 0))
    right = lambda f: jnp.where(both.reshape(both.shape + (1,) * (f.ndim - 2)), f[:, 1:], f[:, :-1])
    depth = jnp.cumsum(0.5 * (nu[:, :-1] + right(nu)) * dt, axis=1)
    weight = jnp.exp(-jnp.pad(depth, ((0, 0), (1, 0))))
    w0, w1 = weight[:, :-1], weight[:, 1:]
    heat = 0.5 * (w0[..., None] * power[:, :-1] + w1[..., None] * right(power)) * dt[..., None]
    cx = (w0 - w1) * 0.5 * (energy[:, :-1] + right(energy))

    thermal = cold.any(1)
    escaped = jnp.isfinite(lost_t) & ~thermal
    escape_E = jnp.asarray(tracing.lcfs_energies) if flux else jnp.zeros(n)
    stop = jnp.where(thermal, jnp.argmax(cold, axis=1), jnp.maximum(seen.sum(1) - 1, 0))
    last = energy[jnp.arange(n), stop] * weight[:, -1]
    failed = failed & ~thermal
    channels = {
        "species": heat.sum(1),
        "charge_exchange": cx.sum(1),
        "escape": jnp.where(escaped, jnp.where(escaped, escape_E, 0.0) * weight[:, -1], 0.0),
        "thermal": jnp.where(thermal, last, 0.0),
        "inventory": jnp.where(thermal | escaped | failed, 0.0, last),
        "unresolved": jnp.where(failed, last, 0.0),
    }
    booked = sum(c.sum(-1) if c.ndim == 2 else c for c in channels.values())
    channels["residual"] = birth - booked
    each = {k: c * rates.reshape((n,) + (1,) * (c.ndim - 1)) for k, c in channels.items()}
    total = {k: c.sum(0) for k, c in each.items()}
    error = {k: jnp.sqrt(n / max(n - 1, 1) * jnp.sum((c - c.mean(0)) ** 2, axis=0)) for k, c in each.items()}
    profile = None
    if flux:
        row = jnp.concatenate((heat, cx[..., None]), axis=-1) * rates[:, None, None]
        index = jnp.clip((safe[:, :-1, 0] * bins).astype(int), 0, bins - 1)
        profile = jnp.zeros((bins, row.shape[-1])).at[index].add(row).T
    stored = 0.5 * (w0 * energy[:, :-1] + w1 * right(energy)) * dt
    return {"power_W": {"shine_through": jnp.asarray(shine_through_W, float), **total}, "orbit_W": each,
            "standard_error_W": error, "profile_W": profile, "source_W": rates @ birth + shine_through_W,
            "stored_J": rates @ stored.sum(1)}
