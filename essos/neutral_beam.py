"""Monoenergetic neutral beam attenuation and fast-ion birth markers."""

from operator import index

import jax
import jax.numpy as jnp
import numpy as np

from essos.constants import ELEMENTARY_CHARGE

# Resolve clipped spans even when no other ESSOS field module has been imported.
jax.config.update("jax_enable_x64", True)
_EDGE_TOL_M = 1e-10


def beam_births(field, xyz_m, direction, rate_s, rigidity_Tm, *, padded=False):
    """Return guiding centers in flux coordinates, pitch, rates [ions/s], row indices and edge rates for Tracing.

    With padded=True, keep original indices and shape for JAX transforms.
    Excluded rows carry zero rate and a copy of a valid point and pitch.
    Weight observables by rates. A batch without a valid birth is invalid.

    Pass a Vmec field at the injector's physical scale, Cartesian positions [m] and
    directions (both N by 3), and N nonnegative rates. Only direction is taken from
    a velocity vector. Trace different energies separately. Points on or outside
    the last closed surface are excluded without rescaling the remaining rates.

    rigidity_Tm is m v / q with the sign of the charge, 0.0204 T m for a 20 keV proton. An ion born at x with
    the velocity v of the neutral gyrates about X = x + m v x b / (q B), with B and the pitch taken at x.
    A birth inside the last closed surface with X on or outside it cannot start a guiding-center orbit. Its rate
    is in the last output, one entry per input row, to be counted as lost at birth.
    """
    xyz, d, rate = (jnp.asarray(x, dtype=float) for x in (xyz_m, direction, rate_s))
    if xyz.shape == (0, 3):
        raise ValueError("the beam makes no fast ions in the plasma, so there are no births to trace")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or d.shape != xyz.shape or rate.shape != (len(xyz),):
        raise ValueError("expected xyz_m and direction of shape (N, 3) and rate_s of shape (N,)")
    valid = _check(jnp.isfinite(xyz).all() & jnp.isfinite(d).all() & (rate >= 0).all(),
                   "beam inputs must be finite with nonnegative rates")
    norm = jnp.linalg.norm(d, axis=1)
    valid &= _check(jnp.isfinite(norm).all() & (norm > 0).all(), "each beam direction needs a finite nonzero norm")
    valid &= _check(jnp.isfinite(rate.sum()) & (rate.sum() > 0), "beam needs a finite positive total rate")

    distance = jax.lax.map(field.boundary_distance, xyz, batch_size=8)
    valid &= _check(jnp.isfinite(distance).all(), "nonfinite distance to the plasma boundary")
    active = (distance > _EDGE_TOL_M) & (rate > 0)
    valid &= _check(active.any(), "no positive-rate beam births inside the plasma")
    # Keep inactive slots away from the singular magnetic axis and clipped inverses.
    idx = jnp.arange(len(rate)) if padded else np.flatnonzero(active)
    sample = jnp.where(active[idx], idx, jnp.argmax(active))
    q, residual = jax.lax.map(field.flux_coordinates, xyz[sample], batch_size=8)
    resolved = jnp.isfinite(q).all() & ((residual < 1e-6) & (q[:, 0] > 0) & (q[:, 0] < 1)).all()
    valid &= _check(resolved, "cannot resolve an interior beam birth in flux coordinates away from the axis")
    B = jax.lax.map(field.B, q, batch_size=32)
    strength = jnp.linalg.norm(B, axis=1)
    valid &= _check((jnp.isfinite(strength) & (strength > 0)).all(), "beam pitch needs a nonzero finite magnetic field")
    b, unit = B / strength[:, None], d[sample] / norm[sample, None]
    center = xyz[sample] + jnp.cross(unit, b) * (rigidity_Tm / strength)[:, None]
    distance = jax.lax.map(field.boundary_distance, center, batch_size=8)
    valid &= _check(jnp.isfinite(distance).all(), "nonfinite distance from a guiding center to the plasma boundary")
    kept = active[idx] & (distance > _EDGE_TOL_M)
    valid &= _check(kept.any(), "every beam ion has its guiding center outside the plasma")
    edge = jnp.zeros_like(rate).at[idx].set(jnp.where(active[idx] & ~kept, rate[idx], 0.))
    slot = jnp.arange(len(idx)) if padded else np.flatnonzero(kept)
    take = jnp.where(kept[slot], slot, jnp.argmax(kept))
    q, residual = jax.lax.map(field.flux_coordinates, center[take], batch_size=8)
    resolved = jnp.isfinite(q).all() & ((residual < 1e-6) & (q[:, 0] > 0) & (q[:, 0] < 1)).all()
    valid &= _check(resolved, "cannot resolve a guiding center in flux coordinates away from the axis")
    pitch = jnp.clip(jnp.sum(b * unit, axis=1)[take], -1, 1)
    rates = jnp.where(kept[slot], rate[idx[slot]], 0.)
    if padded:
        q, pitch, rates, edge = (jnp.where(valid, a, jnp.nan) for a in (q, pitch, rates, edge))
        return q, pitch, rates, idx, edge
    return q, np.asarray(pitch), np.asarray(rates), idx[slot], np.asarray(edge)


def _check(ok, message):
    """Raise eagerly. Under JIT the caller propagates invalid inputs as NaNs."""
    if not isinstance(ok, jax.core.Tracer) and not ok:
        raise ValueError(message)
    return ok


def _plasma_spans(field, origins, direct, probes):
    """Clip half-cells and join contiguous pieces without dynamic indexing."""
    xyz = origins[:, None, :] + probes[None, :, None] * direct
    valid = _check(jnp.isfinite(xyz).all(), "ray cell centers and edges must be finite")
    boundary = jax.lax.map(field.boundary_distance, xyz.reshape(-1, 3), batch_size=8).reshape(xyz.shape[:2])
    valid &= _check(jnp.isfinite(boundary).all(), "nonfinite distance from a ray center or edge to the plasma boundary")
    inside = boundary > 0
    shape = (len(origins), len(probes) - 1)
    left, right = inside[:, :-1], inside[:, 1:]

    def crossing(i):
        ray, half = divmod(i, shape[1])
        lo, hi = probes[half], probes[half + 1]
        entry = right[ray, half]

        def signed(t):
            return field.boundary_distance(origins[ray] + t * direct)

        def root():
            def bisect(_, bracket):
                a, b, ok = bracket
                mid = a + (b - a) * 0.5
                value = signed(mid)
                move = (value > 0) != entry
                return jnp.where(move, mid, a), jnp.where(move, b, mid), ok & jnp.isfinite(value)

            a, b, ok = jax.lax.fori_loop(0, 52, bisect, (lo, hi, True))
            # A simple crossing satisfies d t / d p = -distance_p / distance_t.
            # Differentiating the bisection decisions would lose this motion.
            t = jax.lax.stop_gradient(a + (b - a) * 0.5)
            value, slope = jax.jvp(signed, (t,), (jnp.ones_like(t),))
            correction = (value - jax.lax.stop_gradient(value)) / jax.lax.stop_gradient(slope)
            return jnp.where(ok, t - correction, jnp.nan)

        return jax.lax.cond(left[ray, half] != entry, root, lambda: lo)

    roots = jax.lax.map(crossing, jnp.arange(shape[0] * shape[1])).reshape(shape)
    valid &= _check(jnp.isfinite(roots).all(), "nonfinite distance while clipping a ray cell at the plasma boundary")
    active = (left | right).reshape(len(origins), -1, 2)
    start = jnp.where(~left & right, roots, probes[:-1]).reshape(active.shape)
    stop = jnp.where(left & ~right, roots, probes[1:]).reshape(active.shape)
    joined = inside[:, 1::2]
    stop = stop.at[..., 0].set(jnp.where(joined, stop[..., 1], stop[..., 0]))
    active = active.at[..., 1].set(active[..., 1] & ~joined)
    # Join an unresolved sliver to its neighbour only across a shared plasma edge.
    clipped = active & ((start != probes[:-1:2][None, :, None]) | (stop != probes[2::2][None, :, None]))
    centers = origins[:, None, None, :] + ((start + stop) * 0.5)[..., None] * direct
    depth = jax.lax.map(field.boundary_distance, centers.reshape(-1, 3), batch_size=8)
    shallow = clipped & (depth.reshape(active.shape) <= _EDGE_TOL_M)
    for slot in (0, 1):
        a = (slice(None), slice(None, -1), slot)
        b = (slice(None), slice(1, None), 0)
        shared = active[a] & active[b] & (stop[a] == start[b])
        entry = shared & shallow[a] & ~shallow[b]
        exit_ = shared & shallow[b] & ~shallow[a]
        start = start.at[b].set(jnp.where(entry, start[a], start[b]))
        stop = stop.at[a].set(jnp.where(exit_, stop[b], stop[a]))
        active = active.at[a].set(active[a] & ~entry)
        active = active.at[b].set(active[b] & ~exit_)
    move = ~active[..., 0] & active[..., 1]
    start = start.at[..., 0].set(jnp.where(move, start[..., 1], start[..., 0]))
    stop = stop.at[..., 0].set(jnp.where(move, stop[..., 1], stop[..., 0]))
    active = jnp.stack((active[..., 0] | move, active[..., 1] & ~move), axis=-1)
    return start, jnp.where(valid, jnp.where(active, stop - start, 0.0), jnp.nan)


def neutral_beam_source(
    field, origins_m, direction, length_m, steps, energy_eV, power_W, s,
    ion_birth_m_inv, other_removal_m_inv=None, ray_weights=None, *, padded=False,
):
    """Return Cartesian birth rows, ray profiles and a monoenergetic power budget.

    Use padded=True for JAX transforms. There are two slots per cell, with
    zero rates for unused slots. Invalid traced data give NaNs. Derivatives
    assume fixed crossing topology, transverse roots and smooth profiles.

    Rays start at one or more Cartesian origins [m] with one common direction.
    The input power [W] is split in proportion to ray_weights, or equally if
    omitted. Coefficients [1/m] specify two disjoint removal channels on a
    strictly increasing normalized toroidal flux grid s from zero to one.
    ion_birth_m_inv includes every reaction that converts an injected
    neutral to a fast beam ion, including beam-neutral charge exchange
    with a plasma ion and electron- or ion-impact ionization. Each ion
    receives the initial neutral energy. other_removal_m_inv is for
    explicitly modeled neutral losses that create no fast beam ion.

    Each ray is split into equal cells along length_m. The cell edges and
    centers bracket LCFS crossings, which are refined by bisection. Each
    detected plasma span uses coefficients at its midpoint and assigns
    the integrated exponential event weight to that position. Unresolved
    interior samples raise. Crossings between adjacent probes with the
    same sign can be missed. At tangency the power need not be differentiable.
    A zero derivative on the vacuum branch does not describe a newly formed chord.

    The birth rows have columns x, y, z [m], unit direction dx, dy, dz,
    and rate [ions/s]. The path arrays are indexed by ray then cell, except
    distance_m, which gives the common cell centers along each ray. They
    contain Cartesian cell centers, surviving neutral power there and the
    two cell-integrated removal powers. s is the flux at the first plasma
    span midpoint in each cell (NaN in vacuum). sample_distance_m and
    plasma_length_m have one extra axis for up to two spans per cell.
    Unused spans have a NaN sample distance and zero length.
    The budget closes injected power against the power at the end of the
    rays and the two removal channels. These powers describe the neutral
    beam and the nascent fast-ion source. Thermal power requires following
    energy transfer after birth.
    """
    try:
        count = index(steps)
    except TypeError as exc:
        raise ValueError("steps must be a positive integer") from exc
    if count < 1 or isinstance(steps, (bool, np.bool_)):
        raise ValueError("steps must be a positive integer")

    energy_J = jnp.asarray(energy_eV, float) * ELEMENTARY_CHARGE
    valid = _check(jnp.isfinite(energy_J) & (energy_J > 0), "energy_eV must give a finite positive energy")
    valid &= _check(jnp.isfinite(power_W / energy_J) & (power_W >= 0), "power_W must give a finite nonnegative particle rate")
    valid &= _check(jnp.isfinite(length_m) & (length_m / count > 0), "length_m must give a finite positive cell length")

    origins = jnp.atleast_2d(jnp.asarray(origins_m, float))
    direct = jnp.asarray(direction, float)
    if origins.ndim != 2 or not len(origins) or origins.shape[1] != 3:
        raise ValueError("origins_m must contain one or more Cartesian points")
    valid &= _check(jnp.isfinite(origins).all(), "origins_m must be finite")
    if direct.shape != (3,):
        raise ValueError("direction must be a Cartesian vector")
    valid &= _check(jnp.isfinite(direct).all() & jnp.any(direct != 0), "direction must be finite and nonzero")
    direct = direct / jnp.max(jnp.abs(direct))
    direct = direct / jnp.linalg.norm(direct)
    weights = jnp.ones(len(origins)) if ray_weights is None else jnp.asarray(ray_weights, float)
    if weights.shape != (len(origins),):
        raise ValueError("ray_weights must give one weight per ray")
    valid &= _check(jnp.isfinite(weights).all() & (weights >= 0).all() & (weights > 0).any(),
                    "ray_weights must be finite, nonnegative and have a positive total")
    weights = weights / weights.max()
    ray_power = (weights / weights.sum()) * power_W

    grid = jnp.asarray(s, float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("s must strictly increase from 0 to 1")
    valid &= _check((grid[0] == 0) & (grid[-1] == 1) & (jnp.diff(grid) > 0).all(), "s must strictly increase from 0 to 1")
    ion = jnp.asarray(ion_birth_m_inv, float)
    other = jnp.zeros_like(grid) if other_removal_m_inv is None else jnp.asarray(other_removal_m_inv, float)
    for array in (ion, other):
        if array.shape != grid.shape:
            raise ValueError("each removal coefficient needs one value per s")
        valid &= _check(jnp.isfinite(array).all() & (array >= 0).all(), "invalid removal coefficient")
    valid &= _check(jnp.isfinite(ion + other).all(), "total removal coefficients must be finite")

    probes = jnp.linspace(0.0, length_m, 2 * count + 1)
    distance = probes[1::2]
    start, span_length = _plasma_spans(field, origins, direct, probes)
    valid &= jnp.isfinite(span_length).all()
    xyz = origins[:, None, :] + distance[None, :, None] * direct
    sample_distance = start + span_length * 0.5
    samples = origins[:, None, None, :] + sample_distance[..., None] * direct

    def locate(point):
        q, residual = field.flux_coordinates(point)
        ok = jnp.isfinite(q).all() & (residual < 1e-6) & (q[0] > 0) & (q[0] < 1)
        return q[0], ok & (field.boundary_distance(point) > _EDGE_TOL_M)

    def sample(args):
        point, active = args
        return jax.lax.cond(active, locate, lambda _: (0., True), point)

    inside = span_length > 0
    flux, ok = jax.lax.map(sample, (samples.reshape(-1, 3), inside.ravel()))
    valid &= _check(ok.all(), f"cannot resolve {jnp.sum(~ok)} interior ray span center(s) in flux coordinates away from the magnetic axis")
    flux = flux.reshape(span_length.shape)
    ion = jnp.where(inside, jnp.interp(flux, grid, ion), 0.0)
    other = jnp.where(inside, jnp.interp(flux, grid, other), 0.0)
    total = ion + other
    depth = (total * span_length).reshape(len(origins), -1)
    end_depth = jnp.cumsum(depth, axis=1)
    start_depth = jnp.pad(end_depth[:, :-1], ((0, 0), (1, 0))).reshape(span_length.shape)
    length_to_center = jnp.clip(distance[None, :, None] - start, 0.0, span_length)
    mid_depth = start_depth[..., 0] + (total * length_to_center).sum(axis=-1)
    incoming = ray_power[:, None, None] * jnp.exp(-start_depth)
    # Preserve the derivative of (1-exp(-tau))/tau near zero. Dividing
    # the removed power by opacity there loses cross-channel derivatives.
    tau = depth.reshape(span_length.shape)
    thin = tau < 1e-4
    z = jnp.where(thin, tau, 0.)
    series = span_length * (1 - z / 2 + z**2 / 6 - z**3 / 24)
    per_unit = jnp.where(thin, series, -jnp.expm1(-tau) / jnp.where(thin, 1., total))
    birth_power = incoming * (per_unit * ion)
    other_power = incoming * (per_unit * other)
    birth_rate = birth_power / energy_J
    rows = jnp.concatenate((samples, jnp.broadcast_to(direct, samples.shape), birth_rate[..., None]), axis=-1)
    rows = rows.reshape(-1, 7)
    path = {
        "xyz_m": xyz,
        "distance_m": distance,
        "s": jnp.where(inside, flux, jnp.nan)[..., 0],
        "sample_distance_m": jnp.where(inside, sample_distance, jnp.nan),
        "plasma_length_m": span_length,
        "neutral_W": ray_power[:, None] * jnp.exp(-mid_depth),
        "ion_birth_W": birth_power.sum(axis=-1),
        "other_removed_W": other_power.sum(axis=-1),
    }
    budget = {
        "injected_W": jnp.asarray(power_W, float),
        "transmitted_W": ray_power @ jnp.exp(-end_depth[:, -1]),
        "ion_birth_W": birth_power.sum(),
        "other_removed_W": other_power.sum(),
    }
    if padded:
        return jax.tree.map(lambda a: jnp.where(valid, a, jnp.nan), (rows, path, budget))
    rows = np.asarray(rows)
    return rows[rows[:, 6] > 0], jax.tree.map(np.asarray, path), jax.tree.map(float, budget)
