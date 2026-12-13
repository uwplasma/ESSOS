"""Monoenergetic neutral beam attenuation and fast-ion birth markers."""

from operator import index

import jax
import jax.numpy as jnp
import numpy as np

from essos.constants import ELEMENTARY_CHARGE

# Resolve clipped spans even when no other ESSOS field module has been imported.
jax.config.update("jax_enable_x64", True)
_EDGE_TOL_M = 1e-10


def beam_births(field, xyz_m, direction, rate_s):
    """Return flux points, pitch, source rates [ions/s] and original row indices for Tracing.

    Pass a Vmec field at the injector's physical scale, Cartesian positions [m] and
    directions (both N by 3), and N nonnegative rates. Only direction is taken from
    a velocity vector. Trace different energies separately. Points on or outside
    the last closed surface are excluded without rescaling the remaining rates.
    """
    xyz, d, rate = (np.asarray(x, dtype=float) for x in (xyz_m, direction, rate_s))
    if xyz.ndim != 2 or xyz.shape[1] != 3 or d.shape != xyz.shape or rate.shape != (len(xyz),):
        raise ValueError("expected xyz_m and direction of shape (N, 3) and rate_s of shape (N,)")
    if not all(np.isfinite(x).all() for x in (xyz, d, rate)) or np.any(rate < 0):
        raise ValueError("beam inputs must be finite with nonnegative rates")
    norm = np.linalg.norm(d, axis=1)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("each beam direction needs a finite nonzero norm")
    if not np.isfinite(rate.sum()) or rate.sum() <= 0:
        raise ValueError("beam needs a finite positive total rate")

    # The inverse clips s outside the plasma. Distinguish outside points from
    # failed inversions so lost source power cannot be hidden in the latter.
    def locate(x):
        q, error = field.flux_coordinates(x)
        return q, error, field.boundary_distance(x)

    points, residual, distance = jax.lax.map(locate, jnp.asarray(xyz), batch_size=8)
    if not np.isfinite(distance).all():
        raise ValueError("nonfinite distance to the plasma boundary")
    index = np.flatnonzero((distance > _EDGE_TOL_M) & (rate > 0))
    if not index.size:
        raise ValueError("no positive-rate beam births inside the plasma")
    q = points[index]
    if not np.all((residual[index] < 1e-6) & (q[:, 0] > 0) & (q[:, 0] < 1)) or not np.isfinite(q).all():
        raise ValueError("cannot resolve an interior beam birth in flux coordinates away from the axis")
    B = np.asarray(jax.lax.map(field.B, q, batch_size=32))
    strength = np.linalg.norm(B, axis=1)
    if not np.all(np.isfinite(strength) & (strength > 0)):
        raise ValueError("beam pitch needs a nonzero finite magnetic field")
    pitch = np.sum((B / strength[:, None]) * (d[index] / norm[index, None]), axis=1)
    return q, np.clip(pitch, -1, 1), rate[index], index


def _plasma_spans(field, origins, direct, probes):
    """Clip each pair of half-cells at detected LCFS crossings."""
    xyz = origins[:, None, :] + probes[None, :, None] * direct
    if not np.isfinite(xyz).all():
        raise ValueError("ray cell centers and edges must be finite")
    flat = jnp.asarray(xyz.reshape(-1, 3))
    boundary = np.asarray(jax.lax.map(field.boundary_distance, flat, batch_size=8)).reshape(xyz.shape[:2])
    if not np.isfinite(boundary).all():
        raise ValueError("nonfinite distance from a ray center or edge to the plasma boundary")
    inside = boundary > 0
    shape = (len(origins), len(probes) - 1)
    start = np.broadcast_to(probes[:-1], shape).copy()
    stop = np.broadcast_to(probes[1:], shape).copy()
    ray, half = np.nonzero(inside[:, :-1] != inside[:, 1:])
    if ray.size:
        entering = inside[ray, half + 1]

        def crossing(args):
            origin, lo, hi, entry = args

            def bisect(_, bracket):
                lo, hi, valid = bracket
                mid = lo + (hi - lo) * 0.5
                signed = field.boundary_distance(origin + mid * direct)
                move_lo = (signed > 0) != entry
                return jnp.where(move_lo, mid, lo), jnp.where(move_lo, hi, mid), valid & jnp.isfinite(signed)

            lo, hi, valid = jax.lax.fori_loop(0, 52, bisect, (lo, hi, True))
            return jnp.where(valid, lo + (hi - lo) * 0.5, jnp.nan)

        roots = np.asarray(jax.lax.map(crossing, tuple(map(jnp.asarray, (
            origins[ray], probes[half], probes[half + 1], entering,
        ))), batch_size=8))
        if not np.isfinite(roots).all():
            raise ValueError("nonfinite distance while clipping a ray cell at the plasma boundary")
        start[ray[entering], half[entering]] = roots[entering]
        stop[ray[~entering], half[~entering]] = roots[~entering]

    active = (inside[:, :-1] | inside[:, 1:]).reshape(len(origins), -1, 2)
    start = start.reshape(active.shape)
    stop = stop.reshape(active.shape)
    joined = inside[:, 1::2]
    stop[..., 0] = np.where(joined, stop[..., 1], stop[..., 0])
    active[..., 1] &= ~joined
    # If a clipped sliver cannot hold a birth beyond the boundary tolerance,
    # integrate it with the contiguous span across the shared cell edge.
    # Test normal depth, since even a long span can graze the surface.
    shallow = np.zeros_like(active)
    clipped = active & ((start != probes[:-1:2][None, :, None]) | (stop != probes[2::2][None, :, None]))
    if clipped.any():
        centers = (start[clipped] + stop[clipped]) * 0.5
        xyz = origins[np.nonzero(clipped)[0]] + centers[:, None] * direct
        depth = jax.lax.map(field.boundary_distance, jnp.asarray(xyz), batch_size=8)
        shallow[clipped] = np.asarray(depth) <= _EDGE_TOL_M
    for slot in (0, 1):
        left = (slice(None), slice(None, -1), slot)
        right = (slice(None), slice(1, None), 0)
        shared = active[left] & active[right] & (stop[left] == start[right])
        entry = shared & shallow[left] & ~shallow[right]
        exit_ = shared & shallow[right] & ~shallow[left]
        start[right] = np.where(entry, start[left], start[right])
        stop[left] = np.where(exit_, stop[right], stop[left])
        active[left] &= ~entry
        active[right] &= ~exit_
    # A merged exit can leave only the re-entry span in this cell.
    move_first = ~active[..., 0] & active[..., 1]
    start[..., 0] = np.where(move_first, start[..., 1], start[..., 0])
    stop[..., 0] = np.where(move_first, stop[..., 1], stop[..., 0])
    active[..., 0] |= move_first
    active[..., 1] &= ~move_first
    return start, np.where(active, stop - start, 0.0)


def neutral_beam_source(
    field, origins_m, direction, length_m, steps, energy_eV, power_W, s,
    ion_birth_m_inv, other_removal_m_inv=None, ray_weights=None,
):
    """Return Cartesian birth rows, ray profiles and a monoenergetic power budget.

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
    same sign can be missed.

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

    energy_J = energy_eV * ELEMENTARY_CHARGE
    if not np.isfinite(energy_J) or energy_J <= 0:
        raise ValueError("energy_eV must give a finite positive energy")
    if not np.isfinite(power_W) or power_W < 0 or not np.isfinite(power_W / energy_J):
        raise ValueError("power_W must give a finite nonnegative particle rate")
    if not np.isfinite(length_m) or length_m <= 0 or length_m / count == 0:
        raise ValueError("length_m must give a finite positive cell length")

    origins = np.atleast_2d(np.asarray(origins_m, dtype=float))
    direct = np.asarray(direction, dtype=float)
    if origins.ndim != 2 or not len(origins) or origins.shape[1] != 3 or not np.isfinite(origins).all():
        raise ValueError("origins_m must contain one or more finite Cartesian points")
    if direct.shape != (3,) or not np.isfinite(direct).all() or not np.any(direct):
        raise ValueError("direction must be a finite nonzero Cartesian vector")
    direct = direct / np.max(np.abs(direct))
    direct /= np.linalg.norm(direct)
    weights = np.ones(len(origins)) if ray_weights is None else np.asarray(ray_weights, dtype=float)
    if (
        weights.shape != (len(origins),)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise ValueError("ray_weights must give one finite nonnegative weight per ray with a positive total")
    weights = weights / weights.max()
    ray_power = (weights / weights.sum()) * power_W

    grid = np.asarray(s, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or grid[0] != 0 or grid[-1] != 1 or not np.all(np.diff(grid) > 0):
        raise ValueError("s must strictly increase from 0 to 1")
    ion = np.asarray(ion_birth_m_inv, dtype=float)
    other = np.zeros_like(grid) if other_removal_m_inv is None else np.asarray(other_removal_m_inv, dtype=float)
    if any(array.shape != grid.shape or not np.isfinite(array).all() or np.any(array < 0) for array in (ion, other)):
        raise ValueError("each removal coefficient needs one finite nonnegative value per s")
    with np.errstate(over="ignore"):
        if not np.isfinite(ion + other).all():
            raise ValueError("total removal coefficients must be finite")

    probes = np.linspace(0.0, length_m, 2 * count + 1)
    distance = probes[1::2]
    start, span_length = _plasma_spans(field, origins, direct, probes)
    xyz = origins[:, None, :] + distance[None, :, None] * direct
    sample_distance = start + span_length * 0.5
    samples = origins[:, None, None, :] + sample_distance[..., None] * direct
    flat = jnp.asarray(samples.reshape(-1, 3))
    inside = np.flatnonzero(span_length.ravel() > 0)
    flux = np.full(len(flat), np.nan)
    if inside.size:
        def locate(point):
            q, residual = field.flux_coordinates(point)
            return q, residual, field.boundary_distance(point)

        points, residual, boundary = jax.lax.map(locate, flat[inside], batch_size=8)
        radial = np.asarray(points[:, 0])
        valid = np.isfinite(points).all(axis=1) & (residual < 1e-6) & (radial > 0) & (radial < 1) & (boundary > _EDGE_TOL_M)
        if not valid.all():
            raise ValueError(f"cannot resolve {np.count_nonzero(~valid)} interior ray span center(s) in flux coordinates")
        flux[inside] = radial
    flux = flux.reshape(span_length.shape)
    ion = np.where(np.isfinite(flux), np.interp(flux, grid, ion), 0.0)
    other = np.where(np.isfinite(flux), np.interp(flux, grid, other), 0.0)

    total = ion + other
    with np.errstate(over="ignore"):
        depth = (total * span_length).reshape(len(origins), -1)
        end_depth = np.cumsum(depth, axis=1)
        start_depth = np.pad(end_depth[:, :-1], ((0, 0), (1, 0))).reshape(span_length.shape)
        length_to_center = np.clip(distance[None, :, None] - start, 0.0, span_length)
        mid_depth = start_depth[..., 0] + (total * length_to_center).sum(axis=-1)

    incoming = ray_power[:, None, None] * np.exp(-start_depth)
    removed = incoming * -np.expm1(-depth.reshape(span_length.shape))
    ion_share = np.divide(ion, total, out=np.zeros_like(ion), where=total > 0)
    other_share = np.divide(other, total, out=np.zeros_like(other), where=total > 0)
    birth_power = removed * ion_share
    other_power = removed * other_share
    birth_rate = birth_power / energy_J
    born = birth_rate > 0
    rows = np.column_stack((samples[born], np.broadcast_to(direct, samples.shape)[born], birth_rate[born]))
    path = {
        "xyz_m": xyz,
        "distance_m": distance,
        "s": flux[..., 0],
        "sample_distance_m": np.where(span_length > 0, sample_distance, np.nan),
        "plasma_length_m": span_length,
        "neutral_W": ray_power[:, None] * np.exp(-mid_depth),
        "ion_birth_W": birth_power.sum(axis=-1),
        "other_removed_W": other_power.sum(axis=-1),
    }
    budget = {
        "injected_W": float(power_W),
        "transmitted_W": float(ray_power @ np.exp(-end_depth[:, -1])),
        "ion_birth_W": float(birth_power.sum()),
        "other_removed_W": float(other_power.sum()),
    }
    return rows, path, budget
