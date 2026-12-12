"""Monoenergetic neutral beam attenuation and fast-ion birth markers."""

from operator import index

import jax
import jax.numpy as jnp
import numpy as np

from essos.constants import ELEMENTARY_CHARGE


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
    index = np.flatnonzero((distance > 1e-10) & (rate > 0))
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


def neutral_beam_source(
    field, origins_m, direction, length_m, steps, energy_eV, power_W, s,
    ion_birth_m_inv, other_removal_m_inv=None, ray_weights=None,
):
    """Return Cartesian birth rows, ray profiles and a monoenergetic power budget.

    Rays start at one or more Cartesian origins [m] with one common direction.
    The input power [W] is split in proportion to ray_weights, or equally if
    omitted. Coefficients [1/m] specify two disjoint removal channels on a
    strictly increasing normalized toroidal flux grid s from zero to one.
    Ion birth assigns the initial neutral energy to one fast ion. The other
    removal channel removes neutrals without adding markers.

    Each ray is split into equal cells along length_m. Coefficients are
    interpolated at the cell center and held constant across that cell.
    Exponential attenuation gives the integrated event weights; the cell
    center is the representative position of those events. Exterior cell
    centers have zero attenuation. An unresolved interior center raises.

    The birth rows have columns x, y, z [m], unit direction dx, dy, dz,
    and rate [ions/s]. The path arrays are indexed by ray then cell, except
    distance_m, which gives the common cell centers along each ray. They
    contain Cartesian cell centers, s (NaN in vacuum), surviving neutral
    power at the cell centers and the two cell-integrated removal powers.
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

    width = length_m / count
    distance = (np.arange(count, dtype=float) + 0.5) * width
    xyz = origins[:, None, :] + distance[None, :, None] * direct
    if not np.isfinite(xyz).all():
        raise ValueError("ray cell centers must be finite")
    flat = jnp.asarray(xyz.reshape(-1, 3))
    boundary = np.asarray(jax.lax.map(field.boundary_distance, flat, batch_size=8))
    if not np.isfinite(boundary).all():
        raise ValueError("nonfinite distance from a ray center to the plasma boundary")
    inside = np.flatnonzero(boundary > 1e-10)
    flux = np.full(len(flat), np.nan)
    if inside.size:
        points, residual = jax.lax.map(field.flux_coordinates, flat[inside], batch_size=8)
        radial = np.asarray(points[:, 0])
        valid = np.isfinite(points).all(axis=1) & (residual < 1e-6) & (radial > 0) & (radial < 1)
        if not valid.all():
            raise ValueError(f"cannot resolve {np.count_nonzero(~valid)} interior ray cell center(s) in flux coordinates")
        flux[inside] = radial
    flux = flux.reshape(xyz.shape[:2])
    ion = np.where(np.isfinite(flux), np.interp(flux, grid, ion), 0.0)
    other = np.where(np.isfinite(flux), np.interp(flux, grid, other), 0.0)

    total = ion + other
    with np.errstate(over="ignore"):
        depth = total * width
        end_depth = np.cumsum(depth, axis=1)
        start_depth = np.pad(end_depth[:, :-1], ((0, 0), (1, 0)))
        mid_depth = start_depth + depth * 0.5
    incoming = ray_power[:, None] * np.exp(-start_depth)
    removed = incoming * -np.expm1(-depth)
    ion_share = np.divide(ion, total, out=np.zeros_like(ion), where=total > 0)
    other_share = np.divide(other, total, out=np.zeros_like(other), where=total > 0)
    birth_power = removed * ion_share
    other_power = removed * other_share
    birth_rate = birth_power / energy_J
    born = birth_rate > 0
    rows = np.column_stack((xyz[born], np.broadcast_to(direct, xyz.shape)[born], birth_rate[born]))
    path = {
        "xyz_m": xyz,
        "distance_m": distance,
        "s": flux,
        "neutral_W": ray_power[:, None] * np.exp(-mid_depth),
        "ion_birth_W": birth_power,
        "other_removed_W": other_power,
    }
    budget = {
        "injected_W": float(power_W),
        "transmitted_W": float(ray_power @ np.exp(-end_depth[:, -1])),
        "ion_birth_W": float(birth_power.sum()),
        "other_removed_W": float(other_power.sum()),
    }
    return rows, path, budget
