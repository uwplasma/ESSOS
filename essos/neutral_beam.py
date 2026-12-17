"""Monoenergetic beam ions born at specified Cartesian positions."""

import jax
import jax.numpy as jnp
import numpy as np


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
