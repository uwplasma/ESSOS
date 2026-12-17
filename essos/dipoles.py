"""Arrays of point dipoles (permanent magnets) that cancel the normal field of a background field on a surface.

The dipoles sit on a surface a fixed distance outside the target boundary, each pointing along that surface's
normal with one signed amplitude bounded in magnitude. Their moments minimize the area-weighted squared normal field
of the background plus the dipoles on the target, a bounded linear least-squares problem solved with L-BFGS-B.
Discreteness (magnets that are either full or empty) is not enforced, so the result is not a buildable magnet layout.
"""
import numpy as np
import jax.numpy as jnp

from essos._winding_surface import dipole_induction_matrix
from essos.fields import ExternalField, PointDipoleField
from essos.surfaces import B_on_surface


def _toroidal(xyz, b0r0):
    """B = B0 R0 / R along phi, in Cartesian components."""
    return b0r0[0] * jnp.stack([-xyz[:, 1], xyz[:, 0], jnp.zeros_like(xyz[:, 0])], 1) / jnp.sum(xyz[:, :2]**2, 1)[:, None]


def toroidal_field(B0, R0):
    """The vacuum toroidal field ``B0 R0 / R`` [T] as an :class:`essos.fields.ExternalField`."""
    return ExternalField(_toroidal, jnp.array([B0 * R0]))


def dipole_sites(surface, offset):
    """Positions [m] ``offset`` metres outside ``surface`` on its grid, and the outward unit normals there."""
    outward = -surface.unitnormal  # ESSOS surface normals point inward
    return (np.asarray(surface.gamma + offset * outward).reshape(-1, 3), np.asarray(outward).reshape(-1, 3))


def optimize_dipoles(target, background, positions, directions, max_moment, max_iterations=200, progress=None,
                     check=None):
    """Signed amplitudes [A m^2], at most ``max_moment`` in magnitude, of dipoles at ``positions`` along ``directions``
    that minimize the area-weighted ``(B.n)^2`` of ``background`` plus the dipoles on ``target``.

    Returns the dipole field, the amplitudes and a dict of the normal field before and after on ``check`` (a surface
    with other points than ``target``, so that a fit exact only at the points of ``target`` shows; default ``target``):
    ``mean_abs_Bn_over_B`` and ``max_abs_Bn_over_B`` (dimensionless), and the area-weighted root mean square
    ``rms_Bn_T``. ``progress(iteration, objective)`` is called after each L-BFGS-B iteration, objective in T^2 m^2.
    """
    from scipy.optimize import minimize
    normals = np.asarray(target.unitnormal).reshape(-1, 3)
    points = np.asarray(target.gamma).reshape(-1, 3)
    weights = np.asarray(target.area_element).ravel()
    weights = weights / weights.sum() * float(target.area)
    G = np.asarray(dipole_induction_matrix(jnp.asarray(positions), jnp.asarray(points), jnp.asarray(directions),
                                           jnp.asarray(normals))) * max_moment  # per unit scaled amplitude
    B0 = np.asarray(B_on_surface(target, background)).reshape(-1, 3)
    bn0 = np.sum(B0 * normals, axis=1)

    def objective(x):
        residual = G @ x + bn0
        return 0.5 * np.sum(weights * residual**2), G.T @ (weights * residual)

    # Scale only the solver inputs so its stopping tests are independent of the field and area units.
    x0 = np.zeros(len(positions))
    initial = float(objective(x0)[0])
    scale = initial if initial > 0 else 1.0

    def relative_objective(x):
        value, gradient = objective(x)
        return value / scale, gradient / scale

    step = [0]

    def report(x):
        step[0] += 1
        if progress is not None:
            progress(step[0], objective(x)[0])
    result = minimize(relative_objective, x0, jac=True, method="L-BFGS-B", bounds=[(-1.0, 1.0)] * len(positions),
                      callback=report, options=dict(maxiter=max_iterations, gtol=1e-10, ftol=1e-14))
    if not np.isfinite(initial) or not np.isfinite(result.fun) or not np.all(np.isfinite(result.x)):
        raise ValueError("Dipole fit produced a non-finite objective or moment")
    amplitudes = result.x * max_moment
    field = PointDipoleField(positions, amplitudes[:, None] * directions)

    def normal_field(f):
        surface = target if check is None else check
        B = np.asarray(B_on_surface(surface, f)).reshape(-1, 3)
        n, w = np.asarray(surface.unitnormal).reshape(-1, 3), np.asarray(surface.area_element).ravel()
        bn, absB = np.sum(B * n, axis=1), np.linalg.norm(B, axis=1)
        return dict(mean_abs_Bn_over_B=float(np.mean(np.abs(bn) / absB)), max_abs_Bn_over_B=float(np.max(np.abs(bn) / absB)),
                    rms_Bn_T=float(np.sqrt(np.sum(w * bn**2) / w.sum())))
    from essos.fields import CombinedField
    metrics = dict(before=normal_field(background), after=normal_field(CombinedField(background, field)),
                   objective_initial_T2_m2=initial,
                   objective_final_T2_m2=float(objective(result.x)[0]), iterations=int(result.nit),
                   converged=bool(result.success), message=str(result.message),
                   dipoles=len(positions), total_moment_A_m2=float(np.sum(np.abs(amplitudes))),
                   fraction_at_bound=float(np.mean(np.abs(result.x) > 1 - 1e-6)))
    return field, amplitudes, metrics
