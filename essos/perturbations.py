"""Prescribed shear-Alfven potentials in Boozer, VMEC and Cartesian coordinates.

The reduced model of Paul, Mynick & Bhattacharjee, JPP 89, 905890515
(2023), uses delta A = alpha B0 and leaves |B0| in the Hamiltonian.
These are imposed waves, without growth, saturation or particle feedback.
Frequencies are angular frequencies [rad/s]; n is a full-torus integer,
including any field-period factor. Boozer flux signs follow essos.boozer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from solvax import piecewise_cubic_evaluate


class Perturbation(eqx.Module):
    """Prescribed ``potentials(field, point, t) -> (alpha [m], Phi [V])``.

    ``axis_stop_threshold`` is an optional inner boundary in normalized toroidal
    flux (None disables it); ``derivatives`` returns the potentials and their
    Jacobian in (point, time), shape (2, 4).
    """

    def potentials(self, field, point, t):
        raise NotImplementedError

    def axis_stop_threshold(self):
        return None

    def derivatives(self, field, point, t):
        def evaluate(z):
            value = self.potentials(field, z[:3], z[3])
            return value, value

        derivative, value = jax.jacfwd(evaluate, has_aux=True)(jnp.append(point, t))
        return value, derivative


class BoozerPerturbation(Perturbation):
    """Perturbation of ``trace_boozer``; ``point`` is the regular chart
    ``(sqrt(s) cos(theta), sqrt(s) sin(theta), zeta)``. The equilibrium
    covariant field is ``I dtheta + G dzeta`` (K=0). A computed-mode adapter
    only needs to implement ``potentials``.
    """


class AnalyticalAlfvenMode(BoozerPerturbation):
    """Phi = amplitude * envelope(s) * sin(m theta - n zeta + omega t + phase).

    ``amplitude`` is in volts. By default multiply the harmonic by s**(m/2)
    for a smooth axis; amplitude is then its coefficient, not its peak value.
    Optional ``radial_center``/``radial_width`` specify a Gaussian in s.
    ``regularize_axis=False`` gives the paper's radially uniform harmonic
    (without a Gaussian); it is singular on axis for m>0 and must only be
    used away from it. The tracer stops at ``axis_stop_s`` (default 1e-8)
    for this singular option with nonzero amplitude. Stops have their own
    times, separate from LCFS exits and failures. None disables the stop.

    alpha = (n - m iota) Phi / [omega (G + iota I)] enforces
    B0 . (-dt(alpha B0) - grad(Phi)) = 0 in the linear ideal model.
    """

    m: int = eqx.field(static=True)
    n: int = eqx.field(static=True)
    omega: jax.Array
    amplitude: jax.Array
    phase: jax.Array
    regularize_axis: bool = eqx.field(static=True)
    radial_center: jax.Array
    radial_width: float | None
    axis_stop_s: float | None = eqx.field(static=True)

    def __init__(self, m, n, omega, amplitude, *, phase=0., regularize_axis=True,
                 radial_center=0.5, radial_width=None, axis_stop_s=1e-8):
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (m, n)) or m < 0:
            raise ValueError("m must be a nonnegative integer and n an integer")
        if not isinstance(omega, jax.core.Tracer) and omega == 0:
            raise ValueError("omega must be nonzero for the ideal Alfven relation")
        if radial_width is not None and not radial_width > 0:
            raise ValueError("radial_width must be positive")
        if axis_stop_s is not None and not 0 < axis_stop_s < 1:
            raise ValueError("axis_stop_s must be None or strictly between 0 and 1")
        self.m, self.n = int(m), int(n)
        self.omega, self.amplitude, self.phase = map(jnp.asarray, (omega, amplitude, phase))
        self.regularize_axis = bool(regularize_axis)
        self.radial_center = jnp.asarray(radial_center)
        self.radial_width = None if radial_width is None else float(radial_width)
        self.axis_stop_s = None if axis_stop_s is None else float(axis_stop_s)

    def envelope(self, s):
        if self.radial_width is None:
            return 1.
        return jnp.exp(-((s-self.radial_center)/self.radial_width)**2)

    def axis_stop_threshold(self):
        if self.regularize_axis or self.m == 0 or self.axis_stop_s is None:
            return None
        return jnp.where(self.amplitude != 0, self.axis_stop_s, 0.)

    def potentials(self, field, xyz, t):
        u, w, zeta = xyz
        s = u*u + w*w
        # Cartesian polynomials avoid atan2/sqrt derivatives on the axis.
        harmonic = jnp.imag((u + 1j*w)**self.m
                            * jnp.exp(1j*(self.omega*t - self.n*zeta + self.phase)))
        if not self.regularize_axis and self.m:
            harmonic = jnp.where(s > 0, harmonic / jnp.where(s > 0, s, 1.)**(self.m/2),
                                  jnp.where(self.amplitude == 0, 0., jnp.nan))
        phi = self.amplitude * self.envelope(s) * harmonic
        (iota, G, I), _ = field.profiles(s)
        alpha = (self.n - self.m*iota) * phi / (self.omega*(G+iota*I))
        return jnp.stack([alpha, phi])


def _axis_power(m):
    """Power of sqrt(s) taken out of harmonic m >= 0: m up to 3, then 2 or 3 with the parity of m."""
    return m - (m > 3) * (m - 2 - m % 2)


def _mode_numbers(values):
    """Finite integers as a nonempty signed one-dimensional array."""
    values = np.asarray(values)
    if (values.ndim != 1 or not values.size or values.dtype.kind not in "iuf"
            or not np.all((values > -2**31) & (values < 2**31) & (values == np.rint(values)))):
        raise ValueError("m and n must be nonempty one-dimensional arrays of finite integers")
    return values.astype(np.int64)


# The ``convention`` entry of the ALFVEX records that ComputedAlfvenMode reads.
MODE_RECORD_CONVENTION = ("phi = Re sum_j x_j(s) exp(i(m_j theta - n_j zeta - omega t)), "
                          "Boozer angles, n over the full torus, omega > 0")


class ComputedAlfvenMode(BoozerPerturbation):
    """Phi = amplitude * Re sum_j x_j(s) exp(i(m_j theta - n_j zeta + omega t + phase)), a tabulated eigenmode.

    ``x`` is the complex table ``(len(s), harmonics)`` on surfaces 0 < s < 1; m may be
    negative. Each harmonic divided by sqrt(s)**p, with p = |m| up to 3 and then
    2 or 3 with the parity of m, is a cubic spline in s, and Phi = 0 at s = 1.
    Between surfaces a harmonic can therefore exceed its largest tabulated value.
    The potentials are continuously differentiable on the axis.
    alpha follows from E_parallel = 0 per harmonic, as in AnalyticalAlfvenMode,
    with the iota, G and I of the traced field: it must be the equilibrium of the mode.
    """

    m: jax.Array
    n: jax.Array
    omega: jax.Array
    amplitude: jax.Array
    phase: jax.Array
    s_knots: jax.Array
    coef: jax.Array  # (4, intervals, harmonics, 2): real and imaginary parts

    def __init__(self, s, m, n, x, omega, amplitude, *, phase=0.):
        from essos.boozer import _spline

        s, m, n, x = np.asarray(s, float), _mode_numbers(m), _mode_numbers(n), np.asarray(x, complex)
        if s.ndim != 1 or s.size < 3 or not (s[0] > 0 and s[-1] < 1 and np.all(np.diff(s) > 0)):
            raise ValueError("s must have at least 3 increasing surfaces strictly between 0 and 1")
        if m.shape != n.shape or x.shape != (s.size, m.size) or not np.isfinite(x).all():
            raise ValueError("x must be finite with shape (len(s), harmonics), and m and n of equal length")
        if not isinstance(omega, jax.core.Tracer) and not (np.isfinite(omega) and omega != 0):
            raise ValueError("omega must be finite and nonzero for the ideal Alfven relation")
        self.m, self.n = jnp.asarray(m, int), jnp.asarray(n, int)
        self.omega, self.amplitude, self.phase = map(jnp.asarray, (omega, amplitude, phase))
        table = np.vstack([x / np.sqrt(s)[:, None]**_axis_power(np.abs(m)), np.zeros(m.size)])
        self.s_knots, self.coef = _spline(np.append(s, 1.), np.stack([table.real, table.imag], -1))

    @classmethod
    def from_mode_record(cls, record, amplitude, *, index=0, phase=0.):
        """Mode ``index`` of an ALFVEX ``mode_record``, given as its ``.npz`` file or as the dictionary.

        The record has max|x| = 1, so ``amplitude`` is the peak of the largest harmonic on
        the tabulated surfaces, in volts.
        Its phase is m theta - n zeta - omega t; harmonic (-m, -n) with conj(x) is the
        same wave in the +omega t convention of this module.
        """
        if not isinstance(record, Mapping):
            with np.load(record, allow_pickle=False) as file:
                record = dict(file)
        if str(record["convention"]) != MODE_RECORD_CONVENTION or str(record["kind"]) != "travelling":
            raise ValueError(f"the record must hold travelling modes with {MODE_RECORD_CONVENTION}")
        converged, omega, x = (np.asarray(record[key]) for key in ("converged", "omega", "x"))
        if converged.dtype != bool or converged.shape != () or not converged:  # one flag for the whole solve
            raise ValueError("the record must have converged = True")
        if omega.ndim != 1 or omega.dtype.kind != "f" or not np.all(np.isfinite(omega) & (omega > 0)):
            raise ValueError("omega must be a one-dimensional array of positive finite frequencies")
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or not 0 <= index < omega.size:
            raise ValueError(f"index must be an integer between 0 and {omega.size - 1}")
        m, n = _mode_numbers(record["m"]), _mode_numbers(record["n"])
        if x.shape != (omega.size, np.size(record["s"]), m.size):
            raise ValueError("x must have shape (len(omega), len(s), len(m))")
        if not abs(np.abs(x[index]).max() - 1) < 1e-9:
            raise ValueError(f"mode {index} must be normalized to max|x| = 1")
        return cls(record["s"], -m, -n, np.conj(x[index]), omega[index], amplitude, phase=phase)

    def potentials(self, field, xyz, t):
        u, w, zeta = xyz
        s = u*u + w*w
        # r^p exp(i|m| theta) = z^p (z/r)^(|m|-p) needs no angle and has a finite derivative on the axis.
        z, order = u + 1j*w, jnp.abs(self.m)
        unit = jnp.where(s > 0, z, 1.) / jnp.sqrt(jnp.where(s > 0, s, 1.))
        power = _axis_power(order)
        angular = jnp.stack([jnp.ones_like(z), z, z*z, z*z*z])[power] * unit**(order - power)
        angular = jnp.where(self.m < 0, jnp.conj(angular), angular)
        table = piecewise_cubic_evaluate(self.s_knots, self.coef, s)
        x = (table[..., 0] + 1j*table[..., 1]) * angular
        phi = self.amplitude * jnp.real(x * jnp.exp(1j*(self.omega*t - self.n*zeta + self.phase)))
        (iota, G, I), _ = field.profiles(s)
        alpha = (self.n - self.m*iota) * phi / (self.omega*(G+iota*I))
        return jnp.stack([jnp.sum(alpha), jnp.sum(phi)])


class AlfvenSpectrum(BoozerPerturbation):
    """Superposition of prescribed modes, retaining each frequency and phase."""

    modes: tuple[BoozerPerturbation, ...]

    def __init__(self, *modes):
        if not modes or not all(isinstance(mode, BoozerPerturbation) for mode in modes):
            raise ValueError("AlfvenSpectrum requires one or more BoozerPerturbation objects")
        self.modes = tuple(modes)

    def potentials(self, field, xyz, t):
        return sum(mode.potentials(field, xyz, t) for mode in self.modes)

    def axis_stop_threshold(self):
        thresholds = [mode.axis_stop_threshold() for mode in self.modes]
        thresholds = [value for value in thresholds if value is not None]
        return jnp.max(jnp.stack(thresholds)) if thresholds else None


def poloidal_flux(field, s):
    """Integral_0^s iota(s') psi0 ds', using the equilibrium's exact splines."""
    knots = field.s_knots
    c = field.profile_coef[:, :, 0]  # (power, interval) of iota, highest power first

    def primitive(coef, h):
        return h*(coef[3] + h*(coef[2]/2 + h*(coef[1]/3 + h*coef[0]/4)))

    prefix = jnp.concatenate([jnp.zeros(1), jnp.cumsum(primitive(c, jnp.diff(knots)))])
    index = jnp.clip(jnp.searchsorted(knots, s, side="right")-1, 0, knots.size-2)
    return field.psi0 * (prefix[index] + primitive(c[:, index], s-knots[index]))


def wave_frame_invariant(field, mode, y, mu, mass, charge, t, *, helicity=0):
    """(n-Nm) H - omega P_zeta in exact QS, for ONE fixed-frequency mode.

    y=(u,w,zeta,v_parallel), mu=v_perp**2/(2 B0), N=helicity, and
    chi=theta-N*zeta. This is a numerical invariant only for an exactly QS
    equilibrium and a collisionless single-mode trajectory. H includes q Phi;
    P_zeta includes q alpha (G+N I). General multi-mode fields have no such
    invariant. It also becomes degenerate when n-Nm=0.
    """
    s = y[0]**2 + y[1]**2
    B = field.modB(s, jnp.arctan2(y[1], y[0]), y[2])
    (_, G, I), _ = field.profiles(s)
    alpha, phi = mode.potentials(field, y[:3], t)
    energy = mass*(0.5*y[3]**2 + mu*B) + charge*phi
    momentum = (G+helicity*I)*(mass*y[3]/B+charge*alpha)
    momentum += charge*(helicity*field.psi0*s-poloidal_flux(field, s))
    return (mode.n-helicity*mode.m)*energy-mode.omega*momentum


def _evaluate(knots, coef, x):
    """Values and first derivatives of a piecewise cubic."""
    return piecewise_cubic_evaluate(knots, coef, x, derivative=(0, 1))


class GuidingCenterPerturbation(Perturbation):
    """Potentials at a VMEC or Cartesian point. The action adds q α B₀ to the one-form and q Φ to H."""


class AnalyticalVmecAlfvenMode(GuidingCenterPerturbation):
    """Ideal analytical wave in VMEC angles, not a Boozer-angle eigenmode.

    Phi = amplitude*s**(m/2)*envelope(s)*sin(m*theta_VMEC-n*phi+omega*t+phase).
    The coefficient alpha=(n*B^phi-m*B^theta)*Phi/(omega*B0**2) enforces
    B0 . delta E=0 for a static VMEC field with B^s=0. Unlike its Boozer
    counterpart, this coefficient can depend on the angles. A mapped Boozer
    potential is required to prescribe the identical Boozer-coordinate wave.
    Parameters and units follow AnalyticalAlfvenMode; only smooth envelopes
    are supported by this convenience class.
    """

    mode: AnalyticalAlfvenMode

    def __init__(self, m, n, omega, amplitude, *, phase=0., radial_center=.5, radial_width=None):
        self.mode = AnalyticalAlfvenMode(m, n, omega, amplitude, phase=phase,
                                         radial_center=radial_center, radial_width=radial_width)

    def potentials(self, field, point, t):
        s, theta, phi = point
        mode = self.mode
        harmonic = s**(mode.m/2)*jnp.sin(mode.m*theta-mode.n*phi+mode.omega*t+mode.phase)
        potential = mode.amplitude*mode.envelope(s)*harmonic
        B = field.AbsB(point)
        Bcontra = field.B_contravariant(point)
        alpha = (mode.n*Bcontra[2]-mode.m*Bcontra[1])*potential/(mode.omega*B**2)
        return jnp.stack([alpha, potential])


class VmecBoozerMap(eqx.Module):
    """VMEC -> Boozer angles using the same w and lambda as booz_xform.

    nu=(w-I*lambda)/(G+iota*I), theta_B=theta+lambda+iota*nu,
    zeta_B=phi+nu. The normalized toroidal flux s is unchanged. Fourier
    coefficients are interpolated in sqrt(s), with regular axis powers
    removed before interpolation. No angle inversion is needed during GC steps.
    """

    r_knots: jax.Array
    lambda_coef: jax.Array
    w_coef: jax.Array
    xm: jax.Array
    xn: jax.Array
    xm_nyq: jax.Array
    xn_nyq: jax.Array
    s_knots: jax.Array
    profile_coef: jax.Array

    @classmethod
    def from_booz_xform(cls, booz):
        """Use VMEC input tables of a stellarator-symmetric Booz_xform."""
        from essos.boozer import _spline

        if booz.asym:
            raise ValueError("VmecBoozerMap currently requires stellarator symmetry")
        s, m, n = map(np.asarray, (booz.s_in, booz.xm_nyq, booz.xn_nyq))
        u, v = map(np.asarray, (booz.bsubumnc, booz.bsubvmnc))
        w = np.where(m[:, None] != 0, u/np.where(m[:, None] != 0, m[:, None], 1),
                     np.where(n[:, None] != 0, -v/np.where(n[:, None] != 0, n[:, None], 1), 0))
        xm, xn = map(np.asarray, (booz.xm, booz.xn))
        r = np.sqrt(s)

        def spline(table, modes):
            powers = np.minimum(modes, 2+modes % 2)
            return _spline(r, (np.asarray(table)/r[None, :]**powers[:, None]).T)

        knots, lam = spline(booz.lmns, xm)
        _, wc = spline(w, m)
        zero = (m == 0) & (n == 0)
        profiles = np.stack([np.asarray(booz.iota), v[zero][0], u[zero][0]], axis=1)
        sk, pc = _spline(s, profiles)
        return cls(knots, lam, wc, jnp.asarray(xm), jnp.asarray(xn),
                   jnp.asarray(m), jnp.asarray(n), sk, pc)

    def __call__(self, point):
        s, theta, phi = point
        r = jnp.sqrt(s)

        def series(coef, m, n):
            values, _ = _evaluate(self.r_knots, coef, r)
            return jnp.sum(values*r**jnp.minimum(m, 2+m % 2)*jnp.sin(m*theta-n*phi))

        lam = series(self.lambda_coef, self.xm, self.xn)
        w = series(self.w_coef, self.xm_nyq, self.xn_nyq)
        (iota, G, I), _ = _evaluate(self.s_knots, self.profile_coef, s)
        nu = (w-I*lam)/(G+iota*I)
        return jnp.array([s, theta+lam+iota*nu, phi+nu])

    def inverse(self, point):
        """Boozer -> VMEC birth coordinates; verify the residual before tracing."""
        def step(_, x):
            residual = self(x)[1:]-point[1:]
            jac = jax.jacfwd(self)(x)[1:, 1:]
            a, b, c, d = jac.ravel()
            correction = jnp.array([d*residual[0]-b*residual[1],
                                    a*residual[1]-c*residual[0]])/(a*d-b*c)
            return x.at[1:].add(-correction)

        return jax.lax.fori_loop(0, 12, step, jnp.asarray(point))


class MappedBoozerPerturbation(GuidingCenterPerturbation):
    """Evaluate an existing Boozer wave through an explicit coordinate map.

    coordinate_map(point) must return (s,theta_B,zeta_B) and be JAX
    differentiable with respect to point. Spatial derivatives include its
    full chain rule. VMEC angles must not be silently identified with Boozer
    angles. Computing a VMEC-to-Boozer map is separate from this adapter.
    Singular potentials transfer their inner cutoff only through VmecBoozerMap,
    which preserves s. Arbitrary maps must use smooth potentials.
    """

    background: eqx.Module
    perturbation: BoozerPerturbation
    coordinate_map: Callable

    def __init__(self, background, perturbation, coordinate_map):
        if not isinstance(perturbation, BoozerPerturbation):
            raise TypeError("perturbation must be a BoozerPerturbation")
        if perturbation.axis_stop_threshold() is not None and not isinstance(coordinate_map, VmecBoozerMap):
            raise ValueError("Mapped potentials need a smooth mode or an explicitly handled inner boundary")
        if not callable(coordinate_map):
            raise TypeError("coordinate_map must be callable")
        self.background, self.perturbation = background, perturbation
        self.coordinate_map = coordinate_map if isinstance(coordinate_map, eqx.Module) else eqx.Partial(coordinate_map)

    def axis_stop_threshold(self):
        return self.perturbation.axis_stop_threshold()

    def potentials(self, field, point, t):
        s, theta, zeta = self.coordinate_map(point)
        xyz = jnp.array([jnp.sqrt(s)*jnp.cos(theta), jnp.sqrt(s)*jnp.sin(theta), zeta])
        return self.perturbation.potentials(self.background, xyz, t)
