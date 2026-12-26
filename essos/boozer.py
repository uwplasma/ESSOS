"""Fixed-step Boozer guiding-centre tracing (White, 2014).

B = G grad(zeta) + I grad(theta) + K grad(psi); the finite-beta K is an optional
second spectrum (``BoozerField.K``; None means K = 0).
Interpolate the ``|B|`` spectrum in sqrt(s), with m>=1 coefficients divided by
sqrt(s) for axis regularity; interpolate iota, G and I in s. Inside the first
surface r1 each harmonic is two cubic pieces that join the spline at r1 in
value, slope and curvature and start at the axis value and slope of
x^m (C0 + C1 x^2 + C2 x^4), x = r/r1, matched to the spline at r1: the form of
an analytic ``|B|`` at the axis (Landreman & Sengupta, 2019, eqs. 2.10-2.12). On
the axis m = 0 has no slope and m >= 2 no value, so ``|B|`` is C1 there; the angle
table and the mode sum cover r < r1 at no extra cost. Explicit RK runs in
sqrt(s)*(cos(theta), sin(theta)). LCFS crossings are lost; nonfinite steps
are failed. Optional first-order collision kicks apply pitch scattering,
slowing down and energy diffusion (Boozer & Kuo-Petravic, 1981).
"""

from __future__ import annotations

import dataclasses
import inspect
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from solvax import cubic_spline, cubic_spline_coefficients, piecewise_cubic_evaluate
from solvax.ode import DOPRI5_4, DOPRI8_7, RK4_2, erk_step

from essos.background_species import nu_D_ab, nu_par_ab, d_nu_par_ab, nu_s_ab, JOULE_PER_EV, gamma_ab, dlog_coulomb_dv
from essos.collisions import _shapes as _maxwellian_shapes
from essos.perturbations import BoozerPerturbation

jax.config.update("jax_enable_x64", True)


@jax.jit  # compiled once per (knots, data) shape: an eager fit dispatches every operation
def _spline(x, y):
    sp = cubic_spline(jnp.asarray(x, float), jnp.asarray(y, float))
    return sp.x, cubic_spline_coefficients(sp)  # (4, nint, ...), cubic first


TABLE_MODES = 48  # below about 48 modes the direct sum is cheaper than the table


class BoozerField(eqx.Module):
    """``|B|`` spectrum and ``iota, G, I`` profiles in Boozer coordinates."""

    r_knots: jax.Array
    b_coef: jax.Array  # (4, nint, modes)
    s_knots: jax.Array
    profile_coef: jax.Array  # (4, nint, 3): iota, G, I
    xm: jax.Array
    xn: jax.Array
    psi0: float
    nfp: int = eqx.field(static=True)
    sine_coef: jax.Array | None = None
    table: jax.Array | None = None  # theta row 0: m=0; remaining rows: m>0
    K: BoozerField | None = None  # spectrum of K = B . dr/dpsi; None means K = 0

    @classmethod
    def from_booz(cls, s, bmnc, xm, xn, iota, G, I, *, dpsi_ds, nfp, mode_tolerance=1e-6, bmns=None,
                  angle_grid=6, signgs=-1, k=None):
        """``from_arrays`` after dropping small modes, with an optional angle table.

        Modes whose amplitude never exceeds ``mode_tolerance`` times the largest
        amplitude are dropped. With ``angle_grid`` (default 6 points per shortest wavelength, or a
        ``(ntheta, nzeta)`` pair) the spectrum is summed once on a uniform grid in
        ``theta`` and one field period of ``zeta``, and evaluated by periodic
        quintic B-splines in the angles with continuous radial splines. A step
        then costs the same for any number of modes; a scalar ``angle_grid`` is
        used only above ``TABLE_MODES`` modes, below which the sum is cheaper. ``angle_grid=None``, or a
        toroidal mode number that is not a multiple of ``nfp``, sums the modes at
        every evaluation. Mode selection and the table need host arrays. ``k = (kmnc, kmns)`` from
        :func:`k_harmonics` becomes the field ``K``, built the same way.
        """
        if k is not None and any(np.any(x) for x in k):
            options = dict(dpsi_ds=dpsi_ds, nfp=nfp, mode_tolerance=mode_tolerance, angle_grid=angle_grid, signgs=signgs)
            K = cls.from_booz(s, k[0], xm, xn, iota, G, I, bmns=k[1], **options)
            return dataclasses.replace(cls.from_booz(s, bmnc, xm, xn, iota, G, I, bmns=bmns, **options), K=K)
        bmnc = np.asarray(bmnc, float)
        xm = np.asarray(xm, int)
        sine = None if bmns is None else np.asarray(bmns, float)
        if sine is not None and (sine.shape != bmnc.shape or not np.isfinite(sine).all()):
            raise ValueError("bmns must be finite and have the same shape as bmnc")
        amplitude = (np.abs(bmnc) if sine is None else np.hypot(bmnc, sine)).max(axis=1)
        keep = amplitude > mode_tolerance * amplitude.max()
        xm, xn = xm[keep], np.asarray(xn, int)[keep]
        sine = sine[keep] if sine is not None and np.any(sine[keep]) else None
        field = cls.from_arrays(s, bmnc[keep], xm, xn, iota, G, I, dpsi_ds=dpsi_ds, nfp=nfp, bmns=sine, signgs=signgs)
        if (angle_grid is None or not np.all(xn % int(nfp) == 0)
                or not (np.ndim(angle_grid) or xm.size > TABLE_MODES)):
            return field
        nt, nz = ((max(16, angle_grid * int(np.abs(xm).max())),
                   max(16, angle_grid * int(np.abs(xn).max()) // int(nfp)))
                  if np.ndim(angle_grid) == 0 else map(int, angle_grid))
        table = _angle_table(np.asarray(field.b_coef), None if sine is None else np.asarray(field.sine_coef),
                             xm, xn, int(nfp), nt, nz)
        return dataclasses.replace(field, table=table)

    @classmethod
    def from_arrays(cls, s, bmnc, xm, xn, iota, G, I, *, dpsi_ds, nfp, bmns=None, signgs=-1, k=None):
        """Build from half-mesh Boozer tables, differentiable in every array and in ``dpsi_ds``.

        ``bmnc`` and optional ``bmns`` are ``(modes, len(s))``; ``xn`` includes the
        ``nfp`` factor. ``dpsi_ds`` is the signed flux factor ``Phi_edge / (2 pi)``
        in Wb/rad. With ``B = c (grad s x grad theta + iota grad zeta x grad s)``,
        the flux through a ``zeta`` section is ``dPhi/ds = 2 pi B^zeta sqrt(g) =
        2 pi c`` along ``e_s x e_theta = sqrt(g) grad zeta``; VMEC and
        ``booz_xform`` orient it by the sign ``signgs`` of ``sqrt(g)`` (VMEC's
        ``phips = signgs phi' / 2 pi``), so ``c = signgs * dpsi_ds``. The tracer's
        ``psi0`` is ``c``: its radial drift at ``I = 0`` is
        ``-mu (dB/dtheta) / (q c)``. ``signgs = -1`` (left-handed, every VMEC file
        in use) gives ``psi0 = -dpsi_ds``.

        No mode is dropped and no angle table is built, so ``|B|`` is the mode
        sum: in the QA reactor field a right-hand side costs about 2 times that of
        the tabulated ``from_booz_xform`` field at 128 modes and 8 times at 512. Use ``from_arrays`` to differentiate
        through the tables, and ``from_booz`` or ``from_booz_xform`` to trace at
        fixed geometry. ``k = (kmnc, kmns)`` gives ``K`` the same way.
        """
        if signgs not in (-1, 1):
            raise ValueError("signgs must be -1 or 1")
        s, bmnc = jnp.asarray(s, float), jnp.asarray(bmnc, float)
        xm, xn = np.asarray(xm, int), np.asarray(xn, int)
        if s.ndim != 1 or s.size < 2 or bmnc.shape != (xm.size, s.size) or xn.shape != xm.shape:
            raise ValueError("bmnc must have shape (modes, len(s)) with len(s) >= 2, and xn the shape of xm")
        if any(jnp.shape(p) != s.shape for p in (iota, G, I)) or (bmns is not None and jnp.shape(bmns) != bmnc.shape):
            raise ValueError("iota, G and I need the shape of s, and bmns the shape of bmnc")
        s = eqx.error_if(s, ~jnp.all(jnp.isfinite(s)) | (s[0] <= 0) | jnp.any(jnp.diff(s) <= 0),
                         "s must be finite, positive and strictly increasing")
        r = jnp.sqrt(s)

        def coefficients(table):
            return _axis_pieces(*_spline(r, jnp.where(xm[:, None] > 0, jnp.asarray(table, float) / r, table).T), xm)

        profiles = jnp.stack(jnp.broadcast_arrays(*(jnp.asarray(p, float) for p in (iota, G, I))), axis=1)
        # Axis row: iota and G extrapolated linearly, I(0) = 0, as in ``from_booz``.
        axis = (profiles[0] - s[0] * (profiles[1] - profiles[0]) / (s[1] - s[0])).at[2].set(0.0)
        s_knots, profile_coef = _spline(jnp.concatenate((jnp.zeros(1), s)), jnp.vstack((axis, profiles)))
        r_knots, b_coef = coefficients(bmnc)
        sine_coef = None if bmns is None else coefficients(bmns)[1]
        K = None if k is None else cls.from_arrays(s, k[0], xm, xn, iota, G, I, dpsi_ds=dpsi_ds, nfp=nfp, bmns=k[1],
                                                   signgs=signgs)
        return cls(r_knots, b_coef, s_knots, profile_coef, jnp.asarray(xm), jnp.asarray(xn), signgs * dpsi_ds,
                   int(nfp), sine_coef, None, K)

    @classmethod
    def from_booz_xform(cls, booz, *, dpsi_ds, mode_tolerance=1e-6, angle_grid=6, signgs=-1, with_K=False):
        """Build from a ``Booz_xform`` that has read a wout; ``dpsi_ds`` and ``signgs`` as in ``from_arrays``.

        If no transform is available, evaluate it in one jitted batch across
        all surfaces, with ``magnetic_only`` when ``booz_xform_jax`` offers it.
        ``with_K`` adds the finite-beta ``K`` of :func:`k_harmonics`, which needs ``booz.run()``.
        """
        if with_K and getattr(booz, "bmnc_b", None) is None:
            booz.run()
        if getattr(booz, "bmnc_b", None) is None:
            options = {"magnetic_only": True} if "magnetic_only" in inspect.signature(booz.run_jax).parameters else {}
            out = booz.run_jax(**options)
            sine = np.asarray(out["bmns_b"]).T if booz.asym else None
            surfaces = slice(None) if booz.compute_surfs is None else list(booz.compute_surfs)
            return cls.from_booz(np.asarray(booz.s_in)[surfaces], np.asarray(out["bmnc_b"]).T,
                                 out["ixm_b"], out["ixn_b"], out["iota_b"], out["bvco_b"], out["buco_b"],
                                 dpsi_ds=dpsi_ds, nfp=int(booz.nfp), mode_tolerance=mode_tolerance, bmns=sine,
                                 angle_grid=angle_grid, signgs=signgs)
        sine = getattr(booz, "bmns_b", None)
        if bool(getattr(booz, "asym", False)) and sine is None:
            raise ValueError("Asymmetric Boozer transform requires bmns_b")
        return cls.from_booz(booz.s_b, booz.bmnc_b, booz.xm_b, booz.xn_b, booz.iota,
                             booz.Boozer_G, booz.Boozer_I, dpsi_ds=dpsi_ds, nfp=int(booz.nfp),
                             mode_tolerance=mode_tolerance, bmns=sine, angle_grid=angle_grid, signgs=signgs,
                             k=k_harmonics(booz, signgs * dpsi_ds) if with_K else None)

    def profiles(self, s):
        """``(iota, G, I)`` and their ``s`` derivatives."""
        return piecewise_cubic_evaluate(self.s_knots, self.profile_coef, s, derivative=(0, 1))

    def modB_derivatives(self, r, theta, zeta):
        """``|B|``, ``d|B|/dr``, ``(d|B|/dtheta)/r`` and ``d|B|/dzeta``."""
        if self.table is not None:
            return _table_derivatives(self.r_knots, self.table, self.nfp, r, theta, zeta)
        a, da = piecewise_cubic_evaluate(self.r_knots, self.b_coef, r, derivative=(0, 1))
        phase = self.xm * theta - self.xn * zeta
        c, s = jnp.cos(phase), jnp.sin(phase)
        has_m = self.xm > 0
        f = jnp.where(has_m, r * a, a)
        df = jnp.where(has_m, a + r * da, da)
        values = (jnp.sum(f * c), jnp.sum(df * c), -jnp.sum(self.xm * a * s),
                  jnp.sum(self.xn * f * s))
        if self.sine_coef is not None:
            a, da = piecewise_cubic_evaluate(self.r_knots, self.sine_coef, r, derivative=(0, 1))
            f = jnp.where(has_m, r * a, a)
            df = jnp.where(has_m, a + r * da, da)
            values = tuple(x + y for x, y in zip(values, (
                jnp.sum(f * s), jnp.sum(df * s), jnp.sum(self.xm * a * c),
                -jnp.sum(self.xn * f * c))))
        return values

    def modB(self, s, theta, zeta):
        return self.modB_derivatives(jnp.sqrt(s), theta, zeta)[0]


def k_harmonics(booz, psi0):
    """Harmonics ``(kmnc, kmns)`` of ``K = B . dr/dpsi`` on the surfaces of a run ``booz``, ``psi = psi0 s``.

    ``K = (g_{psi zeta} + iota g_{psi theta}) / sqrt(g)`` with ``sqrt(g) = (G + iota I) / B^2`` and
    positions ``(R, zeta - nu, Z)``; ``d/ds`` of each
    harmonic divided by ``sqrt(s)^min(m, 1)`` is a cubic spline in ``sqrt(s)``.
    """
    from scipy.interpolate import CubicSpline

    xm, xn, nfp = np.asarray(booz.xm_b, int), np.asarray(booz.xn_b, float), int(booz.nfp)
    s, G, I, iota = (np.asarray(x, float) for x in (booz.s_b, booz.Boozer_G, booz.Boozer_I, booz.iota))
    rad, zero = np.sqrt(s), np.zeros((xm.size, s.size))
    harm = {n + p: zero if np.ndim(getattr(booz, n + p, None)) != 2 else np.asarray(getattr(booz, n + p), float)
            for n in ("b", "r", "z", "nu") for p in ("mnc_b", "mns_b")}
    p = np.minimum(xm, 1)[:, None]  # dividing by sqrt(s)^m amplifies high-m noise; m <= 1 is enough
    dharm = {n: (p * x / rad + rad**p * CubicSpline(rad, (x / rad**p).T)(rad, 1).T) / (2 * rad)
             for n, x in harm.items()}
    nt, nz = 2 * (2 * xm.max() + 1), 2 * (2 * int(abs(xn).max()) // nfp + 1)
    angle = (xm[:, None, None] * np.linspace(0, 2 * np.pi, nt, endpoint=False)[:, None]
             - xn[:, None, None] * np.linspace(0, 2 * np.pi / nfp, nz, endpoint=False)).reshape(xm.size, -1)
    cos, sin = np.cos(angle), np.sin(angle)

    def total(name, i, h=harm):  # the series, d/dtheta and d/dzeta
        c, s_ = h[name + "mnc_b"][:, i], h[name + "mns_b"][:, i]
        return c @ cos + s_ @ sin, (s_ * xm) @ cos - (c * xm) @ sin, (c * xn) @ sin - (s_ * xn) @ cos

    kc, ks = zero.copy(), zero.copy()
    for i in range(s.size):
        (R, Rt, Rz), (_, Zt, Zz), (_, nut, nuz) = (total(n, i) for n in ("r", "z", "nu"))
        Rs, Zs, nus = (total(n, i, dharm)[0] for n in ("r", "z", "nu"))
        g_theta = Rs * Rt + R**2 * nus * nut + Zs * Zt
        g_zeta = Rs * Rz - R**2 * nus * (1 - nuz) + Zs * Zz
        K = (g_zeta + iota[i] * g_theta) * total("b", i)[0] ** 2 / (G[i] + iota[i] * I[i])
        kc[:, i], ks[:, i] = cos @ K, sin @ K
    weight = np.where((xm == 0) & (xn == 0), 0.5, 1.0)[:, None] * 2 / (nt * nz)
    return kc * weight / psi0 * bool(getattr(booz, "asym", False)), ks * weight / psi0


AXIS_PIECES = 2  # cubic pieces on [0, r1]
# Cubics on [0, 1/2] and [1/2, 1], highest power first, from the axis value and slope and the value, slope and
# half curvature at 1; rows: axis conditions, C2 joint at 1/2, conditions at 1.
_AXIS_PIECE_MAP = np.linalg.solve(np.array(
    [[0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0],
     [1 / 8, 1 / 4, 1 / 2, 1, 0, 0, 0, -1], [3 / 4, 1, 1, 0, 0, 0, -1, 0], [3 / 2, 1, 0, 0, 0, -1, 0, 0],
     [0, 0, 0, 0, 1 / 8, 1 / 4, 1 / 2, 1], [0, 0, 0, 0, 3 / 4, 1, 1, 0], [0, 0, 0, 0, 3 / 2, 1, 0, 0]]),
    np.eye(8)[:, [0, 1, 5, 6, 7]])


def _axis_pieces(knots, coef, xm):
    """Prepend to a radial spline two cubic pieces on ``[0, r1]`` that start at the axis value and slope of
    x^m (C0 + C1 x^2 + C2 x^4), x = r / r1, and join the spline at r1 in value, slope and curvature.

    ``coef`` is ``(4, pieces, modes)``, highest power first, of each harmonic divided by r for m > 0; the C_k match
    it at r1 in value, r1 d/dr and r1^2 d^2/dr^2. At the axis m = 0 has no slope and m >= 2 no value.
    """
    r1, (a, da, d2a) = knots[0], (coef[3, 0], coef[2, 0], 2 * coef[1, 0])
    has_m = xm > 0
    target = jnp.stack([jnp.where(has_m, r1 * a, a), r1 * jnp.where(has_m, a + r1 * da, da),
                        r1**2 * jnp.where(has_m, 2 * da + r1 * d2a, d2a)], -1)
    e = xm[:, None] + 2 * np.arange(3)  # exponents of x; rows: value, first, second derivative at x = 1
    c0 = jnp.linalg.solve(np.stack([np.ones_like(e), e, e * (e - 1)], 1).astype(float), target[..., None])[:, 0, 0]
    # In units of r1: B_0 or B_1 / r on the axis, slope of B_2 / r there, and the spline's value, slope, curvature / 2.
    ends = jnp.stack([jnp.where(xm == 0, c0, jnp.where(xm == 1, c0 / r1, 0.0)), jnp.where(xm == 2, c0 / r1, 0.0),
                      a, r1 * da, r1**2 * d2a / 2])
    pieces = (_AXIS_PIECE_MAP @ ends).reshape(2, 4, -1) / r1**np.arange(3, -1, -1)[:, None]
    return jnp.concatenate([r1 * jnp.array([0.0, 0.5]), knots]), jnp.concatenate([pieces.swapaxes(0, 1), coef], 1)


DEGREE = 5  # angular B-spline degree: cubic (C2) breaks Dopri8's order at the cell edges


def _angle_table(b_coef, sine_coef, xm, xn, nfp, nt, nz):
    """Periodic B-spline coefficients in the angles of the radial spline
    coefficients, split into ``m = 0`` and ``m > 0`` (still divided by ``r``)."""
    from scipy.ndimage import spline_filter1d

    phase = (xm[:, None, None] * np.linspace(0, 2 * np.pi, nt, endpoint=False)[:, None]
             - xn[:, None, None] * np.linspace(0, 2 * np.pi / nfp, nz, endpoint=False))
    basis = np.cos(phase)
    coef = np.moveaxis(b_coef, 0, -1)
    if sine_coef is not None:
        basis = np.concatenate([basis, np.sin(phase)])
        coef = np.concatenate([coef, np.moveaxis(sine_coef, 0, -1)], axis=1)
    m0 = np.concatenate([xm == 0] * (len(basis) // len(xm)))
    table = np.stack([np.moveaxis(np.moveaxis(coef[:, sel], 1, 2) @ basis[sel].reshape(sel.sum(), nt * nz), 1, 2)
                      .reshape(len(coef), nt, nz, 4) for sel in (m0, ~m0)], -2)
    for axis in (1, 2):
        table = spline_filter1d(table, DEGREE, axis=axis, mode="grid-wrap")
    pad = ((DEGREE - 1) // 2, (DEGREE + 1) // 2)
    # Keep radial pieces continuous; float32 rounding introduces knot jumps.
    table = np.pad(table, ((0, 0), pad, pad, (0, 0), (0, 0)), mode="wrap")
    return jnp.asarray(np.concatenate([table[:, :1, :, 0], table[:, :, :, 1]], axis=1))


def _bspline_matrix():
    """Rows: power coefficients in ``t`` of the B-spline weights on one cell."""
    from scipy.interpolate import BSpline

    beta = BSpline.basis_element(np.arange(DEGREE + 2) - (DEGREE + 1) / 2, extrapolate=False)
    t = np.linspace(0, 1, DEGREE + 1, endpoint=False) + 0.5 / (DEGREE + 1)
    return np.array([np.polyfit(t, beta(t - o), DEGREE) for o in range(-(DEGREE - 1) // 2, (DEGREE + 3) // 2)])


_WEIGHTS = _bspline_matrix()


def _bspline(t):
    """Uniform B-spline weights and their derivatives at offset ``t`` in a cell."""
    powers = t ** np.arange(DEGREE, -1, -1)
    return _WEIGHTS @ powers, (_WEIGHTS[:, :-1] * np.arange(DEGREE, 0, -1)) @ powers[1:]


def _table_derivatives(knots, table, nfp, r, theta, zeta):
    k = jnp.clip(jnp.searchsorted(knots, r, side="right", method="compare_all") - 1, 0, knots.size - 2)
    d = r - knots[k]
    n = jnp.array(table.shape[1:3]) - jnp.array([DEGREE + 1, DEGREE])
    h = jnp.array([2 * np.pi, 2 * np.pi / nfp]) / n
    x = jnp.mod(jnp.stack([theta, zeta]), n * h) / h
    i = jnp.minimum(jnp.floor(x), n - 1).astype(k.dtype)
    (wt, dt), (wz, dz) = _bspline(x[0] - i[0]), _bspline(x[1] - i[1])
    m0 = jax.lax.dynamic_slice(table, (k, 0*k, i[1], 0*k),
                               (1, 1, DEGREE+1, 4))[0, 0].astype(d.dtype)
    mp = jax.lax.dynamic_slice(table, (k, i[0]+1, i[1], 0*k),
                               (1, DEGREE+1, DEGREE+1, 4))[0].astype(d.dtype)
    one = jnp.ones_like(d)
    powers, deriv = jnp.stack([d**3, d**2, d, one]), jnp.stack([3*d**2, 2*d, one, 0*d])
    a, b = m0 @ powers, mp @ powers
    v0, v1 = wz @ a, wt @ (b @ wz)
    vr0, vr1 = wz @ (m0 @ deriv), wt @ ((mp @ deriv) @ wz)
    vt = dt @ (b @ wz) / h[0]
    vz0, vz1 = dz @ a / h[1], wt @ (b @ dz) / h[1]
    return v0 + r*v1, vr0 + v1 + r*vr1, vt, vz0 + r*vz1



def _chart(y):
    u, w = y[0], y[1]
    s = u * u + w * w
    # sqrt and arctan2 have no derivative at the origin: their forward-mode tangents there were NaN.
    off = s > 0
    safe = jnp.sqrt(jnp.where(off, s, 1.0))
    r = jnp.where(off, safe, 0.0)
    cos_t, sin_t = jnp.where(off, u / safe, 1.0), jnp.where(off, w / safe, 0.0)
    return s, r, jnp.arctan2(jnp.where(off, w, 0.0), jnp.where(off, u, 1.0)), cos_t, sin_t, safe


def guiding_center_rhs(field, y, mu, mass, charge, *, t=0., perturbation=None):
    """Time derivative of ``(u, w, zeta, v_par)``; ``mu = v_perp^2 / (2 |B|)``.

    A prescribed ``perturbation`` adds q alpha B0 to the guiding-centre one-form and q Phi to the Hamiltonian
    (Paul et al., 2023, Eq. 8), at time ``t``. ``|B0|`` and ``mu`` keep their reduced shear-Alfven meaning and the
    kinetic energy changes. The equations assume ``K = 0``.
    """
    s, r, theta, cos_t, sin_t, safe = _chart(y)
    zeta, vpar = y[2], y[3]
    B, dB_dr, dB_dtheta_r, dB_dzeta = field.modB_derivatives(r, theta, zeta)
    (iota, G, I), (_, dG_ds, dI_ds) = field.profiles(s)
    psi0 = field.psi0
    I_r = jnp.where(r > 0, I / safe, 0.0)
    fak1 = mass * (vpar * vpar / B + mu)
    C = -charge * iota + mass * vpar * dG_ds / (psi0 * B)
    F = charge + mass * vpar * dI_ds / (psi0 * B)
    k_field = getattr(field, "K", None)  # duck-typed fields have no K
    if perturbation is not None:
        if k_field is not None:
            raise ValueError("a perturbation needs a Boozer field with K = 0")
        (alpha, _), (da, dp) = perturbation.derivatives(field, y[:3], t)
        # alpha B0 adds q alpha to the coefficient m v_par / B of the covariant field.
        C += charge * alpha * dG_ds / psi0
        F += charge * alpha * dI_ds / psi0
    if k_field is not None:  # K, dK/dtheta, dK/dzeta; dK/dpsi cancels (White & Zakharov 2003, SIMSOPT)
        K, _, dK_dtheta_r, dK_dzeta = k_field.modB_derivatives(r, theta, zeta)
        C, F = C - mass * vpar * dK_dzeta / B, F - mass * vpar * r * dK_dtheta_r / B
    theta_num = G * dB_dr / (2 * psi0) * fak1 - r * C * vpar * B
    zeta_num = F * vpar * B - dB_dr * I_r / (2 * psi0) * fak1
    if k_field is not None:
        theta_num, zeta_num = theta_num - r * K * fak1 * dB_dzeta, zeta_num + K * fak1 * r * dB_dtheta_r
    D_iota = F * G - C * I
    # ds/dt / (2 r), r dtheta/dt and dzeta/dt, all regular on the axis.
    sdot_2r = (I_r * dB_dzeta - G * dB_dtheta_r) * fak1 / (2 * D_iota * psi0)
    r_thetadot = theta_num / D_iota
    zetadot = zeta_num / D_iota
    vpardot = (C * r * dB_dtheta_r - F * dB_dzeta) * mu * B / D_iota
    if perturbation is not None:
        # Gradients as (d/dr, (d/dtheta) / r, d/dzeta), regular on the axis.
        rotate = lambda d: jnp.array([cos_t * d[0] + sin_t * d[1], -sin_t * d[0] + cos_t * d[1], d[2]])
        grad_alpha, grad_phi = rotate(da), rotate(dp)
        force = charge * (grad_phi - vpar * B * grad_alpha)
        sdot_2r += (I_r * force[2] - G * force[1]) / (2 * D_iota * psi0)
        r_thetadot += G * force[0] / (2 * D_iota * psi0)
        zetadot -= I_r * force[0] / (2 * D_iota * psi0)
        # What remains of the parallel force, with k = m v_par / B + q alpha and h = m mu B + q Phi;
        # -q D_iota dalpha/dt is the inductive electric force.
        gradB = jnp.array([dB_dr, dB_dtheta_r, dB_dzeta])
        dk = -mass * vpar / B**2 * gradB + charge * grad_alpha
        dh = mass * mu * gradB + charge * grad_phi
        cross = 0.5 * (dk[0] * (G * dh[1] - I_r * dh[2]) - (G * dk[1] - I_r * dk[2]) * dh[0])
        vpardot += B / (mass * D_iota) * (charge * (C * r * grad_phi[1] - F * grad_phi[2] - D_iota * da[3])
                                          + cross / psi0)
    return jnp.array([cos_t * sdot_2r - sin_t * r_thetadot,
                      sin_t * sdot_2r + cos_t * r_thetadot, zetadot, vpardot])


def _collision_rates(species, mass, charge, v, point):
    idx = species.species_indeces

    def total(nu):
        return jnp.sum(jax.vmap(nu, in_axes=(None, None, 0, None, None, None))(
            mass, charge, idx, v, point, species))

    return total(nu_D_ab), total(nu_s_ab), total(nu_par_ab), total(d_nu_par_ab)


def _collisional_step_limit(species, mass, charge, v, point):
    """Longest step h with nu h <= MAX_COLLISIONAL_STEP, nu the largest of nu_D, nu_s and nu_par at speed ``v``."""
    return MAX_COLLISIONAL_STEP / jnp.max(jnp.abs(jnp.array(_collision_rates(species, mass, charge, v, point)[:3])))


def _kick_coefficients(species, mass, charge, v, point):
    """``D = v^2 nu_par/2``, ``dD/dv``, ``nu_s`` and ``v^2 nu_D``, summed over the species and finite at ``v = 0``.

    With ``x = v/v_tb``, ``t = x^2`` and the shapes ``c = G(x)/x`` and ``e = erf(x)/x`` of ``essos.collisions``:
    ``D = gamma n c/v_tb``, ``nu_s = gamma n m c/(T_b v_tb)``, ``v^2 nu_D = gamma n (e - c)/v_tb`` and
    ``dD/dv = 2 v dD/ds`` with ``s = v^2``. The rates of ``background_species`` divide ``G(x)`` by ``v^3``.
    """
    moving = jnp.asarray(v) > 0
    v_safe = jnp.where(moving, v, 1.0)

    def one(b):
        n, vtb, mb = species.get_density(b, point), species.get_v_thermal(b, point), species.mass[b]
        t = v * v / vtb**2
        (c, e, _), (dc, _, _) = jax.jvp(_maxwellian_shapes, (t,), (jnp.ones_like(t),))
        gamma_n = gamma_ab(mass, charge, b, v, point, species) * n
        dlog_ds = jnp.where(moving, dlog_coulomb_dv(mass, charge, b, v, point, species) / (2 * v_safe), 0.0)
        D = gamma_n * c / vtb
        coulomb = (D, 2 * v * (D * dlog_ds + gamma_n * dc / vtb**3), gamma_n * mass * c / (mb * vtb**3 / 2),
                   gamma_n * (e - c) / vtb)
        if not getattr(species, "has_neutrals", False):
            return coulomb
        # A neutral gas: its own rates at v, D = v^2 nu_par/2 and dD/dv = v nu_par + v^2 dnu_par/dv / 2.
        rate = lambda f: f(mass, charge, b, v_safe, point, species)
        n_s, n_D, n_par, dn_par = rate(nu_s_ab), rate(nu_D_ab), rate(nu_par_ab), rate(d_nu_par_ab)
        gas = 0.5 * v * v * n_par, v * n_par + 0.5 * v * v * dn_par, n_s, v * v * n_D
        return tuple(jnp.where(species.charge[b] == 0, g, c_) for g, c_ in zip(gas, coulomb))

    return tuple(jnp.sum(x) for x in jax.vmap(one)(species.species_indeces))


def _root(x):
    """sqrt(x) for x >= 0, with derivative 0 at x = 0 instead of an infinite one."""
    return jnp.where(x > 0, jnp.sqrt(jnp.where(x > 0, x, 1.0)), 0.0)


def _langevin(kappa):
    """L(kappa) = coth(kappa) - 1/kappa, the mean cosine of a von Mises-Fisher direction on the sphere, and dL/dkappa."""
    small = kappa < 1e-2
    k = jnp.where(small, 1.0, kappa)
    t, d = jnp.exp(-2 * k), -jnp.expm1(-2 * k)  # coth = (1 + t)/d and 1/sinh^2 = 4 t/d^2 do not overflow
    direct = (1 + t) / d - 1 / k, 1 / k**2 - 4 * t / d**2
    q = kappa * kappa
    series = kappa * (1 / 3 - q / 45 + 2 * q * q / 945), 1 / 3 - q / 15 + 2 * q * q / 189
    return tuple(jnp.where(small, b, a) for a, b in zip(direct, series))


def _pitch_concentration(s):
    """kappa with L(kappa) = exp(-s): Cohen's Pade start and Newton steps."""
    y, one_minus_y = jnp.exp(-s), -jnp.expm1(-s)
    kappa = y * (3 - y * y) / (one_minus_y * (1 + y))
    for _ in range(6):
        value, slope = _langevin(kappa)
        kappa = jnp.maximum(kappa - (value - y) / slope, 0.5 * kappa)
    return kappa


def collision_kick(species, mass, charge, v, pitch, point, dt, noise):
    """One step of the Lorentz and energy-scattering operator; ``noise`` holds five standard normals.

    The speed obeys ``dv = (-nu_s v + v^-2 d(v^2 D)/dv) dt + sqrt(2 D) dW`` with ``D = v^2 nu_par / 2``, that is
    ``du = (-2 nu_s v^2 + 6 D + 2 v dD/dv) dt + 2 v sqrt(2 D) dW`` for ``u = v^2``. The step moves the velocity
    by ``(-nu_s v + dD/dv) dt`` along itself plus an isotropic Gaussian of variance ``2 D dt`` per direction:
    ``u = (v + (-nu_s v + dD/dv) dt + sqrt(2 D dt) xi_0)^2 + 2 D dt (xi_2^2 + xi_3^2)``. Its mean and variance
    are those of the ``u`` equation to first order in ``dt``, ``u`` is never negative, and near rest, where
    ``nu_D -> nu_par`` and collisions are isotropic diffusion, the step is exact as ``dt -> 0``. At a finite step
    it is first order: the process from rest has variance ``(T_b/m_a)(1 - exp(-2 nu_s(0) dt))`` per direction
    against the kick's ``2 D0 dt``, a relative error ``nu_s(0) dt``.

    The pitch follows the Lorentz operator ``(nu_D / 2) d/dlambda (1 - lambda^2) d/dlambda``, diffusion of the
    velocity direction on the sphere. The step turns the direction by an angle ``theta`` about a uniformly random
    azimuth ``phi = 2 pi Phi(xi_4)``, with ``w = cos(theta)`` from the von Mises-Fisher law ``p(w) ~ exp(kappa w)``
    (by inversion of its distribution, ``U = Phi(xi_1)``) and ``kappa`` such that ``<w> = exp(-nu_D dt)``. The mean
    pitch then decays as ``exp(-nu_D dt)``, the exact rate of the first Legendre mode, for any step; a uniform pitch
    stays uniform; and for small ``nu_D dt`` the mean and variance of the change are those of
    ``dlambda = -lambda nu_D dt + sqrt((1 - lambda^2) nu_D) dW``.
    """
    if jnp.shape(noise) != (5,):
        raise ValueError(f"collision_kick needs 5 standard normals, got shape {jnp.shape(noise)}")
    return _velocity_kick(species, mass, charge, v, pitch, point, dt, noise)[:2]


def _velocity_kick(species, mass, charge, v, pitch, point, dt, noise):
    """:func:`collision_kick`, also returning ``1 - pitch^2`` of the new direction without cancellation."""
    D, dD, nu_s, v2_nu_D = _kick_coefficients(species, mass, charge, v, point)
    w = v + (-nu_s * v + dD) * dt + _root(2 * D * dt) * noise[0]
    speed2 = w * w + 2 * D * dt * (noise[2] ** 2 + noise[3] ** 2)
    v_new = _root(speed2)
    scattering = v2_nu_D * dt > 0  # without deflection the direction is kept
    moving = jnp.asarray(v) > 0  # at rest nu_D dt is infinite and the new direction uniform
    s = jnp.where(moving & scattering, v2_nu_D * dt / jnp.where(moving, v, 1.0) ** 2, 1.0)
    kappa = _pitch_concentration(s)
    flat = (kappa < 1e-12) | ~moving  # the law is uniform to O(kappa): cos(theta) = 2 U - 1
    k = jnp.where(flat, 1.0, kappa)
    upper = jax.scipy.special.ndtr(-noise[1])  # 1 - U
    cos_theta = jnp.where(flat, 1 - 2 * upper, 1 + jnp.log1p(jnp.expm1(-2 * k) * upper) / k)
    cos_theta = jnp.where(scattering, jnp.clip(cos_theta, -1.0, 1.0), 1.0)
    phi = 2 * jnp.pi * jax.scipy.special.ndtr(noise[4])
    # The direction (sin, 0, pitch) turned by theta towards (-pitch cos(phi), sin(phi), sin cos(phi)) in (e_1, e_2, b)
    sin, turn = _root(1 - pitch**2), _root((1 - cos_theta) * (1 + cos_theta))
    n = jnp.array([sin * cos_theta - pitch * turn * jnp.cos(phi), turn * jnp.sin(phi),
                   pitch * cos_theta + sin * turn * jnp.cos(phi)])
    norm2 = jnp.sum(n**2)
    # _root maps a NaN to zero and an invalid deflection rate can skip scattering.
    # Keep genuine rest finite, but let the trace flag an invalid kick as failed.
    valid = (jnp.isfinite(jnp.asarray(noise)).all() & jnp.isfinite(jnp.array(
        [v, pitch, dt, D, dD, nu_s, v2_nu_D, speed2, norm2])).all() & (norm2 > 0))
    result = v_new, n[2] / jnp.sqrt(norm2), (n[0]**2 + n[1]**2) / norm2
    return tuple(jnp.where(valid, value, jnp.nan) for value in result)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BoozerTrace:
    """Result of :func:`trace_boozer` (JAX arrays in differentiable mode).

    ``states`` is ``(particles, n_save, 5)``: ``s, theta, zeta, v_par`` and the
    speed ``v``. Every saved state lies inside the plasma: after a loss it is
    held at the last interior state, and after thermalisation at that point.
    ``loss_times`` is the time at which ``s`` reaches 1, linear in ``s`` over
    the crossing step, and ``-1`` for particles that were not lost;
    ``thermalized_times`` and ``failed_times`` likewise. A failed orbit
    is frozen at its last finite state and is neither lost nor confined.
    With a prescribed wave the kinetic energy changes: ``energy_error`` is then None and
    ``kinetic_energy_change`` holds the largest ``|E_kin / E_kin0 - 1|`` of each particle. A singular mode
    stops particles at its inner boundary: ``axis_stop_times`` is the stop time, ``-1`` for the others, and
    these stops are neither losses nor failures.

    ``energy_error`` covers interior steps only. The step that crosses the
    LCFS ends outside the field tables, where ``|B|`` is an extrapolation, so
    its end point and energy error are kept apart in ``terminal_states``
    (``(particles, 5)``, as ``states``) and ``terminal_energy_error``; both are
    NaN for particles that were not lost and neither is a physical diagnostic.
    """

    times: np.ndarray
    states: np.ndarray
    loss_times: np.ndarray
    thermalized_times: np.ndarray
    energy_error: np.ndarray | None  # max |E/E0 - 1| per particle (collisionless drift only)
    failed_times: np.ndarray | None = None
    terminal_states: np.ndarray | None = None
    terminal_energy_error: np.ndarray | None = None
    kinetic_energy_change: np.ndarray | None = None
    axis_stop_times: np.ndarray | None = None

    @property
    def lost(self):
        return self.loss_times >= 0

    @property
    def failed(self):
        return (np.zeros_like(self.loss_times, dtype=bool) if self.failed_times is None
                else self.failed_times >= 0)

    @property
    def axis_stopped(self):
        return (np.zeros_like(self.loss_times, dtype=bool) if self.axis_stop_times is None
                else self.axis_stop_times >= 0)

    def energy_loss_fraction(self):
        """Share of the birth energy carried out by the lost particles, at their last interior state;
        with collisions the rest of the lost particles' energy and that of the others stays in the plasma."""
        xp = np if isinstance(self.states, np.ndarray) else jnp
        ratio = self.states[:, -1, 4] / self.states[:, 0, 4]
        fraction = xp.mean(xp.where(self.lost, ratio**2, 0.0))
        return float(fraction) if xp is np else jnp.where(jnp.any(self.failed), jnp.nan, fraction)

    def loss_fractions(self, *, include_axis=False):
        """Cumulative losses over the orbits resolved at each time: a failed orbit is neither lost nor confined.
        ``include_axis`` counts the stops at the inner boundary of a singular mode as losses too."""
        error = self.energy_error if self.kinetic_energy_change is None else self.kinetic_energy_change
        if self.failed_times is None and not (np.isfinite(error).all() and np.isfinite(self.states).all()):
            raise RuntimeError("Loss fraction is undefined when trajectories fail and failed_times is missing")
        failed = np.sort(self.failed_times[self.failed]) if self.failed_times is not None else np.zeros(0)
        times = self.loss_times[self.lost]
        if include_axis and self.axis_stop_times is not None:
            times = np.concatenate([times, self.axis_stop_times[self.axis_stopped & ~self.lost]])
        lost = np.searchsorted(np.sort(times), self.times, side="right")
        with np.errstate(invalid="ignore"):  # NaN once no orbit is resolved
            return lost / (self.loss_times.size - np.searchsorted(failed, self.times, side="right"))


def _stages(rhs, t):
    """``rhs(t, y)`` of the stages: ``rhs(y)`` if ``t`` is None (an autonomous field)."""
    return (lambda _, y: rhs(y)) if t is None else rhs


def _rk_step(rhs, y, dt, method, t=None):
    return erk_step(_stages(rhs, t), 0.0 if t is None else t, y, dt, _PAIRS[method])[0]


# attempted adaptive steps allowed per saved interval before a particle is failed
MAX_ATTEMPTS = 1_000_000
# Largest nu h of an adaptive collisional step: the collision kick has a weak error of order nu h.
MAX_COLLISIONAL_STEP = 0.02
_PAIRS = {"rk4": RK4_2, "dopri5": DOPRI5_4, "dopri8": DOPRI8_7, "adaptive": DOPRI5_4, "adaptive8": DOPRI8_7}


def _embedded_step(rhs, y, dt, scale, method, k1=None, t=None):
    """Dormand-Prince solution, its error norm (<= 1 accepts) against ``scale`` and ``rhs(y1)``, which is the first
    stage of the next step (the pair is FSAL); ``k1`` is ``rhs(y)`` if known."""
    y1, error, k_last = erk_step(_stages(rhs, t), 0.0 if t is None else t, y, dt, _PAIRS[method], k1)
    return y1, jnp.sqrt(jnp.mean((error / scale) ** 2)), k_last


def _axis_intersection(y0, y1, s_stop):
    """Whether the chord of a step in (u, w) meets the circle ``s = s_stop``, and the fraction of the step at which it first
    does. A chord crossing is found even when both ends are outside it."""
    position, change = y0[:2], y1[:2] - y0[:2]
    a, b = change @ change, position @ change
    closest = position + jnp.clip(-b / jnp.where(a > 0, a, 1.0), 0.0, 1.0) * change
    inside = position @ position <= s_stop
    hit = (s_stop > 0) & jnp.isfinite(y1).all() & (inside | ((a > 0) & (closest @ closest <= s_stop)))
    # The entry root in its stable form, for a step that starts outside and moves in.
    root = b * b - a * (position @ position - s_stop)
    denominator = -b + jnp.where(root > 0, jnp.sqrt(jnp.where(root > 0, root, 1.0)), 0.0)  # finite derivative at a miss
    fraction = (position @ position - s_stop) / jnp.where(denominator > 0, denominator, 1.0)
    return hit, jnp.where(inside, 0.0, jnp.clip(fraction, 0.0, 1.0))


@jax.jit
def _start(field, y0, mu0, valid=None, axis_stop_s=None):
    def one(y, mu, alive):
        s, r, theta, *_ = _chart(y)
        e0 = 0.5 * y[3] ** 2 + mu * field.modB_derivatives(r, theta, y[2])[0]
        first = jnp.array([s, theta, y[2], y[3], jnp.sqrt(2 * e0)])
        axis = jnp.asarray(False) if axis_stop_s is None else (axis_stop_s > 0) & (s <= axis_stop_s)
        nan = jnp.full(5, jnp.nan)
        axis &= alive
        return (y, mu, 0.0, alive & ~axis, -1.0, -1.0, jnp.where(alive, -1.0, 0.0), 0.0, e0, -1.0, 0, nan, jnp.nan,
                jnp.where(axis, 0.0, -1.0)), first

    return jax.vmap(one)(y0, mu0, jnp.ones_like(mu0, dtype=bool) if valid is None else valid)

def _advance_impl(field, dt, n_sub, mass, charge, species, thermal_cutoff,
             carry, keys, first_interval, count, method="rk4", tolerance=1e-8, perturbation=None, axis_stop_s=None):
    def one(carry, key):
        def finish(carry, y1, h):
            """Accept ``y1`` after a step of ``h``: energy, collisions, loss and failure."""
            y, mu, t, alive, t_loss, t_therm, t_fail, err, e0, h_next, k, terminal, terminal_err, t_axis = carry
            axis, fraction = (jnp.asarray(False), 1.0) if axis_stop_s is None else _axis_intersection(y, y1, axis_stop_s)
            axis &= alive
            y1 = jnp.where(axis, y + fraction * (y1 - y), y1)  # a particle that reaches the inner boundary stops there
            s0, (s1, r1, th1, *_) = _chart(y)[0], _chart(y1)
            B1 = field.modB_derivatives(r1, th1, y1[2])[0]
            e_orbit = 0.5 * y1[3] ** 2 + mu * B1
            step_err = jnp.abs(e_orbit / e0 - 1)
            exterior = jnp.array([s1, th1, y1[2], y1[3], jnp.sqrt(2 * e_orbit)])
            thermal = jnp.asarray(False)
            if species is not None:
                v = jnp.sqrt(2 * e_orbit)
                point = jnp.array([s1, th1, y1[2]])
                # The noise is a Brownian path on the clock t_j = j dt, increment j from fold_in(key, j). A step
                # that crosses ticks j0 .. j1 - 1 gets one kick of length (j1 - j0) dt with their summed noise, so
                # the noise does not depend on the orbit steps.
                j0, j1 = (jnp.floor(x / dt * (1 + 1e-12)).astype(jnp.int32) for x in (t, t + h))
                ticks = jnp.maximum(j1 - j0, 1)
                noise = jax.lax.fori_loop(j0, j1, lambda j, w: w + jax.random.normal(jax.random.fold_in(key, j), (5,)),
                                          jnp.zeros(5))
                kick = (j1 > j0) & ~axis
                v_kick, lam = collision_kick(species, mass, charge, v, y1[3] / v, point, ticks * dt,
                                             noise / jnp.sqrt(ticks))
                y1 = jnp.where(kick, y1.at[3].set(lam * v_kick), y1)
                mu1 = jnp.where(kick, v_kick * v_kick * (1 - lam * lam) / (2 * B1), mu)
                v = jnp.where(kick, v_kick, v)
                t_bulk = species.get_temperature(0, point) * JOULE_PER_EV
                thermal = (0.5 * mass * v * v < thermal_cutoff * t_bulk) & ~axis
                e0_new = jnp.where(kick, 0.5 * v * v, e0)
            else:
                mu1, e0_new = mu, e0
            finite = (jnp.isfinite(y1).all() & jnp.isfinite(mu1) &
                      jnp.isfinite(e_orbit) & jnp.isfinite(e0_new) &
                      jnp.isfinite(B1) & (B1 > 0))
            lost = alive & finite & (s1 >= 1.0)
            axis &= finite
            failed = alive & ~lost & ~finite
            t_axis = jnp.where(axis, t + fraction * h, t_axis)
            t_fail = jnp.where(failed, t + h, t_fail)
            err = jnp.where(alive & finite & ~lost, jnp.maximum(err, step_err), err)
            err = jnp.where(alive & ~finite, jnp.inf, err)
            terminal = jnp.where(lost, exterior, terminal)
            terminal_err = jnp.where(lost, step_err, terminal_err)
            therm = alive & ~lost & finite & thermal
            t_loss = jnp.where(lost, t + h * (1 - s0) / jnp.where(lost, s1 - s0, 1.0), t_loss)  # s = 1, linear in s
            t_therm = jnp.where(therm, t + h, t_therm)
            keep = alive & ~therm & finite
            y = jnp.where(keep & ~lost, y1, y)
            mu = jnp.where(keep & ~lost, mu1, mu)
            e0 = jnp.where(keep & ~lost, e0_new, e0)
            return (y, mu, t + h, keep & ~lost & ~axis, t_loss, t_therm, t_fail, err, e0, h_next, k + 1,
                    terminal, terminal_err, t_axis)

        def rhs_of(carry):
            mu = carry[1]
            return lambda t, state: guiding_center_rhs(field, state, mu, mass, charge, t=t, perturbation=perturbation)

        def fixed(carry):
            # collisional fixed steps start on a tick: snap the summed time so its roundoff never shifts the tick index
            if species is not None:
                carry = carry[:2] + (jnp.round(carry[2] / dt) * dt,) + carry[3:]
            return finish(carry, _rk_step(rhs_of(carry), carry[0], dt, method, carry[2]), dt)

        order = 8 if method == "adaptive8" else 5

        def adaptive(carry, t_end):
            """Error-controlled Dormand-Prince steps that land exactly on ``t_end``."""
            def attempt(state):
                carry, attempts, k1 = state
                y, t, h = carry[0], carry[2], carry[9]
                h_try = jnp.minimum(h, t_end - t)
                if species is not None:  # a step that crosses ticks of the collision clock ends on the last one
                    s0, _, th0, *_ = _chart(y)
                    limit = _collisional_step_limit(species, mass, charge, jnp.sqrt(2 * carry[8]), jnp.array([s0, th0, y[2]]))
                    h_try = jnp.minimum(h_try, jnp.maximum(limit, dt))
                    tick = jnp.floor((t + h_try) / dt * (1 + 1e-12))
                    h_try = jnp.where(tick > jnp.floor(t / dt * (1 + 1e-12)), tick * dt - t, h_try)
                scale = tolerance * jnp.array([1.0, 1.0, 1.0, jnp.sqrt(2 * carry[8])])
                y1, norm, k_last = _embedded_step(rhs_of(carry), y, h_try, scale, method, k1, t)
                ok = jnp.isfinite(norm) & (norm <= 1.0)
                safe = jnp.where(jnp.isfinite(norm) & (norm > 0), norm, jnp.where(ok, 0.0, 1e10))
                grow = jnp.clip(0.9 * safe ** (-1 / order), 0.1, 5.0)
                stepped = finish(carry, y1, h_try)
                carry = jax.tree.map(lambda a, b: jnp.where(ok, a, b), stepped, carry)
                h_next = h_try * grow
                if species is not None:  # a step cut back to a tick does not shrink the next one
                    h_next = jnp.where(ok & (h_try < h), jnp.maximum(h_next, h), h_next)
                # A rejected step keeps y and mu, so rhs(y) stays valid; so does the last stage of an accepted one,
                # unless a collision kick changed y.
                k1 = jnp.where(ok, k_last, k1) if species is None else None
                return carry[:9] + (h_next,) + carry[10:], attempts + 1, k1

            def busy(state):
                carry, attempts, _ = state
                # A step shrunk below 1e-12 of the interval cannot advance the orbit (a singular or non-finite
                # field rejects every step): stop and report it as failed instead of retrying MAX_ATTEMPTS times.
                return (carry[3] & (carry[2] < t_end * (1 - 1e-12)) & (attempts < MAX_ATTEMPTS)
                        & (carry[9] > 1e-12 * t_end))

            # With collisions the first stage is recomputed by every step, as k1 = None says.
            k1 = rhs_of(carry)(carry[2], carry[0]) if species is None else None
            carry, attempts, _ = jax.lax.while_loop(busy, attempt, (carry, 0, k1))
            # a particle still short of t_end has run out of attempts: report it as failed
            stuck = carry[3] & (carry[2] < t_end * (1 - 1e-12))
            return carry[:3] + (carry[3] & ~stuck, carry[4], carry[5],
                                jnp.where(stuck, carry[2], carry[6]), jnp.where(stuck, jnp.inf, carry[7])) + carry[8:]

        if method.startswith("adaptive"):
            carry = carry[:9] + (jnp.where(carry[9] > 0, carry[9], dt),) + carry[10:]

        def interval(carry, i):
            if method.startswith("adaptive"):
                carry = adaptive(carry, (i + 1) * n_sub * dt)
            else:
                carry = jax.lax.fori_loop(0, n_sub, lambda k, state: fixed(state), carry)
            y, mu = carry[0], carry[1]
            s1, r1, th1, *_ = _chart(y)
            B1 = field.modB_derivatives(r1, th1, y[2])[0]
            v = jnp.sqrt(y[3] ** 2 + 2 * mu * B1)
            return carry, jnp.array([s1, th1, y[2], y[3], v])

        return jax.lax.scan(interval, carry, first_interval + jnp.arange(count))

    return jax.vmap(one)(carry, keys)


# Reuse one executable across host step counts. Reverse mode needs static scan lengths.
_advance = jax.jit(_advance_impl, static_argnames=("count", "species", "method"))
_advance_static = jax.jit(_advance_impl, static_argnames=("count", "species", "method", "n_sub"))


def trace_boozer(field, s, theta, zeta, pitch, *, speed, mass, charge, tmax, timestep=None,
                 n_save=100, species=None, seed=0, thermal_cutoff=1.5, devices=None,
                 progress=True, compact=True, method="dopri8", tolerance=1e-8, marker_ids=None,
                 differentiable=False, perturbation=None):
    """Trace guiding centres from Boozer ``(s, theta, zeta)`` with pitch ``v_par/v``.

    The default ``timestep`` is ``R0 / (2 nfp speed)``, with ``R0 = |G| / |B|`` on the
    axis: about 12 steps per field period along the axis at full speed, which
    keeps the Dopri8 energy error of 3.5 MeV alphas below about 1e-3 in QA, ARIES-CS
    and W7-X fields of reactor size. The step is shortened so that a whole number of steps fits between the
    ``n_save`` saved times (``t = 0`` included).  Particles are sharded over
    ``devices`` (default: ``jax.local_devices()``, the devices of this process).

    ``progress`` (default ``True``, a terminal bar; off with ``False`` or
    ``ESSOS_PROGRESS=0``) may be a callable ``progress(done, total)`` in saved
    intervals. With progress the horizon runs as up to ten host-side chunks of the same
    compiled program, with the whole state carried between them, so the orbits
    are those of an unchunked trace.
    With ``compact`` (default) the horizon runs in ten chunks; after each one the
    stopped particles are dropped and the survivors rebalanced over the devices
    whenever that shrinks the batch (sizes rounded up to 3 significant bits). ``compact=False`` skips the host
    synchronizations and extra compiled batch sizes.
    Fixed explicit methods are ``"dopri8"`` (default), ``"dopri5"`` and ``"rk4"``.
    Refine timestep and modes to check loss labels and bounce phase.
    ``"adaptive"`` (Dopri5) and ``"adaptive8"`` (Dopri8) control each particle's step so the embedded error
    stays below ``tolerance`` (in ``sqrt(s)`` and ``zeta`` units and relative to the
    speed for ``v_par``); ``timestep`` is then only the first trial step.

    With ``species``, the collision noise is a Brownian path on a fixed clock ``t_j = j dt`` whose increment
    ``j`` is drawn from ``fold_in(fold_in(PRNGKey(seed), marker_id), j)``. The clock is
    ``dt = tmax / ((n_save - 1) n_sub)``, the fixed step, not the ``timestep`` passed in: two runs share their
    noise only when ``tmax``, ``n_save`` and ``timestep`` are all the same. A marker's trace then does not depend
    on the other markers in the run or their order. An adaptive step that crosses ticks is cut back to the last
    tick it crosses and ends with one kick for those ticks, driven by the sum of their increments; a step shorter
    than a tick takes no kick. Adaptive steps are also held to ``nu h <= MAX_COLLISIONAL_STEP`` (0.02), with ``nu`` the largest collision
    rate at the step start, and never below one tick.
    ``marker_ids`` (default ``0 .. n-1``) are distinct integers in ``[0, 2**32)``.

    ``speed`` is a scalar or one birth speed per marker. ``perturbation`` is a ``BoozerPerturbation``
    (:mod:`essos.perturbations`): a prescribed wave in the potentials alpha and Phi, evaluated at the time of every
    Runge-Kutta stage and without feedback of the particles. With a wave the kinetic energy changes: ``energy_error``
    is None and ``kinetic_energy_change`` is the diagnostic. A singular mode gives an inner boundary: a
    particle that reaches it stops, fills ``axis_stop_times`` and is not in ``lost``;
    ``loss_fractions(include_axis=True)`` counts both.

    With ``differentiable=True``, trace a fixed batch with fixed steps and JAX arrays.
    Birth coordinates, pitch and the wave of ``perturbation`` can be traced. Keep speed, time grid, seed and IDs
    static, and supply a timestep for field derivatives. Progress and compaction
    are disabled. Derivatives condition on unchanged event decisions and noise.
    Invalid births fail at time zero. Any failure makes the energy fraction NaN.
    Hard loss counts are host diagnostics only.
    """
    if perturbation is not None and not isinstance(perturbation, BoozerPerturbation):
        raise TypeError("perturbation must be a BoozerPerturbation")
    if differentiable:
        if method.startswith("adaptive") or devices is not None:
            raise ValueError("differentiable traces require fixed steps and implicit placement")
        progress = False
    if method not in ("rk4", "dopri5", "dopri8", "adaptive", "adaptive8"):
        raise ValueError("method must be 'rk4', 'dopri5', 'dopri8', 'adaptive' or 'adaptive8'")
    if not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError("tolerance must be positive and finite")
    xp = jnp if differentiable else np
    inputs = tuple(xp.atleast_1d(xp.asarray(a, float)) for a in (s, theta, zeta, pitch))
    n = inputs[0].size
    if n < 1 or any(a.ndim != 1 or a.size != n or (not differentiable and not np.isfinite(a).all()) for a in inputs):
        raise ValueError("Boozer births must be nonempty, one-dimensional, equally sized and finite")
    if not differentiable and (np.any((inputs[0] < 0) | (inputs[0] >= 1)) or np.any(np.abs(inputs[3]) > 1)):
        raise ValueError("Boozer births require 0 <= s < 1 and |pitch| <= 1")
    try:
        birth_speed = np.broadcast_to(np.asarray(speed, float), (n,))
    except ValueError as error:
        raise ValueError("speed must be a scalar or have one value per particle") from error
    if (not all(np.ndim(x) == 0 and np.isfinite(x) for x in (mass, charge)) or not np.all(np.isfinite(birth_speed))
            or np.any(birth_speed <= 0) or mass <= 0 or charge == 0):
        raise ValueError("speed and mass must be positive; charge must be nonzero and finite")
    if timestep is None:
        with jax.ensure_compile_time_eval():
            G = float(field.profiles(0.0)[0][1])
            timestep = 0.5 * abs(G / float(field.modB(0.0, 0.0, 0.0))) / (field.nfp * float(birth_speed.max()))
    if not (np.isfinite(tmax) and tmax > 0 and np.isfinite(timestep) and timestep > 0
            and np.ndim(n_save) == 0 and np.isfinite(n_save)
            and n_save >= 2 and n_save == int(n_save)):
        raise ValueError("tmax and timestep must be positive and finite; n_save >= 2")
    if progress is True and os.environ.get("ESSOS_PROGRESS", "1") != "0":
        from tqdm.auto import tqdm
        bar = tqdm(total=max(int(n_save) - 1, 1), desc="Tracing", unit="interval")
        progress = lambda done, total: (bar.update(done - bar.n), done == total and bar.close())
    elif not callable(progress):
        progress = None
    s, theta, zeta, pitch = map(jnp.asarray, inputs)
    n_int = max(int(n_save) - 1, 1)
    n_sub = max(1, int(np.ceil(float(tmax) / n_int / float(timestep) - 1e-9)))
    dt = float(tmax) / (n_int * n_sub)
    speed = jnp.asarray(birth_speed)
    r = jnp.sqrt(s)
    B0 = jax.vmap(field.modB)(s, theta, zeta)
    if not differentiable and not np.all(np.isfinite(B0) & (np.asarray(B0) > 0)):
        raise ValueError("Boozer birth |B| must be positive and finite")
    y0 = jnp.stack([r * jnp.cos(theta), r * jnp.sin(theta), zeta, pitch * speed], axis=1)
    mu0 = speed**2 * (1 - pitch**2) / (2 * B0)
    marker_ids = np.arange(n) if marker_ids is None else np.asarray(marker_ids)
    if (marker_ids.shape != (n,) or not np.issubdtype(marker_ids.dtype, np.integer) or np.any(marker_ids < 0)
            or np.any(marker_ids >= 2**32) or np.unique(marker_ids).size != n):
        raise ValueError("marker_ids must be n distinct integers in [0, 2**32)")
    keys = jax.vmap(jax.random.fold_in, (None, 0))(jax.random.PRNGKey(int(seed)), jnp.asarray(marker_ids))

    axis_stop_s = None if perturbation is None else perturbation.axis_stop_threshold()
    if differentiable:
        valid = (jnp.isfinite(y0).all(axis=1) & (s >= 0) & (s < 1) & (jnp.abs(pitch) <= 1)
                 & jnp.isfinite(B0) & (B0 > 0))
        carry, first = _start(field, y0, mu0, valid, axis_stop_s)
        carry, part = _advance_static(field, dt, n_sub, mass, charge, species, thermal_cutoff,
                                      carry, keys, 0, n_int, method, tolerance, perturbation, axis_stop_s)
        states = jnp.concatenate((first[:, None, :], part), axis=1)
        error, change, axis = (carry[7], None, None) if perturbation is None else (None, carry[7], carry[13])
        return BoozerTrace(jnp.linspace(0.0, tmax, n_int + 1), states, carry[4], carry[5],
                           error, carry[6], carry[11], carry[12], change, axis)

    devices = jax.local_devices() if devices is None else devices
    ndev = max(1, min(len(devices), n))
    pad = (-n) % ndev
    args = [jnp.concatenate([a, jnp.repeat(a[-1:], pad, axis=0)]) for a in (y0, mu0, keys)]
    if ndev > 1:
        sharding = NamedSharding(Mesh(np.asarray(devices[:ndev]), ("p",)), PartitionSpec("p"))
        args = [jax.device_put(a, sharding) for a in args]
    y0, mu0, keys = args
    carry, first = _start(field, y0, mu0, axis_stop_s=axis_stop_s)
    chunk = n_int if progress is None and not compact else -(-n_int // 10)
    states = np.empty((n, n_int + 1, 5), dtype=np.asarray(first).dtype)
    states[:, 0] = np.asarray(first)[:n]
    # loss, thermalisation and failure times, interior energy error, terminal (exterior) state and its error, axis stops
    status = [np.full(n, -1.0), np.full(n, -1.0), np.full(n, -1.0), np.zeros(n),
              np.full((n, 5), np.nan), np.full(n, np.nan), np.full(n, -1.0)]
    selected = np.arange(n)
    for start in range(0, n_int, chunk):
        count = min(chunk, n_int - start)
        carry, part = _advance(field, dt, n_sub, mass, charge, species, thermal_cutoff,
                               carry, keys, start, count, method, tolerance, perturbation, axis_stop_s)
        states[selected, start + 1:start + count + 1] = np.asarray(part)[:selected.size]
        if progress is not None:
            progress(start + count, n_int)
        alive = np.asarray(carry[3])[:selected.size]
        # per-device batch rounded up to 3 significant bits: few distinct compiled sizes
        per_device = max(-(-int(alive.sum()) // ndev), 1)
        step = 1 << max(per_device.bit_length() - 3, 0)
        size = ndev * -(-per_device // step) * step
        last = start + count == n_int
        if last or (compact and size < carry[3].shape[0]):
            done = slice(None) if last else ~alive
            for result, i in zip(status, (4, 5, 6, 7, 11, 12, 13)):
                result[selected[done]] = np.asarray(carry[i])[:selected.size][done]
        if not last and compact and size < carry[3].shape[0]:
            # drop stopped particles and rebalance the survivors over the devices
            states[selected[~alive], start + count + 1:] = np.asarray(part)[:selected.size][~alive, -1:]
            active = np.flatnonzero(alive)
            if not active.size:
                if progress is not None:
                    progress(n_int, n_int)
                break
            selected = selected[active]
            rows = np.pad(active, (0, size - active.size), mode="edge")
            carry, keys = jax.tree.map(lambda x: x[rows], (carry, keys))
            if ndev > 1:
                carry, keys = jax.device_put((carry, keys), sharding)
    t_loss, t_therm, t_fail, err, terminal, terminal_err, t_axis = status
    times = np.linspace(0.0, float(tmax), n_int + 1)
    if perturbation is None:
        return BoozerTrace(times, states, t_loss, t_therm, err, t_fail, terminal, terminal_err)
    return BoozerTrace(times, states, t_loss, t_therm, None, t_fail, terminal, terminal_err, err, t_axis)
