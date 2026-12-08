"""DESC and GVEC equilibria as :class:`essos.fields.Vmec` tables, read without either code.

Each reader returns ``sample(s, u, v)``: R, Z, sqrt(g), B^u, B^v and ``|B|`` on a tensor grid
of VMEC's coordinates (s the normalized toroidal flux, u the poloidal angle with
sqrt(g) < 0 as in VMEC, v = phi the cylindrical angle). :func:`wout_arrays` Fourier
analyses the samples on VMEC's full (R, Z) and half (the rest) radial grids, so the
field, the surfaces and the boundary are the ones a wout gives. The sampling is in
``jax.numpy``: the DESC tables are differentiable in the equilibrium's coefficients (GVEC's radial
B-splines are evaluated in NumPy). The covariant tables ``bsub*`` are zero: the tracer rebuilds the
covariant field from the metric, and nothing else should read them.
"""
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline, CubicSpline

MU0 = 4e-7 * np.pi


def wout_arrays(sample, nfp, mpol, ntor, aminor, ns):
    """The arguments of :meth:`Vmec.from_arrays` from ``sample`` with modes m < mpol, ``|n| <= ntor``
    (three times that for the Nyquist tables: 1/sqrt(g) is not band-limited, and at twice the
    resolution the edge error of grad ``|B|`` was 6e-3 against 2e-5)."""
    def modes(mpol, ntor):
        mn = np.array([(m, n) for m in range(mpol) for n in range(-ntor * (m > 0), ntor + 1)], float)
        return mn[:, 0], mn[:, 1] * nfp

    xm, xn = modes(mpol, ntor)
    xm_nyq, xn_nyq = modes(3 * mpol, 3 * ntor)
    u = np.linspace(0, 2 * np.pi, 6 * mpol + 2, endpoint=False)
    v = np.linspace(0, 2 * np.pi / nfp, 6 * ntor + 2, endpoint=False)
    angle = lambda m, n: (m * u[:, None, None] - n * v[None, :, None]).reshape(-1, len(m))

    s = np.linspace(0, 1, ns)
    full, half = sample(s, u, v), sample(s[1:] - 0.5 / (ns - 1), u, v)  # R, Z only are read on the axis

    def fit(f, m, basis):  # the modes are orthogonal on the grid, so least squares is a weighted projection
        b = basis(angle(*m))
        return f.reshape(f.shape[0], -1) @ jnp.asarray(b / np.maximum((b**2).sum(0), 1))

    rmnc, zmns = fit(full['R'], (xm, xn), np.cos), fit(full['Z'], (xm, xn), np.sin)
    nyq = {k: jnp.vstack([jnp.zeros(len(xm_nyq)), fit(half[k], (xm_nyq, xn_nyq), np.cos)])
           for k in ('B', 'sqrtg', 'bsupu', 'bsupv')}
    zero = jnp.zeros_like(nyq['B'])
    return dict(nfp=nfp, ns=ns, bmnc=nyq['B'], xm=xm, xn=xn, rmnc=rmnc, zmns=zmns, bsubsmns=zero, bsubumnc=zero,
                bsubvmnc=zero, bsupumnc=nyq['bsupu'], bsupvmnc=nyq['bsupv'], gmnc=nyq['sqrtg'], xm_nyq=xm_nyq,
                xn_nyq=xn_nyq, Aminor_p=aminor)


def _field(R, Z, lam_t, lam_z, jac, psi_r, iota):
    """B^theta, B^zeta and |B| of B = psi' [(iota - lam_zeta) e_theta + (1 + lam_theta) e_zeta] / J, from the
    derivatives (value, d_rho, d_theta, d_zeta) of R and Z in a cylindrical (R, phi = +-zeta, Z) map."""
    b_t, b_z = psi_r * (iota - lam_z) / jac, psi_r * (1 + lam_t) / jac
    g_tt, g_tz, g_zz = R[2]**2 + Z[2]**2, R[2] * R[3] + Z[2] * Z[3], R[3]**2 + Z[3]**2 + R[0]**2
    return b_t, b_z, jnp.sqrt(b_t**2 * g_tt + 2 * b_t * b_z * g_tz + b_z**2 * g_zz)


# ---- DESC (Dudt and Kolemen, Phys. Plasmas 27, 102513 (2020)) ----
# An HDF5 group per saved attribute, ``__class__`` naming the class (netCDF4 opens it). R, Z and lambda are
# Fourier-Zernike series: mode (l, m, n) multiplies R_l^|m|(rho), cos(m theta) (sin(|m| theta) for m < 0) and
# cos(n NFP zeta) (sin for n < 0), with zeta = phi and rho = sqrt(s). The same series and conventions as GKX.

def _desc_get(node, name):
    if name in node.groups:
        return node.groups[name]
    value = node.variables[name][...] if name in node.variables else None
    return None if isinstance(value, str) and value == 'None' else value


def _desc_profile(node):
    if node is None:
        return None
    kind, p = str(node['__class__'][...]).rsplit('.', 1)[-1], np.asarray(node['_params'][...], float)
    if kind == 'PowerSeriesProfile':
        powers = np.asarray(node.groups['_basis']['_modes'][...])[:, 0]
        return lambda r: np.asarray(r)[..., None] ** powers @ p
    if kind == 'SplineProfile' and str(node['_method'][...]) == 'cubic2':
        return CubicSpline(np.asarray(node['_knots'][...], float), p)  # interpax cubic2 is not-a-knot
    raise ValueError(f"DESC {kind} profiles are not read; refit iota or the current as a PowerSeriesProfile "
                     "or a SplineProfile(method='cubic2')")


def _zernike_radial(ell, m, rho):
    """DESC's zernike_radial, (-1)^k rho^a P_k^(a, 0)(1 - 2 rho^2) with a = |m|, k = (l - a) / 2, by the Jacobi
    three-term recurrence."""
    a, k = np.abs(m), (ell - np.abs(m)) // 2
    x = 1 - 2 * rho[:, None]**2
    p0, p1 = jnp.ones_like(x), (a + 1) + (a + 2) * (x - 1) / 2
    out = jnp.where(k == 0, p0, p1)
    for j in range(2, int(k.max(initial=0)) + 1):
        t = 2 * j + a
        p0, p1 = p1, ((t - 1) * (t * (t - 2) * x + a**2) * p1 - 2 * (j + a - 1) * (j - 1) * t * p0) \
            / (2 * j * (j + a) * (t - 2))
        out = jnp.where(k == j, p1, out)
    return (-1.0)**k * rho[:, None]**a * out


def _desc_series(modes, coef, nfp, rho, theta, zeta):
    """A Fourier-Zernike series and its rho, theta, zeta derivatives on the grid (rho, theta, zeta)."""
    ell, m, n = modes.T

    def fourier(angle, m, d=0):  # d-th derivative of cos(m x), or of sin(-m x) for m < 0
        return np.abs(m)**d * np.sin(np.abs(m) * angle[:, None] + (m >= 0) * np.pi / 2 + d * np.pi / 2)

    c, c_r = jax.jvp(lambda r: coef * _zernike_radial(ell, m, r), (rho,), (jnp.ones_like(rho),))
    ft, fz = fourier(theta, m), fourier(zeta, n * nfp)
    ev = lambda c, ft, fz: jnp.einsum('rk,tk,zk->rtz', c, ft, fz)
    return ev(c, ft, fz), ev(c_r, ft, fz), ev(c, fourier(theta, m, 1), fz), ev(c, ft, fourier(zeta, n * nfp, 1))


def desc(path, index=-1):
    """``sample``, nfp, M, N and the minor radius of a DESC ``Equilibrium`` file (an ``EquilibriaFamily`` gives
    member ``index``). The equilibrium needs an iota or a toroidal current profile."""
    from netCDF4 import Dataset
    with Dataset(path) as root:
        root.set_auto_mask(False)  # plain arrays: older JAX rejects the masked arrays netCDF4 returns
        node = root
        if str(_desc_get(node, '__class__')).endswith('EquilibriaFamily'):
            family = node.groups['_equilibria']
            node = family.groups[sorted(family.groups, key=int)[index]]
        if not str(_desc_get(node, '__class__')).endswith('.Equilibrium'):
            raise ValueError(f"{path} is not a DESC Equilibrium or EquilibriaFamily (DESC 0.4.13 or later)")
        if not bool(_desc_get(node, '_sym')):
            raise ValueError("only stellarator-symmetric DESC equilibria are read")
        nfp, psi, M, N = (_desc_get(node, k).item() for k in ('_NFP', '_Psi', '_M', '_N'))
        series = {x: (np.asarray(node.groups[f'_{x}_basis']['_modes'][...], int),
                      jnp.asarray(node[f'_{x}_lmn'][...], float)) for x in 'RZL'}
        iota, current = (_desc_profile(_desc_get(node, k)) for k in ('_iota', '_current'))
    if iota is None and current is None:
        raise ValueError("the DESC equilibrium has neither an iota nor a current profile")

    def fields(rho, theta, zeta, iota_of_rho):
        R, Z, L = (_desc_series(*series[x], nfp, rho, theta, zeta) for x in 'RZL')
        jac = R[0] * (R[2] * Z[1] - R[1] * Z[2])
        psi_r = (psi * rho / np.pi)[:, None, None]
        return R, Z, jac, _field(R, Z, L[2], L[3], jac, psi_r, iota_of_rho[:, None, None])

    def iota_of(rho):
        if iota is not None:
            return jnp.asarray(iota(rho))
        # <B_theta> = mu0 I / 2 pi is linear in iota (DESC's iota from the current); 1/sqrt(g) is not band-limited.
        th = np.linspace(0, 2 * np.pi, 4 * M + 32, endpoint=False)
        ze = np.linspace(0, 2 * np.pi / nfp, 4 * N + 2, endpoint=False)
        R, Z, L = (_desc_series(*series[x], nfp, rho, th, ze) for x in 'RZL')
        jac = R[0] * (R[2] * Z[1] - R[1] * Z[2])
        g_tt, g_tz = R[2]**2 + Z[2]**2, R[2] * R[3] + Z[2] * Z[3]
        psi_r = psi * rho / np.pi
        B_t0 = ((1 + L[2]) * g_tz - L[3] * g_tt) / jac  # B_theta / psi' at iota = 0
        return (MU0 * current(rho) / (2 * np.pi) / psi_r - B_t0.mean((1, 2))) / (g_tt / jac).mean((1, 2))

    # DESC's sqrt(g) < 0 when theta turns counter-clockwise in (R, Z), as VMEC's u; else u = -theta.
    one, th = np.ones(1), np.linspace(0, 2 * np.pi, 4 * M + 4, endpoint=False)
    R, Z = (_desc_series(*series[x], nfp, one, th, np.zeros(1)) for x in 'RZ')
    area = float(jnp.mean(R[0] * Z[2])) * 2 * np.pi  # > 0 when theta turns counter-clockwise
    sign = np.sign(area)

    def sample(s, u, v):
        rho = jnp.sqrt(jnp.asarray(s, float))
        R, Z, jac, (b_t, b_z, B) = jax.jit(lambda rho, iota: fields(rho, sign * u, v, iota))(rho, iota_of(rho))
        return dict(R=R[0], Z=Z[0], B=B, sqrtg=sign * jac / (2 * rho[:, None, None]), bsupu=sign * b_t, bsupv=b_z)

    return sample, nfp, M + 1, N, float(np.sqrt(abs(area) / np.pi))


# ---- GVEC (Hindenlang et al., gitlab.mpcdf.mpg.de/gvec-group/gvec) ----
# The ASCII state of WriteStateToASCII (src/restart/restart.F90), one layout from GVEC 0.1 to 1.5: the radial
# breaks; for X1 = R, X2 = Z and lambda the radial basis (clamped B-splines of degree p, continuity p - 1) and a row
# (m, n, coefficients) per mode cos/sin(m theta - n zeta), n with the period factor; then rho, Phi, chi, iota, p at
# the X1 interpolation points. The default map only (which_hmap = 1): x = (R cos zeta, -R sin zeta, Z), phi = -zeta.

def _numbers(lines):  # Fortran drops the E of three-digit exponents; D marks double precision
    tokens = re.split(r'[,\s]+', ' '.join(lines).upper().replace('D', 'E').strip())
    return np.array([float(re.sub(r'(\d)([+-]\d{3})$', r'\1E\2', t)) for t in tokens])


def gvec(path):
    """``sample``, nfp, mpol, ntor and the minor radius of a GVEC state file (``*_State_*.dat``)."""
    blocks = []
    for line in Path(path).read_text().splitlines():
        if line.startswith('##'):
            blocks.append([])
        elif line.strip() and blocks:
            blocks[-1].append(line)
    if len(blocks) != 12:
        raise ValueError(f"{path} is not a GVEC state file (the layout of GVEC 0.1 to 1.5)")
    num = [_numbers(rows) for rows in blocks]
    sp, nfp = num[2], int(num[3][0])
    if int(num[3][4]) != 1:
        raise ValueError(f"{path}: only GVEC's cylindrical map (which_hmap = 1) is read")
    bases = []
    for k, cos_sin in enumerate((2, 1, 1)):
        nbase, deg, cont, modes, sin_cos, _ = (int(x) for x in num[4 + k])
        if cont != deg - 1 or sin_cos != cos_sin:
            raise ValueError(f"{path}: only stellarator-symmetric states on B-splines of continuity deg - 1 are read")
        rows = num[7 + k].reshape(modes, nbase + 2)
        knots = np.r_[[sp[0]] * deg, sp, [sp[-1]] * deg]
        bases.append((BSpline(knots, np.eye(nbase), deg), rows[:, 0], rows[:, 1], sin_cos == 1,
                      jnp.asarray(rows[:, 2:].T)))
    spline = bases[0][0]
    profiles = num[10].reshape(-1, 5)  # rho, Phi, chi, iota, p at the Greville points of X1
    to_coef = np.linalg.solve(spline(profiles[:, 0]), profiles[:, [1, 3]])

    def series(basis, rho, theta, zeta):
        spline, m, n, is_sin, coef = basis
        a = m * theta[:, None, None] - n * zeta[None, :, None]
        f, df = (np.sin(a), np.cos(a)) if is_sin else (np.cos(a), -np.sin(a))
        v, v_r = (jnp.asarray(spline.derivative(d)(rho) if d else spline(rho)) @ coef for d in (0, 1))
        on = lambda x, y: jnp.einsum('rk,tzk->rtz', x, y)
        return on(v, f), on(v_r, f), on(v, df * m), on(v, -df * n)

    def fields(rho, theta, zeta):
        R, Z, L = (series(b, rho, theta, zeta) for b in bases)
        jac = R[0] * (R[1] * Z[2] - R[2] * Z[1])
        dphi = (spline.derivative()(rho) @ to_coef[:, 0])[:, None, None]
        iota = (spline(rho) @ to_coef[:, 1])[:, None, None]
        return R, Z, jac, _field(R, Z, L[2], L[3], jac, dphi, iota)

    # u = theta, v = phi = -zeta; with J > 0 in (rho, theta, zeta) that makes VMEC's sqrt(g) < 0, else u = -theta.
    sign = float(np.sign(fields(np.array([0.5]), np.zeros(1), np.zeros(1))[2].ravel()[0]))
    mpol = max(int(b[1].max()) for b in bases) + 1
    ntor = max(int(np.abs(b[2]).max()) for b in bases) // nfp

    def sample(s, u, v):
        rho = np.sqrt(np.asarray(s, float))
        R, Z, jac, (b_t, b_z, B) = fields(rho, sign * u, -v)
        return dict(R=R[0], Z=Z[0], B=B, sqrtg=-sign * jac / (2 * rho[:, None, None]), bsupu=sign * b_t, bsupv=-b_z)

    return sample, nfp, mpol, ntor, float(num[11][0])
