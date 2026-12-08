"""The M3D-C1 reader on a generated two-element output: the reduced quintic holds any quartic exactly."""
import math

import jax.numpy as jnp
import numpy as np
import pytest

from essos.m3dc1 import M3DC1, monomials

h5py = pytest.importorskip("h5py")

psi = lambda R, Z: (R**2 - 4)**2 / 8 + 0.3 * R**2 * Z**2 - 0.1 * Z**3 * R  # quartic, as is F = I
I = lambda R, Z: 5.0 + 0.2 * R * Z - 0.05 * R**2 * Z**2


def local_coefficients(func, a, b, c, theta, x, z):
    """The 20 reduced-quintic coefficients of ``func`` in an element's local frame, by collocation."""
    xi, eta = np.random.default_rng(0).uniform(-1, 1, (2, 60)) * np.array([[a + b], [c]])
    R, Z = x + (xi + b) * np.cos(theta) - eta * np.sin(theta), z + (xi + b) * np.sin(theta) + eta * np.cos(theta)
    return np.linalg.lstsq(monomials(xi, eta), func(R, Z), rcond=None)[0]


def test_quartic_field_is_exact(tmp_path):
    elements = np.array([[0.4, 0.3, 0.5, 0.35, 1.6, -0.2, 0, 0],  # a, b, c, theta, x, z, bound, region
                         [0.3, 0.4, 0.45, 2.1, 2.2, 0.3, 0, 0]])
    with h5py.File(tmp_path / "C1.h5", "w") as f:
        f.attrs.update(version=45, itor=1, b0_norm=1e4, l0_norm=100.)
        eq = f.create_group("equilibrium")
        eq.create_dataset("mesh/elements", data=elements)
        for name, func in (("psi", psi), ("I", I)):
            eq.create_dataset(f"fields/{name}", data=[local_coefficients(func, *e[:6]) for e in elements])
    run = M3DC1(tmp_path / "C1.h5")
    # points inside the first element, and one outside both
    a, b, c, th, x, z = elements[0, :6]
    s, t = np.random.default_rng(1).uniform(0.05, 0.9, (2, 20))
    xi, eta = (s * (a + b) - b) * (1 - t), t * c
    R, Z = x + (xi + b) * np.cos(th) - eta * np.sin(th), z + (xi + b) * np.sin(th) + eta * np.cos(th)
    BR, Bphi, BZ = run.b_cyl(np.r_[R, 9.], 0., np.r_[Z, 9.])
    h = 1e-6
    dpsi_dR = (psi(R + h, Z) - psi(R - h, Z)) / (2 * h)
    dpsi_dZ = (psi(R, Z + h) - psi(R, Z - h)) / (2 * h)
    np.testing.assert_allclose(BR[:-1], -dpsi_dZ / R, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(BZ[:-1], dpsi_dR / R, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(Bphi[:-1], I(R, Z) / R, rtol=1e-12)
    assert np.isnan(BR[-1])


# ---- 3D (Hermite in phi), eqsubtract, complex and stellarator-mapped runs on the same two elements ----
ELEMENTS = np.array([[0.4, 0.3, 0.5, 0.35, 1.6, -0.2, 0, 0], [0.3, 0.4, 0.45, 2.1, 2.2, 0.3, 0, 0]])
H = np.polynomial.Polynomial([1.0, 0.5, -0.2, 0.05])  # a cubic in phi
quad = lambda R, Z: 0.3 * R**2 * Z - 0.1 * Z**2 * R + 0.2 * R * Z
f_prime = lambda R, Z: 0.02 * R * Z - 0.01 * Z**2
PLANES = [0., np.pi]
MAP = lambda x, y: (3.0 + x + 0.1 * y, y - 0.1 * x)  # logical (x, y) to (R, Z), det 1.01


def fit(func, mapping=None):
    """Coefficients (n, 20) of ``func`` of the real (R, Z); ``mapping`` takes the logical (x, y) to (R, Z)."""
    g = func if mapping is None else (lambda x, y: func(*mapping(x, y)))
    return np.array([local_coefficients(g, *e[:6]) for e in ELEMENTS])


def hermite(c, cubic=True):
    """(planes * n, 4, 20): H(phi) times ``c`` as Taylor coefficients in each plane's local phi, or ``c`` alone."""
    taylor = lambda p: [H.deriv(l)(p) / math.factorial(l) for l in range(4)] if cubic else [1., 0, 0, 0]
    return np.concatenate([np.einsum("l,nk->nlk", taylor(p), c) for p in PLANES])


def write_run(path, attrs, fields, planes=None, **mesh_attrs):
    """``fields`` maps a group (equilibrium, time_000) to {name: coefficients}; ``planes`` (phi of each) make it 3D."""
    n = len(ELEMENTS)
    elements = ELEMENTS if planes is None else np.concatenate(
        [np.c_[ELEMENTS[:, :6], np.full(n, np.pi), np.full(n, p)] for p in planes])
    with h5py.File(path, "w") as f:
        f.attrs.update({"version": 45, "itor": 1, "b0_norm": 1e4, "l0_norm": 100., **attrs})
        for group, data in fields.items():
            g = f.create_group(group)
            g.create_dataset("mesh/elements", data=elements)
            g["mesh"].attrs.update(mesh_attrs)
            for name, value in data.items():
                g.create_dataset(f"fields/{name}", data=value)
    return path


def inside(k=0, m=12):
    a, b, c, th, x, z = ELEMENTS[k, :6]
    s, t = np.random.default_rng(1).uniform(0.05, 0.9, (2, m))
    xi, eta = (s * (a + b) - b) * (1 - t), t * c
    return x + (xi + b) * np.cos(th) - eta * np.sin(th), z + (xi + b) * np.sin(th) + eta * np.cos(th)


def derivatives(func, R, Z, h=1e-6):
    return (func(R + h, Z) - func(R - h, Z)) / (2 * h), (func(R, Z + h) - func(R, Z - h)) / (2 * h)


def test_3d_hermite_eqsubtract_and_f_prime(tmp_path):
    """psi, I and f' cubic in phi over two planes (and past the period), the equilibrium added back."""
    const = lambda R, Z: 2 + 0 * R
    path = write_run(
        tmp_path / "C1.h5", {"3d": 1, "eqsubtract": 1},
        {"equilibrium": dict(psi=hermite(fit(psi), False), I=hermite(fit(const), False)),
         "time_001": dict(psi=hermite(fit(quad)), I=hermite(fit(I)), fp=hermite(fit(f_prime)))}, PLANES, nplanes=2)
    run = M3DC1(path, time=1)
    assert run.nfp == 1 and run.period == pytest.approx(2 * np.pi)
    R, Z = inside()
    for phi in (0.4, 2.0, 4.5):  # H(phi) inside either plane is the one cubic
        h = H(phi)
        BR, Bphi, BZ = run.b_cyl(R, phi, Z)
        dR, dZ = derivatives(lambda R, Z: h * quad(R, Z) + psi(R, Z), R, Z)
        fR, fZ = derivatives(lambda R, Z: h * f_prime(R, Z), R, Z)
        np.testing.assert_allclose(BR, -dZ / R - fR, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(BZ, dR / R - fZ, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(Bphi, (h * I(R, Z) + 2) / R, rtol=1e-10)


def test_complex_time_slice(tmp_path):
    """Re[(psi + i quad) exp(i n phi)] with n = 1 on a toroidal mesh."""
    zeros = np.zeros((2, 20))
    path = write_run(tmp_path / "C1.h5", {"icomplex": 1, "ntor": 1, "eqsubtract": 0},
                     {"equilibrium": {}, "time_000": dict(psi=fit(psi), psi_i=fit(quad), I=fit(I), I_i=zeros,
                                                          fp=zeros, fp_i=zeros)})
    run = M3DC1(path, time=0)
    R, Z = inside()
    BR, Bphi, BZ = run.b_cyl(R, 0.7, Z)
    (pR, pZ), (qR, qZ) = derivatives(psi, R, Z), derivatives(quad, R, Z)
    c, s = np.cos(0.7), np.sin(0.7)
    np.testing.assert_allclose(BR, -(pZ * c - qZ * s) / R, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(BZ, (pR * c - qR * s) / R, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(Bphi, I(R, Z) * c / R, rtol=1e-10)


def stellarator_run(tmp_path):
    mp = lambda func: hermite(fit(func, MAP), False)
    rst, zst = (hermite(fit(lambda x, y: g(x, y)), False) for g in (lambda x, y: 3 + x + .1 * y, lambda x, y: y - .1 * x))
    return write_run(tmp_path / "C1.h5", {"3d": 1, "igeometry": 1},
                     {"equilibrium": dict(psi=mp(psi), I=mp(I), fp=mp(f_prime), rst=rst, zst=zst)}, PLANES, nplanes=2)


def test_stellarator_map_is_inverted(tmp_path):
    """psi, I and f' of the real (R, Z) on a logical mesh mapped by rst, zst: the Newton inversion and the chain rule
    return the fields of the real coordinates, in 3D and outside the mapped domain (NaN)."""
    path = stellarator_run(tmp_path)
    run = M3DC1(path)
    R, Z = MAP(*inside())
    BR, Bphi, BZ = run.b_cyl(np.r_[R, 50.], np.r_[np.full(6, .3), np.full(7, 2.5)], np.r_[Z, 50.])
    dR, dZ = derivatives(psi, R, Z)
    fR, fZ = derivatives(f_prime, R, Z)
    np.testing.assert_allclose(BR[:-1], -dZ / R - fR, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(BZ[:-1], dR / R - fZ, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(Bphi[:-1], I(R, Z) / R, rtol=1e-10)
    assert np.isnan(BR[-1])


@pytest.mark.parametrize("attrs, fields, message", [
    ({"3d": 1, "version": 0}, {}, "older than version 1"),
    ({"igeometry": 1, "version": 30}, {"equilibrium": dict(psi=0, I=0, f=0, rst=0, zst=0)}, "not f'"),
])
def test_unreadable_runs(tmp_path, attrs, fields, message):
    zeros = np.zeros((2, 20))
    fields = {g: {k: zeros for k in d} for g, d in fields.items()}
    with pytest.raises(ValueError, match=message):
        M3DC1(write_run(tmp_path / "C1.h5", attrs, fields), use_f=True)


def test_field_table_matches_the_run(tmp_path):
    """The (R, phi, Z) table reproduces the run at its nodes, ``InterpolatedField.load`` reads the file, and the
    mesh extent is that of its vertices (their image under the map for a stellarator)."""
    from essos.fields import InterpolatedField
    from essos.m3dc1 import M3DC1, _extent, field
    path = write_run(tmp_path / "C1.h5", {}, {"equilibrium": dict(psi=fit(psi), I=fit(I))})
    R0, Z0 = (v.mean() for v in inside(0, 200))
    box = dict(R=(R0 - .02, R0 + .02), Z=(Z0 - .02, Z0 + .02))
    table = field(path, nr=4, nz=4, nphi=4, **box)
    expected = np.array(M3DC1(path).b_cyl(R0 - .02, 0., Z0 - .02)).ravel()
    np.testing.assert_allclose(table.B(jnp.array([R0 - .02, 0., Z0 - .02])), expected, rtol=1e-9)
    assert isinstance(InterpolatedField.load(path), InterpolatedField)

    a, b, c, th, x, z = ELEMENTS[:, :6].T
    R, Z = (np.concatenate(v) for v in zip(*[((x + (xi + b) * np.cos(th) - eta * np.sin(th)),
                                              (z + (xi + b) * np.sin(th) + eta * np.cos(th)))
                                             for xi, eta in ((-b, 0 * a), (a, 0 * a), (0 * a, c))]))
    for run, (R, Z) in ((M3DC1(path), (R, Z)), (M3DC1(stellarator_run(tmp_path)), MAP(R, Z))):
        np.testing.assert_allclose(_extent(run), [[R.min(), R.max()], [Z.min(), Z.max()]], atol=1e-12)
