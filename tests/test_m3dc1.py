"""The M3D-C1 reader on a generated two-element output: the reduced quintic holds any quartic exactly."""
import math
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos import m3dc1
from essos.m3dc1 import M3DC1, monomials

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


def equilibrium_run(tmp_path, **attrs):
    return write_run(tmp_path / "C1.h5", attrs, {"equilibrium": dict(psi=fit(psi), I=fit(I))})


def test_text_attributes_are_ignored(tmp_path):
    assert M3DC1(equilibrium_run(tmp_path, title="example")).itor == 1


def test_an_integer_unit_scale_is_no_scale(tmp_path):
    path = equilibrium_run(tmp_path)
    R, Z = inside()
    np.testing.assert_array_equal(M3DC1(path, scale=1, phase=0).b_cyl(R, 0., Z), M3DC1(path).b_cyl(R, 0., Z))
    with pytest.raises(ValueError, match="linear time slice"):
        jax.grad(lambda s: M3DC1(path, scale=s).b_cyl(R[0], 0., Z[0])[0])(1.)


@pytest.mark.parametrize("bound", ["R", "Z"])
def test_a_table_takes_one_bound_as_an_array(tmp_path, bound):
    R, Z = inside()
    given = np.array([R.min(), R.max()] if bound == "R" else [Z.min(), Z.max()])
    table = m3dc1.field(equilibrium_run(tmp_path), nr=4, nz=4, nphi=4, **{bound: given})
    limits = (table.rmin, table.rmax) if bound == "R" else (table.zmin, table.zmax)
    np.testing.assert_array_equal(limits, given)


def test_the_grid_is_refined_and_lists_every_triangle():
    """A fan of 40 thin triangles shares one corner: the cells away from it hold few, and none misses its triangle."""
    n = 40
    w = np.pi / n
    fan = np.array([[np.sin(w), np.sin(w), np.cos(w), 2 * w * k, 2., 0.] for k in range(n)])
    fan[:, 4:] -= np.sin(w) * np.c_[np.cos(fan[:, 3]), np.sin(fan[:, 3])]
    origin, step, shape, first, members = m3dc1._cells(fan, max_cells=2**14)
    coarse = m3dc1._cells(fan, most=n)[1]
    assert step < coarse and 4 * shape.prod() > 2**14
    weights = np.random.default_rng(0).dirichlet(np.ones(3), 200)
    for k, corners in enumerate(m3dc1._vertices(fan)):
        i, j = np.floor((weights @ corners - origin) / step).astype(int).T
        assert all(k in members[first[c]:first[c + 1]] for c in j * shape[0] + i)


def test_straight_runs_and_an_unread_electric_field(tmp_path):
    """itor = 0 has no toroidal angle: b_cyl gives B along the axis as F, and the Cartesian field and table refuse."""
    path, (R, Z) = equilibrium_run(tmp_path, itor=0, rzero=2.), inside()
    run = M3DC1(path)
    np.testing.assert_allclose(run.b_cyl(R, 0.4, Z)[1], I(R, Z), rtol=1e-10)
    for refused in (lambda: run.B(jnp.array([R[0], 0., Z[0]])), lambda: m3dc1.field(path)):
        with pytest.raises(ValueError, match="straight cylinder"):
            refused()
    with pytest.raises(ValueError, match="electric=True"):
        run.E(jnp.array([R[0], 0., Z[0]]))


def test_guiding_centre_quantities(tmp_path):
    """One Jacobian gives what the generic methods of the field give one by one."""
    run = M3DC1(equilibrium_run(tmp_path))
    x = jnp.array([v[0] for v in (inside()[0], [0.], inside()[1])])
    for got, expected in zip(run.gc_quantities(x), super(M3DC1, run).gc_quantities(x)):
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(run.to_xyz(x), x)


@pytest.mark.parametrize("kind", ["complex", "3d"])
def test_stored_f_gives_its_phi_derivative(tmp_path, kind):
    """Files before version 35 hold f: f' = d f / d phi enters B_R and B_Z."""
    zeros, phi, (R, Z) = np.zeros((2, 20)), 0.7, inside()
    fR, fZ = derivatives(f_prime, R, Z)
    if kind == "complex":
        path = write_run(tmp_path / "C1.h5", dict(version=30, icomplex=1, ntor=2), {"equilibrium": {}, "time_000": {
            **dict.fromkeys(("psi", "psi_i", "I", "I_i"), zeros), "f": fit(f_prime), "f_i": fit(f_prime)}})
        slope = -2 * (np.sin(2 * phi) + np.cos(2 * phi))  # of Re[(1 + i) exp(2 i phi)]
    else:
        zeros3 = np.zeros((4, 4, 20))
        path = write_run(tmp_path / "C1.h5", {"3d": 1, "version": 30}, {"equilibrium": {}, "time_000": dict(
            psi=zeros3, I=zeros3, f=hermite(fit(f_prime)))}, PLANES, nplanes=2)
        slope = H.deriv()(phi)
    run = M3DC1(path, 0)
    assert not any(jnp.iscomplexobj(leaf) for leaf in jax.tree_util.tree_leaves(run))  # Diffrax warns of complex leaves
    BR, Bphi, BZ = run.b_cyl(R, phi, Z)
    np.testing.assert_allclose(BR, -slope * fR, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(BZ, -slope * fZ, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(Bphi, 0., atol=1e-12)


@pytest.mark.parametrize("version, factor", [(7, 3.), (8, 1.)])
def test_the_external_field_is_added_before_version_8(tmp_path, version, factor):
    """The external part is twice the plasma part here, and later versions store the sum."""
    names = ("psi", "I", "f")
    part = {k: fit(g) for k, g in zip(names, (psi, I, f_prime))}
    own = {**part, **{k + "_i": np.zeros((2, 20)) for k in names}}
    fields = {**own, **{k.replace("_i", "") + "_ext" + "_i" * k.endswith("_i"): 2 * v for k, v in own.items()}}
    path = write_run(tmp_path / "C1.h5", dict(version=version, extsubtract=1, icomplex=1, ntor=1),
                     {"equilibrium": {}, "time_000": fields})
    (R, Z), c, s = inside(), np.cos(0.7), -np.sin(0.7)
    (pR, pZ), (fR, fZ) = derivatives(psi, R, Z), derivatives(f_prime, R, Z)
    expected = factor * np.array([-c * pZ / R - s * fR, c * I(R, Z) / R, c * pR / R - s * fZ])
    np.testing.assert_allclose(M3DC1(path, 0).b_cyl(R, 0.7, Z), expected, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("time, options, message", [
    (3, {}, "time_003 is missing"), (0, {}, "psi_i is missing"),
    (-1, {"use_f": True}, "fp is missing.*ifout = 1"), (-1, {"electric": True}, "E_R is missing.*iwrite_aux_vars = 1")])
def test_missing_data_is_named(tmp_path, time, options, message):
    path = write_run(tmp_path / "C1.h5", dict(icomplex=1, ntor=1),
                     {k: dict(psi=fit(psi), I=fit(I)) for k in ("equilibrium", "time_000")})
    with pytest.raises(ValueError, match=f"C1.h5: {message}"):
        M3DC1(path, time, **options)


def test_a_damaged_file_is_refused(tmp_path):
    """One NaN triangle in both psi and I would look like a place outside the mesh."""
    path = equilibrium_run(tmp_path)
    with h5py.File(path, "r+") as f:
        for name in ("psi", "I"):
            f[f"equilibrium/fields/{name}"][0] = np.nan
    with pytest.raises(ValueError, match="psi has coefficients that are not finite"):
        M3DC1(path)


def test_a_table_needs_nodes_inside_and_finite_values(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="inside the mesh of"):
        m3dc1.field(equilibrium_run(tmp_path), R=(8., 9.), Z=(8., 9.), nr=4, nz=4, nphi=4)
    b_cyl = lambda R, phi, Z: (R, np.where(R > 1.9, np.nan, R), Z)  # B_phi alone
    monkeypatch.setattr(m3dc1, "M3DC1", lambda *args: SimpleNamespace(itor=1, nfp=1, b_cyl=b_cyl))
    with pytest.raises(ValueError, match="not finite at nodes inside"):
        m3dc1.field("", R=(1., 2.), Z=(-1., 1.), nr=4, nz=4, nphi=4)


def test_a_table_is_filled_across_the_toroidal_seam(monkeypatch):
    """Planes 0 and 1 of 8 are outside: plane 7 is the nearest of plane 0, and plane 2 that of plane 1."""
    def b_cyl(R, phi, Z):
        plane = np.round(phi * 8 / (2 * np.pi))
        return (np.where(plane < 2, np.nan, plane),) * 3
    monkeypatch.setattr(m3dc1, "M3DC1", lambda *args: SimpleNamespace(itor=1, nfp=1, b_cyl=b_cyl))
    table = m3dc1.field("", R=(1., 2.), Z=(-1., 1.), nr=4, nz=4, nphi=8).table
    np.testing.assert_allclose(table[:, 1, 1, 0], [7, 2, 2, 3, 4, 5, 6, 7], atol=1e-12)


def test_linear_run_adds_the_steady_equilibrium(tmp_path):
    """scale Re[c exp(i n (phi - phase))] on top of an equilibrium that keeps its value at every phi, for B and E."""
    names = ("psi", "I", "fp", "E_R", "E_PHI", "E_Z")
    one = {k: fit(v) for k, v in zip(names, (quad, quad, f_prime, quad, I, psi))}
    zeros = {k + "_i": np.zeros((2, 20)) for k in names}
    base = dict(psi=fit(psi), I=fit(I), **{k: fit(I) for k in names[3:]})
    path = write_run(tmp_path / "C1.h5", dict(icomplex=1, linear=1, ntor=2, eqsubtract=1, ion_mass=2., n0_norm=1e14),
                     {"equilibrium": base, "time_000": {**one, **zeros}})
    run = M3DC1(path, 0, scale=3., phase=0.2, electric=True)
    assert run.nfp == 2
    (R, Z), phi = inside(), 0.9
    c = 3 * np.cos(2 * (phi - 0.2))
    (pR, pZ), (qR, qZ), (fR, fZ) = (derivatives(g, R, Z) for g in (psi, quad, f_prime))
    expected = np.array([-(pZ + c * qZ) / R - c * fR, (I(R, Z) + c * quad(R, Z)) / R, (pR + c * qR) / R - c * fZ])
    np.testing.assert_allclose(run.b_cyl(R, phi, Z), expected, rtol=1e-7, atol=1e-8)
    only = M3DC1(path, 0, scale=3., phase=0.2, perturbation_only=True).b_cyl(R, phi, Z)
    np.testing.assert_allclose(only[1], c * quad(R, Z) / R, rtol=1e-9)

    x = jnp.array([R[0] * np.cos(phi), R[0] * np.sin(phi), Z[0]])
    alfven = 1 / np.sqrt(4e-7 * np.pi * 2 * 1.67262e-27 * 1e20)  # m/s at 1 T, so E is in units of alfven V/m
    E = alfven * (I(R[0], Z[0]) + c * np.array([quad(R[0], Z[0]), I(R[0], Z[0]), psi(R[0], Z[0])]))
    turn = np.array([[np.cos(phi), -np.sin(phi), 0], [np.sin(phi), np.cos(phi), 0], [0, 0, 1]])
    np.testing.assert_allclose(run.electric_field().E(x), turn @ E, rtol=1e-5)
    dB = jax.grad(lambda s: M3DC1(path, 0, scale=s, perturbation_only=True).B(x)[2])(1.)  # linear in the scale
    np.testing.assert_allclose(dB, M3DC1(path, 0, perturbation_only=True).B(x)[2], rtol=1e-12)
    with pytest.raises(ValueError, match="linear time slice"):
        M3DC1(path, -1, scale=2.)


# ---- analytic fields projected on the C1 reduced quintic of an irregular mesh ----
f_wave = lambda R, Z, phi: 0.03 * jnp.sin(2 * R) * jnp.cos(3 * Z) * jnp.cos(phi + 0.3)
psi_wave = lambda R, Z, phi: jnp.cos(1.5 * R) * jnp.cos(2 * Z) + 0.1 * jnp.sin(3 * R + Z) * jnp.sin(phi)
fp_wave = jax.grad(f_wave, 2)
I_wave = lambda R, Z, phi: 2. + R**2 * (jax.grad(jax.grad(f_wave))(R, Z, phi) + jax.grad(f_wave)(R, Z, phi) / R
                                        + jax.grad(jax.grad(f_wave, 1), 1)(R, Z, phi))
basis = jax.jit(monomials, static_argnums=2)


def exact(R, phi, Z):
    """B = grad psi x grad phi + F grad phi - grad_perp f', divergence free as F = 2 + R^2 lap_perp f."""
    dR, dZ = jax.grad(psi_wave)(R, Z, phi), jax.grad(psi_wave, 1)(R, Z, phi)
    return jnp.array([-dZ / R - jax.grad(fp_wave)(R, Z, phi), I_wave(R, Z, phi) / R,
                      dR / R - jax.grad(fp_wave, 1)(R, Z, phi)])


def quintic(corners):
    """Of a triangle: a, b, c, theta, x, z and the matrix from (f, f_xi, f_eta, f_xixi, f_xieta, f_etaeta) at its
    corners to the 20 coefficients. On each edge the normal derivative is cubic, so neighbours share it."""
    lengths = [np.linalg.norm(corners[(k + 1) % 3] - corners[k]) for k in range(3)]
    v = np.roll(corners, -int(np.argmax(lengths)), axis=0)  # the longest edge is the base
    t = (v[1] - v[0]) / max(lengths)
    b, c = (v[2] - v[0]) @ t, (v[2] - v[0]) @ np.array([-t[1], t[0]])
    a = max(lengths) - b
    local = np.array([[-b, 0], [a, 0], [0, c]])
    orders = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    rows = [np.array(basis(*p, d)) for p in local for d in orders]
    for k in (1, 2):
        edge = local[(k + 1) % 3] - local[k]
        line = local[k][:, None] + edge[:, None] * np.linspace(0, 1, 5)
        slope = edge[0] * np.array(basis(*line, (0, 1))) - edge[1] * np.array(basis(*line, (1, 0)))
        rows.append(np.array([1, -4, 6, -4, 1]) @ slope)  # no quartic part
    return (a, b, c, np.arctan2(t[1], t[0]), *v[0], 0, 0), v, np.linalg.inv(np.array(rows))[:, :18]


def write_projection(path, m, planes=8):
    """A 3D run of the fields above on 2 m^2 triangles over 1.2 < R < 2.2, |Z| < 0.5; returns the mesh vertices."""
    grid = np.stack(np.meshgrid(1.2 + np.arange(m + 1) / m, -0.5 + np.arange(m + 1) / m, indexing="ij"), -1)
    grid[1:-1, 1:-1] += np.random.default_rng(3).uniform(-0.2, 0.2, (m - 1, m - 1, 2)) / m
    squares = [(grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]) for i in range(m) for j in range(m)]
    elements, corners, inverse = zip(*(quintic(np.array(t)) for p, q, r, s in squares for t in ((p, q, r), (p, r, s))))
    elements, corners = np.array(elements), np.array(corners)
    d = 2 * np.pi / planes
    phi = d * np.arange(planes)
    # value and slope at both ends of a plane to the cubic in its local phi
    hermite3 = np.linalg.inv([[1, 0, 0, 0], [0, 1, 0, 0], [1, d, d**2, d**3], [0, 1, 2 * d, 3 * d**2]])
    c, s = np.cos(elements[:, 3]), np.sin(elements[:, 3])
    turn = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], 1)  # (R, Z) to (xi, eta)

    def project(func):
        def jet(x, p):
            g = lambda x: func(x[0], x[1], p)
            return g(x), jax.grad(g)(x), jax.hessian(g)(x)
        at = lambda p: jax.vmap(jax.vmap(lambda x: jax.jvp(lambda q: jet(x, q), (p,), (1.,))))(jnp.array(corners))
        nodal = []
        for value, grad, hess in jax.jit(jax.vmap(at))(phi):
            grad = np.einsum("nij,pnkj->pnki", turn, grad)
            hess = np.einsum("nia,pnkab,njb->pnkij", turn, hess, turn)
            nodal.append(np.concatenate([np.asarray(value)[..., None], grad, hess[..., 0, 0, None], hess[..., 0, 1, None],
                                         hess[..., 1, 1, None]], -1).reshape(planes, len(elements), 18))
        flat = np.stack([nodal[0], nodal[1], np.roll(nodal[0], -1, 0), np.roll(nodal[1], -1, 0)])
        return np.einsum("lq,qpnk,njk->pnlj", hermite3, flat, np.array(inverse)).reshape(-1, 80)

    with h5py.File(path, "w") as f:
        f.attrs.update({"version": 45, "itor": 1, "3d": 1, "b0_norm": 1e4, "l0_norm": 100.})
        g = f.create_group("equilibrium")
        g["mesh/elements"] = np.concatenate([np.c_[elements, np.full(len(elements), d), np.full(len(elements), p)] for p in phi])
        g["mesh"].attrs["nplanes"] = planes
        for name, func in (("psi", psi_wave), ("I", I_wave), ("fp", fp_wave)):
            g[f"fields/{name}"] = project(func)
    return corners


def test_projected_field_converges_is_continuous_and_divergence_free(tmp_path):
    """Halving the triangles and planes lowers the error of B 14 times and more (order 4 in the plane and in phi),
    and that of div B, a second derivative, 5 times and more. B, first derivatives of psi and f', does not jump across edges. jit, vmap and
    grad agree with the exact field."""
    x = np.random.default_rng(5).uniform([1.25, 0., -0.45], [2.15, 2 * np.pi, 0.45], (400, 3))
    field, error, div = jax.jit(jax.vmap(lambda p: exact(*p))), [], []
    for m in (4, 8):
        corners = write_projection(tmp_path / f"C{m}.h5", m, planes=4 * m)
        run = M3DC1(tmp_path / f"C{m}.h5", use_f=True)
        B = np.stack(run.b_cyl(*x.T), -1)
        error.append(np.abs(B - field(x)).max())
        xyz = jnp.array([x[:, 0] * np.cos(x[:, 1]), x[:, 0] * np.sin(x[:, 1]), x[:, 2]]).T
        div.append(np.abs(jax.jit(jax.vmap(lambda p: jnp.trace(run.dB_by_dX(p))))(xyz)).max())
    assert error[1] < error[0] / 14 and error[1] < 1e-4
    assert div[1] < div[0] / 5 and div[1] < 1e-3

    inner = [(p, q) for t in corners for p, q in zip(t, np.roll(t, -1, 0)) if min(abs((p + q)[1] / 2 - e) for e in (-.5, .5)) > 1e-9
             and min(abs((p + q)[0] / 2 - e) for e in (1.2, 2.2)) > 1e-9]
    p, q = np.array(inner).transpose(1, 0, 2)
    normal = np.stack([(p - q)[:, 1], (q - p)[:, 0]], -1) * 1e-7
    middle = 0.7 * p + 0.3 * q
    sides = [np.stack(run.b_cyl(*(middle + s * normal).T[:1], 1.1, (middle + s * normal)[:, 1])) for s in (-1, 1)]
    assert np.abs(sides[0] - sides[1]).max() < 1e-6
    phi = 2 * np.pi / 8 + np.array([-1e-8, 1e-8])  # and across a plane
    assert np.ptp(np.stack(run.b_cyl(1.7, phi, 0.1)), axis=1).max() < 1e-6

    magnitude = lambda f: lambda R: jnp.linalg.norm(jnp.array(f(R, 1.1, 0.1)))
    np.testing.assert_allclose(jax.grad(magnitude(run.b_cyl))(1.7), jax.grad(magnitude(exact))(1.7), rtol=1e-3)


def test_stellarator_map_derivatives(tmp_path):
    """grad B through the inverse of a curved map, first and second derivatives."""
    curved = lambda x, y: (3 + x + .02 * y**2, y - .03 * x**2)
    ones = [hermite(fit(lambda x, y: curved(x, y)[k]), False) for k in (0, 1)]
    path = write_run(tmp_path / "C1.h5", {"3d": 1, "igeometry": 1}, {"equilibrium": dict(
        psi=hermite(fit(lambda x, y: x**2 + y), False), I=hermite(fit(lambda x, y: x * y), False),
        fp=np.zeros((4, 4, 20)), rst=ones[0], zst=ones[1])}, PLANES, nplanes=2)
    run = M3DC1(path)
    (x, y), h = (v[3] for v in inside()), 1e-4
    R, Z = curved(x, y)
    f = lambda R: run.b_cyl(R, 0.3, Z)[1]
    slope = lambda g: float(g(R + h) - g(R - h)) / (2 * h)
    assert float(f(R)) == pytest.approx(x * y / R, rel=1e-11)
    assert float(jax.grad(f)(R)) == pytest.approx(slope(f), rel=1e-6)
    assert float(jax.grad(jax.grad(f))(R)) == pytest.approx(slope(jax.grad(f)), rel=1e-5)


def test_the_axial_position_of_a_straight_run_is_in_metres(tmp_path):
    """itor = 0 stores the axial coordinate in units of l0_norm, as R and Z: here 2 m."""
    zeros = np.zeros((4, 4, 20))
    path = write_run(tmp_path / "C1.h5", {"3d": 1, "itor": 0, "l0_norm": 200.},
                     {"equilibrium": dict(psi=hermite(fit(quad)), I=zeros)}, PLANES, nplanes=2)
    (R, Z), z = inside(), 1.2
    BR = M3DC1(path).b_cyl(2 * R, 2 * z, 2 * Z)[0]
    np.testing.assert_allclose(BR, -H(z) * derivatives(quad, R, Z)[1], rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("itor", [1, 0])
def test_the_phase_of_a_linear_run_is_an_angle(tmp_path, itor):
    """Re[(psi + i quad) exp(i n (angle - phase))], the angle being phi, or z / R0 in a straight run (here 2 m units)."""
    zeros, R0, n, phase = np.zeros((2, 20)), 2.5, 2, 0.4
    path = write_run(tmp_path / "C1.h5", dict(icomplex=1, ntor=n, itor=itor, rzero=R0, l0_norm=200.),
                     {"equilibrium": {}, "time_000": dict(psi=fit(psi), psi_i=fit(quad), I=fit(I), I_i=zeros,
                                                          fp=zeros, fp_i=zeros)})
    (R, Z), angle = inside(), 0.7
    BR = M3DC1(path, 0, phase=phase).b_cyl(2 * R, angle if itor else 2 * R0 * angle, 2 * Z)[0]
    c, s = np.cos(n * (angle - phase)), np.sin(n * (angle - phase))
    expected = -(c * derivatives(psi, R, Z)[1] - s * derivatives(quad, R, Z)[1]) / (R if itor else 1)
    np.testing.assert_allclose(BR, expected, rtol=1e-7, atol=1e-8)
