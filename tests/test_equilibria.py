"""DESC and GVEC files read as :class:`essos.fields.Vmec` fields, against each code's own evaluation."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos.dynamics import Particles, Tracing
from essos.fields import Vmec, evaluate

INPUTS = Path(__file__).resolve().parents[1] / "examples" / "input_files"
WOUT = INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
DESC = INPUTS / "desc_LandremanPaul2021_QA_reactorScale_lowres.h5"  # DESC 0.17.4 VMECIO.load(WOUT, L=12, M=8, N=8)
GVEC = INPUTS / "GVEC_State_LandremanPaul2021_QA.dat"

# DESC 0.17.4 eq.compute of DESC at (rho, theta, zeta): R, Z, |B|, sqrt(g) in (rho, theta, zeta), B^theta, B^zeta
DESC_POINTS = {
    (0.644222453575, 6.165030259222, 6.169727901946):
        (12.79365930037, -0.009155096928489, 5.497052589546, 29.48400246532, -0.2144747867406, 0.4103961973598),
    (0.284390979489, 6.014328936414, 3.590184441371):
        (11.52595637312, 1.503395539857, 5.734237213942, 10.48161960774, -0.2153581152439, 0.4703666689619),
    (0.060154053457, 0.934711855896, 0.040268197392):
        (12.30345533297, -0.01619084352381, 5.886593460122, 2.150223798616, -0.190930079513, 0.4527977944549),
    (0.01, 3.633791723279, 0.589646489202):
        (10.67690584377, 1.628643215788, 5.913961276075, 0.3095848075152, -0.2254533677492, 0.5184488003575),
    (1.0, 0.55879910808, 2.692593769428):
        (11.79665828535, -2.389219837742, 5.363374645297, 48.06143787177, -0.2115733324688, 0.4349133604692),
}

# GVEC 1.5.1 State.evaluate at (rho, theta, zeta): R, Z, Jac, |B| (as in GKX's tests of the same state)
GVEC_POINTS = {
    (0.5, 0.1 + 4 * np.pi / 13, 0.05 + 3 * np.pi / 7): (0.915895018961, 0.0179840408617, 0.0128032497352,
                                                        0.980849645494),
    (0.9, 0.1 + 18 * np.pi / 13, 0.05 + np.pi / 7): (0.896670560857, -0.348827241278, 0.0232844446272,
                                                     1.05217319407),
}


@pytest.fixture(scope="module")
def desc():
    return Vmec(DESC, ntheta=8, nphi=8)


def test_desc_field_is_desc_s(desc):
    """u = -theta (DESC's theta turns clockwise in this file), s = rho^2 and sqrt(g)_s = -sqrt(g)_rho / 2 rho. The
    floor, 1e-5 of the peak near the axis, is the radial spline of :class:`Vmec` (101 surfaces)."""
    nodes = np.array(list(DESC_POINTS))
    ref = np.array(list(DESC_POINTS.values())).T
    points = jnp.c_[nodes[:, 0]**2, -nodes[:, 1], nodes[:, 2]]
    xyz = evaluate(desc, points, "to_xyz")
    contra = evaluate(desc, points, "B_contravariant")
    got = [jnp.hypot(xyz[:, 0], xyz[:, 1]), xyz[:, 2], evaluate(desc, points, "AbsB"),
           -evaluate(desc, points, "sqrtg") * 2 * nodes[:, 0], -contra[:, 1], contra[:, 2]]
    for g, r in zip(got, ref):
        np.testing.assert_allclose(g, r, rtol=0, atol=2e-5 * np.abs(r).max())


def test_gvec_field_is_gvec_s():
    """GVEC's phi = -zeta and u = theta; |B| carries GVEC's iota, interpolated from the state's own samples."""
    gvec = Vmec(GVEC, ntheta=8, nphi=8)
    for (rho, theta, zeta), (R, Z, jac, B) in GVEC_POINTS.items():
        point = jnp.array([rho**2, theta, -zeta])
        xyz = gvec.to_xyz(point)
        np.testing.assert_allclose([jnp.hypot(xyz[0], xyz[1]), xyz[2], -gvec.sqrtg(point) * 2 * rho,
                                    gvec.AbsB(point)], [R, Z, jac, B], rtol=1e-6)


@pytest.mark.slow
def test_vmec_and_desc_give_the_same_orbits(desc):
    """The DESC file is a spectral fit of the VMEC surfaces, 2e-4 m from them: 3.5 MeV alphas born at the same
    (s, u, phi) on s = 0.25 are 4e-3 m apart after 1e-6 s (13 m of orbit) and drift apart with the transit phase
    (0.3 m after 1e-5 s)."""
    vmec = Vmec(WOUT, ntheta=8, nphi=8)
    x0 = jnp.array([[0.25, 0.3, 0.1], [0.25, 2.0, 0.7], [0.25, 4.0, 1.3], [0.25, 5.5, 2.5]])
    pitch = jnp.array([0.9, -0.5, 0.15, -0.1])
    paths = [jax.vmap(jax.vmap(f.to_xyz))(Tracing(
        field=f, model="GuidingCenterAdaptative", particles=Particles(initial_xyz=x0, initial_vparallel_over_v=pitch),
        maxtime=1e-6, times_to_trace=2).trajectories[..., :3]) for f in (vmec, desc)]
    assert float(jnp.abs(paths[0] - paths[1]).max()) < 1e-2


def test_desc_field_line_has_desc_s_iota(desc):
    """A field line at s = 0.5 winds d u / d phi = -iota: DESC's iota there is -0.41914 (u = -theta)."""
    tracing = Tracing(field=desc, model="FieldLineAdaptative", initial_conditions=jnp.array([[0.5, 0.0, 0.0]]),
                      maxtime=200.0, times_to_trace=200, atol=1e-10, rtol=1e-10)
    s, u, phi = np.asarray(tracing.trajectories[0]).T
    np.testing.assert_allclose(s, 0.5, atol=1e-7)
    iota = np.polyfit(phi, np.unwrap(u), 1)[0]
    assert iota == pytest.approx(0.41914, rel=1e-3)


def _edited_desc(tmp_path, edit):
    """A copy of the DESC file with ``edit(h5py.File)`` applied."""
    import shutil

    h5py = pytest.importorskip("h5py")  # optional: the essos[m3dc1] extra
    path = tmp_path / "desc.h5"
    shutil.copy(DESC, path)
    with h5py.File(path, "r+") as f:
        edit(f)
    return path


def _replace(f, name, value):
    del f[name]
    f[name] = value


@pytest.mark.parametrize("edit, message", [
    (lambda f: _replace(f, "__class__", b"desc.equilibrium.equilibrium.Surface"), "not a DESC Equilibrium"),
    (lambda f: _replace(f, "_sym", False), "stellarator-symmetric"),
    (lambda f: _replace(f, "_iota", b"None"), "neither an iota nor a current"),
    (lambda f: _replace(f["_iota"], "__class__", b"desc.profiles.MTanhProfile"), "MTanhProfile profiles are not read"),
])
def test_desc_rejects_unreadable_files(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        Vmec(_edited_desc(tmp_path, edit), ntheta=4, nphi=4, ns=5)


def test_desc_family_and_current_profile(tmp_path):
    """The last member of an EquilibriaFamily is read, with a PowerSeriesProfile current in place of the iota:
    I = 0 changes |B| of the QA by under 10% (its iota, set by the current, is not the file's)."""
    h5py = pytest.importorskip("h5py")

    def current(f):
        _replace(f, "_iota", b"None")
        del f["_current"]
        node = f.create_group("_current")
        node["__class__"], node["_params"] = b"desc.profiles.PowerSeriesProfile", np.zeros(1)
        node.create_group("_basis")["_modes"] = np.zeros((1, 3), int)
    single = _edited_desc(tmp_path, current)
    family = tmp_path / "family.h5"
    with h5py.File(family, "w") as out, h5py.File(single) as src:
        out["__class__"] = b"desc.equilibrium.equilibrium.EquilibriaFamily"
        for name in ("0", "1"):
            member = out.require_group(f"_equilibria/{name}")
            for key in src:
                src.copy(key, member)
    point = jnp.array([0.5, 0.3, 0.1])
    B = float(Vmec(family, ntheta=4, nphi=4, ns=5).AbsB(point))
    assert B == pytest.approx(float(Vmec(DESC, ntheta=4, nphi=4, ns=5).AbsB(point)), rel=0.1)


def test_not_an_equilibrium_file(tmp_path):
    from netCDF4 import Dataset
    path = tmp_path / "other.nc"
    with Dataset(path, "w") as nc:
        nc.createVariable("x", "f8", ())
    with pytest.raises(ValueError, match="not a VMEC wout, a DESC output or a GVEC state"):
        Vmec(path)


def test_gvec_rejects_other_layouts(tmp_path):
    text = GVEC.read_text()
    for old, new, message in [("## grid: nElems", "# grid", "not a GVEC state file"),
                              ("17,      21,       1", "17,      21,       2", "which_hmap"),
                              ("15,       5,       4,      49,       1,       0",
                               "15,       5,       3,      49,       1,       0", "continuity deg - 1")]:
        assert old in text
        path = tmp_path / "gvec.dat"
        path.write_text(text.replace(old, new, 1))
        with pytest.raises(ValueError, match=message):
            Vmec(path)


def test_fortran_numbers():
    """Fortran writes three-digit exponents without the E, and D for double precision."""
    from essos.equilibria import _numbers
    np.testing.assert_allclose(_numbers(["1.5D+00, 2.5-100", "-3.0E-02"]), [1.5, 2.5e-100, -0.03])
