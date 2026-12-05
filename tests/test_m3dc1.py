"""The M3D-C1 reader on a generated two-element output: the reduced quintic holds any quartic exactly."""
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
