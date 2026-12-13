"""Point-dipole arrays: the response of one dipole, the toroidal background, and a small bounded optimization."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from essos.dipoles import dipole_sites, optimize_dipoles, toroidal_field
from essos.fields import Vmec
from essos.surfaces import SurfaceRZFourier

jax.config.update("jax_enable_x64", True)
WOUT = Path(__file__).resolve().parents[1] / "examples" / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"


def test_one_dipole_gives_the_analytic_field():
    """B = mu0/(4 pi) (3 (m.r) r / r^5 - m / r^3) at r = (0, 0, 2) m from m = (0, 0, 1e6) A m^2: 2 mu0 m / (4 pi r^3) = 0.025 T
    along z, and the normal component of the optimizer's response matrix agrees with it."""
    from essos._winding_surface import dipole_induction_matrix
    from essos.fields import PointDipoleField
    field = PointDipoleField(jnp.zeros((1, 3)), jnp.array([[0.0, 0.0, 1e6]]))
    np.testing.assert_allclose(field.B(jnp.array([0.0, 0.0, 2.0])), [0, 0, 1e-7 * 2e6 / 8], rtol=1e-12)
    point, normal = jnp.array([[0.3, -0.2, 2.0]]), jnp.array([[0.6, 0.0, 0.8]])
    G = dipole_induction_matrix(jnp.zeros((1, 3)), point, jnp.array([[0.0, 0.0, 1.0]]), normal)
    np.testing.assert_allclose(G[0, 0] * 1e6, field.B(point[0]) @ normal[0], rtol=1e-12)


def test_toroidal_background_is_b0_r0_over_r():
    field = toroidal_field(5.0, 8.0)
    np.testing.assert_allclose(field.B(jnp.array([0.0, 10.0, 1.0])), [-4.0, 0.0, 0.0], rtol=1e-12)


def test_dipoles_lower_the_normal_field_within_their_bound():
    """256 dipoles one minor radius outside a QA boundary in a toroidal field: the area-weighted rms B.n on the 512
    fitted points falls at least 2-fold (measured 1.58 to 0.69 T, 2.3-fold), and no moment exceeds its bound."""
    vmec = Vmec(str(WOUT)).scaled_to_aries_cs()
    target = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=16, nphi=32, close=False)
    winding = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=8, nphi=32, close=False)
    positions, directions = dipole_sites(winding, float(vmec.Aminor_p))
    background = toroidal_field(float(vmec.volavgB), float(vmec.r_axis))
    field, amplitudes, metrics = optimize_dipoles(target, background, positions, directions, 3e7, 200)
    assert metrics["after"]["rms_Bn_T"] < metrics["before"]["rms_Bn_T"] / 2
    assert np.abs(amplitudes).max() <= 3e7 * (1 + 1e-12) and metrics["dipoles"] == 256
    np.testing.assert_allclose(np.linalg.norm(np.asarray(field.moments), axis=1), np.abs(amplitudes), rtol=1e-12)
