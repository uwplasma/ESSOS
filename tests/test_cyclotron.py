import json

import jax.numpy as jnp
import numpy as np
import pytest

from essos.__main__ import Outputs
from essos.cyclotron import cold_resonant_field, cyclotron_layers, run_cyclotron, validate_cyclotron


class CircularEquilibrium:
    coordinates = "vmec"

    def to_xyz(self, point):
        s, theta, phi = point
        rho = jnp.sqrt(s)
        R = 3 + rho * jnp.cos(theta)
        return jnp.array([R * jnp.cos(phi), R * jnp.sin(phi), rho * jnp.sin(theta)])

    def AbsB(self, point):
        s, _, phi = point
        return 1 + s + jnp.sin(phi)


SETTINGS = {
    "toroidal_angles_deg": [0, 90],
    "radial_points": 5,
    "poloidal_points": 9,
    "resonances": [
        {"species": "electron", "frequency_hz": 84e9, "harmonic": 2},
        {"species": "proton", "frequency_hz": 38e6, "harmonic": 1, "label": "38 MHz H+"},
    ],
}


def test_cold_target_and_harmonics():
    electron = cold_resonant_field(70e9, "electron", 2)
    proton = cold_resonant_field(19e6, "proton", 1)
    deuteron = cold_resonant_field(19e6, "deuteron", 2)
    assert electron == pytest.approx(1.25034, rel=1e-5)
    assert proton == pytest.approx(1.2463, rel=1e-4)
    assert deuteron == pytest.approx(proton, rel=0.001)
    assert cold_resonant_field(70e9, "electron", 4) == electron / 2
    assert cold_resonant_field(35e9, "electron", 2) == electron / 2


@pytest.mark.parametrize("update, message", [
    ({"toroidal_angles_deg": [0, np.inf]}, "finite angles"),
    ({"radial_points": 1}, "radial_points"),
    ({"poloidal_points": True}, "poloidal_points"),
    ({"resonances": []}, "at least one"),
    ({"resonances": [{"species": "electron", "frequency_hz": 70e9, "harmonic": 2.5}]}, "harmonic"),
    ({"resonances": [{"species": "proton", "frequency_hz": -1, "harmonic": 1}]}, "frequency_hz"),
    ({"resonances": [{"species": [], "frequency_hz": 19e6, "harmonic": 1}]}, "species"),
    ({"resonances": [{"species": "proton", "frequency_hz": 19e6, "harmonic": 1, "label": "  "}]}, "label"),
])
def test_cyclotron_settings(update, message):
    with pytest.raises(ValueError, match=message):
        validate_cyclotron({**SETTINGS, **update})


def test_analytic_sections():
    data = cyclotron_layers(CircularEquilibrium(), SETTINGS)
    assert data["B_T"].shape == (2, 5, 9)
    np.testing.assert_allclose(data["B_T"][0, :, 0], 1 + data["s"])
    np.testing.assert_allclose(data["B_T"][1, :, 0], 2 + data["s"])
    np.testing.assert_allclose(data["R_m"][0, -1, :], 3 + np.cos(data["theta_rad"]), atol=3e-7)
    np.testing.assert_allclose(data["Z_m"][1, -1, :], np.sin(data["theta_rad"]), atol=3e-7)
    np.testing.assert_array_equal(data["contour_in_sampled_range"], [[True, False], [False, True]])


def test_outputs(tmp_path, monkeypatch):
    import matplotlib

    monkeypatch.setenv("MPLBACKEND", "Agg")
    matplotlib.use("Agg")
    out = Outputs(str(tmp_path / "case"), {"figures": True})
    summary = run_cyclotron(CircularEquilibrium(), SETTINGS, out, equilibrium="circular.nc")
    assert json.loads(json.dumps(summary)) == summary
    assert summary["equilibrium"] == "circular.nc"
    assert summary["sections"][0]["contour_in_sampled_range"] == [True, False]
    assert summary["resonances"][1]["label"] == "38 MHz H+"
    assert (tmp_path / "case_cyclotron_layers.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with np.load(tmp_path / "case_cyclotron_layers.npz", allow_pickle=False) as archive:
        assert archive["equilibrium"] == "circular.nc"
        assert archive["B_T"].shape == (2, 5, 9)
        np.testing.assert_array_equal(archive["contour_in_sampled_range"], [[True, False], [False, True]])
