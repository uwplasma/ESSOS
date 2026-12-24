import json

import jax.numpy as jnp
import numpy as np
import pytest

from essos.__main__ import Outputs
from essos.cyclotron import (
    cold_resonant_field,
    cyclotron_layers,
    run_cyclotron,
    validate_cyclotron,
)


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


@pytest.mark.parametrize("species,harmonic,mhz", [("electron", 2, 84000.), ("proton", 1, 23.)])
def test_detuning_gradients(species, harmonic, mhz):
    import jax

    from essos.cyclotron import cold_detuning

    class Scaled(CircularEquilibrium):
        def __init__(self, scale):
            self.scale = scale

        def AbsB(self, point):
            return self.scale * super().AbsB(point)

    enable_x64 = jax.enable_x64 if hasattr(jax, 'enable_x64') else jax.experimental.enable_x64
    with enable_x64():
        def response(x):
            f, b, phi = x
            points = jnp.stack([jnp.array([s, 0., phi]) for s in (0.2, 0.8)])
            delta = cold_detuning(Scaled(b), points, mhz * 1e6 * f, species, harmonic)
            return 0.2 - 0.6 * delta[0] / (delta[1] - delta[0])

        x = jnp.array([1., 1., 0.1])
        target = cold_resonant_field(mhz * 1e6, species, harmonic)
        expected = target - 1 - np.sin(0.1)
        assert 0.2 < expected < 0.8
        assert float(response(x)) == pytest.approx(expected, abs=1e-12, rel=0)
        grad = jax.jit(jax.grad(response))(x)
        np.testing.assert_allclose(grad, [target, -target, -np.cos(0.1)], rtol=1e-12)
        for h in (1e-4, 1e-5):
            fd = np.array([(response(x + h*d) - response(x - h*d))/(2*h) for d in np.eye(3)])
            np.testing.assert_allclose(grad, fd, rtol=2e-8)


def test_detuning_edge():
    import jax

    from essos.cyclotron import cold_detuning

    field = CircularEquilibrium()
    def edge(f):
        return cold_detuning(field, jnp.array([1., 0., 0.]), f, "electron", 2)

    f = 2 / cold_resonant_field(1., "electron", 2)
    assert edge(f * 0.999) > 0 > edge(f * 1.001)
    assert abs(edge(f)) < 1e-6
    assert jax.grad(edge)(f) < 0
    for invalid in (0., -1., np.inf, np.nan):
        assert np.isnan(edge(invalid))


def test_section_input_contract():
    from essos.cyclotron import cold_detuning

    field = CircularEquilibrium()
    with pytest.raises(ValueError, match="must be a table"):
        validate_cyclotron([])
    with pytest.raises(ValueError, match="unknown keys"):
        validate_cyclotron(dict(SETTINGS, frequency_hz=84e9))
    with pytest.raises(ValueError, match="requires frequency_hz"):
        validate_cyclotron(dict(SETTINGS, resonances=[{"species": "alpha", "harmonic": 1}]))
    point = jnp.array([0.5, 0., 0.])
    with pytest.raises(ValueError, match="real scalar"):
        cold_detuning(field, point, [84e9], "electron", 2)
    with pytest.raises(ValueError, match="points must have shape"):
        cold_detuning(field, point[:2], 84e9, "electron", 2)
    field.coordinates = "cartesian"
    with pytest.raises(ValueError, match="VMEC-coordinate"):
        cold_detuning(field, point, 84e9, "electron", 2)
    with pytest.raises(ValueError, match="VMEC-coordinate"):
        cyclotron_layers(field, SETTINGS)


def test_nonfinite_section_is_rejected():
    class InvalidField(CircularEquilibrium):
        def AbsB(self, point):
            return jnp.where(point[0] == 1, jnp.nan, super().AbsB(point))

    with pytest.raises(ValueError, match="nonfinite"):
        cyclotron_layers(InvalidField(), SETTINGS)


def test_single_crossing_matches_detuning(tmp_path):
    from essos.cyclotron import cold_detuning

    field = CircularEquilibrium()
    line = SETTINGS["resonances"][0]
    settings = dict(SETTINGS, toroidal_angles_deg=[0], resonances=[line])
    out = Outputs(str(tmp_path / "single"), {"figures": True})
    summary = run_cyclotron(field, settings, out)
    assert summary["sections"][0]["contour_in_sampled_range"] == [True]
    with np.load(tmp_path / "single_cyclotron_layers.npz") as data:
        s = data["s"]
        points = jnp.stack((s, jnp.zeros_like(s), jnp.zeros_like(s)), axis=-1)
        detuning = cold_detuning(field, points, **line)
        np.testing.assert_allclose(detuning, data["B_T"][0, :, 0] - data["resonant_B_T"][0], atol=2e-7)
        assert np.count_nonzero(np.diff(np.signbit(detuning))) == 1
