"""The command line ``essos case.toml``: every example is valid, the reference in the docs is the one the code
validates against, bad input names the table and key, and reduced cases run end to end."""
import io
import re
import time
from pathlib import Path

import numpy as np
import pytest

from essos.__main__ import check, echo, main, reference, run, tomllib
from essos.tasks import Heartbeat, clock

INPUTS = Path(__file__).parent.parent / "examples" / "input_files"
EXAMPLES = sorted(INPUTS.glob("*.toml"))
WINDING_CASE = INPUTS.parent / "fieldline_tracing" / "signed_poincare_winding.toml"
WAVE_CASES = sorted((INPUTS.parent / "particle_tracing").glob("alfven_perturbation_*.toml"))
WOUT = INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
COILS = INPUTS / "ESSOS_biot_savart_LandremanPaulQA.json"
FIELD = f'[field]\nwout = "{WOUT}"\n'
TRACE = FIELD + "\n[trace]\n"


def _case(name):
    return tomllib.loads((INPUTS / name).read_text())


@pytest.mark.parametrize("example", [*EXAMPLES, WINDING_CASE, *WAVE_CASES], ids=lambda p: p.stem)
def test_every_example_is_valid(example):
    check(tomllib.loads(example.read_text()), example.parent)


def test_docs_list_every_key_with_the_defaults_the_code_uses(capsys):
    assert reference() in (Path(__file__).parent.parent / "docs" / "command_line.rst").read_text()
    assert main(["--help"]) == 0 and reference() in capsys.readouterr().out
    assert main([]) == 2 and main(["a.toml", "b.toml"]) == 2 and "usage" in capsys.readouterr().err


@pytest.mark.parametrize("text, message", [
    ("", "needs a [field] table"),
    (FIELD, "needs an [optimize], [qfm], [dipoles], [cyclotron] or [trace] table"),
    (f'[field]\ncoils = "{COILS}"\n[dipoles]\nmax_moment_A_m2 = 1\n', "[dipoles] needs [field] wout"),
    (FIELD + f'coils = "{COILS}"\n[dipoles]\nmax_moment_A_m2 = 1\ntoroidal_field_T = 2\n',
     "toroidal_field_T is unused"),
    (FIELD + "[qfm]\n", "[qfm] needs [field] wout, for the start surface, and coils"),
    (FIELD + f'coils = "{COILS}"\n[qfm]\ns = 1.5\n', "[qfm] s: expected a number in (0, 1]"),
    ("field = 3\n", "[field] must be a table"),
    (FIELD + "[traec]\n", "unknown table [traec] (did you mean trace?)"),
    (TRACE + "tme_s = 1e-5\n", "unknown key tme_s (did you mean time_s?)"),
    (TRACE + 'particles = "ten"\n', "[trace] particles: expected a positive integer, got 'ten'"),
    (TRACE + "particles = 0\n", "[trace] particles: expected a positive integer, got 0"),
    (TRACE + "particles = -3\n", "[trace] particles: expected a positive integer"),
    (TRACE + "particles = 2.5\n", "[trace] particles: expected a positive integer"),
    (TRACE + "time_s = 0\n", "[trace] time_s: expected a positive number, got 0"),
    (TRACE + "time_s = -1e-5\n", "[trace] time_s: expected a positive number"),
    (TRACE + 'time_s = "1e-5"\n', "[trace] time_s: expected a positive number, got '1e-5'"),
    (TRACE + "time_s = true\n", "[trace] time_s: expected a positive number, got True"),
    (TRACE + "time_s = nan\n", "[trace] time_s: expected a positive number"),
    (TRACE + "s = 1.5\n", "[trace] s: expected a number in [0, 1] or a list of them, got 1.5"),
    (TRACE + "s = -0.1\n", "[trace] s: expected a number in [0, 1] or a list of them, got -0.1"),
    (TRACE + "s = [0.2, 1.2]\n", "[trace] s: expected a number in [0, 1] or a list of them, got [0.2, 1.2]"),
    (TRACE + "s = []\n", "[trace] s: expected a number in [0, 1] or a list of them"),
    (TRACE + 's = ["a"]\n', "[trace] s: expected a number in [0, 1] or a list of them"),
    (TRACE + "s = nan\n", "[trace] s: expected a number in [0, 1]"),
    (TRACE + 'model = "field_line"\ns = 0.3\n', "[trace] s: not used by model field_line"),
    (FIELD + "scale_to_aries_cs = 1\n\n[trace]\n", "[field] scale_to_aries_cs: expected true or false, got 1"),
    (f'[field]\ncoils = "{COILS}"\nscale_to_aries_cs = true\n\n[trace]\npositions = [[1.2, 0, 0]]\n',
     "[field] scale_to_aries_cs = true needs wout and no coils"),
    (f'[field]\nwout = "{WOUT}"\ncoils = "{COILS}"\nscale_to_aries_cs = true\n\n[trace]\n',
     "[field] scale_to_aries_cs = true needs wout and no coils"),
    (TRACE + 'pitch = [0.5, "a"]\n', "[trace] pitch: expected a number in [-1, 1]"),
    (TRACE + "particles = 2\npitch = [0.5, 0.1, 0.2]\n", "[trace] pitch: 3 values for 2 particles"),
    (TRACE + "positions = [[0.5, 0.0]]\n", "[trace] positions: expected a list of"),
    (TRACE + "positions = [[0.5, 0, 0]]\ns = 0.3\n", "leave out particles and s"),
    (TRACE + "positions = [[0.5, 0, 0]]\nparticles = 1\n", "leave out particles and s"),
    (TRACE + 'birth = "line"\n', '[trace] birth: expected "surface" or "volume"'),
    (TRACE + 'birth = "volume"\ns = 0.3\n', '[trace] s: not used by birth = "volume"'),
    (TRACE + 'model = "gc"\n', '[trace] model: expected "guiding_center", "boozer", "full_orbit" or "field_line"'),
    (TRACE + 'model = "field_line"\ntime_s = 1.0\n', "[trace] time_s: not used by model field_line"),
    (TRACE + "toroidal_turns = 3\n", "[trace] toroidal_turns: not used by model guiding_center"),
    (TRACE + 'model = "full_orbit"\n', 'model "full_orbit" needs coils'),
    (TRACE + '\n[output]\nfigures = "yes"\n', "[output] figures: expected true or false, got 'yes'"),
    (f'[field]\ncoils = "{COILS}"\n\n[trace]\n', "[trace] needs positions"),
    (f'[field]\nwout = "{WOUT}"\ncoils = "{COILS}"\n\n[optimize]\n', "[optimize] needs [field] wout and no coils"),
    (f'[field]\ncoils = "{COILS}"\nelectric_field = "{INPUTS / "Er.h5"}"\n\n[trace]\npositions = [[1.2, 0, 0]]\n',
     "electric_field needs wout and no coils"),
    ('[field]\nwout = "missing.nc"\n\n[trace]\n', "[field] wout: no file"),
    (FIELD + "\n[optimize]\n\n[[species]]\ncharge_e = 1\nmass_amu = 2\ndensity_m3 = 1e20\ntemperature_eV = 1e3\n",
     "[[species]] needs a [trace] table"),
    (TRACE + "\n[species]\ncharge_e = 1\n", "[[species]] must be an array of tables"),
    (TRACE + "\n[[species]]\ncharge_e = 1\ndensity_m3 = 1e20\ntemperature_eV = 1e3\n", "[[species]] 1 needs mass_amu"),
    (TRACE + "\n[[species]]\ncharge_e = 0\nmass_amu = 2\ndensity_m3 = 1e20\ntemperature_eV = 1e3\n",
     "[[species]] 1 charge_e: expected a non-zero number, got 0"),
    (TRACE + "\n[[species]]\ncharge_e = 1\nmass_amu = 2\ndensity_m3 = [1e20, 1e19]\ntemperature_eV = 1e3\n",
     "[[species]] 1 density_m3: a list needs one value per point of an s grid"),
    (TRACE + "\n[[species]]\ncharge_e = 1\nmass_amu = 2\ndensity_m3 = 1e20\ntemperature_eV = 1e3\ns = [0.5, 0.2]\n",
     "[[species]] 1 s: expected an increasing list"),
    (f'[field]\nelectric_field = "{INPUTS / "Er.h5"}"\n\n[trace]\n', "[field] needs wout and/or coils"),
    (f'[field]\nwout = "{WOUT}"\nelectric_field = "{INPUTS / "Er.h5"}"\n\n[trace]\nmodel = "field_line"\n',
     "field lines take no [[species]] or electric_field"),
    (TRACE + "\n[[species]]\ncharge_e = 1\nmass_amu = 2\ndensity_m3 = [1e20, 1e19]\ntemperature_eV = 1e3\ns = [0, 1]\n"
     "\n[[species]]\ncharge_e = -1\nmass_amu = 5e-4\ndensity_m3 = 1e20\ntemperature_eV = 1e3\ns = [0, 0.5, 1]\n",
     "[[species]] s: every species needs the same grid"),
    (TRACE + '\ncollision_solver = "native"\n', "[trace] collision_solver = 'native' requires guiding_center"),
    (TRACE + "\nspatial_diffusion = true\n", "[trace] spatial_diffusion requires guiding_center"),
    ("[field\n", "line 1"),
])
def test_bad_input_names_the_table_and_key(tmp_path, capsys, text, message):
    case = tmp_path / "case.toml"
    case.write_text(text)
    assert main([str(case)]) == 1
    assert message in capsys.readouterr().err
    assert main([str(tmp_path / "missing.toml")]) == 1 and "missing.toml" in capsys.readouterr().err


def test_paths_outputs_and_a_second_run(tmp_path, monkeypatch, capsys):
    """Inputs are read beside the case file and outputs written to [output] directory, created if missing,
    and overwritten by a second run."""
    (tmp_path / "case").mkdir()
    (tmp_path / "case" / "coils.json").write_bytes(COILS.read_bytes())
    (tmp_path / "case" / "lines.toml").write_text('[field]\ncoils = "coils.json"\n\n[trace]\nmodel = "field_line"\n'
                                                  'positions = [[1.25, 0, 0]]\ntoroidal_turns = 2\n\n'
                                                  '[output]\ndirectory = "out/lines"\n')
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        assert main(["case/lines.toml"]) == 0
        saved = np.load("out/lines/lines_trace.npz")
        assert saved["trajectories"].shape == (1, 200, 3) and Path("out/lines/lines_poincare.png").is_file()


def _vtk(path):
    """Names and sizes of the data arrays of a VTK XML file with raw appended data, from its XML header."""
    import xml.etree.ElementTree as ET
    head = ET.fromstring(Path(path).read_bytes().split(b"<AppendedData")[0].decode() + "</VTKFile>")
    piece = head.find(".//Piece")
    points = piece.get("NumberOfPoints") or np.prod([int(b) - int(a) + 1 for a, b in
                                                     zip(*[iter(piece.get("Extent").split())] * 2)])
    return int(points), {a.get("Name") for a in head.iter("DataArray")}


def test_outputs_load_back(tmp_path, monkeypatch, capsys):
    """A trace with every output: the files exist, stay small, load back, and the summary on disk is the one returned;
    single-precision trajectories agree with the double-precision end states to 6e-8."""
    import json

    monkeypatch.chdir(tmp_path)
    summary = run(tomllib.loads(TRACE + "particles = 3\ntime_s = 2e-6\nsaved_times = 20\n\n[output]\nvtk = true\n"
                                "vtk_particles = 2\n"), ".", "case")
    assert "loss fraction over resolved orbits at 2e-06 s:" in capsys.readouterr().out
    assert json.loads(Path("case_summary.json").read_text()) == json.loads(json.dumps(summary, default=float))
    names = {"trace.npz", "orbits.vtu", "boundary.vts", "orbits.png", "losses.png", "energy.png"}
    assert set(summary["files"]) == names
    assert all(0 < Path(f"case_{n}").stat().st_size == summary["files"][n] < 300_000 for n in names)
    assert {"B_VMEC"} <= _vtk("case_boundary.vts")[1]
    points, arrays = _vtk("case_orbits.vtu")
    assert {"time", "energy_eV", "lost", "index"} <= arrays and points == 2 * 20
    saved = np.load("case_trace.npz")
    assert saved["trajectories"].dtype == np.float32 and saved["trajectories"].shape == (3, 20, 4)
    assert saved["end_state"].dtype == saved["energy_eV"].dtype == np.float64
    np.testing.assert_allclose(saved["trajectories"][:, -1], saved["end_state"], rtol=6e-8)
    assert summary["trace"]["launched"] == 3 and summary["trace"]["max_relative_energy_change"] < 1e-6


@pytest.mark.parametrize("extra, lost", [("positions = [[0.3, 0, 0], [0.5, 2, 1]]\npitch = 0.9\n", 0),
                                         ("positions = [[0.9, 0, 0], [0.9, 2, 1]]\npitch = 0.0\nenergy_eV = 1e9\n", 2)])
def test_no_particle_or_every_particle_lost(tmp_path, monkeypatch, extra, lost):
    monkeypatch.chdir(tmp_path)
    Path("case.toml").write_text(TRACE + extra + "time_s = 2e-6\n\n[output]\nfigures = false\n")
    assert main(["case.toml"]) == 0
    saved = np.load("case_trace.npz")
    assert np.sum(saved["lost_times"] >= 0) == lost and saved["loss_fractions"][-1] == lost / 2
    assert sorted(p.name for p in Path(".").iterdir()) == ["case.toml", "case_summary.json", "case_trace.npz"]


def test_a_small_optimization_then_trace_writes_every_coil_output(tmp_path, monkeypatch):
    """One coil per half period, order 1, three evaluations: the coil files, figures and VTK arrays exist."""
    monkeypatch.chdir(tmp_path)
    summary = run(tomllib.loads(FIELD + "\n[optimize]\ncoils_per_half_period = 1\norder = 1\nsegments = 12\n"
                                "max_evaluations = 3\n\n[trace]\nparticles = 2\ntime_s = 1e-6\nsaved_times = 10\n\n"
                                "[output]\nvtk = true\n"), ".", "case")
    assert {"coils.json", "coils.vtu", "boundary.vts", "coils.png", "optimization.png", "orbits.png"} <= set(
        summary["files"])
    points, arrays = _vtk("case_coils.vtu")
    assert points == 4 * 13 and "current_A" in arrays  # 1 coil x 2 nfp x 2 (stellarator symmetry), closed
    assert {"B_dot_n_over_B", "B_BiotSavart", "B_VMEC"} <= _vtk("case_boundary.vts")[1]
    assert summary["optimize"]["evaluations"] <= 4 and len(summary["optimize"]["lengths_m"]) == 1


def test_a_failed_orbit_or_optimization_is_an_error(tmp_path, monkeypatch, capsys):
    """An orbit that reaches max_steps is neither lost nor confined, and makes the run fail after saving it."""
    import types

    import scipy.optimize

    monkeypatch.chdir(tmp_path)
    (tmp_path / "case.toml").write_text(TRACE + "particles = 2\ntime_s = 1e-5\nmax_steps = 2\n\n"
                                        "[output]\nfigures = false\n")
    assert main(["case.toml"]) == 1
    assert "2 of 2 trajectories failed" in capsys.readouterr().err
    assert np.isnan(np.load("case_trace.npz")["lost_times"]).all()

    (tmp_path / "case.toml").write_text(FIELD + "\n[optimize]\ncoils_per_half_period = 1\norder = 1\nsegments = 8\n")
    monkeypatch.setattr(scipy.optimize, "minimize",
                        lambda f, x0, **kwargs: types.SimpleNamespace(x=x0, fun=np.nan, nfev=1, message="ABNORMAL"))
    assert main(["case.toml"]) == 1
    assert "coil optimization failed" in capsys.readouterr().err


QH = INPUTS / "wout_QH_simple_scaled.nc"  # volavgB 5.6678 T, Aminor_p 1.7 m: not of ARIES-CS size


def test_aries_cs_scaling_is_that_of_vmex_and_the_definitions():
    """The factors are those of vmex.core.scaling.aries_cs_scales for this wout (read from VMEX 0.16), the scaled field
    is the similar configuration, and its volume-rms |B| and minor radius, computed from the tables and from the boundary
    rather than read from the wout, are the ARIES-CS ones."""
    import jax
    import jax.numpy as jnp

    from essos.fields import ARIES_CS, Vmec
    from essos.surfaces import SurfaceRZFourier

    vmec = Vmec(str(QH))
    scaled = vmec.scaled_to_aries_cs()
    b, r = 1.0347170957973226, 1.0025882352940814  # VMEX: 5.8646 / volavgB and 1.7044 / Aminor_p
    assert float(scaled.Aminor_p) == pytest.approx(ARIES_CS[1], rel=1e-12) == pytest.approx(r * float(vmec.Aminor_p))
    points = jnp.array([[0.2, 0.7, 0.1], [0.6, 2.9, 0.4], [0.9, 5.0, 0.2]])
    for name, factor in (("AbsB", b), ("sqrtg", r**3)):
        np.testing.assert_allclose(jax.vmap(getattr(scaled, name))(points), factor * jax.vmap(getattr(vmec, name))(points),
                                   rtol=1e-12)
    np.testing.assert_allclose(jax.vmap(scaled.to_xyz)(points), r * jax.vmap(vmec.to_xyz)(points), rtol=1e-12)
    np.testing.assert_allclose(jax.vmap(scaled.B_contravariant)(points), b / r * jax.vmap(vmec.B_contravariant)(points),
                               rtol=1e-12)
    # sqrt(<B^2>) = sqrt(int B^2 sqrt(g) / int sqrt(g)) on midpoint grids, one field period: the wout's volavgB to 1e-3.
    s, theta, phi = np.meshgrid((np.arange(24) + 0.5) / 24, (np.arange(24) + 0.5) * 2 * np.pi / 24,
                                (np.arange(24) + 0.5) * 2 * np.pi / vmec.nfp / 24, indexing="ij")
    grid = jnp.stack([s.ravel(), theta.ravel(), phi.ravel()], 1)
    B, g = jax.vmap(scaled.AbsB)(grid), jnp.abs(jax.vmap(scaled.sqrtg)(grid))
    assert float(jnp.sqrt(jnp.sum(B**2 * g) / jnp.sum(g))) == pytest.approx(ARIES_CS[0], rel=1e-3)
    # sqrt(mean cross-section area / pi) from the boundary, five toroidal angles in a half period: Aminor_p of VMEC, to 1e-3.
    theta, areas = jnp.linspace(0, 2 * np.pi, 256, endpoint=False), []
    for phi in (np.arange(5) + 0.5) * np.pi / vmec.nfp / 5:
        xyz = np.asarray(jax.vmap(scaled.to_xyz)(jnp.stack([jnp.ones(256), theta, jnp.full(256, phi)], 1)))
        R, Z = np.hypot(xyz[:, 0], xyz[:, 1]), xyz[:, 2]
        areas.append(0.5 * abs(np.sum(R * np.roll(Z, -1) - np.roll(R, -1) * Z)))
    assert np.sqrt(np.mean(areas) / np.pi) == pytest.approx(ARIES_CS[1], rel=1e-3)
    assert float(scaled.scaled(1 / b, 1 / r).Aminor_p) == pytest.approx(float(vmec.Aminor_p), rel=1e-12)
    np.testing.assert_allclose(SurfaceRZFourier.from_vmec(scaled).gamma, r * SurfaceRZFourier.from_vmec(vmec).gamma,
                               rtol=1e-12)
    assert scaled.volavgB == pytest.approx(ARIES_CS[0], rel=1e-3)  # computed from the tables: a scaled Vmec has no wout
    assert float(scaled.scaled_to_aries_cs().Aminor_p) == pytest.approx(ARIES_CS[1], rel=1e-12)


def test_scaling_is_on_with_a_wout_and_off_with_coils_unless_stated(tmp_path, monkeypatch):
    """The default of scale_to_aries_cs is true for a wout alone and false with coils, without an error; false keeps
    the wout. The shared decks in input_files state the key, true only without coils."""
    monkeypatch.chdir(tmp_path)
    trace = "\n[trace]\ns = 0.3\nparticles = 2\ntime_s = 1e-7\n\n[output]\nfigures = false\n"
    on = run(tomllib.loads(f'[field]\nwout = "{QH}"\n' + trace), ".", "on")["aries_cs_scaling"]
    assert on["b_scale"] == pytest.approx(1.0347170957973226)
    assert "aries_cs_scaling" not in run(tomllib.loads(f'[field]\nwout = "{QH}"\nscale_to_aries_cs = false\n' + trace), ".", "off")
    both = f'[field]\nwout = "{QH}"\ncoils = "{INPUTS / "ESSOS_biot_savart_LandremanPaulQA.json"}"\n'
    assert "aries_cs_scaling" not in run(tomllib.loads(both + trace.replace("s = 0.3\nparticles = 2", "positions = [[1.2, 0, 0]]")),
                                         ".", "coils")
    for example in EXAMPLES:
        field = tomllib.loads(example.read_text())["field"]
        assert field["scale_to_aries_cs"] is ("coils" not in field), example.name


@pytest.mark.parametrize("s, lost", [(0, 0), (1, 4), (0.5, None)])
def test_start_surfaces_zero_one_and_inside(tmp_path, monkeypatch, s, lost):
    """Births sit on the surface s: on the axis, on the boundary (every orbit starts lost or leaves at once), inside."""
    monkeypatch.chdir(tmp_path)
    summary = run(tomllib.loads(TRACE.replace("[trace]\n", f"[trace]\ns = {s}\nparticles = 4\ntime_s = 2e-7\n")
                                + "\n[output]\nfigures = false\n"), ".", "case")
    saved = np.load("case_trace.npz")
    np.testing.assert_array_equal(saved["start"][:, 0], s)
    assert summary["trace"]["inputs"]["s"] == s and summary["trace"]["unresolved"] == 0
    assert lost is None or summary["trace"]["lost"] == lost


def test_field_lines_in_a_wout_field_are_drawn_with_its_boundary(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    summary = run(tomllib.loads(FIELD + '\n[trace]\nmodel = "field_line"\nparticles = 2\ntoroidal_turns = 2\n'), ".", "case")
    assert "loss fraction over resolved field lines at 12.6 rad:" in capsys.readouterr().out
    assert "poincare.png" in summary["files"] and np.load("case_trace.npz")["poincare_R"].size > 0


def test_a_list_of_start_surfaces_is_dealt_out_in_turn(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run(tomllib.loads(TRACE.replace("[trace]\n", "[trace]\ns = [0.2, 0.6, 0.9]\nparticles = 7\ntime_s = 2e-7\n")
                      + "\n[output]\nfigures = false\n"), ".", "case")
    np.testing.assert_array_equal(np.load("case_trace.npz")["start"][:, 0], [0.2, 0.6, 0.9, 0.2, 0.6, 0.9, 0.2])


@pytest.mark.parametrize("coils", [False, True])
def test_volume_births_in_a_wout_or_a_coil_field(tmp_path, monkeypatch, coils):
    monkeypatch.chdir(tmp_path)
    field = FIELD + (f'coils = "{COILS}"\n' if coils else "")
    summary = run(tomllib.loads(field + '\n[trace]\nbirth = "volume"\nparticles = 3\ntime_s = 1e-7\n\n[output]\nfigures = false\n'),
                  ".", "case")
    assert summary["trace"]["launched"] == 3 and np.load("case_trace.npz")["start"].shape[0] == 3


def test_births_follow_the_volume_element():
    """The fraction of births on the outboard half of the surface is that of the integral of sqrt(g), not 1/2."""
    import jax
    import jax.numpy as jnp

    from essos.__main__ import _births
    from essos.fields import Vmec

    vmec = Vmec(str(WOUT))
    theta, phi = _births(vmec, 0.5, 20000, np.random.default_rng(0))
    assert phi.max() > 2 * np.pi * 0.9 and phi.min() < 0.1
    t, p = np.meshgrid((np.arange(64) + 0.5) * 2 * np.pi / 64, (np.arange(64) + 0.5) * 2 * np.pi / 64)
    g = np.abs(np.asarray(jax.vmap(vmec.sqrtg)(jnp.stack([jnp.full(t.size, 0.5), t.ravel(), p.ravel()], 1))))
    expected = g[np.cos(t.ravel()) > 0].sum() / g.sum()
    observed = np.mean(np.cos(theta) > 0)
    assert expected > 0.52 and abs(observed - expected) < 4 * np.sqrt(expected * (1 - expected) / 20000)


def test_scaling_with_an_optimization_and_an_electric_field(tmp_path, monkeypatch):
    """Both use the scaled equilibrium: the coils carry its on-axis |B| (the wout's, times the factor), and Er stays in V/m
    of the scaled device, whose minor radius sets E_s."""
    pytest.importorskip("h5py")
    from essos.electric_field import Electric_field_flux
    from essos.fields import Vmec

    monkeypatch.chdir(tmp_path)
    field = f'[field]\nwout = "{QH}"\nscale_to_aries_cs = true\n'
    summary = run(tomllib.loads(field + "\n[optimize]\ncoils_per_half_period = 1\norder = 1\nsegments = 12\n"
                                "max_evaluations = 3\n\n[output]\nfigures = false\n"), ".", "opt")
    scaling = summary["aries_cs_scaling"]
    assert scaling["b_scale"] == pytest.approx(1.0347170957973226) and scaling["r_scale"] == pytest.approx(1.0025882352940814)
    scaled = Vmec(str(QH)).scaled_to_aries_cs()
    assert summary["optimize"]["inputs"]["major_radius_m"] == pytest.approx(float(scaled.rmnc[-1, 0]))
    axis = [float(scaled.AbsB(np.array([0.0, 0.0, p]))) for p in np.linspace(0, 2 * np.pi / scaled.nfp, 16, endpoint=False)]
    assert summary["optimize"]["on_axis_B_T"] == pytest.approx(np.mean(axis))
    Er = str(INPUTS / "Er.h5")
    summary = run(tomllib.loads(field + f'electric_field = "{Er}"\n\n[trace]\ns = 0.3\nparticles = 2\ntime_s = 1e-7\n'
                                "\n[output]\nfigures = false\n"), ".", "efield")
    assert summary["trace"]["unresolved"] == 0 and summary["aries_cs_scaling"] == scaling
    assert Electric_field_flux(Er, scaled).Aminor_p == pytest.approx(1.7044)


def test_the_optimization_function_is_what_the_case_file_runs(tmp_path, monkeypatch, capsys):
    """optimize_coils_for_wout takes a wout path or a Vmec and returns the coils and the summary that the case file
    writes, less the per-iteration history."""
    from essos.fields import Vmec
    from essos.objective_functions import optimize_coils_for_wout

    monkeypatch.chdir(tmp_path)
    keys = dict(coils_per_half_period=1, order=1, segments=12, max_evaluations=3)
    summary = run(tomllib.loads(FIELD + "scale_to_aries_cs = false\n\n[optimize]\ncoils_per_half_period = 1\norder = 1\nsegments = 12\n"
                                "max_evaluations = 3\n\n[output]\nfigures = false\n"), ".", "case")["optimize"]
    output = capsys.readouterr().out
    assert output.count("optimize: iteration ") == summary["iterations"] + 1
    assert f"Optimizer stopped: {summary['message']}" in output
    rows = []
    coils, again = optimize_coils_for_wout(Vmec(str(WOUT)), progress=lambda *row: rows.append(row), **keys)
    history = again.pop("history")
    assert [i for i, _, _ in rows] == list(range(len(history)))
    assert rows[0][1] == 1 and rows[-1][1] <= again["evaluations"]
    assert np.all(np.diff([n for _, n, _ in rows]) > 0)
    np.testing.assert_allclose([loss for _, _, loss in rows], history.sum(axis=1))
    # An order that ends at the evaluation limit is reported, and a default start above the order starts at the order.
    assert again["success"] is False and again["orders_at_limit"] == [1] and again["inputs"]["start_order"] == 1
    assert "not converged: the limit of 3 evaluations ended order 1 early" in output
    assert history.shape == (again["iterations"] + 1, 9) and set(again) == set(summary)
    assert again["loss_final"] == summary["loss_final"] and again["inputs"] == summary["inputs"]
    assert again["inputs"]["max_curvature_per_m"] == pytest.approx(5 / float(Vmec(str(WOUT)).rmnc[-1, 0]))
    assert len(coils.gamma) == 4 and again["on_axis_B_T"] == summary["on_axis_B_T"]
    assert optimize_coils_for_wout(str(WOUT), **keys)[1]["loss_final"] == again["loss_final"]


def test_more_fourier_modes_do_not_raise_the_normal_field():
    """Raising the order from the coils of the order below never raises the objective."""
    from essos.fields import Vmec
    from essos.objective_functions import optimize_coils_for_wout

    vmec = Vmec(str(WOUT))
    summary = optimize_coils_for_wout(vmec, coils_per_half_period=1, segments=16, order=2, start_order=1)[1]
    history = summary["history"].sum(axis=1)
    assert summary["success"] and summary["orders_at_limit"] == []
    assert np.all(np.diff(history) <= 0) and len(history) == summary["iterations"] + 1
    # Each order runs until 50 steps together gain less than 0.1%: one short step does not end it.
    assert summary["message"].startswith("converged: 50 steps") and history[-51] - history[-1] < 1e-3 * history[-1]
    with pytest.raises(ValueError, match="start_order"):
        optimize_coils_for_wout(vmec, order=3, start_order=0)


def test_the_force_arclength_and_net_load_penalties_enter_the_objective_and_the_summary(capsys):
    """Each optional penalty is a finite, positive term of the objective, the summary reports the loads, and
    print_coil_summary writes one line per figure of merit, after one that says the evaluation limit was reached."""
    from essos.objective_functions import optimize_coils_for_wout, print_coil_summary

    _, summary = optimize_coils_for_wout(
        str(WOUT), coils_per_half_period=1, order=1, segments=12, max_evaluations=2, arclength_weight=1.0,
        force_weight=1.0, net_force_weight=1.0, net_torque_weight=1.0, max_force_per_m=1e3, max_net_force_N=1e3,
        max_net_torque_N_m=1e3)
    terms = summary["loss_terms_final"]
    assert all(np.isfinite(terms[k]) and terms[k] > 0 for k in ("arclength variation", "force", "net force", "net torque"))
    assert summary["loss_final"] <= summary["loss_initial"] and summary["inputs"]["max_net_force_N"] == 1e3
    assert summary["max_forces_per_m"][0] > 0 and summary["net_forces_N"][0] > 0 and summary["net_torques_N_m"][0] > 0
    print_coil_summary(summary)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("optimization not converged: the limit of 2 evaluations") and len(lines) == 8


def test_python_310_reads_toml_with_tomli(monkeypatch):
    import importlib
    import sys

    tomli = pytest.importorskip("tomli")
    import essos.__main__
    monkeypatch.setitem(sys.modules, "tomllib", None)
    assert importlib.reload(essos.__main__).tomllib is tomli
    monkeypatch.undo()
    importlib.reload(essos.__main__)


@pytest.mark.slow
def test_optimized_coils_carry_the_wout_field_and_alpha_energy_is_conserved(tmp_path, monkeypatch):
    """The complex example at reduced size: the optimized coils carry the on-axis |B| of the wout, and the guiding-centre
    energy, an invariant of a static field, is conserved to the tolerance."""
    import jax
    import jax.numpy as jnp

    from essos.coils import Coils
    from essos.constants import ALPHA_PARTICLE_MASS, ONE_EV
    from essos.fields import BiotSavart, Vmec

    case = _case("optimize_coils_and_trace_alphas.toml")
    case["optimize"].update(max_evaluations=10, segments=24)
    case["trace"].update(particles=4)
    case["output"] = {"vtk": True}
    monkeypatch.chdir(tmp_path)
    summary = run(case, INPUTS, "opt")
    assert {"coils.json", "coils.vtu", "boundary.vts", "coils.png", "optimization.png"} <= set(summary["files"])
    points, arrays = _vtk("opt_coils.vtu")
    assert points == 12 * 25 and "current_A" in arrays  # 24 segments, closed
    assert {"B_dot_n_over_B", "B_BiotSavart", "B_VMEC"} <= _vtk("opt_boundary.vts")[1]
    assert summary["optimize"]["evaluations"] <= 11 and len(summary["optimize"]["lengths_m"]) == 3
    field, vmec = BiotSavart(Coils.from_json("opt_coils.json")), Vmec(str(WOUT))
    phi = jnp.linspace(0, 2 * jnp.pi, 64, endpoint=False)  # not the grid of the optimization
    axis = jnp.stack([0 * phi, 0 * phi, phi], axis=1)
    B_coils = jnp.mean(jax.vmap(field.AbsB)(jax.vmap(vmec.to_xyz)(axis)))
    assert abs(B_coils / jnp.mean(jax.vmap(vmec.AbsB)(axis)) - 1) < 5e-3
    saved = np.load("opt_trace.npz")
    states, vpar = saved["trajectories"], saved["trajectories"][:, :, 3]
    AbsB = np.asarray(jax.vmap(jax.vmap(field.AbsB))(jnp.asarray(states[:, :, :3])))
    E0 = 3.52e6 * ONE_EV
    mu = (E0 - 0.5 * ALPHA_PARTICLE_MASS * vpar[:, :1] ** 2) / AbsB[:, :1]
    error = np.abs((0.5 * ALPHA_PARTICLE_MASS * vpar**2 + mu * AbsB) / E0 - 1)  # non-finite after a loss
    assert np.isfinite(error).sum() >= 100 and np.nanmax(error) < 1e-5


@pytest.mark.parametrize("name, model, scale", [("slowing_down_alphas.toml", None, 100),
                                                ("full_orbit_protons.toml", None, 10),
                                                ("full_orbit_protons.toml", "guiding_center", 10)])
def test_collisional_and_full_orbit_examples_run(tmp_path, monkeypatch, name, model, scale):
    """Reduced in time: every orbit stays finite and resolved, and the figures are drawn."""
    case = _case(name)
    case["trace"].update(time_s=case["trace"]["time_s"] / scale, **({"model": model} if model else {}))
    if name.startswith("slowing"):
        case["trace"].update(particles=2)
    monkeypatch.chdir(tmp_path)
    run(case, INPUTS, "case")
    saved = np.load("case_trace.npz")
    assert np.isfinite(saved["trajectories"][:, -1]).all() and not saved["failed"].any()


def test_a_desc_equilibrium_is_scaled_like_its_wout(tmp_path, monkeypatch):
    """The DESC file of the reactor-scale QA has ARIES-CS size, as its wout: its tables give the factors of 1, to 1e-3."""
    pytest.importorskip("h5py")
    monkeypatch.chdir(tmp_path)
    case = _case("trace_alphas_desc.toml")
    case["trace"].update(particles=2, time_s=1e-6)
    summary = run(case, INPUTS, "desc")
    scaling = summary["aries_cs_scaling"]
    assert scaling["b_scale"] == pytest.approx(1, abs=2e-3) and scaling["r_scale"] == pytest.approx(1, abs=2e-3)
    assert summary["trace"]["unresolved"] == 0


def test_clock_reads_seconds_minutes_and_hours():
    assert (clock(42.4), clock(185), clock(3725)) == ("42 s", "3 min 05 s", "1 h 02 min")


def test_heartbeat_reports_elapsed_time_and_compilations_and_nothing_for_a_short_wait():
    """Beats every 0.05 s over a 0.3 s wait; a compilation inside the block is reported when it ends and counted;
    a wait shorter than the beat, without a long compilation, prints nothing."""
    import jax
    import jax.numpy as jnp

    stream = io.StringIO()
    with Heartbeat("wait", every=0.05, min_compile_s=0.0, stream=stream) as beat:
        jax.jit(lambda x: jnp.sin(x) * 3.0 + 0.123456)(jnp.arange(7.0)).block_until_ready()
        time.sleep(0.3)
    lines = stream.getvalue().splitlines()
    assert sum(line.startswith("wait: ") and line.endswith("elapsed") or "of it compiling" in line
               for line in lines) >= 2
    assert any(line.startswith("wait: compiled in ") for line in lines) and beat.compiles >= 1
    assert 0.3 <= beat.elapsed < 5
    quiet = io.StringIO()
    with Heartbeat("short", every=10.0, stream=quiet):
        time.sleep(0.01)
    assert quiet.getvalue() == ""


def test_library_tracing_respects_the_progress_flag(capsys, monkeypatch):
    """Tracing(progress=False) writes nothing to stdout or stderr; progress=True names the model and reports the end."""
    import jax.numpy as jnp
    from essos.coils import Coils
    from essos.dynamics import Tracing
    from essos.fields import BiotSavart

    monkeypatch.delenv("ESSOS_PROGRESS", raising=False)
    field = BiotSavart(Coils.from_json(str(COILS)))
    starts = jnp.array([[1.25, 0.0, 0.0]])
    capsys.readouterr()
    for progress in (False, True):
        Tracing(field=field, model="FieldLineAdaptative", initial_conditions=starts, maxtime=10.0, times_to_trace=5,
                progress=progress).trajectories.block_until_ready()
        text = capsys.readouterr()
        traced = "FieldLineAdaptative: traced 1/1 particles in" in text.err
        assert traced == progress and "Tracing 1 particles" not in text.out
        if not progress:
            assert "FieldLineAdaptative" not in text.err and text.out == ""


def test_command_line_echoes_settings_first_and_lists_every_file_last(tmp_path, monkeypatch, capsys):
    """Before any work, the resolved settings the run uses, with defaults, and the device; at the end, every file
    written as an existing absolute path with its size, then the final status."""
    monkeypatch.delenv("ESSOS_PROGRESS", raising=False)
    (tmp_path / "coils.json").write_bytes(COILS.read_bytes())
    (tmp_path / "lines.toml").write_text('[field]\ncoils = "coils.json"\n\n[trace]\nmodel = "field_line"\n'
                                         'positions = [[1.25, 0, 0]]\ntoroidal_turns = 2\n')
    monkeypatch.chdir(tmp_path)
    assert main(["lines.toml"]) == 0
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert lines[0].startswith("ESSOS case on cpu") and lines[0].endswith("settings with the defaults filled in:")
    trace = next(line for line in lines if line.startswith("  [trace] "))
    assert 'model = "field_line"' in trace and "toroidal_turns = 2" in trace
    assert not any(f" {k} = " in trace for k in ("seed", "s", "birth", "time_s", "energy_eV", "pitch"))
    assert lines.index(trace) < lines.index("Loading magnetic field inputs.")
    wrote = lines[lines.index("Wrote:") + 1:-1]
    paths = [Path(line.strip().rsplit(" (", 1)[0]) for line in wrote]
    assert paths and all(p.is_absolute() and p.is_file() for p in paths)
    assert {p.name for p in paths} >= {"lines_trace.npz", "lines_poincare.png", "lines_summary.json"}
    assert lines[-1].startswith("Finished in ")
    assert "traced 1/1 particles" in err and np.load(tmp_path / "lines_trace.npz")["trajectories"].shape[0] == 1


def test_settings_name_only_the_keys_of_the_chosen_model_and_birth_mode(capsys):
    """A guiding-centre trace born on a surface reads s, the particle keys and the seed, not the field-line turns or
    the volume-birth profile; volume births read their profile, not s."""
    surface = {"field": {"wout": "w.nc"}, "trace": {"model": "guiding_center", "particles": 4}}
    echo(surface, "cpu x1", {"directory": "."})
    trace = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("  [trace] "))
    assert all(f" {k} = " in trace for k in ("s", "particles", "time_s", "energy_eV", "seed", "timestep_s", "birth"))
    assert not any(f" {k} = " in trace for k in ("toroidal_turns", "birth_density_exponent", "birth_temperature_keV"))
    volume = {"field": {"wout": "w.nc"}, "trace": {"model": "guiding_center", "birth": "volume"}}
    echo(volume, "cpu x1", {"directory": "."})
    trace = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("  [trace] "))
    assert " birth_density_exponent = 5" in trace and " s = " not in trace and "toroidal_turns" not in trace


def test_failed_trace_lists_only_files_written_this_time(tmp_path, monkeypatch, capsys):
    """A reused output prefix may still have an old figure and summary from the preceding run."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lines.toml").write_text(f'[field]\ncoils = "{COILS}"\n[trace]\nmodel = "field_line"\n'
                                          'positions = [[1.25, 0, 0]]\n')
    for name in ("lines_poincare.png", "lines_summary.json"):
        (tmp_path / name).write_text("old")

    def fail(o, species, vmec, coils, electric_field, out, *args, **kwargs):
        Path(out.path("trace.npz")).write_bytes(b"new")
        out.path("poincare.png")
        raise RuntimeError("figure failed")

    monkeypatch.setattr("essos.__main__.trace", fail)
    assert main(["lines.toml"]) == 1
    out, err = capsys.readouterr()
    report = out.split("Wrote:")[-1]
    assert "lines_trace.npz (3 bytes)" in report
    assert "lines_poincare.png" not in report and "lines_summary.json" not in report
    assert "Stopped by an error after" in report and "figure failed" in err


def test_cyclotron_deck_on_qh_sections(tmp_path):
    deck = INPUTS.parent / "particle_tracing" / "cyclotron_layers.toml"
    case = tomllib.loads(deck.read_text())
    case["cyclotron"].update(radial_points=9, poloidal_points=33)
    case["output"] = dict(directory=str(tmp_path), figures=False)
    summary = run(case, deck.parent, "qh")["cyclotron"]
    assert len(summary["sections"]) == 2
    with np.load(tmp_path / "qh_cyclotron_layers.npz") as data:
        assert data["B_T"].shape == (2, 9, 33)
        assert data["contour_in_sampled_range"].all()
        np.testing.assert_allclose(data["resonant_B_T"], [5.71582, 5.93630], rtol=1e-5)
    case["field"]["coils"] = str(COILS)
    with pytest.raises(ValueError, match="without coils"):
        check(case, deck.parent)


def test_qfm_case_writes_its_files_and_matches_the_library(tmp_path, monkeypatch, capsys):
    """The qfm_surface_coils deck, reduced, through the command line: the surface it writes is the one
    essos.surfaces.qfm_surface returns for the same start, volume and steps."""
    import json

    from essos.coils import Coils
    from essos.fields import BiotSavart, Vmec
    from essos.surfaces import SquaredFlux, SurfaceRZFourier, qfm_surface
    case = _case("qfm_surface_coils.toml")
    case["qfm"].update(ntheta=12, nphi=24, max_iterations=2)
    case["field"] = {k: str(INPUTS / v) if isinstance(v, str) else v for k, v in case["field"].items()}
    monkeypatch.chdir(tmp_path)
    summary = run(case, ".", "case")["qfm"]
    printed = capsys.readouterr().out
    assert "[qfm] s = 0.9" in printed and "qfm: step 2, quadratic flux" in printed and "QFM search stopped" in printed
    for name in ("qfm_surface.json", "qfm_input.vmec", "qfm_sections.png", "qfm_convergence.png", "summary.json"):
        assert (tmp_path / f"case_{name}").stat().st_size > 0, name
    assert summary["steps"] == 2 and summary["quadratic_flux_final"] < summary["quadratic_flux_initial"]
    start = SurfaceRZFourier.from_vmec(Vmec(case["field"]["wout"]), s=0.9, ntheta=12, nphi=24, close=False)
    surface, result = qfm_surface(BiotSavart(Coils.from_json(case["field"]["coils"])), start, maxiter=2)
    written = json.loads((tmp_path / "case_qfm_surface.json").read_text())
    np.testing.assert_allclose(written["rc"], np.asarray(surface.rc), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(written["zs"], np.asarray(surface.zs), rtol=1e-12, atol=1e-14)
    assert summary["quadratic_flux_final"] == pytest.approx(result.quadratic_flux, rel=1e-10)
    fine = SurfaceRZFourier(surface.rc, surface.zs, surface.nfp, surface.mpol, surface.ntor, ntheta=96,
                            nphi=48 * surface.nfp, close=False)
    flux = float(SquaredFlux(fine, BiotSavart(Coils.from_json(case["field"]["coils"])), "local") / fine.area)
    assert summary["fine_grid"] == [96, 48 * surface.nfp] and flux > 10 * result.quadratic_flux
    assert summary["quadratic_flux_fine_grid"] == pytest.approx(flux, rel=1e-10) and "Warning: the quadratic flux" in printed
    assert "&INDATA" in (tmp_path / "case_qfm_input.vmec").read_text()


def test_the_finer_qfm_score_keeps_every_coefficient_and_the_mode_order():
    """The score of a surface without stellarator symmetry, its modes in no standard order and its coarse grid already
    evaluated, is that of points and normals computed here from the Fourier series."""
    import equinox as eqx
    import jax.numpy as jnp

    from essos.__main__ import _on_a_finer_grid, _rz
    from essos.surfaces import SurfaceRZFourier

    class Tilted(eqx.Module):
        def B(self, xyz):
            return jnp.array([-xyz[1] + 0.1 * xyz[2], xyz[0], 0.2 + 0.1 * xyz[0]])

    m, n = np.array([1, 0, 1, 0, 1]), 2 * np.array([1, 0, -1, 1, 0])
    rc, zs = np.array([0.02, 1.5, 0.01, 0.03, 0.3]), np.array([-0.01, 0.0, 0.02, 0.04, 0.35])
    rs, zc = np.array([0.01, 0.0, -0.02, 0.01, 0.03]), np.array([0.02, 0.05, 0.01, -0.01, 0.04])
    surface = SurfaceRZFourier(*map(jnp.asarray, (rc, zs)), nfp=2, mpol=1, ntor=1, ntheta=8, nphi=8, close=False,
                               rs=jnp.asarray(rs), zc=jnp.asarray(zc))
    surface._mode_numbers = (tuple(m.tolist()), tuple(n.tolist()))
    coarse = np.asarray(surface.gamma), np.asarray(surface.unitnormal)
    fine, flux, bn = _on_a_finer_grid(surface, Tilted())
    assert (fine.ntheta, fine.nphi) == (96, 96) and coarse[0].shape == surface.gamma.shape == (8, 8, 3)

    phi, theta = np.meshgrid(*2 * [2 * np.pi * np.arange(96) / 96], indexing="ij")
    a = theta[..., None] * m - phi[..., None] * n
    c, s = np.cos(a), np.sin(a)
    R, Z = c @ rc + s @ rs, s @ zs + c @ zc
    x = np.stack([R * np.cos(phi), R * np.sin(phi), Z], -1)
    along = lambda dR, dZ, turn: np.stack([dR * np.cos(phi) - turn * R * np.sin(phi),
                                           dR * np.sin(phi) + turn * R * np.cos(phi), dZ], -1)
    normal = np.cross(along(c @ (m * rs) - s @ (m * rc), c @ (m * zs) - s @ (m * zc), 0),
                      along(s @ (n * rc) - c @ (n * rs), s @ (n * zc) - c @ (n * zs), 1))
    area = np.linalg.norm(normal, axis=-1)
    B = np.stack([-x[..., 1] + 0.1 * x[..., 2], x[..., 0], 0.2 + 0.1 * x[..., 0]], -1)
    expected = np.abs((B * normal).sum(-1)) / area / np.linalg.norm(B, axis=-1)
    np.testing.assert_allclose(bn, expected, atol=1e-12)
    assert flux == pytest.approx(0.5 * (expected ** 2 * area).sum() / area.sum(), rel=1e-10)
    section = _rz(surface, 0.0)
    np.testing.assert_allclose(np.stack(section, -1)[:-1:4], np.stack([R[0], Z[0]], -1)[::3], atol=1e-12)


@pytest.mark.parametrize("flux, fine, largest, warns", [
    (0.0, 1e-9, 1e-4, "on the finer grid and 0 on"), (0.0, 0.0, 0.0, None), (1e-10, 1e-9, 1e-4, None),
    (1e-10, 1.01e-9, 1e-4, "raise [qfm]"), (1e-25, 1e-20, 1e-9, None), (1e-10, np.nan, 1e-4, "not finite"),
    (1e-10, 1e-10, np.inf, "not finite")])
def test_the_finer_qfm_flux_warns_above_ten_times_the_search_or_the_tolerance(flux, fine, largest, warns):
    from essos.__main__ import _fine_flux_warning
    warning = _fine_flux_warning(flux, fine, largest, 1e-20)
    assert warning is None if warns is None else warns in warning

# Decks that no other test runs end to end, reduced to a few orbits or evaluations; the coil-optimization ladder is
# slow (each deck compiles its objective) and runs in the full suite.
REDUCED = {"trace": dict(particles=2, time_s=1e-6, toroidal_turns=2, saved_times=10),
           "optimize": dict(max_evaluations=2, segments=16, order=2),
           "dipoles": dict(ntheta=4, nphi=8, plasma_ntheta=8, plasma_nphi=16, max_iterations=3)}
FILES = {"field_line": {"trace.npz", "poincare.png"}, "particle": {"trace.npz", "orbits.png", "energy.png"},
         "optimize": {"coils.json", "coils.png", "optimization.png"}, "dipoles": {"dipoles.npz", "dipoles_bn.png"}}
UNTESTED = ["poincare_coils", "trace_alphas_aries_cs", "trace_alphas_vmec", "trace_alphas_volume_births",
            "trace_alphas_coils_vmec_boundary", "trace_alphas_electric_field", "trace_alphas_gvec", "optimize_dipoles",
            WINDING_CASE.stem, *(case.stem for case in WAVE_CASES)] + [pytest.param(f"optimize_coils_{k}", marks=pytest.mark.slow) for k in
                                  ("1_normal_field", "2_distances", "3_forces", "4_net_loads")]


@pytest.mark.parametrize("name", UNTESTED)
def test_every_example_deck_runs_reduced_through_the_command_line(name, tmp_path):
    """Each deck, with its own settings except the sizes above, writes its files and figures and a summary."""
    deck = next((c for c in [WINDING_CASE, *WAVE_CASES] if c.stem == name), INPUTS / f"{name}.toml")
    if name.endswith("boozer"):
        pytest.importorskip("booz_xform_jax")
    case = tomllib.loads(deck.read_text())
    if "electric_field" in case["field"]:
        pytest.importorskip("h5py")  # Er files are HDF5: the efield extra
    for table, keys in REDUCED.items():
        lines = case.get(table, {}).get("model") == "field_line"
        for key, value in keys.items():
            if table in case and not (key in ("particles", "time_s") and (lines or "positions" in case[table])) \
                    and not (key == "toroidal_turns" and not lines):
                case[table][key] = value
    case["output"] = dict(case.get("output", {}), directory=str(tmp_path), figures=True)
    summary = run(case, deck.parent, "case")
    expected = set().union(*(FILES[t] for t in ("optimize", "dipoles") if t in case))
    if "trace" in case:
        expected |= FILES["field_line" if case["trace"].get("model") == "field_line" else "particle"]
    assert expected <= set(summary["files"]), sorted(summary["files"])
    assert all((tmp_path / f"case_{file}").stat().st_size > 0 for file in summary["files"])
    assert (tmp_path / "case_summary.json").is_file()
    if "perturbation" in case:  # the wave does work on the particles: the kinetic energy changes
        assert summary["trace"]["max_relative_energy_change"] > 1e-6


@pytest.mark.parametrize("extra, message", [
    ("[perturbation]\nm = 1\nn = 1\nomega_rad_s = 1e5\n", "[perturbation] needs amplitude_V"),
    ("[perturbation]\nm = 1.5\nn = 1\nomega_rad_s = 1e5\namplitude_V = 1\n", "[perturbation] m: expected a non-negative integer"),
    ("[perturbation]\nm = 1\nn = 1\nomega_rad_s = 0\namplitude_V = 1\n", "[perturbation] omega_rad_s: expected a non-zero number"),
    ("[perturbation]\nm = 1\nn = -1\nomega_rad_s = 1e5\namplitude_V = 1\nradial_width = 0\n", "radial_width: expected a positive number"),
    ('[perturbation]\nm = 1\nn = 1\nomega_rad_s = 1e5\namplitude_V = 1\n\n[[species]]\ncharge_e = 1\nmass_amu = 2\n'
     'density_m3 = 1e19\ntemperature_eV = 1e3\n', "[perturbation] needs a [trace] with model"),
    ('[perturbation]\nm = 1\nn = 1\nomega_rad_s = 1e5\namplitude_V = 1\n', None),
])
def test_perturbation_table_rules(extra, message):
    case = tomllib.loads(TRACE + extra)
    if message is None:
        check(case, INPUTS)
        check({**case, "trace": {**case["trace"], "model": "boozer"}}, INPUTS)
        return
    with pytest.raises(ValueError, match=re.escape(message)):
        check(case, INPUTS)


def test_perturbation_and_boozer_model_need_a_wout_without_coils_and_a_plain_particle_trace():
    wave = "\n[perturbation]\nm = 1\nn = 1\nomega_rad_s = 1e5\namplitude_V = 1\n"
    with_coils = f'{FIELD}coils = "{COILS}"\n[trace]\npositions = [[1.2, 0, 0]]\n'
    for text, message in [(with_coils + wave, "[perturbation] needs a [trace]"),
                          (FIELD + '[trace]\nmodel = "field_line"\n' + wave, "[perturbation] needs a [trace]"),
                          (TRACE + wave + "[dipoles]\nmax_moment_A_m2 = 1e5\n", "[perturbation] needs a [trace]"),
                          (TRACE + 'model = "boozer"\n[dipoles]\nmax_moment_A_m2 = 1e5\n', 'model "boozer" needs [field] wout'),
                          (TRACE + 'model = "boozer"\nbirth = "volume"\n', 'model "boozer" needs [field] wout'),
                          (TRACE + 'model = "boozer"\npositions = [[0.3, 0, 0]]\n', 'model "boozer" needs [field] wout'),
                          (TRACE + "boozer_modes = 8\n", "boozer_modes: not used by model guiding_center")]:
        with pytest.raises(ValueError, match=re.escape(message)):
            check(tomllib.loads(text), INPUTS)
    check(tomllib.loads(TRACE + 'model = "boozer"\nboozer_modes = 8\n'), INPUTS)


def test_dipoles_fit_a_coil_background_without_tracing(tmp_path):
    case = dict(field=dict(wout=str(WOUT), coils=str(COILS)),
                dipoles=dict(REDUCED["dipoles"], max_moment_A_m2=1e5),
                output=dict(directory=str(tmp_path), figures=False))
    fit = run(case, INPUTS, "fit")["dipoles"]
    assert fit["background"].endswith(" coils")
    assert fit["iterations"] > 0
    assert fit["objective_final_T2_m2"] < fit["objective_initial_T2_m2"]
    with np.load(tmp_path / "fit_dipoles.npz") as data:
        moments = data["moments_A_m2"]
        assert moments.shape == data["positions_m"].shape == (32, 3)
        assert np.max(np.linalg.norm(moments, axis=1)) <= 1e5 * (1 + 1e-12)


def test_tracing_positional_gpu_kernel_order(monkeypatch):
    """Passing the previous final positional True still sets gpu_kernel, and perturbation is keyword-only."""
    import inspect
    import jax.numpy as jnp
    from essos.dynamics import Tracing

    params = list(inspect.signature(Tracing.__init__).parameters.values())[1:]
    positional = [p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert positional[-1] == "gpu_kernel"
    assert inspect.signature(Tracing.__init__).parameters["perturbation"].kind is inspect.Parameter.KEYWORD_ONLY

    captured = {}

    class _Stop(RuntimeError):
        pass

    def _fake_trace(self):
        captured["tracing"] = self
        raise _Stop()

    monkeypatch.setattr(Tracing, "_trace", _fake_trace)
    defaults = [p.default for p in params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD][:-1]
    args = [jnp.zeros((1, 2, 5)), *defaults[1:], True]
    with pytest.raises(_Stop):
        Tracing(*args)
    assert captured["tracing"].gpu_kernel is True
    assert captured["tracing"].perturbation is None
    with pytest.raises(TypeError):
        Tracing(*args, None)


@pytest.mark.parametrize("signgs", [-1, 1])
def test_cli_boozer_preserves_scaled_bmns_and_flux_sign(tmp_path, monkeypatch, signgs):
    """CLI model='boozer' preserves scaled bmns_b for asymmetric equilibria and matches BoozerField flux sign."""
    import sys
    import types
    from netCDF4 import Dataset
    from essos.__main__ import settings, trace_in_boozer_coordinates

    wout = tmp_path / "wout_asym.nc"
    phi_edge = -2.4
    with Dataset(wout, "w") as nc:
        nc.createDimension("radius", 3)
        phi = nc.createVariable("phi", "f8", ("radius",))
        phi[:] = [0.0, 0.5 * phi_edge, phi_edge]
        sg = nc.createVariable("signgs", "i4", ())
        sg[...] = signgs

    s = np.linspace(0.05, 0.95, 8)
    xm = np.array([0, 1])
    xn = np.array([0, 0])
    bmnc = np.vstack([np.full_like(s, 5.0), np.zeros_like(s)])
    bmns = np.vstack([np.zeros_like(s), 0.25 * np.sqrt(s)])

    class FakeBooz:
        def __init__(self, **kwargs):
            self.asym = True
            self.nfp = 1
            self.s_b = s
            self.xm_b = xm
            self.xn_b = xn
            self.bmnc_b = bmnc
            self.bmns_b = bmns
            self.iota = np.full_like(s, 0.4)
            self.Boozer_G = np.full_like(s, 10.0)
            self.Boozer_I = np.zeros_like(s)

        def read_wout(self, path, flux=False):
            pass

        def run(self):
            pass

    captured = {}

    class StopEarly(RuntimeError):
        pass

    def fake_trace_boozer(field, *args, **kwargs):
        captured["field"] = field
        raise StopEarly()

    monkeypatch.setitem(sys.modules, "booz_xform_jax", types.SimpleNamespace(Booz_xform=FakeBooz))
    monkeypatch.setattr("essos.boozer.trace_boozer", fake_trace_boozer)

    b_scale, r_scale = 1.5, 2.0
    out = types.SimpleNamespace(summary={"aries_cs_scaling": {"b_scale": b_scale, "r_scale": r_scale}})
    opts = settings("trace", {"model": "boozer", "particles": 2, "s": 0.25, "time_s": 1e-6})
    with pytest.raises(StopEarly):
        trace_in_boozer_coordinates(opts, None, out, None, str(wout))

    field = captured["field"]
    assert field.sine_coef is not None
    expected_dpsi_ds = (phi_edge / (2 * np.pi)) * r_scale * r_scale * b_scale
    assert float(field.psi0) == pytest.approx(signgs * expected_dpsi_ds, rel=1e-12)
    # Sine-only (m=1, n=0) mode: B(s, pi/2, 0) - B(s, -pi/2, 0) = 2 * b_scale * 0.25 * sqrt(s).
    b_plus = float(field.modB(0.25, np.pi / 2, 0.0))
    b_minus = float(field.modB(0.25, -np.pi / 2, 0.0))
    assert b_plus - b_minus == pytest.approx(2.0 * b_scale * 0.25 * np.sqrt(0.25), rel=1e-6)
