"""The command line ``essos case.toml``: every example is valid, the reference in the docs is the one the code
validates against, bad input names the table and key, and reduced cases run end to end."""
from pathlib import Path

import numpy as np
import pytest

from essos.__main__ import check, main, reference, run, tomllib

INPUTS = Path(__file__).parent.parent / "examples" / "input_files"
EXAMPLES = sorted(INPUTS.glob("*.toml"))
WOUT = INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
COILS = INPUTS / "ESSOS_biot_savart_LandremanPaulQA.json"
FIELD = f'[field]\nwout = "{WOUT}"\n'
TRACE = FIELD + "\n[trace]\n"


def _case(name):
    return tomllib.loads((INPUTS / name).read_text())


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_every_example_is_valid(example):
    check(tomllib.loads(example.read_text()), example.parent)


def test_docs_list_every_key_with_the_defaults_the_code_uses(capsys):
    assert reference() in (Path(__file__).parent.parent / "docs" / "command_line.rst").read_text()
    assert main(["--help"]) == 0 and reference() in capsys.readouterr().out
    assert main([]) == 2 and main(["a.toml", "b.toml"]) == 2 and "usage" in capsys.readouterr().err


@pytest.mark.parametrize("text, message", [
    ("", "needs a [field] table"),
    (FIELD, "needs an [optimize] or a [trace] table"),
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
    (TRACE + "birth_s = 1.5\n", "[trace] birth_s: expected a number in [0, 1]"),
    (TRACE + 'pitch = [0.5, "a"]\n', "[trace] pitch: expected a number in [-1, 1]"),
    (TRACE + "particles = 2\npitch = [0.5, 0.1, 0.2]\n", "[trace] pitch: 3 values for 2 particles"),
    (TRACE + "positions = [[0.5, 0.0]]\n", "[trace] positions: expected a list of"),
    (TRACE + "positions = [[0.5, 0, 0]]\nparticles = 1\n", "leave out particles and birth_s"),
    (TRACE + 'model = "gc"\n', '[trace] model: expected "guiding_center", "full_orbit" or "field_line"'),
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


def test_outputs_load_back(tmp_path, monkeypatch):
    """A trace with every output: the files exist, stay small, load back, and the summary on disk is the one returned;
    single-precision trajectories agree with the double-precision end states to 6e-8."""
    import json

    monkeypatch.chdir(tmp_path)
    summary = run(tomllib.loads(TRACE + "particles = 3\ntime_s = 2e-6\nsaved_times = 20\n\n[output]\nvtk = true\n"
                                "vtk_particles = 2\n"), ".", "case")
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


def test_a_small_fit_then_trace_writes_every_coil_output(tmp_path, monkeypatch):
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


def test_a_failed_orbit_or_fit_is_an_error(tmp_path, monkeypatch, capsys):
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
def test_fitted_coils_carry_the_wout_field_and_alpha_energy_is_conserved(tmp_path, monkeypatch):
    """The complex example at reduced size: the fitted coils carry the on-axis |B| of the wout, and the guiding-centre
    energy, an invariant of a static field, is conserved to the tolerance."""
    import jax
    import jax.numpy as jnp

    from essos.coils import Coils
    from essos.constants import ALPHA_PARTICLE_MASS, ONE_EV
    from essos.fields import BiotSavart, Vmec

    case = _case("fit_coils_and_trace_alphas.toml")
    case["optimize"].update(max_evaluations=10, segments=24)
    case["trace"].update(particles=4)
    case["output"] = {"vtk": True}
    monkeypatch.chdir(tmp_path)
    summary = run(case, INPUTS, "fit")
    assert {"coils.json", "coils.vtu", "boundary.vts", "coils.png", "optimization.png"} <= set(summary["files"])
    points, arrays = _vtk("fit_coils.vtu")
    assert points == 12 * 25 and "current_A" in arrays  # 24 segments, closed
    assert {"B_dot_n_over_B", "B_BiotSavart", "B_VMEC"} <= _vtk("fit_boundary.vts")[1]
    assert summary["optimize"]["evaluations"] <= 11 and len(summary["optimize"]["lengths_m"]) == 3
    field, vmec = BiotSavart(Coils.from_json("fit_coils.json")), Vmec(str(WOUT))
    phi = jnp.linspace(0, 2 * jnp.pi, 64, endpoint=False)  # not the grid of the fit
    axis = jnp.stack([0 * phi, 0 * phi, phi], axis=1)
    B_coils = jnp.mean(jax.vmap(field.AbsB)(jax.vmap(vmec.to_xyz)(axis)))
    assert abs(B_coils / jnp.mean(jax.vmap(vmec.AbsB)(axis)) - 1) < 5e-3
    saved = np.load("fit_trace.npz")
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
    """Reduced in time: every orbit stays finite and resolved, and the figures are drawn. Collisions need
    diffrax>=0.7.1, which Python 3.10 does not have: the run stops before tracing."""
    import diffrax

    case = _case(name)
    case["trace"].update(time_s=case["trace"]["time_s"] / scale, **({"model": model} if model else {}))
    if name.startswith("slowing"):
        case["trace"].update(particles=2)
    monkeypatch.chdir(tmp_path)
    if name.startswith("slowing") and tuple(map(int, diffrax.__version__.split(".")[:3])) < (0, 7, 1):
        with pytest.raises(ImportError, match="diffrax>=0.7.1"):
            run(case, INPUTS, "case")
        return
    run(case, INPUTS, "case")
    saved = np.load("case_trace.npz")
    assert np.isfinite(saved["trajectories"][:, -1]).all() and not saved["failed"].any()
