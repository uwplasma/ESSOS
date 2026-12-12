"""Progress reporting: the heartbeat of a long wait, explicit quiet mode for library calls, and what the command line
prints at the start and the end of a case."""
import io
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from essos.__main__ import echo, main
from essos.progress import Heartbeat, clock

COILS = Path(__file__).parent.parent / "examples" / "input_files" / "ESSOS_biot_savart_LandremanPaulQA.json"


def test_clock_reads_seconds_minutes_and_hours():
    assert (clock(42.4), clock(185), clock(3725)) == ("42 s", "3 min 05 s", "1 h 02 min")


def test_heartbeat_reports_elapsed_time_and_compilations_and_nothing_for_a_short_wait():
    """Beats every 0.05 s over a 0.3 s wait; a compilation inside the block is reported when it ends and counted;
    a wait shorter than the beat, without a long compilation, prints nothing."""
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

    def fail(*args):
        out = args[-1]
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
