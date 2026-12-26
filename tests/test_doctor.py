import getpass
import os
import runpy
import socket
import subprocess
import sys

import pytest

from essos import doctor


def test_doctor_reports_the_machine_and_passes_its_self_test_without_leaking_names():
    env = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "ESSOS_CPU_DEVICES")}
    env.update(ESSOS_CPU_DEVICES="2", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1000",
               ESSOS_SCRATCH=os.path.join(os.path.expanduser("~"), "scratch"))
    out = subprocess.run([sys.executable, "-m", "essos.doctor"], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    text = out.stdout
    for heading in ("essos doctor", "Python:", "CPU:", "Memory:", "Packages:", "JAX backend: cpu", "JAX devices:",
                    "Environment:", "Compile cache:", "ESSOS will use:", "CPU devices:   2 (ESSOS_CPU_DEVICES",
                    "Self-test", "passed on cpu:0", "Warnings:", "OMP_NUM_THREADS=1000"):
        assert heading in text, heading
    assert "ESSOS_SCRATCH=~/scratch" in text
    for private in {os.path.expanduser("~"), getpass.getuser(), socket.gethostname().split(".")[0]}:
        if len(private) > 2:
            assert private not in text.replace("<user>", "").replace("<host>", ""), private


def test_scrub_replaces_home_user_and_host(monkeypatch):
    monkeypatch.setattr(doctor.getpass, "getuser", lambda: "alice")
    monkeypatch.setattr(doctor.socket, "gethostname", lambda: "node07.example.org")
    monkeypatch.setenv("HOME", "/u/alice")
    assert doctor._scrub("/u/alice/x alice@node07 node07.example.org malice") == "~/x <user>@<host> <host> malice"
    monkeypatch.setenv("HOME", "/")  # containers: a home of / must not turn every slash into ~
    assert doctor._scrub("/usr/lib alice") == "/usr/lib <user>"


def test_doctor_report_in_process(monkeypatch, capsys):
    # python -m essos.doctor in the running test process, so coverage sees it; the warnings branch fires on the thread count.
    monkeypatch.setenv("OMP_NUM_THREADS", "1000")
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("essos.doctor", run_name="__main__")
    text = capsys.readouterr().out
    assert stop.value.code is False
    assert "passed on cpu:0" in text and "Warnings:" in text and "OMP_NUM_THREADS=1000" in text


def test_doctor_without_a_cpu_backend(monkeypatch):
    # JAX_PLATFORMS=cuda leaves JAX without a CPU backend: jax.devices("cpu") raises, and the report must still print.
    import jax
    devices = jax.devices

    def no_cpu(backend=None):
        if backend == "cpu":
            raise RuntimeError("Unknown backend cpu")
        return devices(backend)

    monkeypatch.setattr(jax, "devices", no_cpu)
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")
    assert "CPU devices:   none (JAX_PLATFORMS=cuda)" in doctor.report()[0]


def test_report_names_the_tasks_of_a_launch(monkeypatch):
    from essos import doctor, tasks
    assert "one" in doctor._tasks_line()
    monkeypatch.setattr(tasks, "layout", lambda environ=None: (1, 4, 1, 2, "key"))
    line = doctor._tasks_line()
    assert "task 1 of 4, 2 on this node" in line and "essos-tasks-key" in line


def test_report_says_a_first_gpu_run_compiles(monkeypatch):
    # A GPU that cannot run the self-test still gets the compile-time line; a CPU-only machine does not.
    import jax
    from types import SimpleNamespace
    assert "First GPU run" not in doctor.report()[0]
    gpu = SimpleNamespace(platform="gpu", id=0, device_kind="test GPU", memory_stats=dict)
    devices = jax.devices
    monkeypatch.setattr(jax, "devices", lambda backend=None: devices(backend) if backend else [*devices(), gpu])
    text, ok = doctor.report()
    assert "First GPU run: each new trace shape compiles once" in text and "FAILED on gpu:0" in text and not ok


@pytest.mark.parametrize("directory, setting, note", [
    ("", "", "compile again (ESSOS_XLA_CACHE is empty)"),
    ("", None, "compile again (no writable user cache directory; ESSOS_XLA_CACHE=<directory> names one)"),
    ("/nonexistent-root/cache", None, "compile again (cache not writable)")])
def test_rerun_note_follows_the_cache_state(directory, setting, note, tmp_path, monkeypatch):
    import essos.dynamics
    monkeypatch.setattr(essos.dynamics, "_jaxlib_reloads_cache", lambda: True)  # as on jaxlib 0.10 and later
    monkeypatch.delenv("ESSOS_XLA_CACHE", raising=False)
    if setting is not None:
        monkeypatch.setenv("ESSOS_XLA_CACHE", setting)
    assert doctor._rerun_note(directory).endswith(note)
    assert doctor._rerun_note(str(tmp_path)) == "reruns read the compile cache"


def test_cache_line_says_why_the_cache_is_off(monkeypatch):
    import types
    off = types.SimpleNamespace(config=types.SimpleNamespace(jax_compilation_cache_dir=None))
    monkeypatch.setenv("ESSOS_XLA_CACHE", "")
    assert doctor._cache_line(off) == "Compile cache: disabled (ESSOS_XLA_CACHE is empty)"
    monkeypatch.delenv("ESSOS_XLA_CACHE")
    import essos.dynamics
    monkeypatch.setattr(essos.dynamics, "_jaxlib_reloads_cache", lambda: True)
    assert doctor._cache_line(off).startswith("Compile cache: disabled (no writable user cache directory")
    monkeypatch.setattr(essos.dynamics, "_jaxlib_reloads_cache", lambda: False)
    assert doctor._cache_line(off).startswith("Compile cache: disabled (jaxlib < 0.10")
