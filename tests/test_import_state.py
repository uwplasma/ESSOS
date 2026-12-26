"""What importing ESSOS sets in JAX: float64 and, where jaxlib can reload it, the compilation cache."""
import json
import os
import subprocess
import sys

import pytest

CODE = """
import json, os, jax, jaxlib.version
{setup}
jaxlib.version.__version__ = {version!r}  # after jax's own version check, before ESSOS reads it
before = dict(os.environ)
import essos, essos.dynamics
print(json.dumps(dict(x64=jax.config.jax_enable_x64, cache=jax.config.jax_compilation_cache_dir,
                      limit=jax.config.jax_persistent_cache_min_compile_time_secs,
                      devices=jax.config.jax_num_cpu_devices, environ=dict(os.environ) == before)))
"""
DEFAULT = "default"  # essos/xla in the user cache directory of a fresh home


def _cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def _user_cache(home):
    return os.path.join(home, *(("Library", "Caches") if sys.platform == "darwin" else (".cache",)), "essos", "xla",
                        f"cpus-{_cpus()}")


def _import_state(env, version="0.12.1", setup=""):
    out = subprocess.run([sys.executable, "-c", CODE.format(version=version, setup=setup)], env=env, capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1]), out.stderr


def _clean_env(tmp_path):
    """The test's environment without cache settings, with a fresh home: JAX_COMPILATION_CACHE_DIR (as CI sets) is
    one a user would have chosen, and is left as it is by ESSOS, so it is removed here."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("ESSOS_XLA_CACHE", "XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR", "XDG_CACHE_HOME",
                        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS")}
    env.update(JAX_PLATFORMS="cpu", ESSOS_CPU_DEVICES="2", HOME=str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)
    return env


@pytest.mark.parametrize("version, setting, cache", [
    ("0.6.2", None, None),          # jaxlib < 0.10 can crash reloading a large cached executable
    ("0.9.2", None, None),
    ("0.10.0rc1", None, DEFAULT),
    ("0.12.1", None, DEFAULT),
    ("unknown", None, None),
    ("0.6.2", "named", "named"),    # a directory named in ESSOS_XLA_CACHE is used with any jaxlib
    ("0.12.1", "", None),           # empty disables it
])
def test_import_sets_float64_and_gates_the_compile_cache_on_jaxlib(version, setting, cache, tmp_path):
    env, named = _clean_env(tmp_path), str(tmp_path / "xla")
    if setting is not None:
        env["ESSOS_XLA_CACHE"] = named if setting == "named" else setting
    state, _ = _import_state(env, version)
    expected = {"named": named, DEFAULT: _user_cache(env["HOME"])}.get(cache, cache)
    assert state == dict(x64=True, cache=expected, limit=0.0 if expected else 1.0, devices=2, environ=True)


@pytest.mark.parametrize("own, cache, limit", [
    ({"JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "1"}, "named", 1.0),  # JAX's default, but asked for
    ({"JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "5"}, "named", 5.0),
    ({"JAX_COMPILATION_CACHE_DIR": "own"}, "own", 1.0),  # a cache that ESSOS did not set up
])
def test_the_users_own_cache_settings_are_kept(own, cache, limit, tmp_path):
    env = _clean_env(tmp_path) | {"ESSOS_XLA_CACHE": "named"} | own
    state, _ = _import_state(env)
    assert (state["cache"], state["limit"]) == (cache, limit)


def test_a_cache_limit_set_in_python_is_kept(tmp_path):
    setup = "jax.config.update('jax_persistent_cache_min_compile_time_secs', 2.0)"
    state, _ = _import_state(_clean_env(tmp_path) | {"ESSOS_XLA_CACHE": "named"}, setup=setup)
    assert (state["cache"], state["limit"]) == ("named", 2.0)


@pytest.mark.skipif(sys.platform == "darwin" or os.name == "nt", reason="XDG_CACHE_HOME is the Linux convention")
def test_the_default_cache_follows_xdg_cache_home(tmp_path):
    env = _clean_env(tmp_path) | {"XDG_CACHE_HOME": str(tmp_path / "xdg")}
    assert _import_state(env)[0]["cache"] == str(tmp_path / "xdg" / "essos" / "xla" / f"cpus-{_cpus()}")
    env["XDG_CACHE_HOME"] = "relative/dir"  # the XDG rule: a relative value is ignored
    assert _import_state(env)[0]["cache"] == _user_cache(env["HOME"])


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="permissions do not bind the superuser")
def test_without_a_writable_cache_directory_traces_compile_every_run(tmp_path):
    env = _clean_env(tmp_path) | {"XDG_CACHE_HOME": str(tmp_path / "home" / "xdg")}
    os.chmod(tmp_path / "home", 0o500)  # neither the home's cache directory nor XDG_CACHE_HOME can be created
    try:
        state, err = _import_state(env)
    finally:
        os.chmod(tmp_path / "home", 0o700)
    assert state["cache"] is None and "no writable user cache directory" in err


def test_a_cache_directory_jax_already_has_is_kept(tmp_path):
    env = _clean_env(tmp_path) | {"JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax")}
    assert _import_state(env)[0]["cache"] == str(tmp_path / "jax")


@pytest.mark.parametrize("platform, name, variable, parts", [
    ("linux", "posix", None, (".cache",)),
    ("darwin", "posix", None, ("Library", "Caches")),
    ("win32", "nt", "LOCALAPPDATA", ("local",)),
])
def test_the_user_cache_directory_of_each_platform(platform, name, variable, parts, tmp_path, monkeypatch):
    """The platform rule, with the platform faked (Windows is not run in CI): macOS ~/Library/Caches, Windows
    %LOCALAPPDATA%, others $XDG_CACHE_HOME or ~/.cache; essos/xla inside, created."""
    import essos.dynamics as dynamics
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(dynamics.sys, "platform", platform)
    monkeypatch.setattr(dynamics.os, "name", name)
    if variable:
        monkeypatch.setenv(variable, str(tmp_path / "local"))
    expected = os.path.join(str(tmp_path), *parts, "essos", "xla", f"cpus-{_cpus()}")
    assert dynamics._user_cache_dir() == expected and os.path.isdir(expected)
    if variable:  # no LOCALAPPDATA: no cache directory
        monkeypatch.delenv(variable)
        assert dynamics._user_cache_dir() is None


def test_the_default_falls_back_to_no_cache_with_one_message(tmp_path, monkeypatch, capsys):
    """In process: a directory that cannot be created gives None, and the default then says so on stderr and keeps no cache;
    ESSOS_XLA_CACHE, empty or named, is taken as it is."""
    import types
    import essos.dynamics as dynamics
    monkeypatch.setattr(dynamics.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "file" / "below"))
    (tmp_path / "file").write_text("")  # a file where a directory would go
    assert dynamics._user_cache_dir() is None
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(dynamics.os, "access", lambda *a: False)  # created, but not writable
    assert dynamics._user_cache_dir() is None
    monkeypatch.undo()
    monkeypatch.setattr(dynamics, "_user_cache_dir", lambda: None)  # as above: no writable directory
    monkeypatch.setattr(dynamics, "jax", types.SimpleNamespace(config=types.SimpleNamespace(jax_compilation_cache_dir=None)))
    monkeypatch.setattr(dynamics, "_jaxlib_reloads_cache", lambda: True)
    monkeypatch.delenv("ESSOS_XLA_CACHE", raising=False)
    assert dynamics._default_xla_cache() is None
    assert capsys.readouterr().err.count("no writable user cache directory") == 1
    monkeypatch.setenv("ESSOS_XLA_CACHE", "")
    assert dynamics._default_xla_cache() == "" and not capsys.readouterr().err
    monkeypatch.setenv("ESSOS_XLA_CACHE", str(tmp_path / "named"))
    assert dynamics._default_xla_cache() == str(tmp_path / "named")


def test_each_cpu_allocation_has_its_own_default_cache(tmp_path, monkeypatch):
    """Two affinity sets give two directories; an explicit ESSOS_XLA_CACHE is used as it is, for any allocation."""
    import essos.dynamics as dynamics
    monkeypatch.setattr(dynamics.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    paths = []
    for cpus in ({0, 1}, {0, 1, 2, 3}):
        monkeypatch.setattr(dynamics.os, "sched_getaffinity", lambda pid, c=cpus: c, raising=False)
        paths.append(dynamics._user_cache_dir())
    assert paths == [str(tmp_path / "essos" / "xla" / "cpus-2"), str(tmp_path / "essos" / "xla" / "cpus-4")]
    monkeypatch.setenv("ESSOS_XLA_CACHE", str(tmp_path / "named"))
    assert dynamics._default_xla_cache() == str(tmp_path / "named")


def test_cache_handles_unavailable_affinity(tmp_path, monkeypatch):
    import essos.dynamics as dynamics

    def inaccessible(pid):
        raise OSError("affinity unavailable")

    monkeypatch.setattr(dynamics.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(os, "sched_getaffinity", inaccessible, raising=False)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 3, raising=False)
    assert dynamics._user_cache_dir() == str(tmp_path / "essos" / "xla" / "cpus-3")
    monkeypatch.setattr(os, "process_cpu_count", lambda: None)
    assert dynamics._user_cache_dir() == str(tmp_path / "essos" / "xla" / "cpus-1")


@pytest.mark.parametrize("module", ["coils", "coil_perturbation", "current_potential", "_winding_surface"])
def test_cpu_guard_import(module, tmp_path):
    code = f"import sys, essos.{module}; assert 'solvax' in sys.modules"
    subprocess.run([sys.executable, "-c", code], env=_clean_env(tmp_path), check=True, timeout=120)
