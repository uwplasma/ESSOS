"""What importing ESSOS sets in JAX: float64 and, where jaxlib can reload it, the compilation cache."""
import json
import os
import subprocess
import sys

import pytest

CODE = """
import json, os, jax, jaxlib.version
jaxlib.version.__version__ = {version!r}  # after jax's own version check, before ESSOS reads it
before = dict(os.environ)
import essos, essos.dynamics
print(json.dumps(dict(x64=jax.config.jax_enable_x64, cache=jax.config.jax_compilation_cache_dir,
                      devices=jax.config.jax_num_cpu_devices, environ=dict(os.environ) == before)))
"""
DEFAULT = os.path.join(os.path.expanduser("~"), ".cache", "essos", "xla")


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
    # A cache directory JAX already has (JAX_COMPILATION_CACHE_DIR, as CI sets) is left as it is.
    env = {k: v for k, v in os.environ.items()
           if k not in ("ESSOS_XLA_CACHE", "XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR")}
    env.update(JAX_PLATFORMS="cpu", ESSOS_CPU_DEVICES="2")
    named = str(tmp_path / "xla")
    if setting is not None:
        env["ESSOS_XLA_CACHE"] = named if setting == "named" else setting
    out = subprocess.run([sys.executable, "-c", CODE.format(version=version)], env=env, capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    state = json.loads(out.stdout.strip().splitlines()[-1])
    assert state == dict(x64=True, cache=named if cache == "named" else cache, devices=2, environ=True)
