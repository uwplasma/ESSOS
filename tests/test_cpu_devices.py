import os
import subprocess
import sys
import types

import pytest

CODE = """
import os
os.sched_getaffinity = lambda _pid: {0, 1, 2}
os.cpu_count = lambda: 64
import essos, jax
print(jax.config.jax_num_cpu_devices)
"""


@pytest.mark.parametrize("env, expected", [({}, 3), ({"SLURM_CPUS_PER_TASK": "2"}, 2), ({"ESSOS_CPU_DEVICES": "5"}, 5)])
def test_cpu_devices_follow_the_cores_granted(env, expected):
    clean = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "SLURM_CPUS_PER_TASK", "ESSOS_CPU_DEVICES")}
    out = subprocess.run([sys.executable, "-c", CODE], env=clean | env, capture_output=True, text=True, check=True)
    assert int(out.stdout.split()[-1]) == expected


TRACE_COMMITTED = """
import essos, jax, jax.numpy as jnp, numpy as np
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec, VMEC_WOUT_ARRAYS
assert len(jax.devices()) == 2
vmec = Vmec("examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc", ntheta=8, nphi=8)
committed = {n: jax.device_put(getattr(vmec, n), jax.devices()[0]) for n in VMEC_WOUT_ARRAYS}
particles = Particles(initial_xyz=jnp.array([[0.5, 0.3, 0.2], [0.4, 1.0, 1.0], [0.6, 2.0, 1.0], [0.3, 3.0, 2.0]]),
                      initial_vparallel_over_v=jnp.array([0.3, 0.5, -0.5, 0.2]))

def end_s(scale):
    field = Vmec.from_arrays(nfp=vmec.nfp, ns=vmec.ns, ntheta=8, nphi=8, **{**committed, "bmnc": committed["bmnc"] * scale})
    return Tracing(field=field, model="GuidingCenter", particles=particles, maxtime=1e-6, timestep=1e-8,
                   times_to_trace=3).trajectories[:, -1, 0]

reference = end_s(1.0)
assert reference.shape == (4,) and np.all(np.isfinite(reference))
assert np.isfinite(jax.grad(lambda x: jnp.sum(end_s(x)))(1.0))
print("ok")
"""


def test_tracing_on_several_devices_accepts_field_arrays_committed_to_one_device():
    env = os.environ | {"ESSOS_CPU_DEVICES": "2", "JAX_PLATFORMS": "cpu"}  # two CPU devices even on a GPU machine
    env.pop("XLA_FLAGS", None)
    out = subprocess.run([sys.executable, "-c", TRACE_COMMITTED], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0 and out.stdout.split()[-1] == "ok", out.stderr[-2000:]


LATE = """
import os
os.sched_getaffinity = lambda _pid: {0, 1, 2}
import jax
jax.numpy.zeros(1)  # starts the JAX backends before essos is imported
import essos
print(len(jax.devices("cpu")))
"""


@pytest.mark.parametrize("env, says", [({}, True), ({"ESSOS_CPU_DEVICES": "1"}, False)])
def test_import_after_jax_started_reports_the_device_count_in_use(env, says):
    clean = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "SLURM_CPUS_PER_TASK", "ESSOS_CPU_DEVICES")}
    out = subprocess.run([sys.executable, "-W", "error", "-c", LATE], env=clean | env | {"JAX_PLATFORMS": "cpu"},
                         capture_output=True, text=True, check=True)
    assert out.stdout.split()[-1] == "1"
    lines = [line for line in out.stderr.splitlines() if line.startswith("ESSOS:")]
    assert lines == (["ESSOS: JAX was started before essos was imported, so 1 CPU device(s) are in use instead of 3; "
                      "import essos first, or set ESSOS_CPU_DEVICES or "
                      "XLA_FLAGS=--xla_force_host_platform_device_count=N before starting Python."] if says else [])


@pytest.mark.parametrize("chosen, cpu_devices, says", [(-1, 1, True), (-1, 3, False), (-1, None, False), (2, 1, False)])
def test_started_jax_branches_in_process(monkeypatch, capsys, chosen, cpu_devices, says):
    # The subprocess tests above are not measured by coverage; this runs the same lines here against a stand-in JAX
    # whose backends already started (cpu_devices None: no CPU backend at all; chosen >= 0: a count was already set).
    import essos

    def devices(_platform):
        if cpu_devices is None:
            raise RuntimeError("no CPU backend")
        return [None] * cpu_devices

    def update(_name, _value):
        raise RuntimeError("backends already initialized")

    config = types.SimpleNamespace(jax_num_cpu_devices=chosen, update=update)
    monkeypatch.setitem(sys.modules, "jax", types.SimpleNamespace(config=config, devices=devices))
    monkeypatch.setenv("ESSOS_CPU_DEVICES", "3")
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    with open(essos.__file__) as source:
        exec(compile(source.read(), essos.__file__, "exec"), {"__name__": "essos"})
    assert ("ESSOS:" in capsys.readouterr().err) == says
