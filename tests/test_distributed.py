import os
import subprocess
import sys
import uuid

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# One task, started as srun would: it traces the same particles as the others and writes the trajectories and
# loss fractions as raw float64.
CODE = """
import sys
import essos, jax.numpy as jnp, numpy as np
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec
vmec = Vmec("examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc", ntheta=8, nphi=8)
n = 7  # not a multiple of the device count
particles = Particles(initial_xyz=jnp.stack([jnp.linspace(0.2, 0.9, n), jnp.linspace(0, 6, n), jnp.zeros(n)], 1),
                      initial_vparallel_over_v=jnp.linspace(-0.9, 0.9, n))
for _ in range(2):
    t = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=2e-5, timestep=1e-8,
                times_to_trace=5)
print(f"alone={essos.tasks._state['alone']}", file=sys.stderr)
sys.stdout.buffer.write(np.concatenate([np.ravel(t.trajectories), np.ravel(t.loss_fractions)]).astype(float).tobytes())
"""


def _run(n_tasks, devices=2, **extra):
    launch = {"SLURM_STEP_NUM_TASKS": str(n_tasks), "SLURM_JOB_ID": uuid.uuid4().hex, "SLURM_STEP_ID": "0",
              "SLURM_STEP_TASKS_PER_NODE": str(n_tasks)}
    envs = [{**{k: v for k, v in os.environ.items() if k != "XLA_FLAGS" and not k.startswith(("SLURM_", "OMPI_", "PMI"))},
             "ESSOS_CPU_DEVICES": str(devices), "ESSOS_XLA_CACHE": "", "ESSOS_PROGRESS": "0",
             **(launch if n_tasks > 1 else {}), "SLURM_PROCID": str(r), "SLURM_LOCALID": str(r), **extra}
            for r in range(n_tasks)]
    procs = [subprocess.Popen([sys.executable, "-c", CODE], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) for r, env in enumerate(envs)]
    outs = [p.communicate(timeout=600) for p in procs]
    for p, (_, err) in zip(procs, outs):
        assert p.returncode == 0, err.decode()[-2000:]
    return [np.frombuffer(out) for out, _ in outs], [err.decode() for _, err in outs]


@pytest.mark.slow
def test_two_tasks_split_the_particles_and_both_get_the_single_task_result(tmp_path):
    ((single,), _) = _run(1, devices=4)
    (first, second), errors = _run(2, ESSOS_TASK_DIR=str(tmp_path))
    assert all("alone=False" in e for e in errors)  # they did split, not fall back
    np.testing.assert_array_equal(first, second)  # bit for bit between tasks
    np.testing.assert_allclose(first, single, rtol=1e-6, atol=1e-12)  # round-off of another split of the particles
    assert not list(tmp_path.iterdir())  # the first task removed the exchange directory
