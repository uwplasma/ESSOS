import os
import socket
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Started as one task of `tasks` (as srun does through jax.distributed.initialize), traces the same particles
# and writes its trajectories and loss fractions as raw float64.
CODE = """
import sys
import jax
tasks, rank, port = map(int, sys.argv[1:])
if tasks > 1:
    jax.config.update("jax_cpu_collectives_implementation", "gloo")
    jax.distributed.initialize(f"localhost:{port}", num_processes=tasks, process_id=rank)
import essos, jax.numpy as jnp, numpy as np
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec
assert len(jax.devices()) == 4 and len(jax.local_devices()) == 4 // tasks
vmec = Vmec("examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc", ntheta=8, nphi=8)
n = 7  # not a multiple of the device count
particles = Particles(initial_xyz=jnp.stack([jnp.linspace(0.2, 0.9, n), jnp.linspace(0, 6, n), jnp.zeros(n)], 1),
                      initial_vparallel_over_v=jnp.linspace(-0.9, 0.9, n))
t = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=2e-5, timestep=1e-8,
            times_to_trace=5)
sys.stdout.buffer.write(np.concatenate([np.ravel(t.trajectories), np.ravel(t.loss_fractions)]).astype(float).tobytes())
"""


def _run(tasks):
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE")}
    env |= {"ESSOS_CPU_DEVICES": str(4 // tasks), "ESSOS_XLA_CACHE": "", "ESSOS_PROGRESS": "0"}
    procs = [subprocess.Popen([sys.executable, "-c", CODE, str(tasks), str(rank), str(port)], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) for rank in range(tasks)]
    outs = [p.communicate(timeout=600) for p in procs]
    for p, (_, err) in zip(procs, outs):
        assert p.returncode == 0, err.decode()[-2000:]
    return [np.frombuffer(out) for out, _ in outs]


def test_two_tasks_split_the_particles_and_both_get_the_single_task_result():
    (single,) = _run(1)
    first, second = _run(2)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, single)
