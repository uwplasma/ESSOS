"""Trace 1024 guiding centres per GPU (16 per CPU core), split over every device of this process and, under Slurm, over the tasks.

``Tracing`` shards the particles over all JAX devices it is given (every GPU, or one CPU device per core). Under
Slurm each task traces its own share of the particles on the devices it sees and prints its result; the tasks do
not talk to each other, so this scales to any number of nodes. See trace_particles_many_devices.sbatch.
"""
import os
os.environ.setdefault("ESSOS_DISTRIBUTED", "0")  # each task slices the particles itself and runs on its own devices
from time import time
import numpy as np
import jax
import jax.numpy as jnp
from essos.coils import Coils
from essos.constants import ONE_EV, PROTON_MASS, ELEMENTARY_CHARGE
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart

task, n_tasks = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
per_device = 1024 if jax.default_backend() == "gpu" else 16
n_particles = per_device * len(jax.devices()) * n_tasks
tmax, timestep = 1e-5, 1e-8

coils = Coils.from_json(os.path.join(os.path.dirname(__file__), "..", "input_files", "ESSOS_biot_savart_LandremanPaulQA.json"))
rng = np.random.default_rng(0)
R, phi, Z = 1.2 + 0.08 * rng.random(n_particles), 2 * np.pi * rng.random(n_particles), 0.04 * rng.standard_normal(n_particles)
mine = np.array_split(np.stack([R * np.cos(phi), R * np.sin(phi), Z], -1), n_tasks)[task]
particles = Particles(initial_xyz=jnp.asarray(mine), mass=PROTON_MASS, charge=ELEMENTARY_CHARGE, energy=4e3 * ONE_EV)

start = time()
tracing = Tracing(field=BiotSavart(coils), model="GuidingCenter", particles=particles, maxtime=tmax, timestep=timestep,
                  times_to_trace=10, progress=False)
end = np.asarray(tracing.trajectories[:, -1])
elapsed = time() - start
drift = np.abs(np.hypot(end[:, 0], end[:, 1]) - np.hypot(mine[:, 0], mine[:, 1]))
print(f"task {task} of {n_tasks}: {len(mine)} particles on {len(jax.devices())} {jax.default_backend()} device(s) in "
      f"{elapsed:.1f} s (compilation included); {np.mean(drift < 0.1):.0%} end within 10 cm of their starting major radius")
