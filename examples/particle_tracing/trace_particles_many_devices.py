"""Trace 1024 guiding centres per GPU (16 per CPU core) on every device of every task of an srun or mpirun launch.

``Tracing`` shards the particles over all JAX devices of the process (every GPU, or one CPU device per core). When
the tasks of a launch all make this call, each traces an equal share on its own devices and every task receives all
the trajectories, so the script needs nothing but the launch line. See trace_particles_many_devices.sbatch.
"""
import os
from time import time
import numpy as np
import jax
import jax.numpy as jnp
from essos import tasks
from essos.coils import Coils
from essos.constants import ONE_EV, PROTON_MASS, ELEMENTARY_CHARGE
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart

n_tasks = tasks.layout()[1]
per_device = 1024 if jax.default_backend() == "gpu" else 16
n_particles = per_device * len(jax.devices()) * n_tasks
tmax, timestep = 1e-5, 1e-8

coils = Coils.from_json(os.path.join(os.path.dirname(__file__), "..", "input_files", "ESSOS_biot_savart_LandremanPaulQA.json"))
rng = np.random.default_rng(0)
R, phi, Z = 1.2 + 0.08 * rng.random(n_particles), 2 * np.pi * rng.random(n_particles), 0.04 * rng.standard_normal(n_particles)
xyz = np.stack([R * np.cos(phi), R * np.sin(phi), Z], -1)
particles = Particles(initial_xyz=jnp.asarray(xyz), mass=PROTON_MASS, charge=ELEMENTARY_CHARGE, energy=4e3 * ONE_EV)

start = time()
tracing = Tracing(field=BiotSavart(coils), model="GuidingCenter", particles=particles, maxtime=tmax, timestep=timestep,
                  times_to_trace=10, progress=False)
end = np.asarray(tracing.trajectories[:, -1])
elapsed = time() - start
drift = np.abs(np.hypot(end[:, 0], end[:, 1]) - np.hypot(xyz[:, 0], xyz[:, 1]))
if tasks.rank() == 0:  # every task holds every trajectory; print and write once
    print(f"{n_particles} particles on {len(jax.devices())} {jax.default_backend()} device(s) in each of {n_tasks} "
          f"task(s), {elapsed:.1f} s (compilation included); {np.mean(drift < 0.1):.0%} end within 10 cm of their "
          "starting major radius")
