"""Trace collisional 3.5 MeV guiding-center alphas from s = 0.25 of a VMEC equilibrium; plot velocity statistics."""
import os
from time import time

import jax.numpy as jnp
import numpy as np

from essos._example_inputs import read_example_inputs
from essos.background_species import BackgroundSpecies
from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec
from essos.plot import (
    maxwellian_velocity_references,
    plot_collision_velocity_diagnostics,
    slowing_down_times,
    velocity_statistics,
)

# Input parameters
settings = read_example_inputs(__file__)
tmax = settings["tmax"]
dt = settings["dt"]
nparticles = settings["nparticles"]
s = settings["s"]
times_to_trace = settings["times_to_trace"]
mass = PROTON_MASS
energy = 3.5e6 * ONE_EV
T_b = settings["T_b"]
n_0 = settings["n_0"]

# Load VMEC field and initialize particles
wout_file = os.path.join(os.path.dirname(__file__), "..", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
vmec = Vmec(wout_file, ntheta=60, nphi=60, range_torus="half period", close=True)

initial_xyz = jnp.column_stack([jnp.full(nparticles, s), jnp.zeros(nparticles), jnp.zeros(nparticles)])
particles = Particles(
    initial_xyz=initial_xyz,
    mass=mass,
    charge=ELEMENTARY_CHARGE,
    energy=energy,
    field=vmec,
    initial_vparallel_over_v=jnp.ones(nparticles),
)
species = BackgroundSpecies(
    number_species=1,
    mass_array=jnp.array([ELECTRON_MASS / PROTON_MASS]),
    charge_array=jnp.array([-1.0]),
    n_array=jnp.array([n_0]),
    T_array=jnp.array([T_b]),
)

time0 = time()
tracing = Tracing(
    field=vmec,
    model="GuidingCenterCollisionsMuFixed",
    particles=particles,
    maxtime=tmax,
    timestep=dt,
    times_to_trace=times_to_trace,
    species=species,
    tag_gc=0.0,
)
print(f"ESSOS tracing took {time() - time0:.2f} seconds")

stats = velocity_statistics(tracing)
t_final = slowing_down_times(tracing.times, stats["v"], ratio=0.6)
print("Mean slowing down time is :", np.nanmean(t_final))
print("Standard deviation of slowing down time is :", np.nanstd(t_final))

refs = maxwellian_velocity_references(T_b, ELECTRON_MASS)
plot_collision_velocity_diagnostics(
    tracing,
    refs,
    subset_size=10,
    nbins=64,
    individual_moments=False,
    slowing_down=t_final,
    traj_filename="traj_time.pdf",
    energy_ylabel="Normalized energy variation",
)
