"""Trace collisional guiding-center protons from s = 0.25 of a VMEC equilibrium and plot speed and pitch statistics.

A related case for the command line: ``essos ../input_files/slowing_down_alphas.toml``.
"""
import os
from time import time

import jax.numpy as jnp
from jax import config

from essos.background_species import BackgroundSpecies
from essos.constants import ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec
from essos.plot import (
    maxwellian_velocity_references,
    plot_collision_velocity_diagnostics,
)

config.update("jax_enable_x64", True)

# Input parameters
model = "GuidingCenterCollisionsMuFixed"  # or "GuidingCenterCollisionsMuAdaptative"
tmax = 1.0e-4
dt = 1.0e-14 if model.endswith("Adaptative") else 1.0e-8  # time step, the first one if adaptive
times_to_trace = 1000
nparticles = 10
s = 0.25
mass = PROTON_MASS
T_test = 3000.0
energy = T_test * ONE_EV
T0 = 1.0e3  # eV
n0 = 1.0e20  # m^-3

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
    mass_array=jnp.array([1.0]),
    charge_array=jnp.array([1.0]),
    n_array=jnp.array([n0]),
    T_array=jnp.array([T0]),
)

time0 = time()
tracing = Tracing(
    field=vmec,
    model=model,
    particles=particles,
    maxtime=tmax,
    timestep=dt,
    times_to_trace=times_to_trace,
    species=species,
    tag_gc=0.0,
)
print(f"ESSOS tracing took {time() - time0:.2f} seconds")

refs = maxwellian_velocity_references(T0, PROTON_MASS)
plot_collision_velocity_diagnostics(tracing, refs, subset_size=10, nbins=64)
