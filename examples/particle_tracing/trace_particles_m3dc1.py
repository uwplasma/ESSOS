"""Guiding centres of protons in the field of an M3D-C1 run.

The command line does not read M3D-C1. A related case for it: ``essos ../input_files/trace_alphas_vmec.toml``.
"""
import os
from time import time
import jax.numpy as jnp
import matplotlib.pyplot as plt
from essos import m3dc1
from essos.constants import ONE_EV, PROTON_MASS
from essos.dynamics import Tracing, Particles

# Input parameters: 10 keV protons born on the outboard midplane, R from 0.1 m to 0.3 m outside the axis
c1_file = "C1.h5"  # an M3D-C1 run: C1.h5 next to the equilibrium.h5 and time_NNN.h5 it links
time_slice = -1  # -1 is the equilibrium; 0, 1, ... the time slices
scale = 1.  # multiplies the perturbation of a linear run, keep 1. otherwise
tmax = 1e-5
nparticles = 6

# The field of the run tabulated on an (R, phi, Z) grid of one field period
time0 = time()
run = m3dc1.M3DC1(c1_file, time_slice, scale=scale)
field = m3dc1.field(c1_file, time_slice, scale=scale, nr=96, nz=96, nphi=32 if run.is3d or run.complex else 4)
print(f"Tabulated the field of {os.path.basename(c1_file)} in {time()-time0:.1f} s")

R0 = run.axis[0] + jnp.linspace(0.1, 0.3, nparticles)  # the magnetic axis of the first time slice
particles = Particles(initial_xyz=jnp.stack([R0, 0 * R0, 0 * R0 + run.axis[1]], 1), mass=PROTON_MASS, charge=ONE_EV,
                      energy=1e4 * ONE_EV, field=field)
time0 = time()
tracing = Tracing(field=field, model='GuidingCenterAdaptative', particles=particles, maxtime=tmax, times_to_trace=500)
print(f"Tracing {nparticles} particles for {tmax} s took {time()-time0:.2f} s")

# Plot the orbits in the (R, Z) plane
xyz = tracing.trajectories[..., :3]
plt.plot(jnp.hypot(xyz[..., 0], xyz[..., 1]).T, xyz[..., 2].T)
plt.xlabel("R [m]")
plt.ylabel("Z [m]")
plt.gca().set_aspect("equal")
plt.show()
