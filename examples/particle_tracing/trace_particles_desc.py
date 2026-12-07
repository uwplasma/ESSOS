import os
from time import time
import jax.numpy as jnp
import matplotlib.pyplot as plt
from essos.fields import Vmec
from essos.dynamics import Tracing, Particles

# Input parameters: 3.5 MeV alphas (the default species) born on the surface s = 0.25
tmax = 1e-4
nparticles = 6
s = 0.25
theta = jnp.linspace(0, 2*jnp.pi, nparticles)
phi = jnp.zeros(nparticles)

# A DESC output read without DESC: the Landreman-Paul QA, a DESC fit of the VMEC wout of the other examples
desc_file = os.path.join(os.path.dirname(__file__), "../input_files", "desc_LandremanPaul2021_QA_reactorScale_lowres.h5")
field = Vmec(desc_file)

# Trace
particles = Particles(initial_xyz=jnp.array([[s]*nparticles, theta, phi]).T, field=field)
time0 = time()
tracing = Tracing(field=field, model='GuidingCenterAdaptative', particles=particles, maxtime=tmax, times_to_trace=1000)
print(f"Tracing {nparticles} particles for {tmax} s took {time()-time0:.2f} s; loss fraction {tracing.loss_fractions[-1]:.2f}")

# Plot the orbits and the flux surface they were born on
ax = plt.figure(figsize=(9, 6)).add_subplot(projection='3d')
field.surface.plot(ax=ax, show=False, alpha=0.4)
tracing.plot(ax=ax, show=False)
plt.show()
