"""Trace guiding-center alphas in the Landreman-Paul QA coil field and plot trajectories, energy error and v_parallel."""
import os
from time import time
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from essos.fields import BiotSavart, InterpolatedField
from essos.coils import Coils
from essos.constants import ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE, ONE_EV
from essos.dynamics import Tracing, Particles

# Input parameters
tmax = 1.e-4
timestep=1.e-8
times_to_trace=1000
nparticles_per_core=2
nparticles = nparticles_per_core
R0 = jnp.linspace(1.23, 1.27, nparticles)
atol = 1e-7
rtol = 1e-7
energy=4000*ONE_EV
# Interpolation nodes in R and Z, and per field period in phi; None traces Biot-Savart directly. On a GPU the
# direct field was faster (A4000: 3.2 s against 5.7 s for 32 alphas, plus 18 s to build the table).
grid = 32 if jax.default_backend() == "cpu" else None

# Load coils and field
json_file = os.path.join(os.path.dirname(__file__), '..', 'input_files', 'ESSOS_biot_savart_LandremanPaulQA.json')
coils = Coils.from_json(json_file)
field = BiotSavart(coils)
if grid is not None:
    # For long traces, tabulate the coil field once and trace in the spline (several times faster per particle).
    # The trace is repeated on a 1.5x finer grid below; the gap between the two bounds the interpolation error.
    box = dict(R=(0.8, 1.5), Z=(-0.35, 0.35), nfp=coils.nfp, stellsym=True)
    time0 = time()
    fine = InterpolatedField(field, nr=3 * grid // 2, nz=3 * grid // 2, nphi=3 * grid // 2, **box)
    field = InterpolatedField(field, nr=grid, nz=grid, nphi=grid, **box)
    print(f"Interpolation tables took {time()-time0:.2f} seconds", flush=True)

# Initialize particles
Z0 = jnp.zeros(nparticles)
phi0 = jnp.zeros(nparticles)
initial_xyz=jnp.array([R0*jnp.cos(phi0), R0*jnp.sin(phi0), Z0]).T
particles = Particles(initial_xyz=initial_xyz, mass=ALPHA_PARTICLE_MASS,charge=ALPHA_PARTICLE_CHARGE, energy=energy)

# Trace in ESSOS
time0 = time()
tracing = Tracing(field=field, model='GuidingCenterAdaptative', particles=particles,
                  maxtime=tmax, timestep=timestep,times_to_trace=times_to_trace, atol=atol,rtol=rtol)
print(f"ESSOS tracing took {time()-time0:.2f} seconds")
trajectories = tracing.trajectories
if grid is not None:
    check = Tracing(field=fine, model='GuidingCenterAdaptative', particles=particles,
                    maxtime=tmax, timestep=timestep, times_to_trace=times_to_trace, atol=atol, rtol=rtol)
    gap = jnp.max(jnp.linalg.norm(check.trajectories[:, -1, :3] - trajectories[:, -1, :3], axis=-1))
    print(f"Largest end-point difference between the {grid} and {3 * grid // 2} grids: {gap:.1e} m")

# Plot trajectories, velocity parallel to the magnetic field, and energy error
fig = plt.figure(figsize=(9, 8))
ax1 = fig.add_subplot(221, projection='3d')
ax2 = fig.add_subplot(222)
ax3 = fig.add_subplot(223)
ax4 = fig.add_subplot(224)

coils.plot(ax=ax1, show=False)
tracing.plot(ax=ax1, show=False)

for i, trajectory in enumerate(trajectories):
    ax2.plot(tracing.times, jnp.abs(tracing.energy()[i]-particles.energy)/particles.energy, label=f'Particle {i+1}')
    ax3.plot(tracing.times, trajectory[:, 3]/particles.total_speed, label=f'Particle {i+1}')
    ax4.plot(jnp.sqrt(trajectory[:,0]**2+trajectory[:,1]**2), trajectory[:, 2], label=f'Particle {i+1}')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Relative Energy Error')
ax3.set_ylabel(r'$v_{\parallel}/v$')
ax2.legend()
ax3.set_xlabel('Time (s)')
ax3.legend()
ax4.set_xlabel('R (m)')
ax4.set_ylabel('Z (m)')
ax4.legend()
plt.tight_layout()
plt.show()

## Save results in vtk format to analyze in Paraview
# tracing.to_vtk('trajectories')
# coils.to_vtk('coils')
