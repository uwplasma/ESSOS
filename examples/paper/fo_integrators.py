"""Compare full-orbit integrators (adaptive Runge-Kutta and Boris) by energy error against run time and plot it."""
import os
from time import time
from jax import block_until_ready
import jax.numpy as jnp
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 18})
from essos.fields import BiotSavart
from essos.coils import Coils
from essos.constants import PROTON_MASS, ONE_EV, ELEMENTARY_CHARGE
from essos.dynamics import Tracing, Particles
import diffrax

output_dir = os.path.join(os.path.dirname(__file__), 'output')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Load coils and field
json_file = os.path.join(os.path.dirname(__file__), '../input_files', 'ESSOS_biot_savart_LandremanPaulQA.json')
coils = Coils.from_json(json_file)
field = BiotSavart(coils)

# Particle parameters
nparticles = 1
mass=PROTON_MASS
energy=5000*ONE_EV
cyclotron_period = 2*jnp.pi*mass/(ELEMENTARY_CHARGE*0.3)  # s, in 0.3 T
print("cyclotron period:", cyclotron_period)

# Particles initialization
initial_xyz=jnp.array([[1.23, 0, 0]])
particles = Particles(initial_xyz=initial_xyz, mass=mass, charge=ELEMENTARY_CHARGE, energy=energy, initial_vparallel_over_v=[0.8], field=field)

# Tracing parameters
tmax = 1e-4

fig, ax = plt.subplots(figsize=(9, 6))

# Adaptive Runge-Kutta solvers: for each solver, sweep the integration tolerance
# and record (computation time, energy error). Tighter tolerance -> smaller error
# but longer runtime, which traces out each curve in the time-vs-error plot.
adaptive_solvers = [('Tsit5', diffrax.Tsit5), ('Dopri5', diffrax.Dopri5), ('Dopri8', diffrax.Dopri8)]
for method_name, solver_class in adaptive_solvers:
    energies = []
    tracing_times = []
    for trace_tolerance in [1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15]:
        print(f"Starting {method_name} trace at tolerance {trace_tolerance:.0e}.")
        time0 = time()
        tracing = Tracing(field=field, model='FullOrbitAdaptative', particles=particles,
                          maxtime=tmax, timestep=1e-9,
                          atol=trace_tolerance, rtol=trace_tolerance,
                          solver=solver_class())
        block_until_ready(tracing.trajectories)
        tracing_times += [time() - time0]

        print(f"Tracing with adaptive {method_name} and tolerance {trace_tolerance:.0e} took {tracing_times[-1]:.2f} seconds")

        energies += [jnp.mean(jnp.abs(tracing.energy()-particles.energy)/particles.energy)]
        print(f"Relative energy error: {energies[-1]:.3e}")
    assert energies[-1] < energies[0], f"{method_name}: a tighter tolerance did not lower the energy error"
    ax.plot(tracing_times, energies, label=f'{method_name} adapt', marker='o', markersize=3, linestyle='-')

# Boris pusher: a fixed-step symplectic integrator. Instead of a tolerance, we
# sweep the number of timesteps per gyration (more points per orbit -> smaller
# step -> smaller error), which traces out its own time-vs-error curve.
energies = []
tracing_times = []
for n_points_in_gyration in [10, 20, 50, 75, 100, 150, 200]:
    dt = cyclotron_period/n_points_in_gyration
    print(f"Starting Boris trace with {n_points_in_gyration} target steps per proton gyroperiod at 0.3 T.")
    time0 = time()
    tracing = Tracing(field=field, model='FullOrbit_Boris', particles=particles,
                      maxtime=tmax, timestep=dt)
    block_until_ready(tracing.trajectories)
    tracing_times += [time() - time0]

    print(f"Tracing with Boris and requested maximum step {dt:.2e} s took {tracing_times[-1]:.2f} seconds")

    energies += [jnp.mean(jnp.abs(tracing.energy()-particles.energy)/particles.energy)]
ax.plot(tracing_times, energies, label='Boris', marker='o', markersize=4, linestyle='-')


ax.legend(fontsize=15, loc='upper left')
ax.set_xlabel('Computation time (s)')
ax.set_ylabel('Relative energy error')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(1e-1, 1e2)
ax.set_ylim(1e-16, 1e-4)
plt.grid(axis='x', which='both', linestyle='--', linewidth=0.6)
plt.grid(axis='y', which='major', linestyle='--', linewidth=0.6)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'fo_integration.pdf'))
plt.show()

## Save results in vtk format to analyze in Paraview
# tracing.to_vtk('trajectories')
# coils.to_vtk('coils')
