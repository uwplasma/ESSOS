"""Compare ESSOS and SIMSOPT full-orbit proton tracing in the Landreman-Paul QA coils, in time and energy error."""
import os
from time import time
import jax.numpy as jnp
from diffrax import Dopri5
from jax import block_until_ready, random
from simsopt import load
from simsopt.field import (particles_to_vtk, trace_particles, plot_poincare_data)
from essos.coils import Coils
from essos.constants import PROTON_MASS, ELEMENTARY_CHARGE, ONE_EV
from essos.dynamics import Tracing, Particles
from essos.fields import BiotSavart as BiotSavart_essos
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size': 18})

########################################################################################
method = 'Boris'  # 'Boris' or 'Dopri5'
########################################################################################


tmax = 5e-5
nparticles = 5
axis_shft=0.02
R0 = jnp.linspace(1.2125346+axis_shft, 1.295-axis_shft, nparticles)
trace_tolerance_array = [1e-5, 1e-7, 1e-9, 1e-11, 1e-13]
trace_tolerance_ESSOS = 1e-9
mass=PROTON_MASS
energy=1250*ONE_EV  # at 5000 eV two of the five protons leave the plasma, and their orbits then say nothing about the codes

output_dir = os.path.join(os.path.dirname(__file__), '../output')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

nfp=2
LandremanPaulQA_json_file = os.path.join(os.path.dirname(__file__), '../../examples', 'input_files', 'SIMSOPT_biot_savart_LandremanPaulQA.json')
field_simsopt = load(LandremanPaulQA_json_file)
field_essos = BiotSavart_essos(Coils.from_simsopt(LandremanPaulQA_json_file, nfp))

Z0 = jnp.zeros(nparticles)
phi0 = jnp.zeros(nparticles)
initial_xyz=jnp.array([R0*jnp.cos(phi0), R0*jnp.sin(phi0), Z0]).T
initial_vparallel_over_v = random.uniform(random.PRNGKey(42), (nparticles,), minval=-1, maxval=1)

particles = Particles(initial_xyz=initial_xyz, initial_vparallel_over_v=initial_vparallel_over_v, mass=mass, charge=ELEMENTARY_CHARGE, energy=energy, field=field_essos)

# Trace in SIMSOPT
runtime_SIMSOPT_array = []
trajectories_SIMSOPT_array = []
avg_steps_SIMSOPT_array = []
relative_energy_error_SIMSOPT_array = []
print(f'Output being saved to {output_dir}')
print(f'SIMSOPT LandremanPaulQA json file location: {LandremanPaulQA_json_file}\n')
for trace_tolerance_SIMSOPT in trace_tolerance_array:
    print(f'Tracing SIMSOPT full orbit with tolerance={trace_tolerance_SIMSOPT}')
    t1 = time()
    trajectories_SIMSOPT, trajectories_SIMSOPT_phi_hits = block_until_ready(trace_particles(
                    field=field_simsopt, xyz_inits=particles.initial_xyz, mass=particles.mass,
                    parallel_speeds=particles.initial_vparallel, tmax=tmax, mode='full',
                    charge=particles.charge, Ekin=particles.energy, tol=trace_tolerance_SIMSOPT))
    runtime_SIMSOPT = time() - t1
    runtime_SIMSOPT_array.append(runtime_SIMSOPT)
    avg_steps_SIMSOPT = sum([len(l) for l in trajectories_SIMSOPT]) // nparticles
    avg_steps_SIMSOPT_array.append(avg_steps_SIMSOPT)
    
    print(f"Time for SIMSOPT tracing={runtime_SIMSOPT:.3f}s. Avg num steps={avg_steps_SIMSOPT}\n")
    trajectories_SIMSOPT_array.append(trajectories_SIMSOPT)
    
    relative_energy_SIMSOPT = [jnp.abs(0.5  * mass * jnp.sum(jnp.square(trajectory[:, 4:]), axis=1) - particles.energy) / particles.energy
                               for trajectory in trajectories_SIMSOPT]

    relative_energy_error_SIMSOPT_array.append(relative_energy_SIMSOPT)

    # particles_to_vtk(trajectories_SIMSOPT_this_tolerance, os.path.join(output_dir,f'guiding_center_SIMSOPT'))

# Trace in ESSOS
runtime_ESSOS_array = []
times_essos_array = []
trajectories_ESSOS_array = []
relative_energy_error_ESSOS_array = []

# Creating a tracing object for compilation
if method == 'Dopri5':
    compile_tracing = Tracing(field=field_essos, model='FullOrbitAdaptative', particles=particles,
                      maxtime=tmax, timestep=tmax/100, times_to_trace=100,
                      atol=trace_tolerance_array[0], rtol=trace_tolerance_array[0], solver=Dopri5())
else:
    compile_tracing = Tracing(field=field_essos, model='FullOrbit_Boris', particles=particles,
                      maxtime=tmax, timestep=tmax/100, times_to_trace=100)

block_until_ready(compile_tracing.trajectories)

for tolerance_idx, trace_tolerance_ESSOS in enumerate(trace_tolerance_array):
    print(f'Tracing ESSOS full orbit with tolerance={trace_tolerance_ESSOS}')
    start_time = time()
    if method == 'Dopri5':
        num_steps_essos = 10000
        tracing = Tracing(field=field_essos, model='FullOrbitAdaptative', particles=particles,
                          maxtime=tmax, timestep=tmax/num_steps_essos, times_to_trace=num_steps_essos,
                          atol=trace_tolerance_ESSOS, rtol=trace_tolerance_ESSOS, solver=Dopri5())
    else:
        num_steps_essos = int(avg_steps_SIMSOPT_array[tolerance_idx]*3)
        tracing = Tracing(field=field_essos, model='FullOrbit_Boris', particles=particles,
                           maxtime=tmax, timestep=tmax/num_steps_essos, times_to_trace=num_steps_essos)
        
    block_until_ready(tracing.trajectories)
    runtime_ESSOS = time() - start_time
    runtime_ESSOS_array.append(runtime_ESSOS)
    times_essos_array.append(tracing.times)
    trajectories_ESSOS_array.append(tracing.trajectories)
    # print(tracing.trajectories.shape)

    trajectories_ESSOS = tracing.trajectories
    print(f"Time for ESSOS tracing={runtime_ESSOS:.3f}s. Num steps={len(trajectories_ESSOS[0])}\n")

    relative_energy_error_ESSOS = jnp.abs(tracing.energy()-particles.energy)/particles.energy
    relative_energy_error_ESSOS_array.append(relative_energy_error_ESSOS)
    # tracing.to_vtk(os.path.join(output_dir,f'guiding_center_ESSOS'))

for trajectories in trajectories_ESSOS_array:
    R, Z = jnp.hypot(trajectories[:, :, 0], trajectories[:, :, 1]), trajectories[:, :, 2]
    assert jnp.all((R > 0.5) & (R < 1.6) & (jnp.abs(Z) < 0.6)), "a particle left the plasma, so the codes cannot be compared"

print('Plotting the results to output directory...')
plt.figure(figsize=(9, 6))
colors = ['blue', 'orange', 'green', 'red', 'purple']

SIMSOPT_energy_interp = []

for tolerance_idx in range(len(trace_tolerance_array)):
    interpolation = jnp.stack([
        jnp.interp(times_essos_array[tolerance_idx], trajectories_SIMSOPT_array[tolerance_idx][particle_idx][:, 0], relative_energy_error_SIMSOPT_array[tolerance_idx][particle_idx])
        for particle_idx in range(nparticles)
    ]) # This will have shape (nparticles, len(times_essos_array[tolerance_idx]))
    SIMSOPT_energy_interp.append(interpolation)

    plt.plot(times_essos_array[tolerance_idx]*1000, jnp.mean(interpolation, axis=0), '--', color=colors[tolerance_idx])
    plt.plot(times_essos_array[tolerance_idx]*1000, jnp.mean(relative_energy_error_ESSOS_array[tolerance_idx], axis=0), '-', color=colors[tolerance_idx])

legend_elements = [Line2D([0], [0], color=colors[tolerance_idx], linestyle='-', label=fr"tol=$10^{{{int(jnp.log10(trace_tolerance_array[tolerance_idx])-1e-3)}}}$")
                   for tolerance_idx in range(len(trace_tolerance_array))]

plt.legend(handles=legend_elements, loc='lower right', title='ESSOS (─), SIMSOPT (--)', fontsize=14, title_fontsize=14)
plt.yscale('log')
plt.xlabel('Time (ms)')
plt.ylabel('Average relative energy error')
plt.tight_layout()
if method == 'Dopri5':
    plt.savefig(os.path.join(output_dir, f'comparisons_fo_error_energy.pdf'), dpi=150)
else:
    plt.savefig(os.path.join(output_dir, f'comparisons_fo_boris_error_energy.pdf'), dpi=150)

# Plot time comparison in a bar chart

quantities = [(fr"tol=$10^{{{int(jnp.log10(trace_tolerance_array[tolerance_idx])-1e-3)}}}$", runtime_ESSOS_array[tolerance_idx], runtime_SIMSOPT_array[tolerance_idx]) 
              for tolerance_idx in range(len(trace_tolerance_array))]

labels = [q[0] for q in quantities]
essos_vals = [q[1] for q in quantities]
simsopt_vals = [q[2] for q in quantities]

X_axis = jnp.arange(len(labels))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))
ax.bar(X_axis - bar_width/2, essos_vals, bar_width, label="ESSOS", color="red", edgecolor="black")
ax.bar(X_axis + bar_width/2, simsopt_vals, bar_width, label="SIMSOPT", color="blue", edgecolor="black")

ax.set_xticks(X_axis)
ax.set_xticklabels(labels)
ax.set_ylabel("Computation time (s)")
ax.set_yscale('log')
if method == 'Dopri5':
    ax.set_ylim(1e0, 1e3)
else:
    ax.set_ylim(1e-1, 1e3)

ax.grid(axis='y', which='both', linestyle='--', linewidth=0.6)
ax.legend(fontsize=14)
if method == 'Dopri5':
    plt.savefig(os.path.join(output_dir, 'comparisons_fo_times.pdf'), dpi=150)
else:
    plt.savefig(os.path.join(output_dir, 'comparisons_fo_boris_times.pdf'), dpi=150)

##################################

def interpolate_SIMSOPT_to_ESSOS(trajectory_SIMSOPT, time_ESSOS):
    time_simsopt = trajectory_SIMSOPT[:, 0]  # Time values from SIMSOPT trajectory

    interp_x = jnp.interp(time_ESSOS, time_simsopt, trajectory_SIMSOPT[:, 1])
    interp_y = jnp.interp(time_ESSOS, time_simsopt, trajectory_SIMSOPT[:, 2])
    interp_z = jnp.interp(time_ESSOS, time_simsopt, trajectory_SIMSOPT[:, 3])
    interp_vx = jnp.interp(time_ESSOS, time_simsopt, trajectory_SIMSOPT[:, 4])
    interp_vy = jnp.interp(time_ESSOS, time_simsopt, trajectory_SIMSOPT[:, 5])
    interp_vz = jnp.interp(time_ESSOS, time_simsopt, trajectory_SIMSOPT[:, 6])

    coords_SIMSOPT_interp = jnp.column_stack([interp_x, interp_y, interp_z, interp_vx, interp_vy, interp_vz])
    
    return coords_SIMSOPT_interp

xyz_error_fig, xyz_error_ax = plt.subplots(figsize=(9, 6))
v_error_fig, v_error_ax = plt.subplots(figsize=(9, 6))

avg_relative_xyz_error_array = []
avg_relative_v_error_array = []
for tolerance_idx in range(len(trace_tolerance_array)):
    this_trajectory_SIMSOPT = jnp.stack([interpolate_SIMSOPT_to_ESSOS(
                                            trajectories_SIMSOPT_array[tolerance_idx][particle_idx], times_essos_array[tolerance_idx]
                                        ) for particle_idx in range(nparticles)])

    this_trajectory_ESSOS = trajectories_ESSOS_array[tolerance_idx]

    relative_xyz_errors = jnp.linalg.norm(this_trajectory_ESSOS[:, :, :3] - this_trajectory_SIMSOPT[:, :, :3], axis=2) / (jnp.linalg.norm(this_trajectory_SIMSOPT[:, :, :3], axis=2) + 1e-12)
    relative_v_errors = jnp.linalg.norm(this_trajectory_ESSOS[:, :, 3:] - this_trajectory_SIMSOPT[:, :, 3:], axis=2) / (jnp.linalg.norm(this_trajectory_SIMSOPT[:, :, 3:], axis=2) + 1e-12)
        
    avg_relative_xyz_errors = jnp.mean(relative_xyz_errors, axis=0)
    avg_relative_v_errors = jnp.mean(relative_v_errors, axis=0)
    avg_relative_xyz_error_array.append(jnp.mean(avg_relative_xyz_errors))
    avg_relative_v_error_array.append(jnp.mean(avg_relative_v_errors))

    xyz_error_ax.plot(times_essos_array[tolerance_idx]*1000, avg_relative_xyz_errors, label=rf'tol=$10^{{{int(jnp.log10(trace_tolerance_array[tolerance_idx])-1e-3)}}}$')
    v_error_ax.plot(times_essos_array[tolerance_idx]*1000, avg_relative_v_errors, label=rf'tol=$10^{{{int(jnp.log10(trace_tolerance_array[tolerance_idx])-1e-3)}}}$')

for ax, fig in zip([xyz_error_ax, v_error_ax], [xyz_error_fig, v_error_fig]):
    ax.legend()
    ax.set_xlabel('Time (ms)')
    ax.set_yscale('log')

xyz_error_ax.set_ylabel(r'Relative $x,y,z$ Error')
v_error_ax.set_ylabel(r'Relative $v_x,v_y,v_z$ Error')
if method == 'Dopri5':
    xyz_error_fig.savefig(os.path.join(output_dir, f'comparisons_fo_error_xyz.pdf'), dpi=150)
    v_error_fig.savefig(os.path.join(output_dir, f'comparisons_fo_error_v.pdf'), dpi=150)
else:
    xyz_error_fig.savefig(os.path.join(output_dir, f'comparisons_fo_boris_error_xyz.pdf'), dpi=150)
    v_error_fig.savefig(os.path.join(output_dir, f'comparisons_fo_boris_error_v.pdf'), dpi=150)

quantities = [(fr"tol=$10^{{{int(jnp.log10(trace_tolerance_array[tolerance_idx])-1e-3)}}}$", avg_relative_xyz_error_array[tolerance_idx], avg_relative_v_error_array[tolerance_idx]) 
              for tolerance_idx in range(len(trace_tolerance_array))]

labels = [q[0] for q in quantities]
xyz_vals = [q[1] for q in quantities]
v_vals = [q[2] for q in quantities]

X_axis = jnp.arange(len(labels))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))
ax.bar(X_axis - bar_width/2, xyz_vals, bar_width, label=r"x,y,z", color="red", edgecolor="black")
ax.bar(X_axis + bar_width/2, v_vals, bar_width, label=r"$v_x,v_y,v_z$", color="blue", edgecolor="black")

ax.set_xticks(X_axis)
ax.set_xticklabels(labels)
ax.set_ylabel("Time-averaged relative error")
ax.set_yscale('log')
ax.set_ylim(1e-6, 1e1)
if method == 'Dopri5':
    ax.set_ylim(1e-8, 1e-1)
else:
    ax.set_ylim(1e-4, 1e0)
ax.grid(axis='y', which='both', linestyle='--', linewidth=0.6)
ax.legend(fontsize=14)
if method == 'Dopri5':
    plt.savefig(os.path.join(output_dir, 'comparisons_fo_errors.pdf'), dpi=150)
else:
    plt.savefig(os.path.join(output_dir, 'comparisons_fo_boris_errors.pdf'), dpi=150)

plt.show()