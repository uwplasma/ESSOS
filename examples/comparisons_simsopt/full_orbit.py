"""Compare ESSOS and SIMSOPT full-orbit proton tracing in the Landreman-Paul QA coils, in time and energy error."""
import os
from time import time

import jax.numpy as jnp
import matplotlib.pyplot as plt
from diffrax import Dopri5
from jax import block_until_ready, random
from simsopt import load
from simsopt.field import trace_particles

from essos._example_inputs import read_example_inputs
from essos.coils import Coils
from essos.constants import ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart as BiotSavart_essos
from essos.plot import (
    maybe_show,
    plot_energy_error_comparison,
    plot_grouped_bars,
    plot_trajectory_error_comparison,
    tolerance_labels,
)

plt.rcParams.update({"font.size": 18})

# Input parameters
nfp = 2
settings = read_example_inputs(__file__)
method = settings["method"]
tmax = settings["tmax"]
nparticles = settings["nparticles"]
axis_shft = settings["axis_shift"]
R0 = jnp.linspace(1.2125346 + axis_shft, 1.295 - axis_shft, nparticles)
trace_tolerance_array = settings["trace_tolerance_array"]
mass = PROTON_MASS
energy = 1250 * ONE_EV  # at 5000 eV two of the five protons leave the plasma, and their orbits then say nothing about the codes

output_dir = os.path.join(os.path.dirname(__file__), "../output")
os.makedirs(output_dir, exist_ok=True)

LandremanPaulQA_json_file = os.path.join(
    os.path.dirname(__file__), "../../examples", "input_files", "SIMSOPT_biot_savart_LandremanPaulQA.json"
)
field_simsopt = load(LandremanPaulQA_json_file)
field_essos = BiotSavart_essos(Coils.from_simsopt(LandremanPaulQA_json_file, nfp))

initial_xyz = jnp.column_stack([R0, jnp.zeros(nparticles), jnp.zeros(nparticles)])
initial_vparallel_over_v = random.uniform(random.PRNGKey(42), (nparticles,), minval=-1, maxval=1)
particles = Particles(
    initial_xyz=initial_xyz,
    initial_vparallel_over_v=initial_vparallel_over_v,
    mass=mass,
    charge=ELEMENTARY_CHARGE,
    energy=energy,
    field=field_essos,
)

# Trace in SIMSOPT
runtime_SIMSOPT_array = []
trajectories_SIMSOPT_array = []
avg_steps_SIMSOPT_array = []
relative_energy_error_SIMSOPT_array = []
print(f"Output being saved to {output_dir}")
print(f"SIMSOPT LandremanPaulQA json file location: {LandremanPaulQA_json_file}\n")
for tol in trace_tolerance_array:
    print(f"Tracing SIMSOPT full orbit with tolerance={tol}")
    t1 = time()
    trajectories_SIMSOPT, _ = block_until_ready(
        trace_particles(
            field=field_simsopt,
            xyz_inits=particles.initial_xyz,
            mass=particles.mass,
            parallel_speeds=particles.initial_vparallel,
            tmax=tmax,
            mode="full",
            charge=particles.charge,
            Ekin=particles.energy,
            tol=tol,
        )
    )
    runtime_SIMSOPT = time() - t1
    avg_steps = sum(len(traj) for traj in trajectories_SIMSOPT) // nparticles
    runtime_SIMSOPT_array.append(runtime_SIMSOPT)
    avg_steps_SIMSOPT_array.append(avg_steps)
    trajectories_SIMSOPT_array.append(trajectories_SIMSOPT)
    relative_energy_error_SIMSOPT_array.append(
        [jnp.abs(0.5 * mass * jnp.sum(jnp.square(traj[:, 4:]), axis=1) - particles.energy) / particles.energy for traj in trajectories_SIMSOPT]
    )
    print(f"Time for SIMSOPT tracing={runtime_SIMSOPT:.3f}s. Avg num steps={avg_steps}\n")

# Warm up ESSOS compilation
if method == "Dopri5":
    compile_tracing = Tracing(
        field=field_essos,
        model="FullOrbitAdaptative",
        particles=particles,
        maxtime=tmax,
        timestep=tmax / 100,
        times_to_trace=100,
        atol=trace_tolerance_array[0],
        rtol=trace_tolerance_array[0],
        solver=Dopri5(),
    )
else:
    compile_tracing = Tracing(
        field=field_essos,
        model="FullOrbit_Boris",
        particles=particles,
        maxtime=tmax,
        timestep=tmax / 100,
        times_to_trace=100,
    )
block_until_ready(compile_tracing.trajectories)

# Trace in ESSOS
runtime_ESSOS_array = []
times_essos_array = []
trajectories_ESSOS_array = []
relative_energy_error_ESSOS_array = []
for tol_idx, tol in enumerate(trace_tolerance_array):
    print(f"Tracing ESSOS full orbit with tolerance={tol}")
    start_time = time()
    if method == "Dopri5":
        num_steps = 10000
        tracing = Tracing(
            field=field_essos,
            model="FullOrbitAdaptative",
            particles=particles,
            maxtime=tmax,
            timestep=tmax / num_steps,
            times_to_trace=num_steps,
            atol=tol,
            rtol=tol,
            solver=Dopri5(),
        )
    else:
        num_steps = int(avg_steps_SIMSOPT_array[tol_idx] * 3)
        tracing = Tracing(
            field=field_essos,
            model="FullOrbit_Boris",
            particles=particles,
            maxtime=tmax,
            timestep=tmax / num_steps,
            times_to_trace=num_steps,
        )
    block_until_ready(tracing.trajectories)
    runtime_ESSOS = time() - start_time
    runtime_ESSOS_array.append(runtime_ESSOS)
    times_essos_array.append(tracing.times)
    trajectories_ESSOS_array.append(tracing.trajectories)
    relative_energy_error_ESSOS_array.append(jnp.abs(tracing.energy() - particles.energy) / particles.energy)
    print(f"Time for ESSOS tracing={runtime_ESSOS:.3f}s. Num steps={len(tracing.trajectories[0])}\n")

for trajectories in trajectories_ESSOS_array:
    R, Z = jnp.hypot(trajectories[:, :, 0], trajectories[:, :, 1]), trajectories[:, :, 2]
    assert jnp.all((R > 0.5) & (R < 1.6) & (jnp.abs(Z) < 0.6)), "a particle left the plasma, so the codes cannot be compared"

print("Plotting the results to output directory...")
prefix = "comparisons_fo" if method == "Dopri5" else "comparisons_fo_boris"
labels = tolerance_labels(trace_tolerance_array)

plot_energy_error_comparison(
    times_essos_array,
    relative_energy_error_ESSOS_array,
    trajectories_SIMSOPT_array,
    relative_energy_error_SIMSOPT_array,
    trace_tolerance_array,
    save_path=os.path.join(output_dir, f"{prefix}_error_energy.pdf"),
    close=False,
)
plot_grouped_bars(
    labels,
    runtime_ESSOS_array,
    runtime_SIMSOPT_array,
    ylabel="Computation time (s)",
    ylim=(1e0, 1e3) if method == "Dopri5" else (1e-1, 1e3),
    save_path=os.path.join(output_dir, f"{prefix}_times.pdf"),
    close=False,
)
avg_xyz_errors, avg_v_errors = plot_trajectory_error_comparison(
    times_essos_array,
    trajectories_ESSOS_array,
    trajectories_SIMSOPT_array,
    trace_tolerance_array,
    velocity_ylabel=r"Relative $v_x,v_y,v_z$ Error",
    save_xyz_path=os.path.join(output_dir, f"{prefix}_error_xyz.pdf"),
    save_v_path=os.path.join(output_dir, f"{prefix}_error_v.pdf"),
    close=False,
)
plot_grouped_bars(
    labels,
    avg_xyz_errors,
    avg_v_errors,
    label_a=r"x,y,z",
    label_b=r"$v_x,v_y,v_z$",
    ylabel="Time-averaged relative error",
    ylim=(1e-8, 1e-1) if method == "Dopri5" else (1e-4, 1e0),
    save_path=os.path.join(output_dir, f"{prefix}_errors.pdf"),
    close=False,
)
maybe_show(close_all=True)
