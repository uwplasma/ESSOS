"""Compare ESSOS and SIMSOPT field-line tracing in the Landreman-Paul QA coil field, in run time."""
import os
from time import time

import jax.numpy as jnp
import matplotlib.pyplot as plt
from diffrax import Dopri5
from jax import block_until_ready
from simsopt import load
from simsopt.field import compute_fieldlines

from essos._example_inputs import read_example_inputs
from essos.coils import Coils
from essos.dynamics import Tracing
from essos.fields import BiotSavart as BiotSavart_essos
from essos.plot import (
    maybe_show,
    plot_grouped_bars,
    plot_single_bars,
    plot_trajectory_error_comparison,
    tolerance_labels,
)

plt.rcParams.update({"font.size": 18})

# Input parameters
nfp = 2
settings = read_example_inputs(__file__)
tmax_fl = settings["tmax_fl"]
nfieldlines = settings["nfieldlines"]
axis_shift = settings["axis_shift"]
R0 = jnp.linspace(1.2125346 + axis_shift, 1.295 - axis_shift, nfieldlines)
trace_tolerance_array = settings["trace_tolerance_array"]

output_dir = os.path.join(os.path.dirname(__file__), "../output")
os.makedirs(output_dir, exist_ok=True)

LandremanPaulQA_json_file = os.path.join(
    os.path.dirname(__file__), "../../examples", "input_files", "SIMSOPT_biot_savart_LandremanPaulQA.json"
)
field_simsopt = load(LandremanPaulQA_json_file)
field_essos = BiotSavart_essos(Coils.from_simsopt(LandremanPaulQA_json_file, nfp))

Z0 = jnp.zeros(nfieldlines)
initial_xyz = jnp.column_stack([R0, Z0, Z0])
phis_poincare = [(i / 4) * (2 * jnp.pi / nfp) for i in range(4)]

# Trace in SIMSOPT
runtime_SIMSOPT_array = []
trajectories_SIMSOPT_array = []
avg_steps_SIMSOPT_array = []
print(f"Output being saved to {output_dir}")
print(f"SIMSOPT LandremanPaulQA json file location: {LandremanPaulQA_json_file}\n")
for tol in trace_tolerance_array:
    print(f"Tracing SIMSOPT field lines with tolerance={tol}")
    t1 = time()
    trajectories_SIMSOPT, _ = block_until_ready(
        compute_fieldlines(field_simsopt, R0, Z0, tmax=tmax_fl, tol=tol, phis=phis_poincare)
    )
    runtime_SIMSOPT = time() - t1
    avg_steps = sum(len(traj) for traj in trajectories_SIMSOPT) // nfieldlines
    runtime_SIMSOPT_array.append(runtime_SIMSOPT)
    avg_steps_SIMSOPT_array.append(avg_steps)
    trajectories_SIMSOPT_array.append(trajectories_SIMSOPT)
    print(f"Time for SIMSOPT tracing={runtime_SIMSOPT:.3f}s. Avg num steps={avg_steps}\n")

# Warm up ESSOS compilation
compile_tracing = Tracing(
    field=field_essos,
    model="FieldLineAdaptative",
    initial_conditions=initial_xyz,
    maxtime=tmax_fl,
    timestep=tmax_fl / 100,
    times_to_trace=100,
    atol=trace_tolerance_array[0],
    rtol=trace_tolerance_array[0],
    solver=Dopri5(),
)
block_until_ready(compile_tracing.trajectories)

# Trace in ESSOS
runtime_ESSOS_array = []
times_essos_array = []
trajectories_ESSOS_array = []
for index, tol in enumerate(trace_tolerance_array):
    num_steps = int(avg_steps_SIMSOPT_array[index])
    print(f"Tracing ESSOS field lines with tolerance={tol}")
    start_time = time()
    tracing = Tracing(
        field=field_essos,
        model="FieldLineAdaptative",
        initial_conditions=initial_xyz,
        maxtime=tmax_fl,
        timestep=tmax_fl / num_steps,
        times_to_trace=num_steps,
        atol=tol,
        rtol=tol,
        solver=Dopri5(),
    )
    block_until_ready(tracing.trajectories)
    runtime_ESSOS = time() - start_time
    runtime_ESSOS_array.append(runtime_ESSOS)
    times_essos_array.append(tracing.times)
    trajectories_ESSOS_array.append(tracing.trajectories)
    print(f"Time for ESSOS tracing={runtime_ESSOS:.3f}s. Num steps={len(tracing.trajectories[0])}\n")

print("Plotting the results to output directory...")
labels = tolerance_labels(trace_tolerance_array)

plot_grouped_bars(
    labels,
    runtime_ESSOS_array,
    runtime_SIMSOPT_array,
    ylabel="Computation time (s)",
    ylim=(1e0, 1e2),
    save_path=os.path.join(output_dir, "comparisons_fl_times.pdf"),
    close=False,
)
avg_xyz_errors, _ = plot_trajectory_error_comparison(
    times_essos_array,
    trajectories_ESSOS_array,
    trajectories_SIMSOPT_array,
    trace_tolerance_array,
    time_scale=1.0,
    time_xlabel="Time (a.u.)",
    save_xyz_path=os.path.join(output_dir, "comparisons_fl_error_xyz.pdf"),
    close=False,
)
plot_single_bars(
    labels,
    avg_xyz_errors,
    ylabel="Time-averaged relative error",
    ylim=(1e-6, 1e-1),
    bar_width=0.4,
    legend_label=r"x,y,z",
    save_path=os.path.join(output_dir, "comparisons_fl_error.pdf"),
    close=False,
)
maybe_show(close_all=True)
