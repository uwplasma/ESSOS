"""Optimize coils to reduce full-orbit alpha radial drift, then compare full-orbit and guiding-center traces."""
from math import ceil
from time import time
import jax.numpy as jnp
import matplotlib.pyplot as plt
from essos.dynamics import Particles, Tracing
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS
#  In this exmple, `scipy.optimize.least_squares` is used, but any other optimizer, e.g. from
#  `scipy.optimize.minimize`, can be used as well and may even be preferable.
from scipy.optimize import least_squares
from essos.losses import custom_loss
from essos.fields import BiotSavart
from essos.objective_functions import (coil_separation, loss_linkingnumber, loss_normB_axis_average,
                                      loss_particle_radial_drift_fullorbit)

""" Creating starting coils """
N_COILS = 3
FOURIER_ORDER = 6
LARGE_R = 7.74
SMALL_R = 4.5
NFP = 2
N_SEGMENTS = 60
STELLSYM = True  # Curve parameters
COIL_CURRENT = 1.84e7  # Amperes, about 5.7 T on the axis
MAXIMUM_FUNCTION_EVALUATIONS = 15

# Particle optimization parameters. The Boris pusher takes fixed steps, so TIMESTEP must resolve the
# gyration: a 3.5 MeV alpha in 5.7 T has a gyroperiod 2 pi m / (q B) = 23 ns, here split in 20 steps.
NPARTICLES = 10
MODEL = 'FullOrbit_Boris'
BAXIS_TARGET = 5.7
GYROPERIOD = 2 * jnp.pi * ALPHA_PARTICLE_MASS / (ALPHA_PARTICLE_CHARGE * BAXIS_TARGET)
TIMESTEP = float(GYROPERIOD / 20)
MAXTIME_TRACING = 2e-6  # about half a toroidal transit: 1700 Boris steps per particle
NUM_STEPS = 10
MAXTIME_TRACING_PLOT = 1e-5

init_curves = CreateEquallySpacedCurves(n_curves=N_COILS,
                                   order=FOURIER_ORDER,
                                   R=LARGE_R, r=SMALL_R,
                                   n_segments=N_SEGMENTS,
                                   nfp=NFP, stellsym=STELLSYM)
init_coils = Coils(curves=init_curves, currents=jnp.array([COIL_CURRENT]*N_COILS))
init_field = BiotSavart(init_coils)

""" Setting the losses weights and targets """
LENGTH_WEIGHT = 1.; LENGTH_TARGET = 31.
CURVATURE_WEIGHT = 1.; CURVATURE_TARGET = 0.4
RADIAL_DRIFT_WEIGHT = 1e4

def loss_length(field, length_target=LENGTH_TARGET):
    return jnp.mean(jnp.maximum(0, field.coils.length - length_target))

def loss_curvature(field, curvature_target=CURVATURE_TARGET):
    return jnp.mean(jnp.maximum(0, field.coils.curvature - curvature_target))

# Initialize particles on the circle R = LARGE_R, Z = 0
phi_array = jnp.linspace(0, 2*jnp.pi, NPARTICLES, endpoint=False)
initial_xyz = jnp.array([LARGE_R*jnp.cos(phi_array), LARGE_R*jnp.sin(phi_array), 0*phi_array]).T
particles = Particles(initial_xyz=initial_xyz)

""" Defining custom losses """
L_radial_drift = custom_loss(loss_particle_radial_drift_fullorbit, "field", particles=particles, timestep=TIMESTEP,
                             maxtime=MAXTIME_TRACING, num_steps=NUM_STEPS, model=MODEL)
L_B_axis = custom_loss(loss_normB_axis_average, "field", target_B=BAXIS_TARGET)
L_length = custom_loss(loss_length, "field")
L_curvature = custom_loss(loss_curvature, "field")
L_total = RADIAL_DRIFT_WEIGHT*L_radial_drift + L_B_axis + LENGTH_WEIGHT*L_length + CURVATURE_WEIGHT*L_curvature
L_total.dependencies = {"field": init_field}

""" Optimizing the total loss """
t_start = time()
res = least_squares(L_total, L_total.starting_dofs, L_total.grad, verbose=2, ftol=1e-5, gtol=1e-5, xtol=1e-14, max_nfev=MAXIMUM_FUNCTION_EVALUATIONS)
print(f"\nOptimization took {time() - t_start:.2f} seconds")
print("Initial loss:", L_total(L_total.starting_dofs))
print("Loss after optimization:", L_total(res.x))
opt_field = L_total.dofs_to_pytree(res.x)["field"]
opt_coils = opt_field.coils
print(f"Exact coil separation: {coil_separation(opt_coils):.3f} m")
print(f"Coil linking number: {round(float(loss_linkingnumber(opt_coils)))}")

""" Full orbits against guiding centres, before and after optimization """
STEPS_PER_GYRATION = 20
fig = plt.figure(figsize=(9, 8))
for column, (field, coils, name) in enumerate(((init_field, init_coils, "Initial"), (opt_field, opt_coils, "Optimized"))):
    particles_plot = Particles(initial_xyz=initial_xyz, field=field)
    full_orbit = Tracing(field=field, particles=particles_plot, maxtime=MAXTIME_TRACING_PLOT, model=MODEL,
                         times_to_trace=ceil(MAXTIME_TRACING_PLOT / TIMESTEP) + 1, timestep=TIMESTEP)
    guiding_center = Tracing(field=field, particles=particles_plot, maxtime=MAXTIME_TRACING_PLOT,
                             model='GuidingCenterAdaptative', times_to_trace=200)
    # Change of the distance to the axis over the trace; the full orbit's is averaged over its first and last gyration
    r = lambda xyz: jnp.hypot(jnp.hypot(xyz[..., 0], xyz[..., 1]) - field.r_axis, xyz[..., 2] - field.z_axis)
    r_fo = r(full_orbit.trajectories)
    dr_fo = jnp.mean(r_fo[:, -STEPS_PER_GYRATION:], axis=1) - jnp.mean(r_fo[:, :STEPS_PER_GYRATION], axis=1)
    dr_gc = r(guiding_center.trajectories[:, -1]) - r(guiding_center.trajectories[:, 0])
    energy_error = jnp.max(jnp.abs(full_orbit.energy() / particles_plot.energy - 1))
    print(f"{name} coils: Boris energy error {energy_error:.1e}; radial excursion in {MAXTIME_TRACING_PLOT:g} s, "
          f"mean |dr| full orbit {jnp.mean(jnp.abs(dr_fo)):.3f} m, guiding centre {jnp.mean(jnp.abs(dr_gc)):.3f} m")
    ax = fig.add_subplot(2, 2, column + 1, projection='3d')
    coils.plot(ax=ax, show=False)
    full_orbit.plot(ax=ax, show=False)
    ax.set_title(f"{name} coils")
    ax = fig.add_subplot(2, 2, column + 3)
    for i, (fo, gc) in enumerate(zip(full_orbit.trajectories, guiding_center.trajectories)):
        ax.plot(jnp.hypot(fo[:, 0], fo[:, 1]), fo[:, 2], color=f"C{i}", linewidth=0.3)
        ax.plot(jnp.hypot(gc[:, 0], gc[:, 1]), gc[:, 2], color=f"C{i}", linestyle="--")
    ax.set_xlabel('R (m)'); ax.set_ylabel('Z (m)'); ax.set_title("full orbit (solid), guiding centre (dashed)")
plt.tight_layout()
plt.show()

# # Save the coils to a json file
# opt_coils.to_json("stellarator_coils.json")
# # Save results in vtk format to analyze in Paraview
# full_orbit.to_vtk('trajectories_optimized')
# opt_coils.to_vtk('coils_optimized')
