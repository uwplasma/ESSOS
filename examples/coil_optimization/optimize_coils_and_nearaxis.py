"""Optimize coils to match a near-axis field on axis while also optimizing the axis and iota, then trace field lines.

There is no TOML deck for this joint near-axis coil optimization. For a related
near-axis tracing deck, see examples/fieldline_tracing/trace_fieldlines_nearaxis.toml.
"""

from time import time

import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import vmap
from nearax.near_axis import near_axis
from scipy.optimize import minimize

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.dynamics import Tracing
from essos.fields import BiotSavart
from essos.losses import custom_loss
from essos.objective_functions import (
    coil_separation,
    loss_B_difference_coils_near_axis,
    loss_coil_separation,
    loss_gradB_difference_coils_near_axis,
    loss_linkingnumber,
    near_axis_field_quantities,
)

# Coil and near-axis parameters
N_COILS = 3
FOURIER_ORDER = 6
NFP = 3
N_SEGMENTS = 60
STELLSYM = True
MAXIMUM_FUNCTION_EVALUATIONS = 1000

# Initial near-axis shape (small positive iota, far below IOTA_TARGET)
RC_INITIAL = jnp.array([1.0, 0.01])
ZS_INITIAL = jnp.array([0.0, -0.01])
ETABAR_INITIAL = -0.9

# Loss weights and targets
LENGTH_WEIGHT = 1.0
LENGTH_TARGET = 4.0
CURVATURE_WEIGHT = 1.0
CURVATURE_TARGET = 6.0
MIN_COIL_DISTANCE = 0.12
SEPARATION_WEIGHT = 100.0
B_DIFFERENCE_WEIGHT = 10.0
GRADB_DIFFERENCE_WEIGHT = 2.0
IOTA_TARGET = 0.41
IOTA_WEIGHT = 10.0
R0_WEIGHT = 10.0
ELONGATION_TARGET = 3.0
ELONGATION_WEIGHT = 0.1

# Field-line tracing parameters
N_FIELDLINES = 6
NUM_STEPS = 1000
TMAX = 20.0
TRACE_TOLERANCE = 1e-7


# Keep B0, sigma0, and I2 fixed so the near-axis equilibrium stays vacuum and stellarator symmetric.
def build_near_axis(axis_dofs):
    return near_axis(
        rc=axis_dofs[:2],
        zs=jnp.array([0.0, axis_dofs[2]]),
        etabar=axis_dofs[3],
        nfp=NFP,
        order="r2",
    )


# Initialize near-axis field and coils
axis_dofs_initial = jnp.array([RC_INITIAL[0], RC_INITIAL[1], ZS_INITIAL[1], ETABAR_INITIAL])
field_nearaxis_initial = build_near_axis(axis_dofs_initial)
R0_TARGET = field_nearaxis_initial.R0[0]

current_on_each_coil = 17.0e5 * field_nearaxis_initial.B0 / NFP / 2.0
major_radius_coils = field_nearaxis_initial.R0[0]
minor_radius_coils = major_radius_coils / 2.0
init_curves = CreateEquallySpacedCurves(
    n_curves=N_COILS,
    order=FOURIER_ORDER,
    R=major_radius_coils,
    r=minor_radius_coils,
    n_segments=N_SEGMENTS,
    nfp=NFP,
    stellsym=STELLSYM,
)
init_coils = Coils(curves=init_curves, currents=jnp.array([current_on_each_coil] * N_COILS))
init_field = BiotSavart(init_coils)


# Smooth squared loss terms for L-BFGS-B
def loss_B_mse(field, axis_dofs):
    points, B_nearaxis, _ = near_axis_field_quantities(build_near_axis(axis_dofs))
    B_coils = vmap(field.B)(points.T)
    return jnp.mean(jnp.square(B_coils - B_nearaxis))


def loss_gradB_mse(field, axis_dofs):
    points, _, gradB_nearaxis = near_axis_field_quantities(build_near_axis(axis_dofs))
    gradB_coils = vmap(field.dB_by_dX)(points.T)
    return jnp.mean(jnp.square(gradB_coils - gradB_nearaxis))


def loss_iota_sq(axis_dofs, iota_target=IOTA_TARGET):
    return jnp.square(build_near_axis(axis_dofs).iota - iota_target)


def loss_r0_sq(axis_dofs, r0_target=R0_TARGET):
    return jnp.square(build_near_axis(axis_dofs).R0[0] - r0_target)


def loss_elongation_sq(axis_dofs, elongation_target=ELONGATION_TARGET):
    return jnp.mean(jnp.square(jnp.maximum(0.0, build_near_axis(axis_dofs).elongation - elongation_target)))


def loss_length_sq(field, length_target=LENGTH_TARGET):
    return jnp.mean(jnp.square(jnp.maximum(0.0, field.coils.length - length_target)))


def loss_curvature_sq(field, curvature_target=CURVATURE_TARGET):
    return jnp.mean(jnp.square(jnp.maximum(0.0, field.coils.curvature - curvature_target)))


def loss_separation(field):
    return loss_coil_separation(field.coils, MIN_COIL_DISTANCE)


L_B_difference = custom_loss(loss_B_mse, "field", "axis_dofs")
L_gradB_difference = custom_loss(loss_gradB_mse, "field", "axis_dofs")
L_length = custom_loss(loss_length_sq, "field")
L_curvature = custom_loss(loss_curvature_sq, "field")
L_separation = custom_loss(loss_separation, "field")
L_iota = custom_loss(loss_iota_sq, "axis_dofs")
L_r0 = custom_loss(loss_r0_sq, "axis_dofs")
L_elongation = custom_loss(loss_elongation_sq, "axis_dofs")

L_total = (
    B_DIFFERENCE_WEIGHT * L_B_difference
    + GRADB_DIFFERENCE_WEIGHT * L_gradB_difference
    + LENGTH_WEIGHT * L_length
    + CURVATURE_WEIGHT * L_curvature
    + SEPARATION_WEIGHT * L_separation
    + IOTA_WEIGHT * L_iota
    + R0_WEIGHT * L_r0
    + ELONGATION_WEIGHT * L_elongation
)
L_total.dependencies = {"field": init_field, "axis_dofs": axis_dofs_initial}

# Optimize coils and near-axis parameters jointly with L-BFGS-B
t_start = time()
res = minimize(
    L_total.value_and_grad,
    L_total.starting_dofs,
    jac=True,
    method="L-BFGS-B",
    options={"maxfun": MAXIMUM_FUNCTION_EVALUATIONS},
)
t_end = time()

print(f"\nOptimization took {t_end - t_start:.2f} seconds")
print(
    f"Optimizer status: success={res.success}, status={res.status}, "
    f"nfev={res.nfev}, nit={res.nit}, message={res.message}"
)
if not (bool(jnp.all(jnp.isfinite(res.x))) and bool(jnp.isfinite(res.fun))):
    raise RuntimeError(f"Optimization returned non-finite result: {res.message}")
if not res.success:
    if res.status == 1:
        print(
            f"Note: L-BFGS-B stopped at the {MAXIMUM_FUNCTION_EVALUATIONS}-evaluation "
            "budget before reaching full gradient convergence."
        )
    else:
        raise RuntimeError(f"Optimization terminated abnormally (status={res.status}): {res.message}")
print("Initial loss:", L_total(L_total.starting_dofs))
print("Loss after optimization:", L_total(res.x))

opt_state = L_total.dofs_to_pytree(res.x)
opt_field = opt_state["field"]
opt_coils = opt_field.coils
opt_field_nearaxis = build_near_axis(opt_state["axis_dofs"])

print(f"Exact coil separation: {coil_separation(opt_coils):.3f} m")
print(f"Coil linking number: {round(float(loss_linkingnumber(opt_coils)))}")

B_difference_initial = loss_B_difference_coils_near_axis(init_field, field_nearaxis_initial)
gradB_difference_initial = loss_gradB_difference_coils_near_axis(init_field, field_nearaxis_initial)

B_difference_optimized = loss_B_difference_coils_near_axis(opt_field, opt_field_nearaxis)
gradB_difference_optimized = loss_gradB_difference_coils_near_axis(opt_field, opt_field_nearaxis)

B_rms_optimized = jnp.sqrt(loss_B_mse(opt_field, opt_state["axis_dofs"]))
gradB_rms_optimized = jnp.sqrt(loss_gradB_mse(opt_field, opt_state["axis_dofs"]))

print("############################################")
print(f"Iota for initial near-axis: {field_nearaxis_initial.iota}")
print(f"Iota for optimized near-axis: {opt_field_nearaxis.iota}")
print(f"Maximum elongation for initial near-axis: {max(field_nearaxis_initial.elongation)}")
print(f"Maximum elongation for optimized near-axis: {max(opt_field_nearaxis.elongation)}")
print(f"Loss of B difference for initial near-axis: {B_difference_initial}")
print(f"Loss of B difference for optimized near-axis: {B_difference_optimized} (RMS {B_rms_optimized:.3e} T)")
print(f"Loss of gradB difference for initial near-axis: {gradB_difference_initial}")
print(
    f"Loss of gradB difference for optimized near-axis: {gradB_difference_optimized} "
    f"(RMS {gradB_rms_optimized:.3e} T/m)"
)
print(f"Loss of R0 difference for initial near-axis: {jnp.abs(field_nearaxis_initial.R0[0] - R0_TARGET)}")
print(f"Loss of R0 difference for optimized near-axis: {jnp.abs(opt_field_nearaxis.R0[0] - R0_TARGET)}")

# Trace field lines
R0_initial = jnp.linspace(field_nearaxis_initial.R0[0], 1.05 * field_nearaxis_initial.R0[0], N_FIELDLINES)
R0_optimized = jnp.linspace(opt_field_nearaxis.R0[0], 1.05 * opt_field_nearaxis.R0[0], N_FIELDLINES)
Z0 = jnp.zeros(N_FIELDLINES)
phi0 = jnp.zeros(N_FIELDLINES)
initial_xyz_initial = jnp.array([R0_initial * jnp.cos(phi0), R0_initial * jnp.sin(phi0), Z0]).T
initial_xyz_optimized = jnp.array([R0_optimized * jnp.cos(phi0), R0_optimized * jnp.sin(phi0), Z0]).T

time0 = time()
tracing_initial = Tracing(
    field=init_field,
    model="FieldLineAdaptative",
    initial_conditions=initial_xyz_initial,
    maxtime=TMAX,
    times_to_trace=NUM_STEPS,
    atol=TRACE_TOLERANCE,
    rtol=TRACE_TOLERANCE,
)
tracing_optimized = Tracing(
    field=opt_field,
    model="FieldLineAdaptative",
    initial_conditions=initial_xyz_optimized,
    maxtime=TMAX,
    times_to_trace=NUM_STEPS,
    atol=TRACE_TOLERANCE,
    rtol=TRACE_TOLERANCE,
)
print(f"Tracing took {time() - time0:.2f} seconds")

# Plot coils, before and after optimization
fig = plt.figure(figsize=(8, 4))
ax1 = fig.add_subplot(121, projection="3d")
ax2 = fig.add_subplot(122, projection="3d")
init_coils.plot(ax=ax1, show=False)
field_nearaxis_initial.plot(ax=ax1, show=False, alpha=0.35)
tracing_initial.plot(ax=ax1, show=False)
opt_coils.plot(ax=ax2, show=False)
opt_field_nearaxis.plot(ax=ax2, show=False, alpha=0.35)
tracing_optimized.plot(ax=ax2, show=False)
if plt.get_backend().lower() != "agg":
    plt.show()
else:
    plt.close(fig)
