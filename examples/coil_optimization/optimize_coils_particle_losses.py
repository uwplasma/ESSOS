"""Optimize coils for one measure of alpha-particle confinement, chosen by LOSS, next to the normal field.

- ``alpha_drift``: mean poloidal drift of the guiding centres about the axis,
- ``drift_angle``: angle between the mean drift and the poloidal direction, 1 for a purely radial drift,
- ``rcross_final``: time-averaged distance from the axis,
- ``Br``: magnetic field away from the axis along the orbits,
- ``iota``: shortfall of the field pitch about the axis from IOTA_TARGET,
- ``alpha_loss``: ``alpha_loss_objective`` of the times at which alphas cross the plasma boundary. Once no alpha is
  lost within MAX_TIME it is at its minimum and has no gradient.
All are differentiated through the orbits. The script prints a control, the same optimization without the particle term.
At the default weight each of the six ends with a larger |B.n|/|B| than the control: lower LOSS_WEIGHT to limit that.
The axis is a circle through the mean radius of the coil centres. An orbit of 1e-5 s is about two toroidal transits of a
passing alpha, so this shows how to use the objectives and does not predict the losses of a reactor.
There is no TOML deck for these objectives. To optimize coils and then count lost alphas, see
examples/input_files/optimize_coils_and_trace_alphas.toml.
"""
import os
from time import time
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from essos import objective_functions as objectives
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart, Vmec
from essos.surfaces import BdotN_over_B, SurfaceClassifier, SurfaceRZFourier

# Inputs
LOSS = "rcross_final"       # alpha_drift, drift_angle, rcross_final, Br, iota or alpha_loss
LOSS_WEIGHT = 0.1           # of the loss divided by its initial value
WOUT = os.path.join(os.path.dirname(__file__), "..", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
COILS_PER_HALF_PERIOD = 3   # repeated by the field periods and stellarator symmetry: 12 coils
ORDER = 4                   # Fourier modes of each coil coordinate
SEGMENTS = 60               # quadrature points along each coil
START_EVALUATIONS = 400     # at most, of the fit to the plasma boundary from circles that gives the initial coils
TARGET_LENGTH = 45.0        # m, per coil
LENGTH_WEIGHT = 0.1
PARTICLES = 8               # 3.5 MeV alphas
LAUNCH_S = 0.8              # normalized toroidal flux of the birth points, inside the plasma boundary
MAX_TIME = 1e-5             # s, of each orbit: about two toroidal transits of a passing alpha
SAVED_TIMES = 50
TOLERANCE = 1e-6            # relative and absolute, of the orbits
IOTA_TARGET = 0.41
MAX_EVALUATIONS = 20

vmec = Vmec(WOUT)
surface = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=30, range_torus="half period")
boundary = SurfaceClassifier(SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=60, nphi=120), h=0.2, padding=1.0)
coils, _ = objectives.optimize_coils_for_wout(vmec, coils_per_half_period=COILS_PER_HALF_PERIOD, order=ORDER,
                                              segments=SEGMENTS, max_length_m=TARGET_LENGTH,
                                              max_evaluations=START_EVALUATIONS)
angles = jnp.linspace(0, 2 * jnp.pi, PARTICLES, endpoint=False)
births = jnp.stack([jnp.full(PARTICLES, LAUNCH_S), angles, angles / vmec.nfp], axis=1)  # s, theta, phi
particles = Particles(initial_xyz=jax.vmap(vmec.to_xyz)(births),
                      initial_vparallel_over_v=jnp.linspace(-0.9, 0.9, PARTICLES))


def trace(field, **options):
    return Tracing(field=field, model="GuidingCenterAdaptative", particles=particles, maxtime=MAX_TIME,
                   times_to_trace=SAVED_TIMES, atol=TOLERANCE, rtol=TOLERANCE, **options)


def particle_loss(field):
    if LOSS == "alpha_loss":
        return objectives.alpha_loss_objective(trace(field, boundary=boundary).lost_times, tmax=MAX_TIME, tau=MAX_TIME)
    options = {"target_iota": IOTA_TARGET} if LOSS == "iota" else {}
    return getattr(objectives, f"loss_particle_{LOSS}")(field, particles, maxtime=MAX_TIME, num_steps=SAVED_TIMES,
                                                        trace_tolerance=TOLERANCE, **options)


def field_of(dofs):  # with the currents that give the on-axis |B| of the equilibrium
    return BiotSavart(objectives.currents_for_wout(coils.with_dofs(dofs), vmec))


def terms(dofs):
    field = field_of(dofs)
    return (jnp.mean(jnp.abs(BdotN_over_B(surface, field))), particle_loss(field),
            objectives.loss_coil_length(field.coils, TARGET_LENGTH))


def fit(dofs):
    c = coils.with_dofs(dofs)
    return (jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(c))))
            + LENGTH_WEIGHT * objectives.loss_coil_length(c, TARGET_LENGTH))


def loss(dofs, weight):
    return fit(dofs) + weight * particle_loss(field_of(dofs))


start = time()
terms = jax.jit(terms)
initial = terms(coils.dofs)
options = dict(jac=True, method="L-BFGS-B", options={"maxfun": MAX_EVALUATIONS})
# The control continues from the same coils without the particle term: what it changes is not due to that term.
control = minimize(jax.jit(jax.value_and_grad(fit)), coils.dofs, **options)
# The particle loss is divided by its initial size, so that one LOSS_WEIGHT serves them all. A loss that starts at zero,
# such as an iota target already met, is not scaled.
result = minimize(jax.jit(jax.value_and_grad(loss)), coils.dofs,
                  args=(LOSS_WEIGHT / (abs(float(initial[1])) or 1.0),), **options)
without, final = (terms(jnp.asarray(r.x)) for r in (control, result))
print(f"{control.nfev} + {result.nfev} evaluations, {time() - start:.1f} s")
print(f"  {'':<16s}{'initial':>12s}{'without term':>14s}{'with term':>12s}")
for name, *values in zip(("mean |B.n|/|B|", LOSS, "length"), initial, without, final):
    print(f"  {name:<16s}{values[0]:12.4e}{values[1]:14.4e}{values[2]:12.4e}")

fig = plt.figure(figsize=(10, 5))
for i, (label, x) in enumerate({"without the term": control.x, "with the term": result.x}.items()):
    field = field_of(jnp.asarray(x))
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    field.coils.plot(ax=ax, show=False)
    trace(field).plot(ax=ax, show=False)
    ax.set_title(f"{label}: {LOSS} {(without, final)[i][1]:.3g}")
plt.savefig(os.path.basename(__file__).replace(".py", ".png"), dpi=120)
