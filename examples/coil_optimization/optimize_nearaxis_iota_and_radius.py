"""Shape a near-axis field to a target rotational transform and axis position.

``loss_iota_near_axis`` and ``loss_r0_near_axis`` are absolute differences from their targets. They are squared here,
which is smooth at the target. The free parameters are the axis shape and the first-order shaping ``etabar``.
Needs ``pip install essos[nearax]``. There is no TOML deck for this fit: see
examples/fieldline_tracing/trace_fieldlines_nearaxis.toml for one that traces a near-axis field, and
optimize_coils_and_nearaxis.py for coils fitted at the same time.
"""
import os
from time import time
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from nearax.near_axis import near_axis
from scipy.optimize import minimize
from essos.objective_functions import loss_iota_near_axis, loss_r0_near_axis

# Inputs
NFP = 3
AXIS_INITIAL = [1.0, 0.045, -0.045, -0.9]  # rc_0 (m), rc_1 (m), zs_1 (m), etabar (1/m)
IOTA_TARGET = 0.60
R0_TARGET = 1.10           # m, major radius of the axis at phi = 0
IOTA_WEIGHT = 1.0
R0_WEIGHT = 1.0
PLOT_RADIUS = 0.1          # m, minor radius of the surfaces in the figure


def field(x):
    return near_axis(rc=x[:2], zs=jnp.array([0.0, x[2]]), etabar=x[3], nfp=NFP)


def loss(x):
    f = field(x)
    return (IOTA_WEIGHT * loss_iota_near_axis(f, IOTA_TARGET) ** 2 + R0_WEIGHT * loss_r0_near_axis(f, R0_TARGET) ** 2)


start = time()
result = minimize(jax.jit(jax.value_and_grad(loss)), AXIS_INITIAL, jac=True, method="BFGS", options={"gtol": 1e-8})
print(f"loss {loss(jnp.asarray(AXIS_INITIAL)):.3e} -> {result.fun:.3e} in {result.nfev} evaluations, "
      f"{time() - start:.1f} s")

fig = plt.figure(figsize=(10, 5))
for i, (label, x) in enumerate({"initial": AXIS_INITIAL, "optimized": result.x}.items()):
    f = field(jnp.asarray(x))
    print(f"{label:<10s} iota {f.iota:.4f} (target {IOTA_TARGET}), R0(0) {f.R0[0]:.4f} m (target {R0_TARGET} m), "
          f"largest elongation {jnp.max(f.elongation):.2f}")
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    f.plot(r=PLOT_RADIUS, ax=ax, show=False)
    ax.set_title(f"{label}: iota {f.iota:.3f}")
plt.savefig(os.path.basename(__file__).replace(".py", ".png"), dpi=120)
