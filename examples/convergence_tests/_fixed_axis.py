"""On-axis field and gradient fit shared by the two fixed-target examples."""

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from pyqsc_jax.near_axis import near_axis
from scipy.optimize import minimize

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.objective_functions import near_axis_field_quantities

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def read_case(filename, name):
    with Path(__file__).with_name(filename).open("rb") as stream:
        data = tomllib.load(stream)
    return data["target"], data[name]


def setup(order, ncoils, nfp, rc, zs, etabar, length_limit, curvature_limit):
    axis = near_axis(rc=rc, zs=zs, etabar=etabar, nfp=nfp)
    curves = CreateEquallySpacedCurves(
        n_curves=ncoils,
        order=order,
        R=axis.R0[0],
        r=axis.R0[0] / 2,
        n_segments=order * 10,
        nfp=nfp,
        stellsym=True,
    )
    coils = Coils(curves=curves, currents=[17e5 * axis.B0 / nfp / 2] * ncoils)
    points, target, gradient = near_axis_field_quantities(axis)

    def objective(x):
        field = BiotSavart(coils.with_dofs(x))
        b = jax.vmap(field.B)(points.T) - target
        db = jax.vmap(field.dB_by_dX)(points.T) - gradient
        length = field.coils.length
        curvature = jnp.mean(field.coils.curvature, axis=1)
        penalty = jnp.sum(jax.nn.relu(length - length_limit) ** 2) + jnp.sum(
            jax.nn.relu(curvature - curvature_limit) ** 2
        )
        return jnp.sum(b**2) + jnp.sum(db**2) + 1e3 * penalty, (
            jnp.sum(abs(b)),
            jnp.sum(abs(db)),
        )

    return axis, coils, jax.jit(jax.value_and_grad(objective, has_aux=True))


def fit(coils, evaluate, budget, tolerance):
    """Start each fit from the same coils and exclude first compilation from timing."""

    def loss(x):
        (value, _), grad = evaluate(x)
        return value, grad

    x = coils.dofs
    initial = float(loss(x)[0])
    start = perf_counter()
    result = minimize(
        loss, x, jac=True, method="L-BFGS-B", tol=tolerance, options={"maxfun": budget}
    )
    elapsed = perf_counter() - start
    (final, (b, db)), _ = evaluate(result.x)
    metrics = {
        "time": elapsed,
        "loss_initial": initial,
        "loss_final": float(final),
        "reduction": initial / float(final),
        "B_err": float(b),
        "gradB_err": float(db),
        "evaluations": int(result.nfev),
        "converged": bool(result.success),
        "message": str(result.message),
    }
    return coils.with_dofs(result.x), metrics


def plot_fit(axis, initial, fitted, metrics, filename):
    fig = plt.figure(figsize=(11, 5))
    for panel, coils, label, key in [
        (1, initial, "Initial", "loss_initial"),
        (2, fitted, "Fitted", "loss_final"),
    ]:
        ax = fig.add_subplot(1, 2, panel, projection="3d")
        coils.plot(ax=ax, show=False)
        axis.plot(ax=ax, show=False, alpha=0.25)
        ax.set_title(f"{label} (loss={metrics[key]:.4g})")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
