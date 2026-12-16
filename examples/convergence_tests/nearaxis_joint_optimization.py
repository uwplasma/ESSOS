"""Fit coils to a fixed axis, then vary coil DOFs, rc, zs and etabar together."""

import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
from pyqsc_jax.near_axis import near_axis
from scipy.optimize import minimize

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.objective_functions import (
    loss_B_difference_coils_near_axis,
    loss_gradB_difference_coils_near_axis,
)

with Path(__file__).with_suffix(".toml").open("rb") as case_file:
    case = tomllib.load(case_file)
nfp, order, ncoils = case["nfp"], case["order"], case["ncoils"]
length_limit, curvature_limit = case["length_limit"], case["curvature_limit"]
max_calls, tolerance = case["max_calls"], case["tolerance"]
rc, zs, etabar = case["rc"], case["zs"], case["etabar"]

initial = near_axis(rc=rc, zs=zs, etabar=etabar, nfp=nfp)
curves = CreateEquallySpacedCurves(
    n_curves=ncoils,
    order=order,
    R=initial.R0[0],
    r=initial.R0[0] / 2,
    n_segments=order * 10,
    nfp=nfp,
    stellsym=True,
)
coils = Coils(curves=curves, currents=[17e5 * initial.B0 / nfp / 2] * ncoils)
nc = coils.dofs.size


def unpack(x):
    field = BiotSavart(coils.with_dofs(x[:nc]))
    if x.size == nc:
        return field, initial
    if x.size != nc + initial.dofs.size:
        raise ValueError("Expected coil DOFs followed by rc, zs and etabar")
    return field, near_axis(
        rc=x[nc : nc + len(rc)], zs=x[nc + len(rc) : -1], etabar=x[-1], nfp=nfp
    )


def errors(field, axis):
    return (
        loss_B_difference_coils_near_axis(field, axis),
        loss_gradB_difference_coils_near_axis(field, axis),
    )


def objective(x):
    field, axis = unpack(x)
    b, db = errors(field, axis)
    length = jnp.max(field.coils.length)
    curvature = jnp.max(jnp.mean(field.coils.curvature, axis=1))
    loss = db + 1e3 * (
        jax.nn.relu(length - length_limit) + jax.nn.relu(curvature - curvature_limit)
    )
    if x.size == nc:
        return loss + b
    return loss + 3 * b + jnp.sum(jnp.abs(axis.elongation)) + 30 / jnp.abs(axis.iota)


def fit(x, stage):
    start = perf_counter()
    result = minimize(
        jax.jit(jax.value_and_grad(objective)),
        x,
        jac=True,
        method="L-BFGS-B",
        tol=tolerance,
        options={"maxfun": max_calls},
    )
    out["stage1_time" if stage == "stage1" else "stage2_time"] = perf_counter() - start
    out[stage] = {
        "converged": bool(result.success),
        "evaluations": int(result.nfev),
        "message": str(result.message),
    }
    print(result.message, result.nfev, result.fun)
    return jnp.asarray(result.x)


out = {}
fixed = fit(coils.dofs, "stage1")
joint = fit(jnp.concatenate((fixed, initial.dofs)), "joint")
for x, stage, label in [(fixed, "stage1", "initial"), (joint, "joint", "optimized")]:
    field, axis = unpack(x)
    b, db = errors(field, axis)
    out[f"iota_{label}"] = float(axis.iota)
    out[f"elong_{label}"] = float(jnp.max(axis.elongation))
    out[f"B_err_{stage}"] = float(b)
    out[f"gradB_err_{stage}"] = float(db)
print(out)
Path("joint_results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
