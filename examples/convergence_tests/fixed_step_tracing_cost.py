"""Measure compilation and execution separately for four field lines.

The fixed-step sweep varies the step count and the allocation limit independently.
The adaptive timing uses the same initial conditions and output times.
"""

import json
import time

import diffrax
import jax
import jax.numpy as jnp
from _fixed_axis import read_case, setup
from diffrax import ODETerm, SaveAt, diffeqsolve

from essos.dynamics import FieldLine
from essos.fields import BiotSavart

target, case = read_case("fixed_axis.toml", "trace")
field, coils, _ = setup(order=case["order"], **target)
biot_savart = BiotSavart(coils)
term = ODETerm(FieldLine)
tmax, n_save = case["tmax"], case["n_save"]


def measure(n_lines, n_steps, max_steps, controller):
    """Lower and compile ahead of time so compile and run are timed separately."""
    R0 = jnp.linspace(field.R0[0], 1.04 * field.R0[0], n_lines)
    y0 = jnp.stack([R0, jnp.zeros(n_lines), jnp.zeros(n_lines)], axis=-1)
    ts = jnp.linspace(0, tmax, n_save)

    def trace_one(initial_condition):
        return diffeqsolve(
            term,
            t0=0.0,
            t1=tmax,
            dt0=tmax / n_steps,
            y0=initial_condition,
            solver=diffrax.Dopri5(),
            args=biot_savart,
            saveat=SaveAt(ts=ts),
            throw=True,
            max_steps=max_steps,
            stepsize_controller=controller,
        ).ys

    traced = jax.jit(jax.vmap(trace_one))
    lowered = traced.lower(y0)
    t0 = time.time()
    compiled = lowered.compile()
    t_compile = time.time() - t0
    t0 = time.time()
    out = compiled(y0)
    jax.block_until_ready(out)
    t_run = time.time() - t0
    return t_compile, t_run, len(compiled.as_text())


results = {}

print("compile time and graph size vs max_steps (4 lines, 2000 fixed steps)")
for max_steps in case["max_steps"]:
    t_compile, t_run, hlo = measure(4, 2000, max_steps, diffrax.ConstantStepSize())
    print(
        f"  max_steps={max_steps:<15d} compile {t_compile:5.2f} s   run {t_run:6.3f} s   HLO {hlo} chars"
    )
    results[f"max_steps_{max_steps}"] = {"compile": t_compile, "run": t_run, "hlo": hlo}

print("\nrun time vs number of fixed steps (4 lines, max_steps generous)")
for n_steps in case["steps"]:
    t_compile, t_run, _ = measure(
        4, n_steps, max(2 * n_steps, 4096), diffrax.ConstantStepSize()
    )
    print(f"  {n_steps:6d} steps   compile {t_compile:5.2f} s   run {t_run:7.3f} s")
    results[f"steps_{n_steps}"] = {"compile": t_compile, "run": t_run}

print("\nsame trace with an adaptive controller")
t_compile, t_run, _ = measure(
    4, 2000, 4096, diffrax.PIDController(rtol=1e-7, atol=1e-7)
)
print(f"  PIDController 1e-7   compile {t_compile:5.2f} s   run {t_run:7.4f} s")
results["adaptive"] = {"compile": t_compile, "run": t_run}

with open("fixed_step_tracing_cost.json", "w") as stream:
    json.dump(results, stream, indent=1, allow_nan=False)
print("\nwrote fixed_step_tracing_cost.json")
