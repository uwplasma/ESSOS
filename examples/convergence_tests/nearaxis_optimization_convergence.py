"""Sweep L-BFGS-B evaluation budgets for a fixed near-axis target.

A line search can exceed the requested budget. The JSON gives the actual
evaluation count and termination status. Field errors are absolute sums.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from _fixed_axis import fit, plot_fit, read_case, setup

target, case = read_case("fixed_axis.toml", "sweep")
axis, coils, evaluate = setup(order=case["order"], **target)
budgets, tolerance = case["budgets"], case["tolerance"]
results = {}
for budget in budgets:
    fitted, results[budget] = fit(coils, evaluate, budget, tolerance)
    print(budget, results[budget])
Path("nearaxis_results.json").write_text(
    json.dumps(results, indent=2, allow_nan=False) + "\n"
)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, key, label in [(a1, "loss_final", "Final loss"), (a2, "time", "Wall time (s)")]:
    ax.plot(budgets, [results[k][key] for k in budgets], "o-")
    ax.set_xlabel("Requested evaluation budget")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
a1.set_yscale("log")
fig.tight_layout()
fig.savefig("nearaxis_convergence.png", dpi=200)
plt.close(fig)
plot_fit(axis, coils, fitted, results[budgets[-1]], f"nearaxis_coils_{budgets[-1]}.png")
