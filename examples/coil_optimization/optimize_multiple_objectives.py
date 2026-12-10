"""Optimize coils for a VMEC surface with Optuna multi-objective weights and plot the Pareto fronts."""
# Needs the multiobjective extra: pip install 'essos[multiobjective]'
import os
import jax.numpy as jnp
from essos.fields import BiotSavart
from essos.fields import Vmec
from essos.surfaces import BdotN_over_B
from essos.objective_functions import (coil_separation, loss_BdotN_sum, loss_coil_curvature, loss_coil_length,
                                      loss_coil_separation, loss_linkingnumber, loss_normB_axis_average)
from essos.multiobjectiveoptimizer import MultiObjectiveOptimizer

MIN_COIL_DISTANCE = 1.0  # m

def loss_coil_distance(coils, min_coil_distance):
    # Optuna draws each weight in [0.001, 10]; the factor 1e3 lets the penalty hold the minimum distance
    return 1.e3 * loss_coil_separation(coils, min_coil_distance)

vmec = Vmec(os.path.join(os.path.dirname(__file__), "..", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"), ntheta=32, nphi=32, range_torus='half period')

# inputs
manager = MultiObjectiveOptimizer(
    loss_functions=(loss_BdotN_sum, loss_coil_length, loss_coil_curvature, loss_normB_axis_average, loss_coil_distance),
    vmec=vmec,
    function_inputs={
        "max_coil_length": 42,
        "max_coil_curvature": 0.4,
        "min_coil_distance": MIN_COIL_DISTANCE,
    },
    opt_config={
        "n_trials": 4,
        "maximum_function_evaluations": 300,
        "tolerance_optimization": 1e-5,
        "optimizer_choices": ["adam", "amsgrad", "sgd"],
        "num_coils": 4,
        "order_Fourier": 6,
    }
)

print("\n--------Starting multi-objective optimization...")
manager.run()
print("--------Optimization completed!")

best = manager.study.best_trials[0]
print("\n[Best Trial]")
print(f"Losses: {best.values}\nParams: {best.params}")



print("\n--------Starting Optax refinement...")
weights = [1, 1, 1, 1, 1]  # Example weights
best_coils = manager.rebuild_best_coils(weights=weights, plot=True)
print("--------Optax refinement completed!")

BdotN_over_B_initial = BdotN_over_B(vmec.surface, BiotSavart(manager.initial_coils))
BdotN_over_B_optimized = BdotN_over_B(vmec.surface, BiotSavart(manager.best_coils))
print(f"Maximum BdotN/B before optimization: {jnp.max(BdotN_over_B_initial):.2e}")
print(f"Maximum BdotN/B after optimization: {jnp.max(BdotN_over_B_optimized):.2e}")
print(f"Exact coil separation: {coil_separation(manager.best_coils):.3f} m (target {MIN_COIL_DISTANCE} m)")
print(f"Coil linking number: {round(float(loss_linkingnumber(manager.best_coils)))}")




manager.plot_pareto_fronts(z_thresh=3, save= True)
try:  # the interactive figures need the optional plotly dependency
    manager.plot_optimization_history(z_thresh=3, save=True)
    manager.plot_param_importances(save=True)
    manager.plot_parallel_coordinates(z_thresh=3, save=True)
except ImportError as err:
    print(err)
