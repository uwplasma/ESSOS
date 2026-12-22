import os
from copy import copy
from time import time
import jax
import jax.numpy as jnp
import numpy as np
from types import SimpleNamespace
from scipy.optimize import minimize
import datetime

# ESSOS imports
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.surfaces import ( SurfaceRZFourier, BdotN_over_B, iota_approx_on_surface )
from essos.losses import custom_loss
from essos.objective_functions import ( loss_BdotN_mean_squared, loss_coil_curvature_from_field,
                                        loss_coil_length_max, loss_cross_sectional_area_mean,
                                        loss_quasi_symmetry, loss_quasi_symmetry_two_term, loss_iota_approx,
                                        quasi_symmetry_residual_on_surface )
from essos.vmex_tools import (vmex_run, vmex_diagnostics, surface_to_vmex_input)
from essos.plot import (vmex_plot, plot_coils_and_surfaces)

# ====================================================================================
# ====================================================================================
""" INPUT DATA """
# ====================================================================================
# ====================================================================================

# ====================================================================================
# OUTPUT PATH: where to save the results of the optimization
# ====================================================================================
EXPORT = True # False -> skip coils/surface/VMEC exports AND the VMEX run (res_x.npy, record and plots are always saved)
output_filepath = os.path.join(os.path.dirname(__file__), "output_coils_surface_opt/mode1")

# ====================================================================================
# WHERE TO START FROM: new run, restart from previous run, or load a saved result
# ====================================================================================

# ------------------------------------------------------------------------------------
# A) NEW RUN: start from the initial torus (vmec_input) and equally spaced coils.
# Path to the VMEC input file (wout or in) that defines the initial toroidal surface.
input_filepath = os.path.join(os.path.dirname(__file__), "..", "input_files")
vmec_input = os.path.join(input_filepath, 'input.toroidal_surface_02')
# vmec_input = os.path.join(input_filepath, 'wout_LandremanPaul2021_QA_reactorScale_lowres.nc')

# ------------------------------------------------------------------------------------
# B) RESTART FROM: start from an already optimized surface and coils (select the folder),
#    at the surface resolution set in SURFACE PARAMETERS.
RESTART_FROM = False
restart_filepath = os.path.join(os.path.dirname(__file__), "output_coils_surface_opt/test_QA_iota0p4_it00")

# ------------------------------------------------------------------------------------
# C) LOAD RESULT: skip optimization and load a saved result (select the folder).
# True -> skip optimization, load saved dofs from load_result_filepath
LOAD_RESULT = False
load_result_filepath = os.path.join(os.path.dirname(__file__), "output_coils_surface_opt/mode1")

# ====================================================================================
# SURFACE PARAMETERS: maximum boundary m and |n|, number of poloidal and toroidal angles
# ====================================================================================

# Boundary resolution: the surface read from the input file is truncated or padded with zeros to these modes.
SURFACE_MPOL = 1; SURFACE_NTOR = 1   # maximum boundary m and |n|

# ====================================================================================
# COILS PARAMETERS: number of coils, Fourier order, and other coil-related parameters
# ====================================================================================

# NEW RUN only: equally spaced circular coils around the torus (on a restart or load, the coils come from the .json).
N_COILS = 4; # unique coils; total = N_COILS * 2 * NFP with stellarator symmetry
STELLSYM = True
LARGE_R = 10; SMALL_R = 5.6; # major and minor radius of the initial coil circles
COIL_CURRENT = 1. # Amperes; all objectives are scale-free, so the value does not matter

# ====================================================================================
# CONTROL PARAMETERS: weights, targets, and scaling factors for the optimization
# ====================================================================================
# There are two different controls (A and B):

# A) Losses weights and targets  → control what results the optimizer considers important
# Common weight for B.n/B, target iota, and section area.
CONSTRAINT_WEIGHT = 3e6  
IOTA_APPROX_TARGET = 0.41

# Coil weights and target values
COIL_LENGTH_WEIGHT = 30.; COIL_LENGTH_MAX = 50.
COIL_CURVATURE_WEIGHT = 1500.; COIL_CURVATURE_MAX = 2.

# QS weight: depends on which QS objective is active in "Defining custom losses".
#   - three-term (loss_quasi_symmetry, current default): QS_WEIGHT = 2.2493766610787115e4
#   - two-term (loss_quasi_symmetry_two_term):            QS_WEIGHT = 2e5
QS_WEIGHT = 2.2493766610787115e4

# B) x_scale  → controls how easily variables move
SCALE_FIELD = 2.18
SCALE_SURFACE = 1.

# ====================================================================================
# OTHER INPUT PARAMETERS FOR THE OPTIMIZATION
# ====================================================================================

# Numerical method parameters --------------------------------------------------------
MAXITER = 1000
FTOL = 1e-3

#True -> run a fixed-boundary VMEX equilibrium on the exported surface
RUN_VMEX = True
# VMEX resolution of the whole equilibrium. VMEC convention: MPOL is a COUNT (m = 0..MPOL-1), NTOR is the maximum |n|
VMEC_MPOL = SURFACE_MPOL + 2; VMEC_NTOR = SURFACE_NTOR + 2


# ====================================================================================
# DERIVED INPUT PARAMETERS: numerical resolution that follows the boundary resolution
# ====================================================================================
# Defined here, not with the other functions, because it is called at module level:
# the values below are globals, shared by all functions and written to the run record.

def resolution_parameters(mpol, ntor):
    """Numerical resolution set by the boundary resolution (maximum m and |n| of the surface).

    Returns:
        iota_modes: maximum m and |n| of the straight-field-line angle lambda in the iota fit
            (also used by the two-term QS objective).
        ntheta, nphi: surface grid on half a field period.
        coil_order: Fourier order of the coils.
        coil_segments: points per coil for Biot-Savart.
        curvature_segments: points per coil for the coil-curvature loss.
    """
    mode = max(mpol, ntor)
    # lambda needs more harmonics than the boundary: boundary modes + 5, at least 8 from mode 2.
    iota_modes = 6 if mode == 1 else max(8, mode + 5)
    # 4 grid points per lambda mode, at least 32 from mode 2; nphi = ntheta + 1 avoids a commensurate grid.
    ntheta = 4 * iota_modes if mode == 1 else max(32, 4 * iota_modes)
    nphi = ntheta + 1
    # Coils: Fourier order about twice the boundary mode; segments and curvature quadrature follow the order.
    coil_order = 2 * mode + 2
    coil_segments = 32 if mode == 1 else max(64, 8 * coil_order)
    curvature_segments = max(128, 16 * coil_order)
    return iota_modes, ntheta, nphi, coil_order, coil_segments, curvature_segments


IOTA_MODES, ntheta, nphi, COIL_ORDER, COIL_SEGMENTS, CURVATURE_SEGMENTS = resolution_parameters(SURFACE_MPOL, SURFACE_NTOR)


# ====================================================================================
# ====================================================================================
""" MAIN """
# ====================================================================================
# ====================================================================================

def main():
    os.makedirs(output_filepath, exist_ok=True)
    if RESTART_FROM and LOAD_RESULT:
        raise ValueError("Choose only one start: RESTART_FROM or LOAD_RESULT")

    # Where the initial surface and coils come from (coils_file = None -> new circular coils).
    # On a load, the coils keep the order they were saved with (coil_order = None).
    if LOAD_RESULT:
        surface_file = os.path.join(load_result_filepath, "input.initial_surface")
        coils_file = os.path.join(load_result_filepath, "init_coils_coils_surface.json")
        coil_order = None
        print(f"\nLOADED RESULT: coils and surface from '{os.path.basename(load_result_filepath)}'\n")
    elif RESTART_FROM:
        surface_file = os.path.join(restart_filepath, "input.coils_surface_fixb")
        coils_file = os.path.join(restart_filepath, "opt_coils_coils_surface.json")
        coil_order = COIL_ORDER
        print(f"\nRESTART: initial coils and surface from '{os.path.basename(restart_filepath)}', "
              f"surface resolution raised to mpol = {SURFACE_MPOL}, ntor = {SURFACE_NTOR}\n")
    else:
        surface_file, coils_file, coil_order = vmec_input, None, COIL_ORDER
        print(f"\nNEW RUN: initial surface from '{os.path.basename(vmec_input)}' and circular coils\n")

    # Initial surface, coils and field. The section-area target always comes from the original vmec_input.
    surface_init, surface_reference = initialize_surfaces(surface_file, vmec_input, SURFACE_MPOL, SURFACE_NTOR, ntheta, nphi)
    area_target = float(jnp.mean(surface_reference.area_section_by_phi()))
    init_coils = initialize_coils(surface_init.nfp, COIL_SEGMENTS, coil_order=coil_order, coils_file=coils_file)
    field_init = BiotSavart(init_coils)

    # Total loss, then optimize it (or load a saved result).
    L_total, losses = build_total_loss(field_init, surface_init, area_target)
    if LOAD_RESULT:
        res, elapsed = load_result(L_total, load_result_filepath)
    else:
        res, elapsed = optimize(L_total, output_filepath)

    # Optimized field, surface and coils.
    opt_dict = L_total.dofs_to_pytree(res.x)
    field_opt, surface_opt = opt_dict["field"], opt_dict["surface"]
    opt_coils = field_opt.coils

    # Results on screen and the record of the run parameters.
    print_losses(L_total, res, losses, field_init, surface_init, opt_dict, elapsed)
    print_diagnostics(field_init, surface_init, init_coils, field_opt, surface_opt, opt_coils)
    if not LOAD_RESULT:
        write_run_record(output_filepath, surface_init.nfp)

    # Full-torus copies of the surfaces for the plot and the VTK export; the originals keep their half-period grid.
    surface_init_full, surface_opt_full = copy(surface_init), copy(surface_opt)
    for surface_full in (surface_init_full, surface_opt_full):
        surface_full.range_torus = "full torus"
        surface_full.reset_cache()

    essos_plots_filepath = os.path.join(output_filepath, "ESSOS_plots")
    os.makedirs(essos_plots_filepath, exist_ok=True)
    plot_coils_and_surfaces([init_coils, opt_coils], [surface_init_full, surface_opt_full], titles=["Initial", "Optimized"],
                            filename=os.path.join(essos_plots_filepath, "coils_surface_init_opt.png"))

    if EXPORT:
        export_results(output_filepath, init_coils, opt_coils, surface_init, surface_init_full, surface_opt_full,
                       field_init, field_opt, save_initial=not LOAD_RESULT)
        vmex_inputs = surface_to_vmex_input(surface_opt, "coils_surface", output_filepath,
                                            field=field_opt, mpol=VMEC_MPOL, ntor=VMEC_NTOR)
        if RUN_VMEX:
            vmex_output_filepath = os.path.join(output_filepath, "vmex_output")
            vmex_results = vmex_run(vmex_inputs["fixb"], vmex_output_filepath)
            vmex_plot(vmex_results["wout"], vmex_results["boozmn"], vmex_output_filepath)
            vmex_diagnostics(vmex_results["wout"], vmex_results["boozmn"], helicity=(1, 0))


# ====================================================================================
# ====================================================================================
""" FUNCTIONS """
# ====================================================================================
# ====================================================================================

def initialize_surfaces(surface_file, reference_file, mpol, ntor, ntheta, nphi):
    """Initial surface and reference surface, both on half a field period.

    surface_file is the boundary the optimization starts from, at resolution (mpol, ntor).
    reference_file is the original boundary; its section area is the area target of every run.
    """
    surface_init = SurfaceRZFourier.from_input_file(surface_file, ntheta=ntheta, nphi=nphi, close=False,
                                                   range_torus='half period', mpol=mpol, ntor=ntor)
    surface_reference = SurfaceRZFourier.from_input_file(reference_file, ntheta=ntheta, nphi=nphi,
                                                        close=False, range_torus='half period')
    return surface_init, surface_reference


def initialize_coils(nfp, coil_segments, *, coil_order=None, coils_file=None):
    """Initial coils: loaded from coils_file, or equally spaced circular coils if coils_file is None.

    coil_order: Fourier order of the coils; loaded coils are raised to it (None keeps the file's order).
    The coils must have the field periods nfp of the boundary.
    """
    if coils_file is None:
        init_curves = CreateEquallySpacedCurves(N_COILS, coil_order, LARGE_R, SMALL_R, n_segments=coil_segments,
                                                nfp=nfp, stellsym=STELLSYM)
        init_coils = Coils(curves=init_curves, currents=[COIL_CURRENT] * N_COILS)
    else:
        init_coils = Coils.from_json(coils_file)
    init_coils.n_segments = coil_segments
    if coil_order is not None:
        init_coils.curves.order = coil_order
    if init_coils.nfp != nfp:
        raise ValueError(f"Coils have NFP = {init_coils.nfp}, but the boundary has NFP = {nfp}")
    return init_coils


def build_total_loss(field, surface, area_target):
    """Weighted sum of the six objectives, with the field and surface as optimization variables.

    Returns the total loss and the list of (name, weight, loss) used to report each objective.
    """
    L_normal_field = custom_loss(loss_BdotN_mean_squared, "field", "surface")
    L_length_max = custom_loss(loss_coil_length_max, "field", max_coil_length=COIL_LENGTH_MAX, squared=True)
    L_curvature = custom_loss(loss_coil_curvature_from_field, "field", max_coil_curvature=COIL_CURVATURE_MAX,
                              n_segments=CURVATURE_SEGMENTS)
    L_quasi_symmetry = custom_loss(loss_quasi_symmetry, "field", "surface")
    # L_quasi_symmetry = custom_loss(loss_quasi_symmetry_two_term, "field", "surface",
    #                                lambda_mpol=IOTA_MODES, lambda_ntor=IOTA_MODES)
    L_cross_sectional_area = custom_loss(loss_cross_sectional_area_mean, "surface", target_area=area_target)
    L_iota_approx = custom_loss(loss_iota_approx, "field", "surface", iota_target=IOTA_APPROX_TARGET,
                                lambda_mpol=IOTA_MODES, lambda_ntor=IOTA_MODES)

    losses = [("Normal field", CONSTRAINT_WEIGHT, L_normal_field),
              ("QS", QS_WEIGHT, L_quasi_symmetry),
              ("Iota", CONSTRAINT_WEIGHT, L_iota_approx),
              ("Section area", CONSTRAINT_WEIGHT, L_cross_sectional_area),
              ("Coil length", COIL_LENGTH_WEIGHT, L_length_max),
              ("Coil curvature", COIL_CURVATURE_WEIGHT, L_curvature)]
    L_total = (CONSTRAINT_WEIGHT * L_normal_field
               + COIL_LENGTH_WEIGHT * L_length_max
               + COIL_CURVATURE_WEIGHT * L_curvature
               + CONSTRAINT_WEIGHT * L_cross_sectional_area
               + CONSTRAINT_WEIGHT * L_iota_approx
               + QS_WEIGHT * L_quasi_symmetry)
    L_total.dependencies = {"field": field, "surface": surface}
    return L_total, losses


def optimize(L_total, output_dir):
    """Minimize the total loss with L-BFGS-B; the optimized dofs are saved to output_dir/res_x.npy.

    The optimizer works with dofs / x_scale, so coil and surface variables take balanced steps.
    The major radius and the identically zero ZBS(0,0) are fixed by bounds; all coil currents stay free.
    Returns the SciPy result (res.x in physical dofs) and the elapsed time in seconds.
    """
    n_field_dofs = L_total.dependencies["field"].dofs.size
    n_surface_dofs = L_total.dependencies["surface"].dofs.size
    print(f"Surface dofs: {n_surface_dofs}")
    x_scale = jnp.concatenate([SCALE_FIELD * jnp.ones(n_field_dofs), SCALE_SURFACE * jnp.ones(n_surface_dofs)])

    value_and_grad = jax.jit(jax.value_and_grad(L_total))
    def scaled_value_and_grad(x):
        value, gradient = value_and_grad(jnp.asarray(x) * x_scale)
        return float(value), np.asarray(gradient * x_scale)

    x_initial = np.asarray(L_total.starting_dofs / x_scale)
    bounds = [(None, None)] * x_initial.size
    for index in (n_field_dofs, n_field_dofs + L_total.dependencies["surface"].rc.size):
        bounds[index] = (x_initial[index], x_initial[index])

    t_start = time()
    res = minimize(scaled_value_and_grad, x_initial, jac=True, method="L-BFGS-B", bounds=bounds,
                   callback=lambda intermediate_result: print(f"Cost: {intermediate_result.fun:.6e}"),
                   options={'maxiter': MAXITER, 'maxfun': 100000, 'maxcor': 50, 'maxls': 30, 'ftol': FTOL, 'gtol': 1e-8})
    elapsed = time() - t_start

    res.x = np.asarray(res.x * x_scale)
    jnp.save(os.path.join(output_dir, "res_x.npy"), res.x)  # Retain the checkpoint on failure.
    print("Optimizer stop:", res.status, res.message)
    if not (np.isfinite(res.fun) and np.all(np.isfinite(res.x))):
        raise RuntimeError("L-BFGS-B returned a nonfinite objective or state")
    if not (res.success or (res.status == 1 and res.nit >= MAXITER)):
        raise RuntimeError(f"L-BFGS-B stopped before convergence or the iteration budget: {res.message}")
    return res, elapsed


def load_result(L_total, folder):
    """Optimized dofs saved in folder/res_x.npy, as a result with the same fields used after an optimization."""
    x_opt = jnp.load(os.path.join(folder, "res_x.npy"))
    # The saved dofs only fit the problem they were optimized in (same coils and surface resolution).
    if x_opt.size != L_total.starting_dofs.size:
        raise ValueError(f"res_x.npy has {x_opt.size} dofs, but this setup has {L_total.starting_dofs.size}. "
                         f"Use the coil and surface settings in {os.path.join(folder, 'essos_surf_coils.in')}.")
    return SimpleNamespace(x=x_opt, nfev=0), 0.0


def print_losses(L_total, res, losses, field_init, surface_init, opt_dict, elapsed):
    """Total loss before and after, and each objective raw and weighted."""
    print("\n===========================================================================")
    print("===========================================================================")
    print("GENERAL RESULTS:")
    print(f"\nOptimization took {elapsed:.2f} seconds")
    print("Initial loss:", L_total(L_total.starting_dofs))
    print("Loss after optimization:", L_total(res.x))
    print("Total function evaluations:", res.nfev)
    print("Optimizer status:", getattr(res, 'message', 'loaded result'))

    print("\nLOSSES (initial, optimized; raw and weighted):")
    for name, weight, loss in losses:
        initial = float(loss.call_pytree({"field": field_init, "surface": surface_init}))
        optimized = float(loss.call_pytree(opt_dict))
        print(f"{name}: raw {initial:.6e}, {optimized:.6e}; "
              f"weighted {weight * initial:.6e}, {weight * optimized:.6e}")


def print_diagnostics(field_init, surface_init, init_coils, field_opt, surface_opt, opt_coils):
    """Physical diagnostics of the initial and optimized configurations."""
    print("\n===========================================================================")
    print("DIAGNOSTICS:")
    print("\n---------------------------------------------------------------------------")
    print("Normal-field:")
    B_dot_n_over_B_init = BdotN_over_B(surface_init, field_init)
    B_dot_n_over_B_opt = BdotN_over_B(surface_opt, field_opt)
    print("mean abs residual (initial):", jnp.mean(jnp.abs(B_dot_n_over_B_init)))
    print("mean abs residual (optimized):", jnp.mean(jnp.abs(B_dot_n_over_B_opt)))
    print("max abs residual (initial):", jnp.max(jnp.abs(B_dot_n_over_B_init)))
    print("max abs residual (optimized):", jnp.max(jnp.abs(B_dot_n_over_B_opt)))
    print("\n---------------------------------------------------------------------------")
    print("Three-term QS diagnostic:")
    QS_residual_xyz_init = quasi_symmetry_residual_on_surface(field_init, surface_init)
    QS_residual_xyz_opt = quasi_symmetry_residual_on_surface(field_opt, surface_opt)
    print("mean abs residual (initial):", jnp.mean(jnp.abs(QS_residual_xyz_init)))
    print("mean abs residual (optimized):", jnp.mean(jnp.abs(QS_residual_xyz_opt)))
    print("max abs residual (initial):", jnp.max(jnp.abs(QS_residual_xyz_init)))
    print("max abs residual (optimized):", jnp.max(jnp.abs(QS_residual_xyz_opt)))
    print("\n---------------------------------------------------------------------------")
    print("Rotational transform:")
    print("iota (target):", IOTA_APPROX_TARGET)
    print("iota (initial):", iota_approx_on_surface(surface_init, field_init, lambda_mpol=IOTA_MODES, lambda_ntor=IOTA_MODES))
    fit = iota_approx_on_surface(surface_opt, field_opt, lambda_mpol=IOTA_MODES, lambda_ntor=IOTA_MODES, return_diagnostics=True)
    print("iota (optimized):", fit["iota"])
    print("Straight-angle fit RMS and minimum Jacobian:", fit["rms_residual"], fit["minimum_angle_jacobian"])
    print("RMS B.n/B:", jnp.sqrt(jnp.mean(B_dot_n_over_B_opt**2)))
    if (not np.all(np.isfinite([fit["iota"], fit["rms_residual"], fit["minimum_angle_jacobian"]]))
            or float(fit["minimum_angle_jacobian"]) <= 0):
        raise ValueError("Final straight-angle fit is invalid; refine or restart before interpreting QS")

    print("\n---------------------------------------------------------------------------")
    print("Nonaxisymmetric coefficient amplitude:")
    print("3D coefficient amplitude (initial):", surface_init.non_axisymmetric_amplitude())
    print("3D coefficient amplitude (optimized):", surface_opt.non_axisymmetric_amplitude())

    print("\n---------------------------------------------------------------------------")
    print("Mean cross-sectional area:")
    cross_sectional_area_initial = surface_init.area_section_by_phi()
    cross_sectional_area_optimized = surface_opt.area_section_by_phi()
    relative_cross_sectional_area_change = (cross_sectional_area_optimized - cross_sectional_area_initial) / cross_sectional_area_initial
    print("Relative area change (%):", 100 * relative_cross_sectional_area_change)

    print("\n---------------------------------------------------------------------------")
    print("Cross-sectional curvature:")
    curvature_section_init = surface_init.curvature_section_by_phi()
    curvature_section_opt = surface_opt.curvature_section_by_phi()
    print("Curvature array shape:", curvature_section_init.shape)
    print("Mean curvature (initial):", jnp.mean(curvature_section_init))
    print("Mean curvature (optimized):", jnp.mean(curvature_section_opt))
    print("Maximum curvature (initial):", jnp.max(curvature_section_init))
    print("Maximum curvature (optimized):", jnp.max(curvature_section_opt))
    print("95th percentile (initial):", jnp.percentile(curvature_section_init, 95))
    print("95th percentile (optimized):", jnp.percentile(curvature_section_opt, 95))
    print("99th percentile (initial):", jnp.percentile(curvature_section_init, 99))
    print("99th percentile (optimized):", jnp.percentile(curvature_section_opt, 99))
    index_curvature_max_opt = jnp.unravel_index(jnp.argmax(curvature_section_opt), curvature_section_opt.shape)
    index_phi_max_opt = int(index_curvature_max_opt[0])
    index_theta_max_opt = int(index_curvature_max_opt[1])
    print("Index of optimized maximum (phi, theta):", index_phi_max_opt, index_theta_max_opt)
    print("Phi at optimized maximum:", surface_opt.phi2d[index_phi_max_opt, index_theta_max_opt])
    print("Theta at optimized maximum:", surface_opt.theta2d[index_phi_max_opt, index_theta_max_opt])

    print("\n---------------------------------------------------------------------------")
    print("Norm of the poloidal-parametrization derivative:")
    qq_init = jnp.linalg.norm(surface_init.gammadash_theta, axis=2)
    qq_opt = jnp.linalg.norm(surface_opt.gammadash_theta, axis=2)
    print("Minimum ||dc_phi/dtheta|| (initial):", jnp.min(qq_init))
    print("Minimum ||dc_phi/dtheta|| (optimized):", jnp.min(qq_opt))
    print("||dc_phi/dtheta|| at maximum optimized curvature:", qq_opt[index_phi_max_opt, index_theta_max_opt])

    print("\n---------------------------------------------------------------------------")
    print("Coils displacement:")
    coil_displacement = jnp.linalg.norm(opt_coils.gamma - init_coils.gamma, axis=-1)
    print("Mean coil-point displacement:", jnp.mean(coil_displacement))
    print("Maximum coil-point displacement:", jnp.max(coil_displacement))

    print("\n---------------------------------------------------------------------------")
    print("Coil-length residuals and losses:")
    coil_length_residual_init = jnp.maximum(0, field_init.coils.length - COIL_LENGTH_MAX)
    coil_length_residual_opt = jnp.maximum(0, field_opt.coils.length - COIL_LENGTH_MAX)
    print("Coil lengths (initial):", field_init.coils.length)
    print("Coil lengths (optimized):", field_opt.coils.length)
    print("mean excess length (initial):", jnp.mean(coil_length_residual_init))
    print("mean excess length (optimized):", jnp.mean(coil_length_residual_opt))
    print("max excess length (initial):", jnp.max(coil_length_residual_init))
    print("max excess length (optimized):", jnp.max(coil_length_residual_opt))

    print("\n---------------------------------------------------------------------------")
    print("Coil-curvature residuals and losses:")
    curves_init, curves_opt = init_coils.curves.copy(), opt_coils.curves.copy()
    curves_init.n_segments = curves_opt.n_segments = CURVATURE_SEGMENTS
    coil_curvature_residual_init = jnp.maximum(0, curves_init.curvature - COIL_CURVATURE_MAX)
    coil_curvature_residual_opt = jnp.maximum(0, curves_opt.curvature - COIL_CURVATURE_MAX)
    print("mean curvature (initial):", jnp.mean(curves_init.curvature))
    print("mean curvature (optimized):", jnp.mean(curves_opt.curvature))
    print("max curvature (initial):", jnp.max(curves_init.curvature))
    print("max curvature (optimized):", jnp.max(curves_opt.curvature))
    print("mean excess curvature (initial):", jnp.mean(coil_curvature_residual_init))
    print("mean excess curvature (optimized):", jnp.mean(coil_curvature_residual_opt))
    print("max excess curvature (initial):", jnp.max(coil_curvature_residual_init))
    print("max excess curvature (optimized):", jnp.max(coil_curvature_residual_opt))

    print("\n---------------------------------------------------------------------------")
    print("Coil currents:")
    print("Base-coil currents (initial):", init_coils.dofs_currents_raw)
    print("Base-coil currents (optimized):", opt_coils.dofs_currents_raw)


def write_run_record(output_dir, nfp):
    """Write the input parameters to output_dir/essos_surf_coils.in, grouped as in INPUT DATA.

    Each line is "NAME = value", so the file can later be read back to set up a run.
    NFP is not an input (it comes from the boundary), so it is passed in.
    """
    run_parameters = {
        "Run control":          ["EXPORT", "RUN_VMEX", "VMEC_MPOL", "VMEC_NTOR", "LOAD_RESULT", "MAXITER", "FTOL"],
        "Continuation":         ["RESTART_FROM", "restart_filepath", "SURFACE_MPOL", "SURFACE_NTOR"],
        "Initial surface":      ["ntheta", "nphi"],
        "Coils":                ["N_COILS", "COIL_ORDER", "LARGE_R", "SMALL_R", "NFP", "COIL_SEGMENTS",
                                 "STELLSYM", "COIL_CURRENT"],
        "Loss weights":         ["CONSTRAINT_WEIGHT", "QS_WEIGHT", "COIL_LENGTH_WEIGHT", "COIL_CURVATURE_WEIGHT"],
        "Coil limits":          ["COIL_LENGTH_MAX", "COIL_CURVATURE_MAX", "CURVATURE_SEGMENTS"],
        "Rotational transform": ["IOTA_APPROX_TARGET", "IOTA_MODES"],
        "x_scale":              ["SCALE_FIELD", "SCALE_SURFACE"],
    }
    values = {**globals(), "NFP": nfp}
    with open(os.path.join(output_dir, "essos_surf_coils.in"), "w") as f:
        f.write(f"# ESSOS single-stage run parameters ({datetime.datetime.now():%Y-%m-%d %H:%M})\n")
        f.write(f"VMEC_INPUT = {os.path.basename(vmec_input)!r}\n")
        for section, names in run_parameters.items():
            f.write(f"\n# {section}\n")
            for name in names:
                f.write(f"{name} = {values[name]!r}\n")


def export_results(output_dir, init_coils, opt_coils, surface_init, surface_init_full, surface_opt_full,
                   field_init, field_opt, *, save_initial=True):
    """Coils as .json (to restart or load) and coils and surfaces as VTK (for Paraview).

    save_initial: also write the initial coils and surface (False when reloading a saved result).
    """
    if save_initial:
        init_coils.to_json(os.path.join(output_dir, "init_coils_coils_surface.json"))
        surface_init.to_vmec(os.path.join(output_dir, "input.initial_surface"))
        opt_coils.to_json(os.path.join(output_dir, "opt_coils_coils_surface.json"))
    surface_init_full.to_vtk(os.path.join(output_dir, "init_surface_coils_surface"), field=field_init)
    surface_opt_full.to_vtk(os.path.join(output_dir, "opt_surface_coils_surface"), field=field_opt)
    init_coils.to_vtk(os.path.join(output_dir, "init_coils_coils_surface"))
    opt_coils.to_vtk(os.path.join(output_dir, "opt_coils_coils_surface"))


# ====================================================================================
# Run main when the file is executed (not when it is imported, e.g. by a ladder script).
# ====================================================================================
if __name__ == "__main__":
    main()
