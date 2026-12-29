import os
from copy import copy
from time import time
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from types import SimpleNamespace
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
EXPORT = True # False -> skip json/vtk/boundary exports AND the VMEX runs (res_x.npy, record and plots are always saved)
output_filepath = os.path.join(os.path.dirname(__file__), "output_coils_surface_opt/QH_test04_mode3")

# ====================================================================================
# WHERE TO START FROM: new run, restart from previous run, or load a saved result
# ====================================================================================

# Starting point of the optimization:
#   "new"     -> A) initial torus (vmec_input) and equally spaced circular coils
#   "restart" -> B) optimized surface and coils of a previous run (restart_filepath)
#   "load"    -> C) no optimization: reload the saved result in load_result_filepath
START = "load"

# ------------------------------------------------------------------------------------
# A) START = "new": start from an vmec_input and equally spaced coils.
# Path to the VMEC input file (wout or in) that defines the initial toroidal surface.
input_filepath = os.path.join(os.path.dirname(__file__), "..", "input_files")
vmec_input = os.path.join(input_filepath, 'input.toroidal_surface_QH')
# vmec_input = os.path.join(input_filepath, 'wout_LandremanPaul2021_QA_reactorScale_lowres.nc')

# ------------------------------------------------------------------------------------
# B) START = "restart": start from an already optimized surface and coils (select the folder).
restart_filepath = os.path.join(os.path.dirname(__file__), "output_coils_surface_opt/QH_test04_mode2")

# ------------------------------------------------------------------------------------
# C) START = "load": skip optimization and load the saved dofs of a previous run (select the folder).
load_result_filepath = os.path.join(os.path.dirname(__file__), "output_coils_surface_opt/QH_test04_mode3")

# ====================================================================================
# SURFACE PARAMETERS: maximum boundary m and |n|, number of poloidal and toroidal angles
# ====================================================================================
SURFACE_MPOL = 3; SURFACE_NTOR = 3 # The surface read from the input file is truncated or padded with zeros to these modes.

# ====================================================================================
# COILS PARAMETERS: number of coils, Fourier order, and other coil-related parameters
# ====================================================================================
# NEW RUN only: equally spaced circular coils around the torus (on a restart or load, the coils come from the .json).
N_COILS = 4; # unique coils; total = N_COILS * 2 * NFP with stellarator symmetry
STELLSYM = True
LARGE_R = 10; SMALL_R = 3.5; # major and minor radius of the initial coil circles
COIL_CURRENT = 1. # Amperes; all objectives are scale-free, so the value does not matter

# ====================================================================================
# CONTROL PARAMETERS: weights, targets, and scaling factors for the optimization
# ====================================================================================
# There are two different controls (A and B):

# A) Losses weights and targets  → control what results the optimizer considers important
# Common weight for B.n/B, target iota, and section area.
CONSTRAINT_WEIGHT = 3e6

# QA: = CONSTRAINT_WEIGHT; QH: 0
IOTA_WEIGHT = 1e5  # QH guide (1e4: ignored, B.n locks iota ~ 0); QA: 3e6 = CONSTRAINT_WEIGHT
IOTA_APPROX_TARGET = -1.1  # QH: reachable at mode 1, raise |iota| through the ladder toward -1.1 (QH_simple); QA: 0.41

# Coil weights and target values
COIL_LENGTH_WEIGHT = 30.; COIL_LENGTH_MAX = 50.
COIL_CURVATURE_WEIGHT = 1500.; COIL_CURVATURE_MAX = 2.

# Quasisymmetry objective:
#   - "one_term" -> grad(psi) x grad(B) . grad(B . grad B) = 0  (loss_quasi_symmetry, no helicity)
#   - "two_term" -> F(psi) = (MG + NI)/(iota M - N)            (loss_quasi_symmetry_two_term, vacuum: I = 0)
QS_OBJECTIVE = "two_term"
# QS weight of each objective; the one of QS_OBJECTIVE is used. PENDING (Rogerio): confirm which value belongs to which.
QS_WEIGHT = {"one_term": 2.2493766610787115e4, "two_term": 2e5}
# Quasisymmetry helicity (M, N), with N per field period (the loss uses N*nfp): (1, 0) -> QA, (1, -1) -> QH
QS_HELICITY = (1, -1) # Only the "two_term" objective uses it; "one_term" has no helicity.

# B) x_scale  → controls how easily variables move
SCALE_FIELD = 2.18
SCALE_SURFACE = 1.

# ====================================================================================
# OTHER INPUT PARAMETERS
# ====================================================================================

# Numerical method parameters --------------------------------------------------------
MAXITER = 1000
FTOL = 1e-4

#True -> run a fixed-boundary VMEX equilibrium on the exported surface
RUN_VMEX_01 = True # Standard vmex run with the optimized surface as fixed boundary
# A more detailed run. VMEC convention: MPOL is a COUNT (m = 0..MPOL-1), NTOR is the maximum |n|
RUN_VMEX_02 = True
VMEC_MPOL_02 = 11; VMEC_NTOR_02 = 11

# ====================================================================================
# ====================================================================================
# ====================================================================================
""" MAIN """
# ====================================================================================
# ====================================================================================
# ====================================================================================

def main():
    
    # ====================================================================================
    """ INITIALIZING """
    # ====================================================================================
    
    os.makedirs(output_filepath, exist_ok=True) # Creating the output folder if it does not exist yet.
    essos_data_filepath = os.path.join(output_filepath, "essos_data") # Data produced (res_x.npy, run record, json, vtk, boundary)
    os.makedirs(essos_data_filepath, exist_ok=True)
    essos_plots_filepath = os.path.join(output_filepath, "essos_plots")# Plots output folder.
    os.makedirs(essos_plots_filepath, exist_ok=True)

    # Numerical resolution that follows the boundary resolution (surface grid, iota fit, coils).
    (IOTA_MODES, ntheta, nphi, COIL_ORDER, COIL_SEGMENTS, CURVATURE_SEGMENTS,
     VMEC_MPOL_01, VMEC_NTOR_01) = initialize_parameters(SURFACE_MPOL, SURFACE_NTOR)
    
    # ------------------------------------------------------------------------------------
    # Where the initial surface and coils come from (coils_file = None -> new circular coils).
    # On a load, the coils keep the order they were saved with (coil_order = None).
    # ------------------------------------------------------------------------------------
    surface_file, coils_file, coil_order = select_starting_point(START, restart_filepath, load_result_filepath,
                                                                 COIL_ORDER, SURFACE_MPOL, SURFACE_NTOR)

    # ------------------------------------------------------------------------------------
    # Initial surface, coils and field.
    # ------------------------------------------------------------------------------------
    surface_init, surface_reference = initialize_surfaces(surface_file, vmec_input, SURFACE_MPOL, SURFACE_NTOR, ntheta, nphi)
    # The section-area target always comes from the original vmec_input (retained through the mode ladder).
    CROSS_SECTIONAL_AREA_TARGET = float(jnp.mean(surface_reference.area_section_by_phi()))
    # NFP is read from the surface, so it is consistent with the coils.
    NFP = surface_init.nfp

    coils_init = initialize_coils(NFP, COIL_SEGMENTS, coil_order=coil_order, coils_file=coils_file)

    field_init = BiotSavart(coils_init)

    # ====================================================================================
    """ CUSTOM LOSSES, TOTAL LOSS AND DEPENDENCIES """
    # ====================================================================================
    (L_normal_field, L_cross_sectional_area, L_iota_approx,
     L_length_max, L_curvature, L_quasi_symmetry) = define_losses(CROSS_SECTIONAL_AREA_TARGET, IOTA_MODES, CURVATURE_SEGMENTS)

    # Each addend: (weight, loss). Terms with weight 0 are left out, so they are never computed
    weighted_losses = [
        (CONSTRAINT_WEIGHT,        L_normal_field),
        (COIL_LENGTH_WEIGHT,       L_length_max),
        (COIL_CURVATURE_WEIGHT,    L_curvature),
        (CONSTRAINT_WEIGHT,        L_cross_sectional_area),
        (IOTA_WEIGHT,              L_iota_approx),
        (QS_WEIGHT[QS_OBJECTIVE],  L_quasi_symmetry),
    ]
    active_terms = [weight * loss for weight, loss in weighted_losses if weight > 0]
    if not active_terms:
        raise ValueError("All loss weights are 0: nothing to optimize")
    L_total = sum(active_terms[1:], active_terms[0])

    # The dependencies of the total loss are set to the field and surface. Both will be modified during the optimization.
    L_total.dependencies = { "field": field_init, "surface": surface_init }

    # ====================================================================================
    """ OPTIMIZING THE TOTAL LOSS """
    # ====================================================================================
    t_start = time()
    if START == "load":
        res = load_result(L_total, load_result_filepath)
    else: # START == "new" or START == "restart"
        res = optimize(L_total, essos_data_filepath)
    t_end = time()

    # We extract the results from the optimization.
    dict_opt = L_total.dofs_to_pytree(res.x)
    field_opt = dict_opt["field"]
    surface_opt = dict_opt["surface"]
    coils_opt = field_opt.coils

    # Stop here if the optimized surface has no valid straight-field-line angle: iota (and QS) would be meaningless.
    check_iota_fit(surface_opt, field_opt, IOTA_MODES)

    # ====================================================================================
    """ PRINTING RESULTS """
    # ====================================================================================
    print("===========================================================================")
    print("GENERAL RESULTS:")
    print(f"\nOptimization took {t_end - t_start:.2f} seconds")
    print("Total function evaluations:", res.nfev)
    print("Optimizer status:", getattr(res, 'message', 'loaded result'))

    losses_diagnostic(L_total, res, field_init, surface_init, dict_opt,
                      L_normal_field, L_cross_sectional_area, L_iota_approx, L_length_max, L_curvature, L_quasi_symmetry)

    # Extra diagnostics of each objective (comment out the ones you do not want to see).
    normal_field_extra_diagnostic(surface_init, field_init, surface_opt, field_opt)
    rotational_transform_extra_diagnostic(surface_init, field_init, surface_opt, field_opt, IOTA_MODES)
    mcs_area_extra_diagnostic(surface_init, surface_opt)
    coils_extra_diagnostic(coils_init, coils_opt, CURVATURE_SEGMENTS)
    
    # ====================================================================================
    """ PLOTING THE INITIAL AND OPTIMIZED COILS AND SURFACES """
    # ====================================================================================

    # Full-torus copies of the surfaces for the plot and the VTK export; the originals keep their half-period grid.
    surface_init_full, surface_opt_full = copy(surface_init), copy(surface_opt)
    for surface_full in (surface_init_full, surface_opt_full):
        surface_full.range_torus = "full torus"
        surface_full.reset_cache()

    plot_coils_and_surfaces([coils_init, coils_opt], [surface_init_full, surface_opt_full], titles=["Initial", "Optimized"],
                            filename=os.path.join(essos_plots_filepath, "coils_surface_init_opt.png"))


    # ====================================================================================
    """ EXPORTING RESULTS """
    # ====================================================================================
    # Record of the run parameters (essos_surf_coils.in): it is the only description of the settings that produced res_x.npy.
        # Record of the run parameters (essos_surf_coils.in): it is the only description of the settings that produced res_x.npy.
    if START != "load":
        write_run_record(essos_data_filepath, locals())

    if EXPORT:

        """ Save the coils (json) and the boundaries (VMEC format); input.coils_surface is what a restart reads """
        if START != "load":
            coils_init.to_json(os.path.join(essos_data_filepath, "init_coils_coils_surface.json"))
            surface_init.to_vmec(os.path.join(essos_data_filepath, "input.initial_surface"))
            coils_opt.to_json(os.path.join(essos_data_filepath, "opt_coils_coils_surface.json"))
            surface_opt.to_vmec(os.path.join(essos_data_filepath, "input.coils_surface"))

        """ Save results in vtk format to analyze in Paraview """
        surface_init_full.to_vtk(os.path.join(essos_data_filepath, "init_surface_coils_surface"), field=field_init)
        surface_opt_full.to_vtk(os.path.join(essos_data_filepath, "opt_surface_coils_surface"), field=field_opt)
        coils_init.to_vtk(os.path.join(essos_data_filepath, "init_coils_coils_surface"))
        coils_opt.to_vtk(os.path.join(essos_data_filepath, "opt_coils_coils_surface"))

        """ Fixed-boundary VMEX equilibria of the optimized boundary: standard (01) and high resolution (02) """
        if RUN_VMEX_01: vmex_equilibrium(surface_opt, field_opt, "vmex01", VMEC_MPOL_01, VMEC_NTOR_01, output_filepath)
        if RUN_VMEX_02: vmex_equilibrium(surface_opt, field_opt, "vmex02", VMEC_MPOL_02, VMEC_NTOR_02, output_filepath)

# ====================================================================================
# ====================================================================================
""" FUNCTIONS """
# ====================================================================================
# ====================================================================================

def initialize_parameters(mpol, ntor):
    """Numerical resolution set by the boundary resolution (maximum m and |n| of the surface).

    Returns:
        iota_modes: maximum m and |n| of the straight-field-line angle lambda in the iota fit
            (also used by the two-term QS objective).
        ntheta, nphi: surface grid on half a field period.
        coil_order: Fourier order of the coils.
        coil_segments: points per coil for Biot-Savart.
        curvature_segments: points per coil for the coil-curvature loss.
        vmec_mpol_01, vmec_ntor_01: resolution of the standard VMEX run (VMEX 01).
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
    # VMEX 01: solver resolution follows the boundary (VMEC MPOL is a count, so mpol + 2 keeps m = mpol + 1).
    vmec_mpol_01, vmec_ntor_01 = mpol + 2, ntor + 2
    return iota_modes, ntheta, nphi, coil_order, coil_segments, curvature_segments, vmec_mpol_01, vmec_ntor_01


def select_starting_point(start, restart_filepath, load_result_filepath, coil_order, mpol, ntor):
    """Files the initial surface and coils are read from, for the starting point start.

    Args:
        start: "new", "restart" or "load".
        restart_filepath: run folder used when start = "restart".
        load_result_filepath: run folder used when start = "load".
        coil_order: Fourier order of the coils for a new run or a restart.
        mpol, ntor: boundary resolution (only for the printed message).

    Returns:
        surface_file, coils_file (None -> new circular coils) and coil_order
        (None on a load: the coils keep the order they were saved with).
    """
    if start == "new":
        print(f"\nNEW RUN: initial surface from '{os.path.basename(vmec_input)}' and circular coils\n")
        return vmec_input, None, coil_order
    if start == "restart":
        print(f"\nRESTART: initial coils and surface from '{os.path.basename(restart_filepath)}', "
              f"surface resolution raised to mpol = {mpol}, ntor = {ntor}\n")
        return (os.path.join(restart_filepath, "essos_data", "input.coils_surface"),
                os.path.join(restart_filepath, "essos_data", "opt_coils_coils_surface.json"), coil_order)
    if start == "load":
        print(f"\nLOADED RESULT: coils and surface from '{os.path.basename(load_result_filepath)}'\n")
        return (os.path.join(load_result_filepath, "essos_data", "input.initial_surface"),
                os.path.join(load_result_filepath, "essos_data", "init_coils_coils_surface.json"), None)
    raise ValueError(f'START must be "new", "restart" or "load", not {start!r}')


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
        curves_init = CreateEquallySpacedCurves(N_COILS, coil_order, LARGE_R, SMALL_R, n_segments=coil_segments,
                                                nfp=nfp, stellsym=STELLSYM)
        coils_init = Coils(curves=curves_init, currents=[COIL_CURRENT] * N_COILS)
    else:
        coils_init = Coils.from_json(coils_file)
    coils_init.n_segments = coil_segments
    if coil_order is not None:
        coils_init.curves.order = coil_order
    if coils_init.nfp != nfp:
        raise ValueError(f"Coils have NFP = {coils_init.nfp}, but the boundary has NFP = {nfp}")
    return coils_init


def define_losses(area_target, iota_modes, curvature_segments):
    """The six objectives as ESSOS custom losses (unweighted); the weights are applied in the total loss.

    Args:
        area_target: target mean cross-sectional area.
        iota_modes: maximum m and |n| of lambda in the iota fit (also used by the two-term QS objective).
        curvature_segments: points per coil for the coil-curvature loss.

    Returns:
        L_normal_field, L_cross_sectional_area, L_iota_approx, L_length_max, L_curvature, L_quasi_symmetry.
        The QS loss is the one selected by QS_OBJECTIVE.
    """

    L_normal_field = custom_loss( loss_BdotN_mean_squared, "field", "surface" )
    L_cross_sectional_area = custom_loss( loss_cross_sectional_area_mean, "surface", target_area=area_target )
    L_iota_approx = custom_loss( loss_iota_approx, "field", "surface", iota_target=IOTA_APPROX_TARGET, lambda_mpol=iota_modes, lambda_ntor=iota_modes )
    L_length_max = custom_loss( loss_coil_length_max , "field", max_coil_length=COIL_LENGTH_MAX, squared=True )
    L_curvature = custom_loss( loss_coil_curvature_from_field , "field" , max_coil_curvature=COIL_CURVATURE_MAX, n_segments=curvature_segments )

    if QS_OBJECTIVE == "one_term":
        L_quasi_symmetry = custom_loss(loss_quasi_symmetry, "field", "surface")
    elif QS_OBJECTIVE == "two_term":
        L_quasi_symmetry = custom_loss(loss_quasi_symmetry_two_term, "field", "surface",
                                       helicity_m=QS_HELICITY[0], helicity_n=QS_HELICITY[1],
                                       lambda_mpol=iota_modes, lambda_ntor=iota_modes)
    else:
        raise ValueError(f'QS_OBJECTIVE must be "one_term" or "two_term", not {QS_OBJECTIVE!r}')

    return L_normal_field, L_cross_sectional_area, L_iota_approx, L_length_max, L_curvature, L_quasi_symmetry


def optimize(L_total, output_dir):
    """Minimize the total loss with L-BFGS-B, starting from its current dependencies (field and surface).

    The optimizer moves u = dofs / x_scale, so coil and surface variables take balanced steps;
    the loss always sees the real dofs. The major radius R00 and the identically zero Z00 are frozen
    by bounds; all coil currents stay free. The optimized dofs are saved to output_dir/res_x.npy
    before any check, so a failed run keeps its checkpoint.

    Returns:
        the SciPy result, with res.x in real (unscaled) dofs.
    """
    # Number of field (coil shapes + currents) and surface (rc, then zs) dofs, in the order of the dofs vector.
    NN_field_dofs = L_total.dependencies["field"].dofs.size
    NN_surface_dofs = L_total.dependencies["surface"].dofs.size
    print(f"Surface dofs: {NN_surface_dofs}, field dofs: {NN_field_dofs}")

    # Scale of each dof: the optimizer variable is u = dofs / x_scale_optimization.
    x_scale_optimization = jnp.concatenate([
        SCALE_FIELD   * jnp.ones(NN_field_dofs),
        SCALE_SURFACE * jnp.ones(NN_surface_dofs),
    ])

    # Loss and exact gradient in one compiled call; the wrapper evaluates them at the real dofs u * scale
    # and returns the gradient with respect to u (chain rule), as SciPy expects.
    value_and_grad = jax.jit(jax.value_and_grad(L_total))
    def scaled_value_and_grad(x):
        value, gradient = value_and_grad(jnp.asarray(x) * x_scale_optimization)
        return float(value), np.asarray(gradient * x_scale_optimization)
    x_initial = np.asarray(L_total.starting_dofs / x_scale_optimization)

    # Freeze two surface dofs with equal lower and upper bounds (they depend on the dof order: field, rc, zs).
    index_R00 = NN_field_dofs                                              # rc(m=0, n=0): the major radius, fixes the size
    index_Z00 = NN_field_dofs + L_total.dependencies["surface"].rc.size    # zs(m=0, n=0): identically zero
    bounds = [(None, None)] * x_initial.size
    for index in (index_R00, index_Z00):
        bounds[index] = (x_initial[index], x_initial[index])

    res = minimize(scaled_value_and_grad, x_initial,
                   jac=True, method="L-BFGS-B", bounds=bounds,
                   callback=lambda intermediate_result: print(f"Cost: {intermediate_result.fun:.6e}"),
                   options={'maxiter': MAXITER, 'maxfun': 100000, 'maxcor': 50, 'maxls': 30, 'ftol': FTOL, 'gtol': 1e-8})

    # Back to real dofs, checkpoint, and stop if the run is not usable.
    res.x = np.asarray(res.x * x_scale_optimization)
    jnp.save(os.path.join(output_dir, "res_x.npy"), res.x)
    print("Optimizer stop:", res.status, res.message)
    if not (np.isfinite(res.fun) and np.all(np.isfinite(res.x))):
        raise RuntimeError("L-BFGS-B returned a nonfinite objective or state")
    if not (res.success or (res.status == 1 and res.nit >= MAXITER)):
        raise RuntimeError(f"L-BFGS-B stopped before convergence or the iteration budget: {res.message}")
    return res


def load_result(L_total, folder):
    """Saved dofs folder/res_x.npy, as a result with the fields used after an optimization (x, nfev)."""
    x_opt = jnp.load(os.path.join(folder, "essos_data", "res_x.npy"))

    # The saved dofs only fit the problem they were optimized in (same coils and surface resolution).
    if x_opt.size != L_total.starting_dofs.size:
        raise ValueError(f"res_x.npy has {x_opt.size} dofs, but this setup has {L_total.starting_dofs.size}. "
                         f"Use the coil and surface settings in {os.path.join(folder, 'essos_data', 'essos_surf_coils.in')}.")      
    return SimpleNamespace(x=x_opt, nfev=0)


def check_iota_fit(surface, field, iota_modes):
    """Stop if the straight-field-line fit on the surface is invalid (non-finite, or angle Jacobian <= 0)."""
    fit = iota_approx_on_surface(surface, field, lambda_mpol=iota_modes, lambda_ntor=iota_modes, return_diagnostics=True)
    if (not np.all(np.isfinite([fit["iota"], fit["rms_residual"], fit["minimum_angle_jacobian"]]))
            or float(fit["minimum_angle_jacobian"]) <= 0):
        raise ValueError("Final straight-angle fit is invalid; refine or restart before interpreting QS")


def losses_diagnostic(L_total, res, field_init, surface_init, dict_opt,
                      L_normal_field, L_cross_sectional_area, L_iota_approx, L_length_max, L_curvature, L_quasi_symmetry):
    """Total loss, and each objective raw and weighted, for the initial and the optimized configuration.

    The six losses come in the order define_losses returns them.
    """
    print(f"Total loss (initial, optimized): {L_total(L_total.starting_dofs):.6e}, {L_total(res.x):.6e}")
    print("\nLOSSES (initial, optimized) raw and weighted:")
    for name, weight, loss in (
        ("Normal field", CONSTRAINT_WEIGHT, L_normal_field),
        (f"QS ({QS_OBJECTIVE})", QS_WEIGHT[QS_OBJECTIVE], L_quasi_symmetry),
        ("Iota", IOTA_WEIGHT, L_iota_approx),          # <- was CONSTRAINT_WEIGHT
        ("Section area", CONSTRAINT_WEIGHT, L_cross_sectional_area),
        ("Coil length", COIL_LENGTH_WEIGHT, L_length_max),
        ("Coil curvature", COIL_CURVATURE_WEIGHT, L_curvature),
    ):
        initial = float(loss.call_pytree({"field": field_init, "surface": surface_init}))
        optimized = float(loss.call_pytree(dict_opt))
        print(f"{name}: raw {initial:.6e}, {optimized:.6e}; "
              f"weighted {weight * initial:.6e}, {weight * optimized:.6e}")


def normal_field_extra_diagnostic(surface_init, field_init, surface_opt, field_opt):
    """Mean and maximum |B.n/B| on the boundary (the loss is the mean of (B.n/B)^2)."""
    print("\n---------------------------------------------------------------------------")
    print("Normal-field:")
    B_dot_n_over_B_init = BdotN_over_B( surface_init , field_init )
    B_dot_n_over_B_opt = BdotN_over_B( surface_opt , field_opt )
    print(f"mean abs residual (initial, optimized): {jnp.mean(jnp.abs(B_dot_n_over_B_init)):.6e}, {jnp.mean(jnp.abs(B_dot_n_over_B_opt)):.6e}")
    print(f"max abs residual (initial, optimized): {jnp.max(jnp.abs(B_dot_n_over_B_init)):.6e}, {jnp.max(jnp.abs(B_dot_n_over_B_opt)):.6e}")


def rotational_transform_extra_diagnostic(surface_init, field_init, surface_opt, field_opt, iota_modes):
    """iota and the quality of the straight-field-line fit; stops if the final fit is invalid."""
    print("\n---------------------------------------------------------------------------")
    print("Rotational transform:")
    iota_init = iota_approx_on_surface(surface_init, field_init, lambda_mpol=iota_modes, lambda_ntor=iota_modes)
    fit = iota_approx_on_surface(surface_opt, field_opt, lambda_mpol=iota_modes, lambda_ntor=iota_modes, return_diagnostics=True)
    print(f"iota (target, initial, optimized): {IOTA_APPROX_TARGET}, {float(iota_init):.6f}, {float(fit['iota']):.6f}")
    print("Straight-angle fit RMS and minimum Jacobian:", fit["rms_residual"], fit["minimum_angle_jacobian"])
    

def mcs_area_extra_diagnostic(surface_init, surface_opt):
    """Relative change of every cross-sectional area, optimized against initial surface."""
    print("\n---------------------------------------------------------------------------")
    print("Mean cross-sectional area:")
    cross_sectional_area_initial = surface_init.area_section_by_phi()
    cross_sectional_area_optimized = surface_opt.area_section_by_phi()
    relative_cross_sectional_area_change = ( cross_sectional_area_optimized - cross_sectional_area_initial ) / cross_sectional_area_initial
    print("Relative area change (%):", 100 * relative_cross_sectional_area_change)


def coils_extra_diagnostic(coils_init, coils_opt, curvature_segments):
    """Coil displacement, lengths of the unique coils, and coil curvature."""
    print("\n---------------------------------------------------------------------------")
    print("Coils displacement:")
    coil_displacement = jnp.linalg.norm(coils_opt.gamma - coils_init.gamma, axis=-1)
    print("Mean coil-point displacement:", jnp.mean(coil_displacement))
    print("Maximum coil-point displacement:", jnp.max(coil_displacement))

    print("\n---------------------------------------------------------------------------")
    print("Coil lengths:")
    n_base_coils = len(coils_init.dofs_currents_raw)  # unique coils; the others are copies by nfp and stellarator symmetry
    print("Coil lengths, unique coils (initial; optimized):",
          np.array2string(np.asarray(coils_init.length[:n_base_coils]), precision=4), ";",
          np.array2string(np.asarray(coils_opt.length[:n_base_coils]), precision=4))

    print("\n---------------------------------------------------------------------------")
    print("Coil curvature:")
    curves_init, curves_opt = coils_init.curves.copy(), coils_opt.curves.copy()
    curves_init.n_segments = curves_opt.n_segments = curvature_segments
    print(f"mean curvature (initial, optimized): {jnp.mean(curves_init.curvature):.6e}, {jnp.mean(curves_opt.curvature):.6e}")
    print(f"max curvature (initial, optimized): {jnp.max(curves_init.curvature):.6e}, {jnp.max(curves_opt.curvature):.6e}")


def write_run_record(output_dir, main_values):
    """Write the run parameters to output_dir/essos_surf_coils.in, grouped as in INPUT DATA.

    Each line is "NAME = value", so the file can later be read back to set up a run.
    Inputs are read from the module; the values computed in main (NFP, ntheta, COIL_ORDER, ...)
    come in main_values (main passes locals()).
    """
    run_parameters = {
        "Run control":          ["EXPORT", "RUN_VMEX_01", "VMEC_MPOL_01", "VMEC_NTOR_01",
                                 "RUN_VMEX_02", "VMEC_MPOL_02", "VMEC_NTOR_02", "MAXITER", "FTOL"],
        "Continuation":         ["START", "restart_filepath", "load_result_filepath", "SURFACE_MPOL", "SURFACE_NTOR"],
        "Initial surface":      ["ntheta", "nphi"],
        "Coils":                ["N_COILS", "COIL_ORDER", "LARGE_R", "SMALL_R", "NFP", "COIL_SEGMENTS",
                                 "STELLSYM", "COIL_CURRENT"],
        "Loss weights":         ["CONSTRAINT_WEIGHT", "QS_OBJECTIVE", "QS_HELICITY", "QS_WEIGHT", "COIL_LENGTH_WEIGHT", "COIL_CURVATURE_WEIGHT"],
        "Coil limits":          ["COIL_LENGTH_MAX", "COIL_CURVATURE_MAX", "CURVATURE_SEGMENTS"],
        "Rotational transform": ["IOTA_APPROX_TARGET", "IOTA_WEIGHT", "IOTA_MODES"],
        "x_scale":              ["SCALE_FIELD", "SCALE_SURFACE"],
    }
    run_values = {**globals(), **main_values}
    with open(os.path.join(output_dir, "essos_surf_coils.in"), "w") as f:
        f.write(f"# ESSOS single-stage run parameters ({datetime.datetime.now():%Y-%m-%d %H:%M})\n")
        f.write(f"VMEC_INPUT = {os.path.basename(vmec_input)!r}\n")
        for section, names in run_parameters.items():
            f.write(f"\n# {section}\n")
            for name in names:
                f.write(f"{name} = {run_values[name]!r}\n")

def vmex_equilibrium(surface, field, label, mpol, ntor, output_dir):
    """One fixed-boundary VMEX run of the optimized boundary, in its own folder <label>_<mpol>x<ntor>.

    Writes the VMEC inputs (fixed and free boundary, PHIEDGE from the coils), solves the equilibrium,
    runs booz_xform, saves the plots and prints the diagnostics for QS_HELICITY.

    Args:
        surface, field: optimized boundary and coil field.
        label: "vmex01" (standard) or "vmex02" (high resolution).
        mpol, ntor: VMEX resolution (VMEC convention: MPOL is a count).
        output_dir: run folder.

    Returns:
        dict of vmex_run (wout, boozmn, converged, ...).
    """
    folder = os.path.join(output_dir, f"{label}_{mpol}x{ntor}")
    print(f"\n{label.upper()}: VMEX with MPOL = {mpol}, NTOR = {ntor} -> {os.path.basename(folder)}")
    vmex_inputs = surface_to_vmex_input(surface, "coils_surface", folder, field=field, mpol=mpol, ntor=ntor)
    vmex_results = vmex_run(vmex_inputs["fixb"], folder)
    vmex_plot(vmex_results["wout"], vmex_results["boozmn"], folder)
    vmex_diagnostics(vmex_results["wout"], vmex_results["boozmn"], helicity=QS_HELICITY)
    return vmex_results

# ====================================================================================
# Run main when the file is executed (not when it is imported, e.g. by a ladder script).
# ====================================================================================
if __name__ == "__main__":
    main()
