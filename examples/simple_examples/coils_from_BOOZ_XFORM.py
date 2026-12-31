"""Build coils from the Boozer-coordinate surface of a VMEC equilibrium, trace field lines and plot Poincare sections."""
import os
from time import time

import jax.numpy as jnp
import numpy as np
from jax import block_until_ready
from simsopt.mhd import Boozer, Vmec

from essos._example_inputs import read_example_inputs
from essos.coils import Coils, Curves, fit_dofs_from_coils
from essos.dynamics import Tracing
from essos.fields import BiotSavart
from essos.plot import (
    evaluate_boozer_surface,
    plot_boozer_coils_and_fieldlines,
    plot_boozer_poincare_and_modb,
)

# Input parameters
settings = read_example_inputs(__file__)
number_of_processors_to_use = settings["number_of_processors_to_use"]
file_to_use = settings["file_to_use"]
ntheta = settings["ntheta"]
ncoils = settings["ncoils"]
tmax = settings["tmax"]
nfieldlines_per_core = settings["nfieldlines_per_core"]
trace_tolerance = settings["trace_tolerance"]
num_steps = settings["num_steps"]
order_Fourier_coils = settings["order_Fourier_coils"]
current_on_each_coil = settings["current_on_each_coil"]
refine_nphi_for_surface_plot = settings["refine_nphi_for_surface_plot"]
radial_extension_of_the_surface = settings["radial_extension_of_the_surface"]
Poincare_plot_phi = jnp.array([0])
shift_surface_plot_for_phi = jnp.pi
plot_fieldlines_constant_phi = settings["plot_fieldlines_constant_phi"]
show_coils_fitted_to_Fourier = settings["show_coils_fitted_to_Fourier"]

input_dir = os.path.join(os.path.dirname(__file__), "..", "input_files")
output_dir = os.path.join(os.path.dirname(__file__), "output_files")
os.makedirs(output_dir, exist_ok=True)

wout_filename = os.path.join(input_dir, f"wout_{file_to_use}.nc")
print(f"Computing Boozer harmonics for {wout_filename}")
vmec = Vmec(wout_filename, verbose=False)
boozer = Boozer(vmec, mpol=64, ntor=64, verbose=True)
time0 = time()
boozer.register([1])
boozer.run()
b = boozer.bx
print(f"Computing Boozer harmonics took {time() - time0:.2f} seconds")

current_on_each_coil = current_on_each_coil / ncoils * vmec.wout.Aminor_p**2 / 1.7**2
nfieldlines = number_of_processors_to_use * nfieldlines_per_core
nphi = ncoils * 2 * b.nfp

theta1D = np.linspace(0, 2 * np.pi, ntheta)
phi1D = np.linspace(np.pi / nphi, 2 * np.pi + np.pi / nphi, nphi, endpoint=False)
phi1D_surface = np.linspace(0, 2 * np.pi, nphi * refine_nphi_for_surface_plot, endpoint=True)
varphi, theta = np.meshgrid(phi1D, theta1D)
varphi_surface, theta_surface = np.meshgrid(phi1D_surface, theta1D)

R, Z, nu, _ = evaluate_boozer_surface(b, theta, varphi, radial_extension=radial_extension_of_the_surface)
R_surface, Z_surface, _, _ = evaluate_boozer_surface(
    b, theta_surface, varphi_surface, radial_extension=radial_extension_of_the_surface
)
phi_Boozerplot, theta_Boozerplot = np.meshgrid(
    np.linspace(0, np.pi / b.nfp, nphi * refine_nphi_for_surface_plot), theta1D
)
_, _, _, modB_Boozerplot = evaluate_boozer_surface(b, theta_Boozerplot, phi_Boozerplot)

# Convert from Boozer toroidal angle to standard cylindrical angle: phi = varphi - nu
phi = varphi - nu
X, Y = R * np.cos(phi), R * np.sin(phi)
coils_gamma = np.stack([X[:, :ncoils].T, Y[:, :ncoils].T, Z[:, :ncoils].T], axis=-1)

time0 = time()
print("Fitting Fourier coefficients to the Boozer-space coils.")
dofs, _ = fit_dofs_from_coils(coils_gamma, order=order_Fourier_coils, n_segments=ntheta, assume_uniform=True)
curves = Curves(dofs=dofs, n_segments=ntheta, nfp=b.nfp, stellsym=True)
coils = Coils(curves=curves, currents=[-current_on_each_coil] * ncoils)
field_coils_DOFS = BiotSavart(coils)
print(f"Fitting coils took {time() - time0:.2f} seconds")

extra_coils = []
if show_coils_fitted_to_Fourier:
    gamma_coils = np.transpose(curves.gamma, (1, 0, 2))
    extra_coils.append(((gamma_coils[:, :, 0], gamma_coils[:, :, 1], gamma_coils[:, :, 2]), "blue", 12, "Coils fitted to Fourier"))

tracing_coils_phi = None
R0 = jnp.linspace(sum(vmec.wout.rmnc)[0], sum(vmec.wout.rmnc)[-1], nfieldlines)
initial_xyz = jnp.column_stack([R0, jnp.zeros(nfieldlines), jnp.zeros(nfieldlines)])

time0 = time()
tracing_coils_DOFS = block_until_ready(
    Tracing(
        field=field_coils_DOFS,
        model="FieldLineAdaptative",
        initial_conditions=initial_xyz,
        maxtime=tmax,
        times_to_trace=num_steps,
        atol=trace_tolerance,
        rtol=trace_tolerance,
    )
)
print(f"ESSOS tracing coils_DOFS took {time() - time0:.2f} seconds")

fieldlines_list = [(tracing_coils_DOFS.trajectories, "black", "Fieldline constant Boozer coils")]
if plot_fieldlines_constant_phi:
    js_phi = b.compute_surfs[0]
    phi_phi, _ = np.meshgrid(phi1D, theta1D)
    R_phi = sum(b.rmnc[jmn, js_phi] * np.cos(b.xm[jmn] * theta - b.xn[jmn] * phi_phi) for jmn in range(b.mnmax))
    Z_phi = sum(b.zmns[jmn, js_phi] * np.sin(b.xm[jmn] * theta - b.xn[jmn] * phi_phi) for jmn in range(b.mnmax))
    X_phi, Y_phi = R_phi * np.cos(phi_phi), R_phi * np.sin(phi_phi)
    extra_coils.append(((X_phi, Y_phi, Z_phi), "green", 12, "Constant phi contours"))

    coils_gamma_phi = np.stack([X_phi[:, :ncoils].T, Y_phi[:, :ncoils].T, Z_phi[:, :ncoils].T], axis=-1)
    dofs_phi, _ = fit_dofs_from_coils(coils_gamma_phi, order=order_Fourier_coils, n_segments=ntheta, assume_uniform=True)
    coils_phi = Coils(
        curves=Curves(dofs=dofs_phi, n_segments=ntheta, nfp=b.nfp, stellsym=True),
        currents=[-current_on_each_coil] * ncoils,
    )
    time0 = time()
    tracing_coils_phi = block_until_ready(
        Tracing(
            field=BiotSavart(coils_phi),
            model="FieldLineAdaptative",
            initial_conditions=initial_xyz,
            maxtime=tmax,
            times_to_trace=num_steps,
            atol=trace_tolerance,
            rtol=trace_tolerance,
        )
    )
    print(f"ESSOS tracing coils_phi took {time() - time0:.2f} seconds")
    fieldlines_list.append((tracing_coils_phi.trajectories, "blue", "Fieldline constant phi coils"))

plot_boozer_coils_and_fieldlines(
    Xsurf=R_surface * np.cos(phi1D_surface),
    Ysurf=R_surface * np.sin(phi1D_surface),
    Zsurf=Z_surface,
    coils_xyz=(X, Y, Z),
    fieldlines_list=fieldlines_list,
    extra_coils=extra_coils,
    show=True,
)
plot_boozer_poincare_and_modb(
    tracing_main=tracing_coils_DOFS,
    booz=b,
    vmec=vmec,
    theta1D=theta1D,
    phi1D=phi1D,
    phi_boozer=phi_Boozerplot,
    theta_boozer=theta_Boozerplot,
    modB_boozer=modB_Boozerplot,
    ncoils=ncoils,
    nfieldlines=nfieldlines,
    poincare_shifts=Poincare_plot_phi / b.nfp / 2,
    shift_surface_phi=shift_surface_plot_for_phi,
    tracing_extra=tracing_coils_phi,
    modb_path="modB_Boozerplot.png",
)
