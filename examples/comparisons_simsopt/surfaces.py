"""Compare ESSOS and SIMSOPT VMEC surface geometry, B.n and squared flux for a set of coils, in error and run time."""
import os
from time import perf_counter as time

import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import block_until_ready
from simsopt.field import BiotSavart as BiotSavart_simsopt
from simsopt.geo import SurfaceRZFourier as SurfaceRZFourier_SIMSOPT
from simsopt.objectives import SquaredFlux as SquaredFlux_SIMSOPT

from essos._example_inputs import read_example_inputs
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart, Vmec
from essos.plot import maybe_show, plot_grouped_bars, plot_single_bars
from essos.surfaces import B_on_surface
from essos.surfaces import SquaredFlux as SquaredFlux_ESSOS
from essos.surfaces import SurfaceRZFourier as SurfaceRZFourier_ESSOS

# Parameters
settings = read_example_inputs(__file__)
order_Fourier_series_coils = settings["order_Fourier_series_coils"]
number_coil_points = settings["number_coil_points"]
number_coils_per_half_field_period = settings["number_coils_per_half_field_period"]
ntheta = settings["ntheta"]
nphi = settings["nphi"]
current_on_each_coil = settings["current_on_each_coil"]
definition = settings["definition"]

plt.rcParams.update({"font.size": 18})

output_dir = os.path.join(os.path.dirname(__file__), "../output")
os.makedirs(output_dir, exist_ok=True)

vmec_file = os.path.join(
    os.path.dirname(__file__), "../../examples", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
)
vmec = Vmec(vmec_file, ntheta=ntheta, nphi=nphi, close=False)

curves_essos = CreateEquallySpacedCurves(
    n_curves=number_coils_per_half_field_period,
    order=order_Fourier_series_coils,
    R=vmec.r_axis,
    r=vmec.r_axis / 1.5,
    n_segments=number_coil_points,
    nfp=vmec.nfp,
    stellsym=True,
)
coils_essos = Coils(curves=curves_essos, currents=[current_on_each_coil] * number_coils_per_half_field_period)
field_essos = BiotSavart(coils_essos)
surface_essos = SurfaceRZFourier_ESSOS.from_vmec(vmec, ntheta=ntheta, nphi=nphi, close=False)

field_simsopt = BiotSavart_simsopt(coils_essos.to_simsopt())
surface_simsopt = SurfaceRZFourier_SIMSOPT.from_wout(vmec_file, range="full torus", nphi=nphi, ntheta=ntheta)
field_simsopt.set_points(surface_simsopt.gamma().reshape((-1, 3)))

# Warm up compilation
surface_simsopt.gamma()
surface_simsopt.gammadash1()
surface_simsopt.gammadash2()
surface_simsopt.unitnormal()
field_simsopt.B()
SquaredFlux_SIMSOPT(surface_simsopt, field_simsopt).J()
block_until_ready(surface_essos.gamma)


def _compare(name, essos_fn, simsopt_fn):
    t0 = time()
    e_val = block_until_ready(essos_fn())
    t_e = time() - t0
    t0 = time()
    s_val = block_until_ready(simsopt_fn())
    t_s = time() - t0
    err = float(jnp.sum(jnp.abs(s_val - e_val)))
    print(f"{name}: abs error = {err:.3e}")
    return err, t_e, t_s


gamma_err, t_gamma_e, t_gamma_s = _compare("Gamma", lambda: surface_essos.gamma, surface_simsopt.gamma)
gd_theta_err, t_gdt_e, t_gdt_s = _compare(
    "Gamma dash theta", lambda: surface_essos.gammadash_theta, surface_simsopt.gammadash2
)
gd_phi_err, t_gdp_e, t_gdp_s = _compare(
    "Gamma dash phi", lambda: surface_essos.gammadash_phi, surface_simsopt.gammadash1
)
unorm_err, t_unorm_e, t_unorm_s = _compare("Unit normal", lambda: surface_essos.unitnormal, surface_simsopt.unitnormal)
_compare(
    "B on surface",
    lambda: B_on_surface(surface_essos, field_essos),
    lambda: field_simsopt.B().reshape((nphi, ntheta, 3)),
)
sf_err, t_sf_e, t_sf_s = _compare(
    f"Squared flux ({definition})",
    lambda: SquaredFlux_ESSOS(surface_essos, field_essos, definition=definition),
    lambda: SquaredFlux_SIMSOPT(surface_simsopt, field_simsopt, definition=definition).J(),
)

labels = [r"$\Gamma$", r"$\Gamma'_\theta$", r"$\Gamma'_\phi$", r"$\mathbf{n}$", r"$L_\text{flux}$"]
plot_single_bars(
    labels,
    [gamma_err, gd_theta_err, gd_phi_err, unorm_err, sf_err],
    ylabel="Absolute error",
    ylim=(1e-14, 1e-10),
    transparent=True,
    save_path=os.path.join(output_dir, "comparisons_surfaces_error.pdf"),
    close=False,
)
plot_grouped_bars(
    labels,
    [t_gamma_e, t_gdt_e, t_gdp_e, t_unorm_e, t_sf_e],
    [t_gamma_s, t_gdt_s, t_gdp_s, t_unorm_s, t_sf_s],
    ylabel="Computation time (s)",
    ylim=(1e-7, 1e-1),
    transparent=True,
    legend_fontsize=12,
    save_path=os.path.join(output_dir, "comparisons_surfaces_time.pdf"),
    close=False,
)
maybe_show(close_all=True)
