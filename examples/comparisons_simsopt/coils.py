"""Compare ESSOS and SIMSOPT coil geometry and Biot-Savart fields for several stellarators, in error and run time.

A related case for the command line: ``essos ../input_files/poincare_coils.toml``.
"""
import os
from time import time

import jax.numpy as jnp
import matplotlib.pyplot as plt
from _comparison_plots import plot_grouped_bars, plot_single_bars
from jax import block_until_ready
from simsopt import load
from simsopt.configs import get_giuliani_data, get_hsx_data, get_ncsx_data, get_w7x_data
from simsopt.field import BiotSavart as BiotSavart_simsopt
from simsopt.field import coils_via_symmetries
from simsopt.geo import CurveXYZFourier

from essos.coils import Coils, Curves
from essos.fields import BiotSavart as BiotSavart_essos

n_segments = 100

plt.rcParams.update({"font.size": 18})

output_dir = os.path.join(os.path.dirname(__file__), "../output")
os.makedirs(output_dir, exist_ok=True)

LandremanPaulQA_json_file = os.path.join(
    os.path.dirname(__file__), "../../examples/", "input_files", "SIMSOPT_biot_savart_LandremanPaulQA.json"
)
configs = [
    (3, *get_ncsx_data(), "NCSX"),
    (2, LandremanPaulQA_json_file, None, "QA(json)"),
    (5, *get_w7x_data(), "W7-X"),
    (4, *get_hsx_data(), "HSX"),
    (2, *get_giuliani_data(), "Giuliani"),
]

print(f"Output being saved to {output_dir}")
print(f"SIMSOPT LandremanPaulQA json file location: {LandremanPaulQA_json_file}")
for nfp, curves_stel, currents_stel, name in configs:
    print(f" Running {name} and saving to output directory...")
    if currents_stel is None:
        field_simsopt = load(curves_stel)
        coils_simsopt = field_simsopt.coils
        coils_essos = Coils.from_simsopt(curves_stel, nfp)
        curves_essos = Curves.from_simsopt(curves_stel, nfp)
    else:
        coils_simsopt = coils_via_symmetries(curves_stel, currents_stel, nfp, True)
        coils_essos = Coils.from_simsopt(coils_simsopt, nfp)
        curves_essos = Curves.from_simsopt([c.curve for c in coils_simsopt], nfp)

    currents_simsopt = [c.current for c in coils_simsopt]
    base_coils_simsopt = coils_simsopt[: int(len(coils_simsopt) / 2 / nfp)]
    R = jnp.mean(
        jnp.array(
            [
                jnp.hypot(
                    coil.curve.x[coil.curve.local_dof_names.index("xc(0)")],
                    coil.curve.x[coil.curve.local_dof_names.index("yc(0)")],
                )
                for coil in base_coils_simsopt
            ]
        )
    )
    positions = jnp.array(((R + 0.01, R, R), (R, R + 0.01, R - 0.01), (0.05, 0.06, 0.07)))

    coils_essos.n_segments = n_segments
    base_curves_simsopt = []
    for coil in base_coils_simsopt:
        new_curve = CurveXYZFourier(n_segments, coil.curve.order)
        new_curve.x = coil.curve.x
        base_curves_simsopt.append(new_curve)
    coils_simsopt = coils_via_symmetries(base_curves_simsopt, currents_simsopt[: len(base_coils_simsopt)], nfp, True)
    curves_simsopt = [c.curve for c in coils_simsopt]

    # Warm up compilation and caches
    for curve in curves_simsopt:
        curve.gamma()
        curve.gammadash()
        curve.gammadashdash()
    _ = (coils_essos.gamma, coils_essos.gamma_dash, coils_essos.gamma_dashdash, coils_essos.curvature)
    coils_essos.reset_cache()

    def _timed_pair(simsopt_fn, essos_fn):
        t0 = time()
        s_val = block_until_ready(simsopt_fn())
        t_s = time() - t0
        t0 = time()
        e_val = block_until_ready(essos_fn())
        t_e = time() - t0
        return float(jnp.linalg.norm(e_val - s_val)), t_e, t_s

    gamma_err, t_gamma_e, t_gamma_s = _timed_pair(
        lambda cs=curves_simsopt: jnp.array([c.gamma() for c in cs]),
        lambda ce=coils_essos: jnp.array(ce.gamma),
    )
    gammadash_err, t_gd_e, t_gd_s = _timed_pair(
        lambda cs=curves_simsopt: jnp.array([c.gammadash() for c in cs]),
        lambda ce=coils_essos: jnp.array(ce.gamma_dash),
    )
    gammadashdash_err, t_gdd_e, t_gdd_s = _timed_pair(
        lambda cs=curves_simsopt: jnp.array([c.gammadashdash() for c in cs]),
        lambda ce=coils_essos: jnp.array(ce.gamma_dashdash),
    )
    curv_err, t_curv_e, t_curv_s = _timed_pair(
        lambda cs=curves_simsopt: jnp.array([c.kappa() for c in cs]),
        lambda ce=coils_essos: jnp.array(ce.curvature),
    )

    field_essos = BiotSavart_essos(coils_essos)
    field_simsopt = BiotSavart_simsopt(coils_simsopt)
    t_B_e = t_B_s = B_err = t_dB_e = t_dB_s = dB_err = 0.0
    for position in positions:
        field_essos.B(position)
        t0 = time()
        res_e = field_essos.B(position)
        t_B_e += time() - t0

        field_simsopt.set_points(jnp.array([position]))
        field_simsopt.B()
        t0 = time()
        field_simsopt.set_points(jnp.array([position]))
        res_s = field_simsopt.B()
        t_B_s += time() - t0
        B_err += float(jnp.abs(jnp.linalg.norm(res_e) - jnp.linalg.norm(jnp.array(res_s))))

        field_essos.dB_by_dX(position)
        t0 = time()
        res_de = field_essos.dB_by_dX(position)
        t_dB_e += time() - t0

        field_simsopt.set_points(jnp.array([position]))
        field_simsopt.dB_by_dX()
        t0 = time()
        field_simsopt.set_points(jnp.array([position]))
        res_ds = field_simsopt.dB_by_dX()
        t_dB_s += time() - t0
        dB_err += float(jnp.abs(jnp.linalg.norm(res_de) - jnp.linalg.norm(jnp.array(res_ds))))

    labels = [r"$B$", r"$B'$", r"$\Gamma$", r"$\Gamma'$", r"$\Gamma''$", r"$\kappa$"]
    single_figure = plot_single_bars(
        labels,
        [abs(B_err), abs(dB_err), abs(gamma_err), abs(gammadash_err), abs(gammadashdash_err), abs(curv_err)],
        ylabel="Absolute error",
        ylim=(1e-17, 1e-12),
        transparent=True,
        save_path=os.path.join(output_dir, f"comparisons_coils_error_{name}.pdf"),
    )
    grouped_figure = plot_grouped_bars(
        labels,
        [t_B_e, t_dB_e, t_gamma_e, t_gd_e, t_gdd_e, t_curv_e],
        [t_B_s, t_dB_s, t_gamma_s, t_gd_s, t_gdd_s, t_curv_s],
        ylabel="Computation time (s)",
        ylim=(1e-5, 1e-1),
        transparent=True,
        legend_fontsize=12,
        save_path=os.path.join(output_dir, f"comparisons_coils_time_{name}.pdf"),
    )
    plt.close(single_figure)
    plt.close(grouped_figure)
