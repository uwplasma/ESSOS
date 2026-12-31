"""Compare ESSOS and SIMSOPT coil curvature, length and separation losses for several stellarators."""
import os
from time import perf_counter as time

import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import block_until_ready
from simsopt import load
from simsopt.configs import get_giuliani_data, get_hsx_data, get_ncsx_data, get_w7x_data
from simsopt.field import coils_via_symmetries
from simsopt.geo import (
    CurveCurveDistance,
    CurveLength,
    CurveXYZFourier,
    LpCurveCurvature,
)

from essos._example_inputs import read_example_inputs
from essos.coils import Coils
from essos.objective_functions import (
    compute_candidates,
    loss_coil_curvature,
    loss_coil_length,
    loss_coil_separation,
)
from essos.plot import plot_grouped_bars, plot_single_bars

settings = read_example_inputs(__file__)
n_segments = settings["n_segments"]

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
        coils_simsopt = load(curves_stel).coils
        coils_essos = Coils.from_simsopt(curves_stel, nfp)
    else:
        coils_simsopt = coils_via_symmetries(curves_stel, currents_stel, nfp, True)
        coils_essos = Coils.from_simsopt(coils_simsopt, nfp)

    currents_simsopt = [c.current for c in coils_simsopt]
    base_coils_simsopt = coils_simsopt[: int(len(coils_simsopt) / 2 / nfp)]
    coils_essos.n_segments = n_segments
    base_curves_simsopt = []
    for coil in base_coils_simsopt:
        new_curve = CurveXYZFourier(n_segments, coil.curve.order)
        new_curve.x = coil.curve.x
        base_curves_simsopt.append(new_curve)
    coils_simsopt = coils_via_symmetries(base_curves_simsopt, currents_simsopt[: len(base_coils_simsopt)], nfp, True)
    curves_simsopt = [c.curve for c in coils_simsopt]

    # Warm up compilation
    _ = [LpCurveCurvature(c, p=2, threshold=0).J() for c in curves_simsopt]
    loss_coil_curvature(coils_essos, 0)
    _ = [CurveLength(c).J() for c in curves_simsopt]
    loss_coil_length(coils_essos, 10)
    CurveCurveDistance(curves_simsopt, 0.5).J()
    loss_coil_separation(coils_essos, 0.5)

    def _timed_loss(simsopt_fn, essos_fn):
        t0 = time()
        s_val = block_until_ready(simsopt_fn())
        t_s = time() - t0
        t0 = time()
        e_val = block_until_ready(essos_fn())
        t_e = time() - t0
        rel = float(jnp.linalg.norm(e_val - s_val) / jnp.linalg.norm(s_val))
        return s_val, e_val, rel or float(jnp.finfo(jnp.float64).eps), t_e, t_s

    _, _, curv_err, t_curv_e, t_curv_s = _timed_loss(
        lambda cs=curves_simsopt: 2 * sum(LpCurveCurvature(c, p=2, threshold=0).J() for c in cs),
        lambda ce=coils_essos: jnp.sum(loss_coil_curvature(ce, 0)),
    )
    l_s, l_e, len_err, t_len_e, t_len_s = _timed_loss(
        lambda cs=curves_simsopt: sum((CurveLength(c).J() / 10 - 1) ** 2 for c in cs),
        lambda ce=coils_essos: jnp.sum(loss_coil_length(ce, 10)),
    )
    sep_s, sep_e, sep_err, t_sep_e, t_sep_s = _timed_loss(
        lambda cs=curves_simsopt: CurveCurveDistance(cs, 0.5).J(),
        lambda ce=coils_essos: loss_coil_separation(ce, 0.5),
    )
    _ = loss_coil_separation(coils_essos, 0.5, candidates=compute_candidates(coils_essos, 0.5))

    print(f"Length loss SIMSOPT: {l_s}, ESSOS: {l_e} (rel err {len_err:.2e})")
    print(f"Curvature rel err: {curv_err:.2e}")
    print(f"Separation loss SIMSOPT: {sep_s}, ESSOS: {sep_e} (rel err {sep_err:.2e})")

    labels = [r"$L_\ell$", r"$L_\kappa$", r"$L_\text{sep}$"]
    plot_single_bars(
        labels,
        [abs(len_err), abs(curv_err), abs(sep_err)],
        ylabel="Relative error",
        ylim=(1e-16, 1e-1),
        transparent=True,
        save_path=os.path.join(output_dir, f"comparisons_losses_error_{name}.pdf"),
    )
    plot_grouped_bars(
        labels,
        [t_len_e, t_curv_e, t_sep_e],
        [t_len_s, t_curv_s, t_sep_s],
        ylabel="Computation time (s)",
        ylim=(1e-4, 1e0),
        transparent=True,
        legend_fontsize=12,
        save_path=os.path.join(output_dir, f"comparisons_losses_time_{name}.pdf"),
    )
