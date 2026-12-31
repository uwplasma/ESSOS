"""Unit tests for reusable plotting and diagnostic helpers in ``essos.plot``."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from essos.constants import ONE_EV, PROTON_MASS, SPEED_OF_LIGHT
from essos.plot import (
    benchmark_host_metadata,
    boozer_to_vmec_angles,
    plot_boozer_coils_and_fieldlines,
    scale_wout,
    cross_code_fate_agreement,
    desc_fates,
    evaluate_boozer_surface,
    fix_matplotlib_3d,
    interpolate_reference_trajectory,
    is_interactive_backend,
    maxwellian_velocity_references,
    maybe_show,
    pitch_invariant_drift,
    plot_boozer_poincare_and_modb,
    plot_collision_velocity_diagnostics,
    plot_cross_code_benchmark,
    plot_energy_error_comparison,
    plot_grouped_bars,
    plot_single_bars,
    plot_trajectory_error_comparison,
    record_benchmark_json,
    save_quantized_png,
    slowing_down_times,
    summarize_loss_record,
    tolerance_labels,
    velocity_statistics,
)


def _mock_tracing(n_particles=6, n_times=12, mass=PROTON_MASS):
    times = np.linspace(0.0, 1e-4, n_times)
    energy = np.linspace(3000.0, 1200.0, n_times)[None, :] * ONE_EV * np.ones((n_particles, 1))
    speed = np.sqrt(2.0 * energy / mass)
    vpar_over_c = 0.5 * speed / SPEED_OF_LIGHT
    vperp = np.sqrt(np.maximum(speed**2 - (vpar_over_c * SPEED_OF_LIGHT) ** 2, 0.0))

    phi = np.linspace(0.0, 2.0 * np.pi, n_times)[None, :]
    r = 1.2 + 0.05 * np.arange(n_particles)[:, None]
    trajectories = np.stack(
        [r * np.cos(phi), r * np.sin(phi), 0.1 * np.sin(phi) * np.ones((n_particles, 1)), vpar_over_c],
        axis=-1,
    )
    trajectories[0, -1, 3] = np.nan

    def poincare_plot(ax=None, show=False, shifts=None, color="b", s=0.15):
        ax.scatter([1.2, 1.3], [0.0, 0.1], color=color, s=s)

    return SimpleNamespace(
        times=times,
        trajectories=trajectories,
        particles=SimpleNamespace(mass=mass),
        energy=lambda: energy,
        v_perp=lambda: vperp,
        poincare_plot=poincare_plot,
    )


def test_maxwellian_references_and_velocity_statistics():
    refs = maxwellian_velocity_references(1000.0, PROTON_MASS)
    vth_c = np.sqrt(1000.0 * ONE_EV / PROTON_MASS) / SPEED_OF_LIGHT
    assert np.isclose(refs["vth_c"], vth_c)
    assert np.isclose(refs["v_mean"], vth_c * np.sqrt(8.0 / np.pi))
    assert np.isclose(refs["vpar_sigma"], vth_c)
    assert np.isclose(refs["pitch_sigma"], np.sqrt(4.0 / 12.0))

    tracing = _mock_tracing()
    stats = velocity_statistics(tracing)
    assert set(stats) == {"v", "vpar", "vperp", "pitch"}
    assert stats["v"].shape == (6, 12)
    assert np.isnan(stats["vpar"][0, -1])
    assert np.isnan(stats["pitch"][0, -1])
    assert np.allclose(stats["pitch"][1:, :], 0.5)


def test_slowing_down_times_handles_crossing_and_non_crossing():
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    speed = np.array(
        [
            [1.0, 0.8, 0.55, 0.4, 0.3],
            [1.0, 0.9, 0.85, 0.8, 0.75],
        ]
    )
    t_cross = slowing_down_times(times, speed, ratio=0.6)
    assert t_cross[0] == pytest.approx(2.0)
    assert np.isnan(t_cross[1])


def test_collision_velocity_diagnostics_outputs(tmp_path):
    tracing = _mock_tracing(n_particles=4, n_times=10)
    refs = maxwellian_velocity_references(1000.0, PROTON_MASS)

    # Individual moment files mode (Fixed / Adaptative examples)
    out_ind = tmp_path / "ind"
    plot_collision_velocity_diagnostics(tracing, refs, output_dir=out_ind, subset_size=10, nbins=8, seed=0)
    for name in (
        "traj.pdf",
        "statistics_v.pdf",
        "statistics_pitch.pdf",
        "statistics_vpar.pdf",
        "statistics_vperp.pdf",
        "dist_v.pdf",
        "dist_pitch.pdf",
        "dist_vpar.pdf",
        "dist_vperp.pdf",
        "dist_vperp_color.pdf",
    ):
        assert (out_ind / name).stat().st_size > 0

    # Combined grid + slowing-down histogram mode (_time example)
    out_grid = tmp_path / "grid"
    t_slow = slowing_down_times(tracing.times, velocity_statistics(tracing)["v"], ratio=0.8)
    plot_collision_velocity_diagnostics(
        tracing,
        refs,
        output_dir=out_grid,
        subset_size=3,
        nbins=8,
        seed=0,
        individual_moments=False,
        slowing_down=t_slow,
        traj_filename="traj_time.pdf",
    )
    for name in ("traj_time.pdf", "statistics.pdf", "dist_time.pdf"):
        assert (out_grid / name).stat().st_size > 0


def test_code_comparison_plotting_helpers(tmp_path):
    tols = [1e-5, 1e-7]
    labels = tolerance_labels(tols)
    assert labels == [r"tol=$10^{-5}$", r"tol=$10^{-7}$"]

    times = np.linspace(0.0, 1e-4, 20)
    ref_t = np.linspace(0.0, 1e-4, 10)
    ref_traj = np.column_stack([ref_t, 1.0 + ref_t, 2.0 * ref_t, 0.5 * ref_t, np.ones_like(ref_t)])
    interp = interpolate_reference_trajectory(ref_traj, times)
    assert interp.shape == (20, 4)
    assert np.allclose(interp[:, 0], 1.0 + times)

    essos_traj = np.stack([interp * (1.0 + 1e-4), interp * (1.0 + 2e-4)], axis=0)
    essos_err = np.full((2, 20), 1e-6)
    ref_err = [np.full(10, 2e-6), np.full(10, 2e-6)]

    energy_pdf = tmp_path / "energy.pdf"
    plot_energy_error_comparison(
        [times, times],
        [essos_err, essos_err * 0.1],
        [[ref_traj, ref_traj], [ref_traj, ref_traj]],
        [ref_err, ref_err],
        tols,
        save_path=energy_pdf,
    )
    assert energy_pdf.stat().st_size > 0

    xyz_pdf = tmp_path / "xyz.pdf"
    v_pdf = tmp_path / "v.pdf"
    avg_xyz, avg_v = plot_trajectory_error_comparison(
        [times, times],
        [essos_traj, essos_traj],
        [[ref_traj, ref_traj], [ref_traj, ref_traj]],
        tols,
        velocity_ylabel=r"Relative $v_\parallel$ Error",
        save_xyz_path=xyz_pdf,
        save_v_path=v_pdf,
    )
    assert len(avg_xyz) == 2 and len(avg_v) == 2
    assert np.all(np.asarray(avg_xyz) > 0.0)
    assert xyz_pdf.stat().st_size > 0 and v_pdf.stat().st_size > 0

    single_pdf = tmp_path / "single.pdf"
    grouped_pdf = tmp_path / "grouped.pdf"
    plot_single_bars(labels, [1e-4, 1e-6], ylabel="Error", ylim=(1e-8, 1e-2), legend_label="x,y,z", save_path=single_pdf)
    plot_grouped_bars(labels, [0.5, 1.0], [1.2, 2.5], ylabel="Time (s)", ylim=(1e-1, 1e1), save_path=grouped_pdf)
    assert single_pdf.stat().st_size > 0 and grouped_pdf.stat().st_size > 0


def test_cross_code_benchmark_plotting_and_agreement(tmp_path):
    rec = {
        "times": [0.0, 1e-4, 5e-4, 1e-3],
        "tmax": 1e-3,
        "particles": 4,
        "codes": {
            "ESSOS": {"particles": 4, "curve": [0.0, 0.25, 0.5, 0.5], "energy_error": 1e-10, "loss_times": [1e-4, 5e-4, None, None]},
            "SIMPLE": {"particles": 4, "curve": [0.0, 0.25, 0.5, 0.5], "energy_error": None, "loss_times": [1e-4, 5e-4, None, None]},
            "FIRM3D": {"particles": 4, "curve": [0.0, 0.25, 0.5, 0.5], "energy_error": 2e-9, "loss_times": [1e-4, 5e-4, None, None]},
            "DESC": {"particles": 2, "curve": [0.0, 0.5, 0.5, 0.5], "energy_error": 3e-8, "loss_times": [1e-4, None]},
        },
    }
    fates = cross_code_fate_agreement(rec)
    assert fates["ESSOS"] == pytest.approx(1.0)
    assert fates["DESC"] == pytest.approx(0.5)

    losses_png, bars_png = plot_cross_code_benchmark({"QA": rec, "anchors": {}}, tmp_path)
    assert losses_png.stat().st_size > 0
    assert bars_png.stat().st_size > 0


@pytest.mark.parametrize("extra", [False, True])
def test_boozer_surface_evaluation_and_plots(tmp_path, extra):
    booz = SimpleNamespace(
        mnboz=2,
        xm_b=np.array([0, 1]),
        xn_b=np.array([0, 0]),
        rmnc_b=np.array([[1.5], [0.3]]),
        zmns_b=np.array([[0.0], [0.3]]),
        numns_b=np.array([[0.0], [0.0]]),
        bmnc_b=np.array([[5.0], [-0.5]]),
    )
    theta1D = np.linspace(0.0, 2.0 * np.pi, 17)
    phi1D = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    varphi, theta = np.meshgrid(phi1D, theta1D)
    R, Z, nu, modB = evaluate_boozer_surface(booz, theta, varphi, radial_extension=0.1)
    assert R.shape == theta.shape
    assert np.allclose(np.hypot(R - 1.5, Z), 0.2, atol=1e-12) or np.allclose(np.hypot(R - 1.5, Z), 0.4, atol=1e-12)
    assert np.allclose(nu, 0.0)
    assert np.allclose(modB, 5.0 - 0.5 * np.cos(theta))

    vmec = SimpleNamespace(
        wout=SimpleNamespace(
            ns=5,
            xm=np.array([0, 1]),
            xn=np.array([0, 0]),
            rmnc=np.array([[1.5] * 5, np.linspace(0.0, 0.3, 5)]),
            zmns=np.array([[0.0] * 5, np.linspace(0.0, 0.3, 5)]),
        )
    )
    modb_path = tmp_path / "modB.png"
    fig_p, _ = plot_boozer_poincare_and_modb(
        tracing_main=_mock_tracing(n_particles=2, n_times=4),
        tracing_extra=_mock_tracing(n_particles=2, n_times=4) if extra else None,
        booz=booz,
        vmec=vmec,
        theta1D=theta1D,
        phi1D=phi1D,
        phi_boozer=varphi,
        theta_boozer=theta,
        modB_boozer=modB,
        ncoils=4,
        nfieldlines=3,
        poincare_shifts=np.array([0.0]),
        shift_surface_phi=0.0,
        modb_path=modb_path,
    )
    labels = fig_p.axes[0].get_legend_handles_labels()[1]
    assert ("Fieldlines (constant phi)" in labels) == extra
    assert modb_path.stat().st_size > 0
    import matplotlib.pyplot as plt

    plt.close(fig_p)


def test_fix_matplotlib_3d_save_quantized_and_maybe_show(tmp_path):
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot([0.0, 2.0], [0.0, 1.0], [0.0, 0.5])
    fix_matplotlib_3d(ax)
    assert np.isclose(np.ptp(ax.get_xlim3d()), np.ptp(ax.get_ylim3d()))
    assert np.isclose(np.ptp(ax.get_xlim3d()), np.ptp(ax.get_zlim3d()))
    png_path = tmp_path / "q.png"
    save_quantized_png(fig, png_path)
    assert png_path.stat().st_size > 0
    maybe_show()  # Agg backend: must not emit UserWarning
    plt.close(fig)


def test_is_interactive_backend_and_show_before_close_order(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    for gui_backend in ("QtAgg", "TkAgg", "MacOSX", "WebAgg"):
        assert is_interactive_backend(gui_backend) is True
    for headless_backend in ("Agg", "agg", "pdf", "svg", "ps", "cairo", "module://matplotlib_inline.backend_inline"):
        assert is_interactive_backend(headless_backend) is False

    events = []
    real_close = plt.close
    monkeypatch.setattr(plt, "get_backend", lambda: "QtAgg")
    monkeypatch.setattr(plt, "show", lambda: events.append("show"))
    monkeypatch.setattr(plt, "close", lambda arg=None: (events.append("close"), real_close(arg)))

    out_pdf = tmp_path / "show_order.pdf"
    plot_single_bars(["a", "b"], [1e-3, 1e-4], ylabel="err", save_path=out_pdf, show=True, close=True)
    assert out_pdf.stat().st_size > 0
    assert events == ["show", "close"]

    events.clear()
    plot_single_bars(["a", "b"], [1e-3, 1e-4], ylabel="err", save_path=out_pdf, show=False, close=False)
    maybe_show(close_all=True)
    assert events == ["show", "close"]

    events.clear()
    monkeypatch.setattr(plt, "get_backend", lambda: "Agg")
    plot_single_bars(["a", "b"], [1e-3, 1e-4], ylabel="err", save_path=out_pdf, show=True, close=True)
    assert events == ["close"]


def test_benchmark_diagnostic_and_record_helpers(tmp_path):
    speed = 1.0e7
    pitch0 = np.array([[0.5], [-0.3]])
    mod_b = np.array([[5.0, 5.5, 4.8], [5.0, 4.9, 5.2]])
    # Exact mu-conserving v_par: 1 - (vpar/speed)^2 = (1 - pitch0^2) * B / B0
    vpar = speed * np.sqrt(1.0 - (1.0 - pitch0**2) * mod_b / mod_b[:, :1])
    assert pitch_invariant_drift(vpar, speed, mod_b, pitch0) < 1e-14

    times = np.linspace(0.0, 1.0, 4)
    x = np.zeros((2, 4, 3))
    x[..., 0] = [[0.5, 0.8, 1.05, np.inf], [0.5, 0.6, 0.7, 0.8]]
    v = np.ones((2, 4, 1))
    loss, failed, interior = desc_fates(x, v, times, np.array([False, True]), np.array([True, False]))
    np.testing.assert_array_equal(loss, [times[2], np.inf])
    np.testing.assert_array_equal(failed, [False, False])
    np.testing.assert_array_equal(interior.sum(axis=1), [2, 4])

    entry = summarize_loss_record(loss, 1.25, 1e-10, "Dopri8", times)
    assert entry["loss_fraction"] == pytest.approx(0.5)
    assert entry["particles"] == 2
    assert entry["loss_times"] == [pytest.approx(times[2]), None]

    rec_file = tmp_path / "bench.json"
    record_benchmark_json(rec_file, "QA", {"host": benchmark_host_metadata(4), "codes": {"ESSOS": entry}})
    assert rec_file.exists()


def test_benchmark_worker_runs_without_essos_or_jax():
    import os
    import subprocess
    import sys
    from pathlib import Path

    bench_path = Path(__file__).resolve().parents[1] / "examples" / "cross_code_benchmark" / "benchmark.py"
    code = f"""
import importlib.util, os, sys
import numpy as np

class _BlockEssosAndJax:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in ("essos", "jax"):
            raise ModuleNotFoundError(f"blocked {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockEssosAndJax())
os.environ["BENCHMARK_WORKER"] = "library"
spec = importlib.util.spec_from_file_location("standalone_benchmark", {str(bench_path)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

assert "essos" not in sys.modules
assert "jax" not in sys.modules
assert mod._pitch_drift(np.array([[0.5, 0.5]]), 1.0, np.array([[1.0, 1.0]]), np.array([[0.5]])) < 1e-14
loss, failed, inside = mod._desc_fates(
    np.zeros((1, 2, 3)), np.ones((1, 2, 1)), np.array([0.0, 1.0]), np.array([True]), np.array([False])
)
assert np.isinf(loss[0]) and not failed[0] and inside.all()
"""
    env = dict(os.environ)
    env.pop("BENCHMARK_WORKER", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=60)


def test_benchmark_firm3d_initializes_mpi4py_before_firm3d():
    import os
    import subprocess
    import sys
    from pathlib import Path

    bench_path = Path(__file__).resolve().parents[1] / "examples" / "cross_code_benchmark" / "benchmark.py"
    code = f"""
import importlib.abc, importlib.machinery, importlib.util, os, sys, types

order = []

class _StubLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        name = module.__name__
        order.append(name)
        if name == "mpi4py":
            module.MPI = types.SimpleNamespace(COMM_WORLD="comm")
        elif name == "firm3d.field.boozermagneticfield":
            assert "mpi4py" in order, f"mpi4py must load before firm3d, got {{order}}"
            class _Field:
                @classmethod
                def from_booz_xform(cls, *args, **kwargs):
                    return "stub_field"
            module.InterpolatedBoozerField = _Field
        elif name == "firm3d.field.tracing":
            assert "mpi4py" in order, f"mpi4py must load before firm3d, got {{order}}"
            module.MaxToroidalFluxStoppingCriterion = object
            module.trace_particles_boozer = object

class _StubFinder(importlib.abc.MetaPathFinder):
    _PACKAGES = {{"mpi4py", "firm3d", "firm3d.field"}}
    _MODULES = {{"mpi4py", "firm3d", "firm3d.field", "firm3d.field.boozermagneticfield", "firm3d.field.tracing"}}
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in ("essos", "jax"):
            raise ModuleNotFoundError(f"blocked {{fullname}}")
        if fullname in self._MODULES:
            return importlib.machinery.ModuleSpec(
                fullname, _StubLoader(), is_package=fullname in self._PACKAGES
            )
        return None

sys.meta_path.insert(0, _StubFinder())
os.environ["BENCHMARK_WORKER"] = "library"
spec = importlib.util.spec_from_file_location("standalone_benchmark", {str(bench_path)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._boozer_field("firm3d")
assert order.index("mpi4py") < order.index("firm3d.field.boozermagneticfield"), order
assert mod._FIELD["field"] == "stub_field"
assert "essos" not in sys.modules and "jax" not in sys.modules
"""
    env = dict(os.environ)
    env.pop("BENCHMARK_WORKER", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=60)


def test_boozer_coil_and_fieldline_coordinates(monkeypatch):
    go = pytest.importorskip("plotly.graph_objects")
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    xyz = np.arange(18).reshape(3, 3, 2)
    trajectory = xyz[:, :, 0].T
    fig = plot_boozer_coils_and_fieldlines(
        Xsurf=xyz[0], Ysurf=xyz[1], Zsurf=xyz[2], coils_xyz=xyz,
        extra_coils=[(xyz + 1, "green", 2, "fitted")],
        fieldlines_list=[([trajectory], "blue", "trace")],
    )
    assert shown == [fig]
    assert [trace.type for trace in fig.data] == ["surface"] + ["scatter3d"] * 5
    np.testing.assert_array_equal(fig.data[2].x, xyz[0, :, 1])
    np.testing.assert_array_equal(fig.data[3].y, xyz[1, :, 0] + 1)
    np.testing.assert_array_equal(fig.data[-1].z, trajectory[:, 2])


def test_scale_wout_and_invert_boozer_angles(tmp_path):
    import netCDF4

    source, ref, scaled = (tmp_path / name for name in ("source.nc", "ref.nc", "scaled.nc"))
    for path, radius, field in [(source, 1, 2), (ref, 2, 6)]:
        with netCDF4.Dataset(path, "w") as ds:
            ds.createVariable("Aminor_p", "f8")[:] = radius
            ds.createVariable("volavgB", "f8")[:] = field
    with netCDF4.Dataset(source, "a") as ds:
        ds.createDimension("radius", 3)
        ds.createDimension("mode", 1)
        ds.createVariable("phi", "f8", ("radius",))[:] = [0, 1, 2]
        ds.createVariable("phipf", "f8", ("radius",))[:] = 2
        ds.createVariable("iotaf", "f8", ("radius",))[:] = [0, 0.5, 1]
        ds.createVariable("xm", "i4", ("mode",))[:] = 1
        ds.createVariable("xn", "i4", ("mode",))[:] = 0
        ds.createVariable("lmns", "f8", ("radius", "mode"))[:] = [[0], [0.1], [0.2]]

    scale_wout(source, scaled, ref)
    with netCDF4.Dataset(scaled) as ds:
        np.testing.assert_allclose(ds["phi"][:], [0, 12, 24])
        np.testing.assert_allclose(ds["chi"][:], [0, 3, 12])
        np.testing.assert_allclose(ds["chipf"][:], [0, 12, 24])
    with netCDF4.Dataset(source) as ds:
        assert "chi" not in ds.variables
    bx = SimpleNamespace(xm_b=[1], xn_b=[0], numns_b=[[0.2]], iota=[0.5])
    t, z = np.array([0.3, 0.8]), np.array([0.1, 0.4])
    theta, phi = boozer_to_vmec_angles(scaled, bx, 0, 0.25, t, z)
    np.testing.assert_allclose(phi, z - 0.2 * np.sin(t))
    np.testing.assert_allclose(theta + 0.1 * np.sin(theta), t - 0.1 * np.sin(t))


def test_example_decks_resolve_relative_to_script(monkeypatch, tmp_path):
    from pathlib import Path

    from essos._example_inputs import read_example_inputs

    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.chdir(tmp_path)
    for name in ("coils", "losses"):
        assert read_example_inputs(examples / f"comparisons_simsopt/{name}.py")["n_segments"] == 100
    for name in ("field_lines", "full_orbit", "guiding_center"):
        deck = read_example_inputs(examples / f"comparisons_simsopt/{name}.py")
        assert deck["trace_tolerance_array"] == [1e-5, 1e-7, 1e-9, 1e-11, 1e-13]
    assert read_example_inputs(examples / "comparisons_simsopt/surfaces.py")["ntheta"] == 36
    assert read_example_inputs(examples / "simple_examples/coils_from_BOOZ_XFORM.py")["current_on_each_coil"] == 2e8
    collision = examples / "particle_tracing_collisions"
    for method, dt in [("Adaptative", 1e-14), ("Fixed", 1e-8)]:
        assert read_example_inputs(collision / f"statistics_collisions_velocity_distributions_mu_{method}.py")["dt"] == dt
    assert read_example_inputs(collision / "statistics_collisions_velocity_distributions_mu_time.py")["nparticles"] == 100


@pytest.mark.parametrize("velocity", [None, "Relative velocity error"])
def test_trajectory_errors_for_field_lines_and_full_orbits(velocity):
    times = np.linspace(0, 1, 5)
    state = np.ones((5, 3 if velocity is None else 6))
    reference = np.column_stack((times, state))
    position, speed = plot_trajectory_error_comparison(
        [times], [[state * 1.1]], [[reference]], [1e-5], velocity_ylabel=velocity, show=True,
    )
    assert position == pytest.approx([0.1])
    assert speed == pytest.approx([] if velocity is None else [0.1])
