"""Unit tests for reusable plotting and diagnostic helpers in ``essos.plot``."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from essos.constants import ONE_EV, PROTON_MASS, SPEED_OF_LIGHT
from essos.plot import (
    evaluate_boozer_surface,
    fix_matplotlib_3d,
    maxwellian_velocity_references,
    plot_boozer_coils_and_fieldlines,
    plot_boozer_poincare_and_modb,
    plot_collision_velocity_diagnostics,
    slowing_down_times,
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


def test_fix_matplotlib_3d():
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot([0.0, 2.0], [0.0, 1.0], [0.0, 0.5])
    fix_matplotlib_3d(ax)
    assert np.isclose(np.ptp(ax.get_xlim3d()), np.ptp(ax.get_ylim3d()))
    assert np.isclose(np.ptp(ax.get_xlim3d()), np.ptp(ax.get_zlim3d()))
    plt.close(fig)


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
