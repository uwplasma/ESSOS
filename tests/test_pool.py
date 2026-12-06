import os
import subprocess
import sys

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos import pool
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.constants import ONE_EV
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart
from essos.surfaces import SurfaceClassifier, SurfaceRZFourier

TIMES = jnp.linspace(0.0, 2.0, 5)


def trace(rhs, y0, values=lambda t, y: jnp.ones(1)):
    return pool.trace(rhs, jnp.asarray(y0), TIMES, 1e-3, 1e-10, 1e-10, values)


def test_gyration_in_a_uniform_field_is_the_closed_form():
    omega = 3.0
    y0 = jnp.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.5, 2.0]])
    ys, t_end, _, hit, failed = trace(lambda t, y: jnp.array([y[2], y[3], omega * y[3], -omega * y[2]]), y0)
    c, s = jnp.cos(omega * TIMES), jnp.sin(omega * TIMES)
    for row, (vx, vy) in zip(ys, y0[:, 2:]):
        exact = jnp.stack([(vx * s + vy * (1 - c)) / omega, (vy * s - vx * (1 - c)) / omega,
                           vx * c + vy * s, vy * c - vx * s], -1)
        np.testing.assert_allclose(row, exact, atol=1e-8)
    assert np.all(t_end == 2.0) and not hit.any() and not failed.any()


def test_a_blow_up_fails_alone_and_a_crossing_is_found_in_time():
    # dy/dt = -y with y(0) = 1 or 2, and dy/dt = y^2 with y(0) = 1, which blows up at t = 1; the state is (y, c)
    # with c = 1 for the blow-up. Orbits end at y = 1/2: t = ln 2 and ln 4.
    y0 = jnp.array([[1.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    rhs = lambda t, y: jnp.array([y[1] * y[0] ** 2 - (1 - y[1]) * y[0], 0.0])
    ys, t_end, _, hit, failed = trace(rhs, y0, lambda t, y: y[:1] - 0.5)
    assert failed.tolist() == [False, True, False] and hit[:, 0].tolist() == [True, False, True]
    np.testing.assert_allclose(np.asarray(t_end)[[0, 2]], np.log([2.0, 4.0]), rtol=1e-7)
    assert abs(t_end[1] - 1.0) < 1e-6
    assert np.isinf(ys[0, -1]).all() and ys[0, 1, 0] == pytest.approx(np.exp(-0.5), rel=1e-8)  # saves stop at the end
    ys, t_end, y_end, _, failed = trace(rhs, y0[:1])
    assert t_end[0] == 2.0 and y_end[0, 0] == pytest.approx(np.exp(-2.0), rel=1e-8)


def _small_coils():
    curves = CreateEquallySpacedCurves(n_curves=2, order=1, R=1.0, r=0.4, n_segments=24, nfp=2, stellsym=True)
    return Coils(curves=curves, currents=jnp.array([1e6, 1e6]))


def _tracing(coils, n=6, **kwargs):
    R0 = jnp.linspace(0.9, 1.1, n)
    particles = Particles(initial_xyz=jnp.array([R0, 0 * R0, 0 * R0]).T, initial_vparallel_over_v=jnp.linspace(-0.9, 0.9, n),
                          energy=1e5 * ONE_EV)
    surface = SurfaceRZFourier(jnp.array([1.0, 0.1]), jnp.array([0.0, 0.1]), 2, 1, 0, ntheta=24, nphi=24)
    return Tracing(field=BiotSavart(coils), model="GuidingCenterAdaptative", particles=particles, maxtime=2e-6,
                   times_to_trace=9, boundary=SurfaceClassifier(surface, h=0.05), progress=False, **kwargs)


def test_coil_orbits_agree_with_the_diffrax_path_in_saves_loss_times_and_failures():
    pooled, diffrax_path = _tracing(_small_coils()), _tracing(_small_coils(), solver=diffrax.Dopri8())
    a, b = np.asarray(pooled.trajectories), np.asarray(diffrax_path.trajectories)
    assert (np.isfinite(a) == np.isfinite(b)).all() and np.isfinite(a).any(axis=(1, 2)).all()
    finite = np.isfinite(a)
    np.testing.assert_allclose(a[finite], b[finite], rtol=1e-6, atol=1e-7)
    lost = np.asarray(pooled.lost_times) >= 0
    assert 0 < lost.sum() < len(lost) and (lost == (np.asarray(diffrax_path.lost_times) >= 0)).all()
    np.testing.assert_allclose(np.asarray(pooled.lost_times)[lost], np.asarray(diffrax_path.lost_times)[lost], rtol=1e-3)
    assert (np.asarray(pooled.failed) == np.asarray(diffrax_path.failed)).all()


def test_gradient_through_tracing_keeps_the_differentiable_path_and_matches_finite_differences():
    def end_radius(scale):
        coils = _small_coils()
        coils = Coils(curves=coils.curves, currents=scale * coils.currents)
        x = Tracing(field=BiotSavart(coils), model="GuidingCenterAdaptative", times_to_trace=3, maxtime=1e-6, progress=False,
                    particles=Particles(initial_xyz=jnp.array([[0.95, 0.0, 0.0], [1.05, 0.0, 0.0]]), energy=1e5 * ONE_EV),
                    rtol=1e-10, atol=1e-10).trajectories[:, -1, :3]
        return jnp.sum(jnp.hypot(x[:, 0], x[:, 1]) + x[:, 2])

    gradient = jax.grad(end_radius)(1.0)  # traced: Diffrax
    step = 1e-4
    central = float((end_radius(1 + step) - end_radius(1 - step)) / (2 * step))  # pool
    assert float(gradient) == pytest.approx(central, rel=1e-5)


POOLS_ON_TWO_DEVICES = """
import jax, jax.numpy as jnp, numpy as np
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart
from tests.test_pool import _small_coils, _tracing
assert len(jax.devices()) == 2
one = _tracing(_small_coils(), n=5, devices=jax.devices()[:1]).trajectories  # 5 orbits do not divide over 2 devices
two = _tracing(_small_coils(), n=5).trajectories
np.testing.assert_allclose(two, one, rtol=1e-6, atol=1e-6)  # a pool follows its orbit up to rounding in its lanes
print("ok")
"""


def test_one_pool_per_device_gives_the_orbits_of_one_device():
    env = os.environ | {"ESSOS_CPU_DEVICES": "2", "JAX_PLATFORMS": "cpu"}
    env.pop("XLA_FLAGS", None)
    out = subprocess.run([sys.executable, "-c", POOLS_ON_TWO_DEVICES], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0 and out.stdout.split()[-1] == "ok", out.stderr[-2000:]
