import os
import subprocess
import sys
from types import SimpleNamespace

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos import pool
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.constants import ONE_EV
from essos.dynamics import LevelsetStoppingCriterion, Particles, Tracing
from essos.fields import BiotSavart
from essos.surfaces import SurfaceClassifier, SurfaceRZFourier

TIMES = jnp.linspace(0.0, 2.0, 5)


def trace(rhs, y0, values=lambda t, y: jnp.ones(1)):
    return pool.trace(rhs, jnp.asarray(y0), TIMES, 1e-3, 1e-10, 1e-10, values, tmax=2.0)


def test_gyration_in_a_uniform_field_is_the_closed_form():
    omega = 3.0
    y0 = jnp.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.5, 2.0]])
    ys, t_end, _, hit, failed, _ = trace(lambda t, y: jnp.array([y[2], y[3], omega * y[3], -omega * y[2]]), y0)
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
    ys, t_end, _, hit, failed, _ = trace(rhs, y0, lambda t, y: y[:1] - 0.5)
    assert failed.tolist() == [False, True, False] and hit[:, 0].tolist() == [True, False, True]
    np.testing.assert_allclose(np.asarray(t_end)[[0, 2]], np.log([2.0, 4.0]), rtol=1e-7)
    assert abs(t_end[1] - 1.0) < 1e-6
    assert np.isinf(ys[0, -1]).all() and ys[0, 1, 0] == pytest.approx(np.exp(-0.5), rel=1e-8)  # saves stop at the end
    ys, t_end, y_end, _, failed, _ = trace(rhs, y0[:1])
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


class _ConstantField:
    def B_contravariant(self, point):
        return jnp.array([1.0, 0.0, 0.0], dtype=point.dtype)

    def to_xyz(self, point):
        return point


def _field_line(**kwargs):
    options = dict(initial_conditions=jnp.zeros((1, 3)), maxtime=1.0, timestep=0.2, times_to_trace=11,
                   devices=jax.devices()[:1], progress=False)
    return Tracing(field=_ConstantField(), model="FieldLineAdaptative", **(options | kwargs))


@pytest.mark.parametrize("state_dtype", [jnp.float32, jnp.int32])
def test_adaptive_tracing_preserves_diffrax_precision_for_nondefault_inputs(state_dtype):
    options = dict(initial_conditions=jnp.zeros((3, 3), state_dtype), particle_batch_size=2)
    result = _field_line(**options)
    reference = _field_line(solver=diffrax.Dopri8(), **options)
    assert result.trajectories.dtype == reference.trajectories.dtype
    np.testing.assert_allclose(result.trajectories, reference.trajectories)


def test_one_save_preserves_the_integration_horizon():
    result = _field_line(times_to_trace=1)
    np.testing.assert_array_equal(result.trajectories, np.zeros((1, 1, 3)))
    np.testing.assert_allclose(result._end_times, [1.0])
    np.testing.assert_allclose(result._end_states, [[1.0, 0.0, 0.0]])
    assert not result.failed.any()


@pytest.mark.parametrize(("parameter", "expected"), [("maxtime", 1.0), ("timestep", 0.0), ("rtol", 0.0),
                                                     ("atol", 0.0), ("threshold", 1.0)])
def test_reverse_mode_with_only_solve_configuration_traced(parameter, expected):
    def end(value):
        options = ({"stopping_criteria": lambda t, y, args, **kwargs: y[0] - value}
                   if parameter == "threshold" else {parameter: value})
        return _field_line(**({"timestep": 0.05} | options))._end_states[0, 0]

    assert jax.grad(end)(0.2) == pytest.approx(expected, abs=1e-10)


def test_reverse_mode_with_a_traced_surface_boundary():
    class UniformCoils(BiotSavart):
        def B_contravariant(self, point):
            return jnp.array([1.0, 0.0, 0.0])

        def to_xyz(self, point):
            return point

    field = UniformCoils(_small_coils())
    initial = jnp.array([[1.0, 0.0, 0.0]])
    rc, zs = jnp.array([1.0, 0.12]), jnp.array([0.0, 0.12])

    def end(scale):
        surface = SurfaceRZFourier(scale * rc, scale * zs, 2, 1, 0, ntheta=24, nphi=24)
        result = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=initial,
                         boundary=SurfaceClassifier(surface, h=0.047), times_to_trace=5, maxtime=1.0,
                         timestep=0.02, progress=False, devices=jax.devices()[:1])
        return result._end_states[0, 0]

    # The outgoing ray crosses at the outer cylindrical radius, scale * (1 + 0.12).
    value, slope = jax.value_and_grad(end)(1.0)
    np.testing.assert_allclose([value, slope], [1.12, 1.12], atol=1e-10)


def test_competing_real_events_keep_the_first_listed_priority():
    farther = lambda t, y, args, **kwargs: y[0] - 0.70
    nearer = lambda t, y, args, **kwargs: y[0] - 0.37
    for criteria, expected in [((farther, nearer), 0.70), ((nearer, farther), 0.37)]:
        result = _field_line(stopping_criteria=criteria)
        assert [flag.tolist() for flag in result.event_mask] == [[True], [False]]
        assert result._end_times[0] == pytest.approx(expected, abs=1e-10)


def test_cuda_memory_query_does_not_assume_numeric_device_order(monkeypatch):
    stdout = "00000000:81:00.0, GPU-large, 12000\n00000000:01:00.0, GPU-small, 6000\n"
    monkeypatch.setattr(pool.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=stdout))
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert pool._cuda_free_bytes() == 6000 * 2**20
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert pool._cuda_free_bytes() == 12000 * 2**20
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-large")
    assert pool._cuda_free_bytes() == 12000 * 2**20


def test_suggested_gpu_batch_leaves_room_when_a_card_is_shared(monkeypatch):
    gpu = SimpleNamespace(platform="gpu", memory_stats=lambda: {"bytes_limit": 12 * 2**30})
    y0 = jnp.zeros((100_000, 4))
    monkeypatch.setattr(pool, "_cuda_free_bytes", lambda: 15 * 2**30)
    empty = pool.suggested_batch_size(y0, 100, [gpu], coil_nodes=1200)
    monkeypatch.setattr(pool, "_cuda_free_bytes", lambda: 7 * 2**30)
    shared = pool.suggested_batch_size(y0, 100, [gpu], coil_nodes=1200)
    assert 0 < shared < empty < len(y0)


def test_no_gpu_batch_is_suggested_without_a_gpu_or_its_free_memory(monkeypatch):
    def missing(*args, **kwargs):
        raise OSError("nvidia-smi not found")
    monkeypatch.setattr(pool.subprocess, "run", missing)
    y0, unknown = jnp.zeros((10, 4)), SimpleNamespace(platform="gpu", memory_stats=lambda: None)
    assert pool._cuda_free_bytes() is None
    assert pool.suggested_batch_size(y0, 100, jax.devices("cpu")) is None
    assert pool.suggested_batch_size(y0, 100, [unknown]) is None


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("batch_size", [None, 2])
def test_tracing_progress_uses_stderr_only(monkeypatch, capsys, explicit, batch_size):
    monkeypatch.delenv("ESSOS_PROGRESS", raising=False)
    options = dict(initial_conditions=jnp.zeros((3, 3)), solver=diffrax.Dopri8() if explicit else None,
                   particle_batch_size=batch_size)
    _field_line(progress=True, **options)
    streams = capsys.readouterr()
    name = "Diffrax, explicit solver" if explicit else "slot pool"
    assert streams.err.count(f"({name})") == 1
    assert streams.out == ""
    if batch_size is None:
        assert "traced 3/3 particles" in streams.err
    else:
        assert "first batch finished (2/3 particles)" in streams.err
        assert "3/3" in streams.err

    _field_line(progress=False, **options)
    silent = capsys.readouterr()
    assert silent.out == silent.err == ""


def test_competing_user_stop_preserves_the_wall_loss():
    class Wall:
        def evaluate_xyz(self, point):
            return 0.7 - point[0]

    wall = Wall()
    result = _field_line(stopping_criteria=(LevelsetStoppingCriterion(wall),
                                           lambda t, y, args, **kwargs: y[0] >= 0.37))
    assert [flag.tolist() for flag in result.event_mask] == [[True], [False]]
    _, losses, lost_times = result.loss_fraction(wall)
    assert losses == 1
    np.testing.assert_allclose(lost_times, [0.7], atol=1e-10)


@pytest.mark.parametrize("criterion", [
    lambda t, y, args, **kwargs: y[0] >= 0.37,
    lambda t, y, args, **kwargs: jnp.where(y[0] >= 0.37, jnp.nan, 1.0),
    lambda t, y, args, **kwargs: y[0],
])
def test_user_event_matches_diffrax_for_boolean_nonfinite_and_launch_values(criterion):
    result = _field_line(stopping_criteria=criterion)
    reference = _field_line(stopping_criteria=criterion, solver=diffrax.Dopri8())
    np.testing.assert_array_equal(result.event_mask, reference.event_mask)
    np.testing.assert_array_equal(result.failed, reference.failed)
    np.testing.assert_array_equal(result.trajectories, reference.trajectories)
    np.testing.assert_array_equal(result._end_times, reference._end_times)


def test_last_allowed_accepted_step_is_saved_on_failure():
    result = _field_line(max_steps=1)
    assert result.failed.tolist() == [True]
    np.testing.assert_allclose(result._end_times, [0.2])
    np.testing.assert_allclose(result._end_states, [[0.2, 0.0, 0.0]])
    np.testing.assert_allclose(result.trajectories[0, :3, 0], [0.0, 0.1, 0.2], atol=1e-10)
    assert np.isinf(result.trajectories[0, 3:]).all()


def test_pool_respects_the_explicit_batch_bound(monkeypatch):
    original = pool.trace
    shapes = []

    def record(rhs, y0, *args, **kwargs):
        shapes.append(len(y0))
        return original(rhs, y0, *args, **kwargs)

    monkeypatch.setattr(pool, "trace", record)
    y0 = jnp.arange(15, dtype=float).reshape(5, 3)
    bounded = _field_line(initial_conditions=y0, particle_batch_size=2)
    assert shapes and all(size <= 2 for size in shapes)
    np.testing.assert_allclose(bounded.trajectories[:, -1], y0 + jnp.array([1.0, 0.0, 0.0]))


POOLS_ON_TWO_DEVICES = """
import jax, jax.numpy as jnp, numpy as np
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart
from tests.test_pool import _small_coils, _tracing
assert len(jax.devices()) == 2
one = _tracing(_small_coils(), n=5, devices=jax.devices()[:1]).trajectories  # 5 orbits do not divide over 2 devices
import essos.dynamics as dynamics
put = dynamics.device_put
seen = []
def check_result(x, device):
    if getattr(x, "ndim", 0) == 3 and x.shape[1:] == one.shape[1:]:
        shards = [shard.data for shard in x.addressable_shards]
        if len(shards) == 2:
            seen.append([shard.shape[0] for shard in shards])
    return put(x, device)
dynamics.device_put = check_result
two = _tracing(_small_coils(), n=5).trajectories
assert seen == [[3, 3]], seen
np.testing.assert_allclose(two, one, rtol=1e-6, atol=1e-6)  # a pool follows its orbit up to rounding in its lanes
print("ok")
"""


def test_one_pool_per_device_gives_the_orbits_of_one_device():
    env = os.environ | {"ESSOS_CPU_DEVICES": "2", "JAX_PLATFORMS": "cpu"}
    env.pop("XLA_FLAGS", None)
    out = subprocess.run([sys.executable, "-c", POOLS_ON_TWO_DEVICES], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0 and out.stdout.split()[-1] == "ok", out.stderr[-2000:]


def _spirals(n):
    """n orbits on circles of growing radius whose angular speed grows with the radius; each ends when its angle
    passes 0.5 + radius, at t = 0.5/r + 1 before tmax = 2, so the pool empties one orbit at a time down to one slot."""
    y0 = jnp.stack([jnp.array([1.0 + 0.1 * k, 0.0, 0.0]) for k in range(n)])
    rhs = lambda t, y: jnp.array([-y[1], y[0], 1.0]) * jnp.hypot(y[0], y[1])
    values = lambda t, y: (0.5 + jnp.hypot(y[0], y[1]) - y[2])[None]
    return y0, rhs, values


@pytest.mark.parametrize("n", [1, 2, 3, 7, 15, 16, 17])
def test_one_slot_at_a_time_gives_the_orbits_of_the_vmapped_blocks(n):
    """``serial`` changes only the width of the step; the orbits, their event times and failures are the same up to
    the rounding of the vector lanes."""
    y0, rhs, values = _spirals(n)
    run = lambda serial: pool.trace(rhs, y0, TIMES, 1e-3, 1e-10, 1e-10, values, tmax=2.0, serial=serial)
    ys, te, ye, hit, failed, nonfinite = run(False)
    ys1, te1, ye1, hit1, failed1, nonfinite1 = run(True)
    np.testing.assert_array_equal(nonfinite1, nonfinite)
    assert not nonfinite.any()
    np.testing.assert_array_equal(hit1, hit)
    np.testing.assert_array_equal(failed1, failed)
    assert hit[:, 0].all() and len(np.unique(np.asarray(te))) == n  # every orbit ends on its event, each at its own time
    # Both widths find the event within the solve's own error of the exact time 0.5 / r + 1 (about 4e-9 at
    # rtol 1e-10); the widths differ by lane rounding, from 1e-12 on x86 to 2e-9 on Apple silicon.
    exact = 0.5 / np.hypot(np.asarray(y0)[:, 0], np.asarray(y0)[:, 1]) + 1
    np.testing.assert_allclose(te, exact, rtol=1e-8)
    np.testing.assert_allclose(te1, te, rtol=1e-8, atol=0)
    np.testing.assert_allclose(ye1, ye, rtol=1e-8, atol=1e-8)  # states of order 1, moved by the event time
    np.testing.assert_array_equal(np.isfinite(ys1), np.isfinite(ys))  # the same saves, and none after an event
    np.testing.assert_allclose(np.where(np.isfinite(ys), ys1, 0), np.where(np.isfinite(ys), ys, 0), rtol=1e-8, atol=1e-8)


def _end_before_the_crossing(monkeypatch):
    """The root find returns the last point before the crossing, 2^-40 of a step from it, in place of the first after:
    the side on which rounding can leave the end of an orbit."""
    loop = jax.lax.fori_loop

    def fori_loop(lower, upper, body, init):
        out = loop(lower, upper, body, init)
        return (out[0], out[0], *out[2:]) if body.__name__ == "bisect" else out
    monkeypatch.setattr(jax.lax, "fori_loop", fori_loop)


@pytest.mark.parametrize("serial", [True, False])
def test_a_crossing_is_hit_when_its_end_rounds_to_the_old_side(monkeypatch, serial):
    """Only the criterion that the orbit crossed first is hit: not one that the same step crosses 1e-7 later, in units
    that make it the smallest at the end, nor a tiny constant."""
    y0, rhs, values = _spirals(3)
    _end_before_the_crossing(monkeypatch)

    def criteria(t, y):
        first = values(t, y)[0]
        return jnp.array([first, 1e-12 * (first + 1e-7), 1e-20])
    _, te, ye, hit, failed, _ = pool.trace(rhs, y0, TIMES, 1e-3, 1e-10, 1e-10, criteria, tmax=2.0, serial=serial)
    assert (jax.vmap(values)(te, ye) > 0).all()  # every end is on the old side
    assert hit.tolist() == [[True, False, False]] * 3 and not failed.any()


def test_an_alpha_that_crosses_the_lcfs_is_lost_when_its_end_rounds_to_the_inside(monkeypatch):
    from pathlib import Path
    from essos.dynamics import _compiled_solver
    from essos.fields import Vmec
    wout = Path(__file__).resolve().parents[1] / "examples" / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    vmec = Vmec(str(wout), ntheta=8, nphi=8)
    theta = jnp.linspace(0, 2 * jnp.pi, 8, endpoint=False)
    particles = Particles(initial_xyz=jnp.stack([jnp.full(8, 0.99), theta, 0 * theta], 1),
                          initial_vparallel_over_v=jnp.full(8, 0.1))

    def run():
        _compiled_solver.cache_clear()  # a cached solve would keep the other root find
        return Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=1e-5,
                       times_to_trace=5, devices=jax.devices("cpu")[:1], progress=False)
    expected = run()
    with monkeypatch.context() as patch:
        _end_before_the_crossing(patch)
        tracing = run()
    _compiled_solver.cache_clear()
    assert 0 < int(expected.total_particles_lost) < 8
    np.testing.assert_array_equal(tracing.status, expected.status)
    np.testing.assert_array_equal(tracing.loss_fractions, expected.loss_fractions)


def test_only_cpu_placement_steps_one_slot_at_a_time(monkeypatch):
    """The width follows the devices the pool is given: CPU devices step one orbit at a time, an accelerator keeps
    the vmapped blocks, and a mesh that holds an accelerator keeps them too."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from essos.dynamics import _on_cpu
    cpu, gpu = jax.devices("cpu")[0], SimpleNamespace(platform="gpu")
    assert _on_cpu(cpu) and not _on_cpu(gpu)
    assert _on_cpu(NamedSharding(Mesh(np.array(jax.devices("cpu")), ("dev",)), PartitionSpec()))
    assert not _on_cpu(SimpleNamespace(mesh=SimpleNamespace(devices=np.array([cpu, gpu], dtype=object))))
    seen, original = [], pool.trace
    monkeypatch.setattr(pool, "trace", lambda *a, **k: seen.append(k.get("serial")) or original(*a, **k))
    _field_line(initial_conditions=jnp.arange(6, dtype=float).reshape(2, 3))
    assert seen == [True]


def test_a_vmec_trace_on_cpu_steps_one_slot_at_a_time_with_the_orbits_of_the_blocks(monkeypatch, capsys):
    """The VMEC path takes the same width: on CPU devices one slot at a time, with the end states, fates and loss
    times of the vmapped blocks up to lane rounding over a short trace."""
    from pathlib import Path
    from essos.dynamics import _compiled_solver
    from essos.fields import Vmec
    wout = Path(__file__).resolve().parents[1] / "examples" / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    vmec = Vmec(str(wout), ntheta=8, nphi=8)
    starts = jnp.array([[0.3, 0.1, 0.2], [0.6, 2.0, 1.0], [0.9, 4.0, 0.5]])
    particles = Particles(initial_xyz=starts, initial_vparallel_over_v=jnp.array([0.4, -0.7, 0.1]))
    seen, original = [], pool.trace

    def run(serial):
        def record(*a, **k):
            seen.append(k.get("serial"))
            return original(*a, **(k | {"serial": serial}))
        monkeypatch.setattr(pool, "trace", record)
        _compiled_solver.cache_clear()  # a cached solve would not reach the pool again
        return Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=1e-5,
                       times_to_trace=5, devices=jax.devices("cpu")[:1], progress=False, gpu_kernel=serial)
    blocks, one = run(False), run(True)
    assert capsys.readouterr().err.count("it needs a coil field") == 1
    assert seen == [True, True]  # CPU placement asks for one slot at a time
    np.testing.assert_array_equal(one.lost_times >= 0, blocks.lost_times >= 0)
    # rtol 1e-8 per step: the lanes differ at rounding, which this short trace grows to about 2e-9 (measured)
    np.testing.assert_allclose(one.trajectories, blocks.trajectories, rtol=1e-7, atol=1e-12)


def test_vmec_pool_separates_nonfinite_from_exhausted_and_lost(monkeypatch):
    from types import SimpleNamespace

    def trace(rhs, chart, times, *args, **kwargs):
        # Nonfinite last step, finite budget failure, and an outside launch.
        return (chart[:, None], jnp.ones(3), chart.at[2].set(jnp.nan), jnp.zeros((3, 1), bool), jnp.ones(3, bool),
                jnp.array([True, False, True]))

    monkeypatch.setattr(pool, "trace", trace)
    obj = SimpleNamespace(field=SimpleNamespace(to_xyz=lambda x: x), exterior_field=None,
                          _vmec_to_exterior=lambda y: (y, y[0]), times=jnp.zeros(1),
                          timestep=0.1, max_steps=1, maxtime=1., model="GuidingCenterAdaptative")
    starts = jnp.zeros((3, 4)).at[:, 0].set(jnp.array([0.5, 0.5, 1.1]))
    output = Tracing._pool_vmec(obj, None, starts, None, None, None, ())
    result = Tracing._vmec_results(obj, output)
    np.testing.assert_array_equal(result["failed"], [True, True, False])
    np.testing.assert_array_equal(result["boundary_hits"], [False, False, True])
    np.testing.assert_array_equal(result["nonfinite"], [True, False, False])


def test_nonfinite_launch_level_fails_only_its_own_orbit():
    def level(t, y):
        return jnp.where((t == 0) & (y < 0), jnp.nan, 1.)

    _, times, states, hit, failed, nonfinite = trace(lambda t, y: jnp.zeros_like(y),
                                          [[-1.], [1.]], level)
    assert failed.tolist() == [True, False] and not hit.any()
    np.testing.assert_array_equal(times, [0., 2.])
    assert nonfinite.tolist() == [True, False] and states[:, 0].tolist() == [-1., 1.]


def test_an_orbit_that_left_the_boundary_before_a_nonfinite_step_is_lost():
    """x = 0.1 + t leaves x < 0.22 at t = 0.12, after the only save, and meets a NaN field at x = 0.3."""
    class Boundary:
        def evaluate_xyz(self, x):
            return 0.22 - x[0]

    class Field:
        def B_contravariant(self, x):
            return jnp.array([jnp.where(x[0] > 0.3, jnp.nan, 1.0), 0.0, 0.0])

        def to_xyz(self, x):
            return x

    trace = Tracing(field=Field(), model="FieldLineAdaptative", initial_conditions=jnp.array([[0.1, 0.0, 0.0]]),
                    maxtime=1.0, times_to_trace=2, progress=False)
    assert trace._trace_backend(False)[0] == "slot pool"
    assert trace.failed.all() and trace.nonfinite.all()
    _, lost, times = trace.loss_fraction(Boundary())
    assert lost == 1
    np.testing.assert_allclose(times, 0.12, rtol=1e-7)
