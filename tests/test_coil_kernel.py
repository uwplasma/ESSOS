"""The coil CUDA kernels, run through the Pallas interpreter on CPU, against the slot pool and closed forms."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos import coil_kernel, pool
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.constants import ONE_EV, ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart

jax.config.update("jax_enable_x64", True)
MU0_OVER_4PI = 1e-7
CURRENT, RADIUS = 1e6, 1.0
MASS, CHARGE = ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE


@pytest.fixture(autouse=True)
def interpret(monkeypatch):
    monkeypatch.setattr(coil_kernel, "_INTERPRET", True)


def _circle():
    """One circular coil of radius 1 m about the y axis, through the origin."""
    curves = CreateEquallySpacedCurves(n_curves=1, order=1, R=0.0, r=RADIUS, n_segments=32, nfp=1, stellsym=False)
    return BiotSavart(Coils(curves=curves, currents=jnp.array([CURRENT])))


def _axis_field(z):
    return 2 * np.pi * MU0_OVER_4PI * CURRENT * RADIUS**2 / (RADIUS**2 + z**2) ** 1.5


def _particles(start, pitch, energy_ev=1e4):
    return Particles(initial_xyz=jnp.asarray(start), initial_vparallel_over_v=jnp.asarray(pitch),
                     mass=MASS, charge=CHARGE, energy=energy_ev * ONE_EV)


def _tracing(field, particles, model, kernel, **kwargs):
    kwargs = {"maxtime": 2e-6, "times_to_trace": 5, "rtol": 1e-12, **kwargs}
    return Tracing(field=field, model=model, particles=particles, gpu_kernel=kernel, progress=False, **kwargs)


def test_on_axis_gyration_follows_the_circular_coil_field():
    """A slow gyration about the coil axis has the angular frequency q B / m, B the closed-form on-axis field.

    The gyroradius is 1e-4 of the coil radius, so the off-axis correction to B is of order 1e-8 and the comparison holds
    to 1e-6; the kernel's Biot-Savart sum of 32 segments is exact to that on the axis by symmetry.
    """
    z0, speed = 0.3, 1e3
    omega = -CHARGE * _axis_field(z0) / MASS  # B points along -y for this current
    times = np.linspace(0, 0.5 * 2 * np.pi / abs(omega), 5)
    y0 = jnp.array([[0.0, z0, 0.0, speed, 0.0, 0.0]])
    energy = 0.5 * MASS * speed**2
    ys, t_end, y_end, hit, failed, nonfinite = coil_kernel.trace(_circle(), MASS, CHARGE, energy, "lorentz", y0, times, 1e-9,
                                                      1e-11, 1e-11, 100_000)
    assert not failed.any() and t_end[0] == pytest.approx(times[-1])
    np.testing.assert_allclose(np.asarray(ys[0, 1:, 3]), speed * np.cos(omega * times[1:]), atol=1e-6 * speed)
    np.testing.assert_allclose(np.asarray(ys[0, 1:, 5]), speed * np.sin(omega * times[1:]), atol=1e-6 * speed)


@pytest.mark.parametrize("model", ["GuidingCenterAdaptative", "FullOrbitAdaptative"])
def test_kernel_agrees_with_the_slot_pool(model):
    """Saves and end states agree to 1e-8 relative to the orbit's size.

    Both solve with Dormand-Prince 8(7) to 1e-12, so the truncation error is far below 1e-8. What is left is the
    reassociation of float64 sums in the Biot-Savart quadrature (the kernel sums in one power-of-two reduction, the pool
    in XLA's order) and its effect on the accepted steps; on a GPU the same comparison measured 1.3e-9.
    """
    start = np.array([[0.3, 0.1, 0.1], [0.2, -0.2, -0.1], [0.1, 0.3, 0.2]])
    particles = _particles(start, [0.3, -0.6, 0.9])
    if model == "FullOrbitAdaptative":
        particles.to_full_orbit(_circle())
    kernel, reference = (_tracing(_circle(), particles, model, flag) for flag in (True, False))
    a, b = np.asarray(kernel.trajectories), np.asarray(reference.trajectories)
    assert np.isfinite(a).all() and not kernel.failed.any()
    scale = np.abs(b).max(axis=(0, 1))
    np.testing.assert_allclose(a / scale, b / scale, rtol=0, atol=1e-8)


def test_a_crossing_is_found_in_time_and_a_confined_orbit_has_none():
    """The level y - 0.5 along the axis, where the orbit is a straight line, crosses at the exact time.

    A particle moving along the axis feels no force, so y = y0 + v t, and the dense-output bisection (52 halvings)
    returns the crossing to rounding: the tolerance is 1e-9 relative, set by the step-end interpolation of the 1e-11 solve.
    """
    z0, speed, zc = 0.1, 1e5, 0.5
    y0 = jnp.array([[0.0, z0, 0.0, 0.0, speed, 0.0], [0.0, z0, 0.0, 0.0, -speed, 0.0]])
    energy = 0.5 * MASS * speed**2
    times = np.linspace(0, 1e-5, 6)
    level = lambda y: coil_kernel._select_one(y, 1, 0).reshape(()) - zc
    ys, t_end, y_end, hit, failed, nonfinite = coil_kernel.trace(_circle(), MASS, CHARGE, energy, "lorentz", y0, times, 1e-7,
                                                      1e-11, 1e-11, 100_000, event=level)
    assert hit.tolist() == [True, False] and not failed.any()
    assert float(t_end[0]) == pytest.approx((zc - z0) / speed, rel=1e-9)
    assert float(t_end[1]) == pytest.approx(times[-1]) and np.isfinite(np.asarray(ys[1])).all()


def test_a_non_finite_state_or_level_fails_and_is_not_lost():
    """A start on a coil node has an infinite field, an event function that turns NaN is non-finite: both fail.

    The pool classifies the same two orbits as failed, with no event hit and no loss time.
    """
    field = _circle()
    node = np.asarray(field.coils.gamma[0, 0])
    y0 = jnp.array([[*node, 0.0, 0.0, 1e5], [0.5, 0.0, 0.0, 0.0, 0.0, 1e5], [0.4, 0.0, 0.0, 0.0, 0.0, 1e5]])
    times = np.linspace(0, 1e-6, 4)
    energy = 0.5 * MASS * 1e10
    level = lambda y: jnp.where(coil_kernel._select_one(y, 0, 0).reshape(()) > 0.45, jnp.nan, 1.0)
    ys, t_end, y_end, hit, failed, nonfinite = coil_kernel.trace(field, MASS, CHARGE, energy, "lorentz", y0, times, 1e-8, 1e-10,
                                                      1e-10, 10_000, event=level)
    assert failed.tolist() == [True, True, False] and not hit.any()
    assert float(t_end[0]) == 0.0 and nonfinite.tolist() == [True, True, False]
    np.testing.assert_array_equal(y_end[:2], y0[:2])
    budget = coil_kernel.trace(field, MASS, CHARGE, energy, "lorentz", y0, times, 1e-8, 1e-10, 1e-10, 1)
    assert budget[4].tolist() == [True, True, True] and budget[5].tolist() == [True, False, False]

    # The slot pool, on the same orbits: a NaN field or criterion rejects every step, and the orbit is failed.
    from essos.dynamics import Lorentz
    rhs = lambda t, y: Lorentz(t, y, (field, SimpleParticle(MASS, CHARGE, energy, np.sqrt(2 * energy / MASS))))
    values = lambda t, y: jnp.where(y[0] > 0.45, jnp.nan, 1.0)[None]
    _, _, _, pool_hit, pool_failed, pool_nonfinite = pool.trace(rhs, y0, jnp.asarray(times), 1e-8, 1e-10, 1e-10, values, tmax=times[-1])
    assert pool_failed.tolist() == failed.tolist() and not pool_hit.any()
    assert pool_nonfinite.tolist() == nonfinite.tolist()


class SimpleParticle:
    def __init__(self, mass, charge, energy, total_speed):
        self.mass, self.charge, self.energy, self.total_speed = mass, charge, energy, total_speed

    def __iter__(self):
        return iter((self.mass, self.charge, self.energy, self.total_speed))


def test_a_failed_orbit_is_reported_failed_on_both_paths_and_not_lost():
    """A start on a coil node blows up the field: failed, no loss, and the same set on the kernel and the pool."""
    field = _circle()
    node = np.asarray(field.coils.gamma[0, 0])
    start = np.array([node, [0.3, 0.1, 0.1], [0.2, -0.2, -0.1]])
    results = [_tracing(field, _particles(start, [0.5, 0.5, -0.5]), "GuidingCenterAdaptative", flag, rtol=1e-10)
               for flag in (True, False)]
    kernel, reference = results
    assert kernel.failed.tolist() == reference.failed.tolist() == [True, False, False]
    assert not np.asarray(kernel.stopped).any() and not np.asarray(reference.stopped).any()


def test_the_notice_names_the_reason_once_and_the_pool_traces(capsys):
    """Without a CUDA device the request falls back to the pool with one plain line."""
    coil_kernel._INTERPRET = False
    tracing = _tracing(_circle(), _particles([[0.3, 0.1, 0.1]], [0.5]), "GuidingCenterAdaptative", True)
    out = capsys.readouterr()
    assert (out.out + out.err).count("gpu_kernel=True is not used") == 1 and "CUDA" in out.err
    assert np.isfinite(np.asarray(tracing.trajectories)).all()
    tracing = _tracing(_circle(), _particles([[0.3, 0.1, 0.1]], [0.5]), "GuidingCenterAdaptative", False)
    assert "gpu_kernel" not in capsys.readouterr().err


def test_many_saves_use_the_pool(capsys):
    """More than 256 saves use the pool, with one notice."""
    tracing = _tracing(_circle(), _particles([[0.3, 0.1, 0.1]], [0.5]), "GuidingCenterAdaptative", True,
                       times_to_trace=300)
    assert "256 times" in capsys.readouterr().err and np.isfinite(np.asarray(tracing.trajectories)).all()


def test_the_pool_with_a_boundary_reports_a_blow_up_as_failed_and_not_lost():
    """With a wall, an orbit that starts on a coil node is failed (non-finite), has no loss time and counts as no loss."""
    from essos.surfaces import SurfaceClassifier, SurfaceRZFourier
    field = _circle()
    node = np.asarray(field.coils.gamma[0, 0])
    surface = SurfaceRZFourier(jnp.array([1.0, 0.1]), jnp.array([0.0, 0.1]), 2, 1, 0, ntheta=24, nphi=24)
    tracing = _tracing(field, _particles(np.array([node, [0.3, 0.1, 0.1]]), [0.5, 0.5]), "GuidingCenterAdaptative",
                       False, boundary=SurfaceClassifier(surface, h=0.05), rtol=1e-8)
    assert tracing.failed.tolist() == [True, False] and tracing.nonfinite.tolist() == [True, False]
    assert np.isnan(np.asarray(tracing.lost_times)[0]) and int(tracing.total_particles_unresolved) == 1


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="needs a CUDA device")
@pytest.mark.parametrize("model", ["GuidingCenterAdaptative", "FullOrbitAdaptative"])
def test_the_compiled_kernel_agrees_with_the_slot_pool_on_a_gpu(monkeypatch, model):
    """The CUDA kernel, not the interpreter, is selected and agrees with the pool to 1e-8 relative.

    The tolerance and its reason are those of the interpreter comparison above.
    """
    monkeypatch.setattr(coil_kernel, "_INTERPRET", False)
    start = np.array([[0.3, 0.1, 0.1], [0.2, -0.2, -0.1], [0.1, 0.3, 0.2]])
    particles = _particles(start, [0.3, -0.6, 0.9])
    if model == "FullOrbitAdaptative":
        particles.to_full_orbit(_circle())
    assert coil_kernel.unusable(jax.devices()[:1]) is None
    kernel, reference = (_tracing(_circle(), particles, model, flag, devices=jax.devices()[:1]) for flag in (True, False))
    a, b = np.asarray(kernel.trajectories), np.asarray(reference.trajectories)
    scale = np.abs(b).max(axis=(0, 1))
    np.testing.assert_allclose(a / scale, b / scale, rtol=0, atol=1e-8)


def test_kernel_probe_runs_both_models_and_handles_lowering_failure(monkeypatch):
    """Exercise the real probe in interpreter mode without caching a hardware verdict."""
    trace = coil_kernel.trace
    seen = []

    def probe(*args):
        seen.append(args[4])
        return trace(*args)

    monkeypatch.setattr(coil_kernel, "trace", probe)
    assert coil_kernel._lowers.__wrapped__()
    assert seen == ["gc", "lorentz"]

    def unsupported(*args):
        raise NotImplementedError("unsupported lowering")

    monkeypatch.setattr(coil_kernel, "trace", unsupported)
    assert not coil_kernel._lowers.__wrapped__()


def test_kernel_guard_rejects_nonfinite_values_at_both_precisions():
    for dtype in (jnp.float32, jnp.float64):
        values = jnp.array([0., -1., jnp.finfo(dtype).max, jnp.inf, -jnp.inf, jnp.nan], dtype)
        np.testing.assert_array_equal(coil_kernel._kernel_is_finite(values), jnp.isfinite(values))
    with pytest.raises(TypeError, match="float32/float64"):
        coil_kernel._kernel_is_finite(jnp.array([1], jnp.int32))


def test_magnetic_moment_state_stays_on_the_general_solver(capsys):
    class ZeroField:
        def E_covariant(self, x):
            return 0 * x

    tr = _tracing(_circle(), _particles([[0.3, 0.1, 0.1]], [0.5]), "GuidingCenterAdaptative",
                  True, electric_field=ZeroField(), maxtime=1e-7)
    assert "magnetic moment" in capsys.readouterr().err
    assert tr.trajectories.shape[-1] == 5
    assert np.isfinite(np.asarray(tr.trajectories)).all()


def test_one_kernel_build_for_padded_batches(monkeypatch):
    particles = _particles([[0.3, 0.1, 0.1], [0.2, -0.2, -0.1], [0.1, 0.3, 0.2]], [0.3, -0.6, 0.9])
    field = _circle()
    model = "GuidingCenterAdaptative"
    expected = _tracing(field, particles, model, True).trajectories
    build = coil_kernel._coil_solver
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs["model"])
        return build(*args, **kwargs)

    monkeypatch.setattr(coil_kernel, "_coil_solver", counted)
    actual = _tracing(field, particles, model, True, particle_batch_size=2)
    assert calls == ["gc"]
    np.testing.assert_allclose(actual.trajectories, expected, rtol=1e-12, atol=1e-12)
