from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos._winding_surface import dipole_induction_matrix
from essos.dipoles import dipole_sites, optimize_dipoles, toroidal_field
from essos.surfaces import SurfaceRZFourier
from essos.coils import Coils, Curves
from essos.constants import mu_0
from essos.dynamics import Tracing
from essos.fields import BiotSavart, CombinedField, PointDipoleField, Vmec


def test_point_dipole_on_axis_and_in_current_free_space():
    moment = 2e3
    field = PointDipoleField([[0, 0, 0]], [[0, 0, moment]])
    axis = jnp.array([[0., 0., -0.5], [0., 0., 0.5]])
    expected = jnp.array([0., 0., mu_0 * 2 * moment / (4 * jnp.pi * 0.5**3)])
    np.testing.assert_allclose(field.evaluate(axis), jnp.broadcast_to(expected, axis.shape), rtol=1e-12)

    point = jnp.array([0.3, -0.2, 0.4])
    normal = jnp.array([[0.6, 0.0, 0.8]])
    response = dipole_induction_matrix(jnp.zeros((1, 3)), point[None], jnp.array([[0., 0., 1.]]), normal)
    np.testing.assert_allclose(response[0, 0] * moment, field.B(point) @ normal[0], rtol=1e-12)
    jacobian = field.dB_by_dX(point)
    atol = 1e-12 * jnp.max(jnp.abs(jacobian))
    np.testing.assert_allclose(jnp.trace(jacobian), 0, atol=atol)
    np.testing.assert_allclose(field.curl_B(point), jnp.zeros(3), atol=atol)
    np.testing.assert_allclose(field.gc_quantities(point)[2], field.AbsB(point), rtol=1e-12)


def test_point_dipole_moment_jvp_and_vjp_match_the_analytic_kernel():
    positions = jnp.array([[0., 0., 0.], [0.7, -0.1, 0.1]])
    moments = jnp.array([[2., 0., 4.], [0.1, -1., 3.]])
    point = jnp.array([0.3, -0.2, 0.4])
    direction = jnp.array([[1., 2., 3.], [-2., 0.5, 0.1]])
    cotangent = jnp.array([1., -2., 0.5])
    displacement = point - positions
    radii = jnp.linalg.norm(displacement, axis=1)
    radial_unit = displacement / radii[:, None]
    kernel = (mu_0 / (4 * jnp.pi)) * (3 * jnp.einsum("ni,nj->nij", radial_unit, radial_unit)
                                      - jnp.eye(3)) / radii[:, None, None]**3

    @jax.jit
    def response(field):
        return field.B(point)

    field = PointDipoleField(positions, moments)
    tangent = PointDipoleField(jnp.zeros_like(positions), direction)
    value, jvp = jax.jvp(response, (field,), (tangent,))
    np.testing.assert_allclose(value, jnp.einsum("nij,nj->i", kernel, moments), rtol=1e-12)
    np.testing.assert_allclose(jvp, jnp.einsum("nij,nj->i", kernel, direction), rtol=1e-12)
    _, pullback = jax.vjp(response, field)
    (vjp,) = pullback(cotangent)
    np.testing.assert_allclose(vjp.dofs, jnp.einsum("nij,i->nj", kernel, cotangent), rtol=1e-12)


def test_point_dipole_moments_can_be_replaced_with_same_shape():
    with pytest.raises(ValueError, match="positions"):
        PointDipoleField([0, 0, 0], [[0, 0, 1]])
    with pytest.raises(ValueError, match="moments"):
        PointDipoleField([[0, 0, 0]], [[0, 0, 1], [0, 0, 1]])
    field = PointDipoleField([[0, 0, 0]], [[0, 0, 1]])
    point = jnp.array([0., 0., 0.5])
    initial = field.B(point)
    field.dofs = 3 * field.dofs
    np.testing.assert_allclose(field.B(point), 3 * initial, rtol=1e-12)


def test_coil_and_point_dipole_sum_traces_a_different_field_line():
    coefficients = jnp.array([[[0., 0., 1.], [0., 1., 0.], [0., 0., 0.]]])
    coils = BiotSavart(Coils(Curves(coefficients, n_segments=32, stellsym=False), [2e4]))
    dipoles = PointDipoleField([[1.8, 0., 0.]], [[0., 5e3, 0.]])
    combined = CombinedField(dipoles, coils)
    start = jnp.array([[0.15, 0., 0.2]])
    traces = [Tracing(field=field, model="FieldLineArclength", initial_conditions=start,
                      maxtime=0.25, times_to_trace=5, progress=False) for field in (coils, combined)]
    for trace in traces:
        assert not trace.failed[0]
        assert np.isfinite(trace.trajectories_xyz).all()
        np.testing.assert_allclose(trace.trajectories_xyz[:, 0], start)
    coil_end, combined_end = [trace.trajectories_xyz[0, -1] for trace in traces]
    assert np.linalg.norm(combined_end - coil_end) > 1e-4


def test_point_dipole_chunks_match_one_sum_in_value_and_reverse_mode_and_bound_memory():
    rng = np.random.default_rng(0)
    positions = jnp.asarray(rng.uniform(-1, 1, (37, 3)) + [3., 0., 0.])
    moments = jnp.asarray(rng.normal(size=(37, 3)))
    points = jnp.asarray(rng.uniform(-0.5, 0.5, (16, 3)))
    loss = lambda m, chunk: jnp.sum(PointDipoleField(positions, m, chunk_size=chunk).evaluate(points) ** 2)  # noqa: E731
    (whole, whole_grad), (chunked, chunked_grad) = (jax.value_and_grad(loss)(moments, c) for c in (37, 8))
    np.testing.assert_allclose(chunked, whole, rtol=1e-12)
    np.testing.assert_allclose(chunked_grad, whole_grad, rtol=1e-11)
    # reverse-mode temporaries follow the chunk, not the number of dipoles
    positions = jnp.asarray(rng.uniform(-1, 1, (4096, 3)) + [3., 0., 0.])
    temp = lambda chunk, n=4096: jax.jit(jax.grad(  # noqa: E731
        lambda m: jnp.sum(PointDipoleField(positions[:n], m, chunk_size=chunk).evaluate(points) ** 2))).lower(
        jnp.ones((n, 3))).compile().memory_analysis().temp_size_in_bytes
    assert temp(64) < temp(4096) / 4
    # two chunks hold one chunk's temporaries, not two, and no second array of all the moment cotangents
    assert temp(2048) < temp(2048, n=2048) + jnp.ones((4096, 3)).nbytes / 2
    default = PointDipoleField(positions, jnp.ones((4096, 3)))
    np.testing.assert_allclose(default.B(points[0]), PointDipoleField(positions, jnp.ones((4096, 3)), 4096).B(points[0]),
                               rtol=1e-13)
    with pytest.raises(ValueError, match="chunk_size"):
        PointDipoleField([[0, 0, 0]], [[0, 0, 1]], chunk_size=0)
    np.testing.assert_array_equal(PointDipoleField(jnp.zeros((0, 3)), jnp.zeros((0, 3))).B(points[0]), jnp.zeros(3))


def test_toroidal_background_is_b0_r0_over_r():
    field = toroidal_field(5.0, 8.0)
    np.testing.assert_allclose(field.B(jnp.array([0.0, 10.0, 1.0])), [-4.0, 0.0, 0.0], rtol=1e-12)


def test_dipoles_lower_the_normal_field_within_their_bound():
    """256 dipoles one minor radius outside a QA boundary in a toroidal field: the area-weighted rms B.n on the 512
    fitted points falls at least 2-fold (measured 1.58 to 0.69 T, 2.3-fold), and no moment exceeds its bound."""
    wout = Path(__file__).resolve().parents[1] / "examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    vmec = Vmec(str(wout)).scaled_to_aries_cs()
    target = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=16, nphi=32, close=False)
    winding = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=8, nphi=32, close=False)
    positions, directions = dipole_sites(winding, float(vmec.Aminor_p))
    background = toroidal_field(float(vmec.volavgB), float(vmec.r_axis))
    field, amplitudes, metrics = optimize_dipoles(target, background, positions, directions, 3e7, 200)
    assert metrics["after"]["rms_Bn_T"] < metrics["before"]["rms_Bn_T"] / 2
    assert np.abs(amplitudes).max() <= 3e7 * (1 + 1e-12) and metrics["dipoles"] == 256
    np.testing.assert_allclose(np.linalg.norm(np.asarray(field.moments), axis=1), np.abs(amplitudes), rtol=1e-12)


def test_dipoles_reject_nonfinite_optimizer_output(monkeypatch):
    from scipy.optimize import OptimizeResult

    wout = Path(__file__).resolve().parents[1] / "examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    target = SurfaceRZFourier.from_vmec(Vmec(str(wout)), s=1, ntheta=4, nphi=8, close=False)
    positions, directions = dipole_sites(target, 0.1)
    for value, moment in [(np.inf, 0.0), (0.0, np.nan)]:
        result = OptimizeResult(fun=value, x=np.full(len(positions), moment))
        monkeypatch.setattr("scipy.optimize.minimize", lambda *args, result=result, **kwargs: result)
        with pytest.raises(ValueError, match="non-finite objective or moment"):
            optimize_dipoles(target, toroidal_field(1.0, 1.0), positions, directions, 1e4)


def test_dipole_fit_scales_with_field_and_reports_physical_objectives():
    wout = Path(__file__).resolve().parents[1] / "examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    target = SurfaceRZFourier.from_vmec(Vmec(str(wout)), s=1, ntheta=4, nphi=8, close=False)
    positions, directions = dipole_sites(target, 0.1)

    def fit(scale):
        history = []
        _, amplitudes, metrics = optimize_dipoles(
            target, toroidal_field(scale, 1.0), positions, directions, scale * 1e4,
            max_iterations=5, progress=lambda i, value: history.append(value))
        assert history and history[-1] < metrics["objective_initial_T2_m2"]
        expected = 0.5 * float(target.area) * metrics["after"]["rms_Bn_T"]**2
        np.testing.assert_allclose([metrics["objective_final_T2_m2"], history[-1]], expected, rtol=1e-9, atol=0)
        return amplitudes / scale

    np.testing.assert_allclose(fit(1e-6), fit(1.), rtol=1e-7, atol=1e-7)


def test_dipole_fit_accepts_exactly_tangent_background(monkeypatch):
    from types import SimpleNamespace

    target = SimpleNamespace(gamma=jnp.array([[[1., 0., 0.]]]), unitnormal=jnp.array([[[1., 0., 0.]]]),
                             area_element=jnp.ones((1, 1)), area=1.)
    monkeypatch.setattr("essos.dipoles.B_on_surface", lambda surface, field: jnp.array([[[0., 1., 0.]]]))
    positions, directions = dipole_sites(target, 0.1)
    _, amplitudes, metrics = optimize_dipoles(target, toroidal_field(1., 1.), positions, directions, 1.)
    assert metrics["iterations"] == 0 and metrics["converged"]
    assert metrics["objective_initial_T2_m2"] == metrics["objective_final_T2_m2"] == 0
    np.testing.assert_array_equal(amplitudes, [0.])
