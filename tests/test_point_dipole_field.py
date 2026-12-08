import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos.coils import Coils, Curves
from essos.constants import mu_0
from essos.dynamics import Tracing
from essos.fields import BiotSavart, CombinedField, PointDipoleField


def test_point_dipole_on_axis_and_in_current_free_space():
    moment = 2e3
    field = PointDipoleField([[0, 0, 0]], [[0, 0, moment]])
    axis = jnp.array([[0., 0., -0.5], [0., 0., 0.5]])
    expected = jnp.array([0., 0., mu_0 * 2 * moment / (4 * jnp.pi * 0.5**3)])
    np.testing.assert_allclose(field.evaluate(axis), jnp.broadcast_to(expected, axis.shape), rtol=1e-12)

    point = jnp.array([0.3, -0.2, 0.4])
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
