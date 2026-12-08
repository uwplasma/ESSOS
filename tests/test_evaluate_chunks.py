"""``evaluate(..., chunk_size=)``: same values and derivatives as one ``vmap``, bounded reverse-mode memory."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from essos.coils import Coils, Curves, CreateEquallySpacedCurves
from essos.fields import BiotSavart, evaluate

COILS = Coils(CreateEquallySpacedCurves(n_curves=2, order=1, R=1.0, r=0.4, n_segments=16, nfp=2, stellsym=True),
              jnp.array([1e5, 1.2e5]))
POINTS = jax.random.uniform(jax.random.PRNGKey(0), (13, 3), minval=-0.2, maxval=0.2) + jnp.array([1.0, 0.1, 0.0])


def test_chunks_match_the_axis_field_of_a_circular_loop():
    """B_z(z) = mu0 I R^2 / (2 (R^2 + z^2)^(3/2)) on the axis; mu0 I / (2R) at the centre."""
    radius, current = 1.3, 2.5e5
    dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(radius).at[0, 1, 1].set(radius)  # x = R cos t, y = R sin t
    loop = BiotSavart(Coils(Curves(dofs, n_segments=64, nfp=1, stellsym=False), jnp.array([current])))
    z = jnp.linspace(-1.0, 1.0, 7)
    exact = 2e-7 * jnp.pi * current * radius**2 / (radius**2 + z**2) ** 1.5
    B = loop.evaluate(jnp.stack([0 * z, 0 * z, z], -1), chunk_size=3)
    np.testing.assert_allclose(B[:, 2], exact, rtol=1e-12)
    np.testing.assert_allclose(B[:, :2], 0, atol=1e-12 * exact.max())
    np.testing.assert_allclose(B[3, 2], 4e-7 * jnp.pi * current / (2 * radius), rtol=1e-12)


def test_chunks_match_one_vmap_in_value_and_derivatives():
    def loss(dofs, chunk_size, quantity="B"):
        return jnp.sum(evaluate(BiotSavart(COILS.with_dofs(dofs)), POINTS, quantity, chunk_size) ** 2)

    dofs = COILS.dofs  # curve coefficients and currents
    value, gradient = jax.jit(jax.value_and_grad(lambda d: loss(d, None)))(dofs)
    for chunk in (1, 5, 64):  # one point at a time, two chunks and a tail, one chunk larger than the point count
        chunked = jax.jit(jax.value_and_grad(lambda d: loss(d, chunk)))(dofs)
        np.testing.assert_allclose(chunked[0], value, rtol=1e-13)
        np.testing.assert_allclose(chunked[1], gradient, rtol=1e-11, atol=1e-14 * np.abs(gradient).max())
    tangent = jax.random.normal(jax.random.PRNGKey(1), dofs.shape)
    np.testing.assert_allclose(jax.jvp(lambda d: loss(d, 5), (dofs,), (tangent,))[1], tangent @ gradient, rtol=1e-11)
    np.testing.assert_allclose(loss(dofs, 5, "dB_by_dX"), loss(dofs, None, "dB_by_dX"), rtol=1e-13)
    batch = jnp.stack([dofs, 1.01 * dofs])
    np.testing.assert_allclose(jax.vmap(jax.grad(lambda d: loss(d, 5)))(batch),
                               jax.vmap(jax.grad(lambda d: loss(d, None)))(batch), rtol=1e-11, atol=1e-14 * np.abs(gradient).max())


def test_chunks_bound_reverse_mode_memory():
    field = lambda dofs: BiotSavart(COILS.with_dofs(dofs))
    points = jnp.tile(POINTS, (316, 1))[:4096]

    def temp(chunk):
        grad = jax.jit(jax.grad(lambda d: jnp.sum(evaluate(field(d), points, chunk_size=chunk) ** 2)))
        return grad.lower(COILS.dofs).compile().memory_analysis().temp_size_in_bytes

    assert temp(64) < temp(None) / 8


def test_edge_cases_and_invalid_chunks():
    field = BiotSavart(COILS)
    assert evaluate(field, jnp.zeros((0, 3)), chunk_size=4).shape == (0, 3)
    np.testing.assert_allclose(evaluate(field, POINTS[0], chunk_size=4), field.B(POINTS[0]), rtol=1e-13)
    for bad in (0, -2, 2.5, True, "auto"):
        with pytest.raises(ValueError, match="positive integer number of points"):
            evaluate(field, POINTS, chunk_size=bad)
