import os
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from essos.coils import Coils
from essos.fields import BiotSavart, BiotSavart_from_gamma
from essos.rotational_transform import field_period_map, magnetic_axis, rotational_transform

JSON = os.path.join(os.path.dirname(__file__), '..', 'examples', 'input_files', 'ESSOS_biot_savart_LandremanPaulQA.json')
coils = Coils.from_json(JSON)
field = BiotSavart(coils)


def test_axis_is_fixed_point():
    axis = magnetic_axis(field, jnp.array([field.r_axis, 0.0]), coils.nfp)
    np.testing.assert_allclose(field_period_map(field, axis, coils.nfp), axis, atol=1e-10)


def test_iota_matches_equilibrium_and_converges():
    axis = magnetic_axis(field, jnp.array([field.r_axis, 0.0]), coils.nfp)
    R = axis[0] + jnp.array([0.02, 0.06])
    i64 = rotational_transform(field, R, 0.0, coils.nfp, axis, n_periods=64)
    i256 = rotational_transform(field, R, 0.0, coils.nfp, axis, n_periods=256)
    np.testing.assert_allclose(i64, i256, atol=2e-4)
    assert np.all((i256 > 0.41) & (i256 < 0.43))  # VMEC target 0.417-0.423


def test_gradient_wrt_coil_dofs_matches_finite_difference():
    R0 = 1.25

    def iota(dofs):
        return rotational_transform(BiotSavart(coils.with_dofs(dofs)), R0, 0.0, coils.nfp, n_periods=32, steps=16)

    dofs = coils.dofs
    g = jax.grad(iota)(dofs)
    v = jax.random.normal(jax.random.PRNGKey(0), dofs.shape)
    eps = 1e-6
    fd = (iota(dofs + eps * v) - iota(dofs - eps * v)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g, v), fd, rtol=1e-4)


QH = Coils.from_json(os.path.join(os.path.dirname(JSON), 'ESSOS_biot_savart_QH_simple_scaled.json'))


def test_iota_error_is_small_on_a_surface_and_large_in_the_chaotic_edge():
    """One line of the edge is not enough: it is chaotic, and a start moved by 1e-14 changes its error by orders of
    magnitude. The largest error of nine lines is compared with that of a surface near the axis."""
    axis = magnetic_axis(field, None, coils.nfp)
    surface, edge = jnp.array([0.02]), jnp.linspace(0.36, 0.40, 9)
    for dR, n in ((surface, 512), (jnp.concatenate([surface, edge]), 64)):
        iota, error = rotational_transform(field, axis[0] + dR, 0.0, coils.nfp, axis, n, steps=64, return_error=True)
        np.testing.assert_array_equal(iota, rotational_transform(field, axis[0] + dR, 0.0, coils.nfp, axis, n, steps=64))
        assert error[0] < 1e-7 if n == 512 else jnp.nanmax(error[1:]) > 10 * error[0]


def test_iota_error_with_odd_periods_under_jit_vmap_and_grad():
    axis = magnetic_axis(field, None, coils.nfp)
    R = axis[0] + jnp.array([0.03, 0.06])
    f = lambda R: rotational_transform(field, R, 0.0, coils.nfp, axis, n_periods=15, steps=16, return_error=True)
    for got, want in zip(jax.jit(jax.vmap(f))(R), f(R)):
        np.testing.assert_allclose(got, want, rtol=1e-12)
    np.testing.assert_allclose(jax.grad(lambda R: f(R)[0])(R[0]), jax.grad(lambda R: rotational_transform(
        field, R, 0.0, coils.nfp, axis, n_periods=15, steps=16))(R[0]), rtol=1e-12)
    assert np.isfinite(jax.grad(lambda R: f(R)[1])(R[0]))


@pytest.mark.parametrize("c", [coils, QH], ids=["QA", "QH"])
def test_axis_from_coil_centres_over_a_field_period(c):
    f, nfp = BiotSavart(c), c.nfp
    phi = jnp.linspace(0, 2 * jnp.pi / nfp, 6, endpoint=False)
    axes = {guess: jax.vmap(lambda p: magnetic_axis(f, guess and jnp.array([f.r_axis, 0.0]), nfp, phi0=p))(phi)
            for guess in (None, True)}
    residual = {g: jax.vmap(lambda a, p: jnp.linalg.norm(field_period_map(f, a, nfp, phi0=p) - a))(a, phi) / f.r_axis
                for g, a in axes.items()}
    assert np.all(residual[None] < 1e-10)
    converged = residual[True] < 1e-10
    np.testing.assert_allclose(axes[None][converged], axes[True][converged], rtol=1e-10, atol=1e-10 * f.r_axis)
    # The QH axis at phi0 = 0 is at R = 17.07; from (r_axis, 0) = (14.9, 0) the centroid rounds and Newton diverge.
    assert converged.all() if c is coils else not converged[0]
    if c is QH:
        assert np.isfinite(rotational_transform(f, axes[None][0, 0] + 0.2, 0.0, nfp, n_periods=8, steps=16))


def test_axis_of_a_field_without_coils_starts_from_r_axis():
    from_gamma = BiotSavart_from_gamma(coils.gamma, coils.gamma_dash, coils.gamma_dashdash, coils.currents)
    np.testing.assert_allclose(magnetic_axis(from_gamma, None, coils.nfp), magnetic_axis(field, None, coils.nfp),
                               rtol=1e-10, atol=1e-10)
