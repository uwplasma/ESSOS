import runpy
from pathlib import Path

import numpy as np
import pytest
import jax
from essos.coils import Coils, Curves
from essos.surfaces import surfacerzfourier_from_boundary
import jax.numpy as jnp
import random

def test_curves_initialization():
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs)
    assert curves.dofs.shape == (2, 3, 5)
    assert curves.n_segments == 100
    assert curves.nfp == 1
    assert curves.stellsym == True
    assert curves.order == 2
    assert curves.curves.shape == (4, 3, 5)
    assert curves.gamma.shape == (4, 100, 3)
    assert curves.gamma_dash.shape == (4, 100, 3)

def test_curve_and_coil_dof_names_follow_flattened_dofs():
    curves = Curves(jnp.zeros((2, 3, 5)), stellsym=False)
    assert curves.dof_names[:15] == (
        "coil[0].xc(0)", "coil[0].xs(1)", "coil[0].xc(1)", "coil[0].xs(2)", "coil[0].xc(2)",
        "coil[0].yc(0)", "coil[0].ys(1)", "coil[0].yc(1)", "coil[0].ys(2)", "coil[0].yc(2)",
        "coil[0].zc(0)", "coil[0].zs(1)", "coil[0].zc(1)", "coil[0].zs(2)", "coil[0].zc(2)",
    )
    assert len(curves.dof_names) == curves.dofs.size
    coils = Coils(curves, jnp.array([1.0, 2.0]))
    assert coils.dof_names[-2:] == ("coil[0].current", "coil[1].current")
    assert len(coils.dof_names) == coils.dofs.size
    updated = coils.with_dofs(coils.dofs + 1.0)
    assert jnp.allclose(updated.dofs, coils.dofs + 1.0)
    assert not jnp.allclose(coils.dofs, updated.dofs)
    gradient = jax.grad(lambda dofs: jnp.sum(coils.with_dofs(dofs).gamma))(coils.dofs)
    assert gradient.shape == coils.dofs.shape and jnp.all(jnp.isfinite(gradient))
    updated_curves = curves.with_dofs(curves.dofs + 2.0)
    assert jnp.allclose(updated_curves.dofs, curves.dofs + 2.0)
    assert not jnp.allclose(curves.dofs, updated_curves.dofs)


def test_free_dofs_fit_a_circular_coil_current_at_fixed_geometry():
    from scipy.optimize import minimize

    from essos.constants import mu_0
    from essos.fields import BiotSavart

    radius, target_current = 0.6, 2.5e4
    coefficients = jnp.array([[[0., 0., radius], [0., radius, 0.], [0., 0., 0.]]])
    coils = Coils(Curves(coefficients, n_segments=32, stellsym=False), [1.e4])
    start, rebuild = coils.free_dofs("coil[0].current")
    target = mu_0 * target_current / (2 * radius)

    def loss(values):
        bz = BiotSavart(rebuild(values)).B(jnp.zeros(3))[2]
        return (bz / target - 1)**2

    result = minimize(jax.jit(jax.value_and_grad(loss)), start, jac=True, method="L-BFGS-B")
    assert result.success
    fitted = rebuild(result.x)
    np.testing.assert_allclose(fitted.dofs_currents_raw, [target_current], rtol=1e-12)
    np.testing.assert_array_equal(fitted.dofs_curves, coefficients)
    np.testing.assert_array_equal(coils.dofs_currents_raw, [1.e4])


def test_optimize_selected_coil_dofs_example():
    example = (Path(__file__).resolve().parents[1] / "examples" / "coil_optimization"
               / "optimize_selected_coil_dofs.py")
    case = runpy.run_path(str(example))
    assert case["result"].success
    assert case["result"].fun < 1e-12
    coils, optimized = case["coils"], case["optimized_coils"]
    frozen = [i for i, name in enumerate(coils.dof_names) if name not in case["free_dofs"]]
    np.testing.assert_array_equal(np.asarray(optimized.dofs)[frozen], np.asarray(coils.dofs)[frozen])
    np.testing.assert_allclose(optimized.gamma[..., 2], case["target_coil_center_z"], atol=1e-6)
    np.testing.assert_allclose(optimized.currents, [case["target_coil_current"]], rtol=1e-6)


def test_free_dofs_select_coefficients_in_requested_order():
    coils = Coils(Curves(jnp.arange(18.).reshape(2, 3, 3)), [1., 2.])
    names = ("coil[1].ys(1)", "coil[0].xc(1)", "coil[1].zc(0)")
    start, rebuild = coils.free_dofs(*names)
    np.testing.assert_array_equal(start, [13., 2., 15.])
    expected = np.asarray(coils.dofs).copy()
    expected[[13, 2, 15]] = [-1., -2., -3.]
    np.testing.assert_array_equal(rebuild([-1., -2., -3.]).dofs, expected)
    with pytest.raises(ValueError, match="3 free DOF values"):
        rebuild([1.])
    with pytest.raises(ValueError, match="must be unique"):
        coils.free_dofs(names[0], names[0])
    with pytest.raises(ValueError, match="unknown coil DOF"):
        coils.free_dofs("coil[2].current")


def test_surface_from_vmec_boundary_preserves_modes_and_is_differentiable():
    rbc = jnp.arange(15.0).reshape(5, 3); zbs = -rbc
    surface = surfacerzfourier_from_boundary(
        rbc, zbs, nfp=2, nphi=8, ntheta=10)
    expected_r = jnp.concatenate((rbc[2:, 0], rbc[:, 1:].T.ravel()))
    expected_z = jnp.concatenate((zbs[2:, 0], zbs[:, 1:].T.ravel()))
    assert surface.mpol == 2 and surface.ntor == 2
    assert jnp.array_equal(surface.rc, expected_r)
    assert jnp.array_equal(surface.zs, expected_z)
    gradient = jax.grad(lambda values: jnp.sum(
        surfacerzfourier_from_boundary(values, zbs, 2, nphi=8, ntheta=10).gamma))(rbc)
    assert jnp.all(jnp.isfinite(gradient))

    with pytest.raises(ValueError, match="equal shape"):
        surfacerzfourier_from_boundary(jnp.zeros((4, 3)), jnp.zeros((4, 3)), 2)

def _small_surface():
    rbc = jnp.zeros((5, 3)); zbs = jnp.zeros((5, 3))
    rbc = rbc.at[2, 0].set(1.0).at[2, 1].set(0.2)
    zbs = zbs.at[2, 1].set(0.2)
    return surfacerzfourier_from_boundary(rbc, zbs, 2, nphi=8, ntheta=10)

@pytest.mark.parametrize("name, caches", (
    ("theta2d", ("_theta2d", "_phi2d")),
    ("phi2d", ("_theta2d", "_phi2d")),
    ("angles", ("_angles",)),
    ("gamma", ("_gamma", "_gammadash_theta", "_gammadash_phi")),
    ("gammadash_theta", ("_gamma", "_gammadash_theta", "_gammadash_phi")),
    ("gammadash_phi", ("_gamma", "_gammadash_theta", "_gammadash_phi")),
    ("normal", ("_normal", "_unitnormal", "_area_element")),
    ("unitnormal", ("_normal", "_unitnormal", "_area_element")),
    ("area_element", ("_normal", "_unitnormal", "_area_element")),
))
def test_surface_cache_is_concrete_and_does_not_retain_tracers(name, caches):
    surface = _small_surface()
    value = jax.jit(lambda scale: scale * jnp.sum(getattr(surface, name)))(1.0)
    assert jnp.isfinite(value)
    # Access after the transform must recompute concrete values, not retrieve a
    # DynamicJaxprTracer that escaped from the compiled objective.
    assert jnp.all(jnp.isfinite(getattr(surface, name)))
    cached = [getattr(surface, cache) for cache in caches]
    assert all(item is not None and not isinstance(item, jax.core.Tracer) for item in cached)

def test_curves_initialization_with_params():
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs, n_segments=50, nfp=2, stellsym=False)
    assert curves.dofs.shape == (2, 3, 5)
    assert curves.n_segments == 50
    assert curves.nfp == 2
    assert curves.stellsym == False
    assert curves.order == 2
    assert curves.curves.shape == (4, 3, 5)
    assert curves.gamma.shape == (4, 50, 3)
    assert curves.gamma_dash.shape == (4, 50, 3)

def test_curves_computed_attributes():
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs)
    assert curves.gamma.shape == (4, 100, 3)
    assert curves.gamma_dash.shape == (4, 100, 3)
    assert curves.length.shape == (4,)

def test_curves_property_setters():
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs)
    new_dofs = jnp.ones((2, 3, 5))
    curves.dofs = new_dofs
    assert jnp.allclose(curves.dofs, new_dofs)
    curves.n_segments = 50
    assert curves.n_segments == 50
    curves.nfp = 2
    assert curves.nfp == 2
    curves.stellsym = False
    assert curves.stellsym == False

def test_curves_pytree_preserves_scaling_metadata():
    dofs = jnp.ones((2, 3, 5))
    curves = Curves(dofs, scaling_type=2, scaling_factor=0.3, scale_fixed=7.0)
    curves_copy = jax.tree_util.tree_map(lambda x: x, curves)

    assert curves_copy.scaling_type == curves.scaling_type
    assert curves_copy.scaling_factor == curves.scaling_factor
    assert curves_copy.scale_fixed == curves.scale_fixed

def _fake_simsopt(monkeypatch):
    import sys
    import types
    import numpy as np

    class CurveXYZFourier:
        def __init__(self, n_segments, order):
            self.x = np.zeros(3 * (2 * order + 1))

    geo = types.SimpleNamespace(CurveXYZFourier=CurveXYZFourier)
    field = types.SimpleNamespace(
        Current=lambda value: value,
        coils_via_symmetries=lambda curves, currents, nfp, stellsym: [
            types.SimpleNamespace(curve=c, current=i) for c, i in zip(curves, currents)])
    monkeypatch.setitem(sys.modules, "simsopt", types.ModuleType("simsopt"))
    monkeypatch.setitem(sys.modules, "simsopt.geo", geo)
    monkeypatch.setitem(sys.modules, "simsopt.field", field)


def test_scaled_curves_convert_with_physical_coefficients(monkeypatch):
    from essos.coils import DiscretizedCoils
    _fake_simsopt(monkeypatch)
    dofs = jnp.zeros((1, 3, 5)).at[0, 0, 2].set(2.0).at[0, 1, 1].set(2.0).at[0, 2, 3].set(0.3)
    curves = Curves(dofs, 32, 1, False, scaling_factor=0.3, scale_fixed=7.0)
    coils = Coils(curves, jnp.array([2.0e5]), currents_scale=1.0e5)
    assert not jnp.allclose(curves.dofs, dofs)  # public dofs are scaled

    assert jnp.allclose(curves.to_simsopt()[0].x, dofs[0].ravel())
    simsopt_coil = coils.to_simsopt()[0]
    assert jnp.allclose(simsopt_coil.curve.x, dofs[0].ravel())
    assert jnp.isclose(simsopt_coil.current, 2.0e5)
    assert jnp.allclose(DiscretizedCoils.from_Coils(coils).gamma, coils.gamma, atol=1e-12)


def test_curves_str_repr():
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs)
    assert isinstance(str(curves), str)
    assert isinstance(repr(curves), str)

def test_curves_save_curves(tmp_path):
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs)
    filename = tmp_path / "curves.txt"
    curves.save_curves(filename)
    with open(filename, "r") as file:
        content = file.read()
    assert "nfp stellsym order" in content

def test_curves_plot():
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs)
    curves.plot(show=False)

def test_curves_len():
    dofs = jnp.zeros((2, 3, 5))
    nfp = random.randint(1, 10)
    curves = Curves(dofs, nfp=nfp)
    assert len(curves) == 2*2*nfp

def test_curves_getitem():
    dofs = jnp.ones((2, 3, 5))
    nfp = random.randint(4, 10)
    curves = Curves(dofs, nfp=nfp)
    assert curves[0].curves.shape == (1, 3, 5)
    assert curves[1].curves.shape == (1, 3, 5)
    assert curves[2].curves.shape == (1, 3, 5)
    assert curves[3].curves.shape == (1, 3, 5)
    assert curves[1:3].curves.shape == (2, 3, 5)
    assert curves[jnp.array([0, 3])].curves.shape == (2, 3, 5)    

def test_curves_add():
    dofs = jnp.zeros((2, 3, 5))
    curves1 = Curves(dofs, stellsym=False)
    curves2 = Curves(dofs, stellsym=False)
    curves3 = curves1 + curves2
    assert curves3.dofs.shape == (4, 3, 5)

def test_curves_contains():
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs, stellsym=False)
    assert curves[0] in curves
    assert curves[1] in curves

def test_curves_eq():
    dofs = jnp.zeros((2, 3, 5))
    curves1 = Curves(dofs, stellsym=False)
    curves2 = Curves(dofs, stellsym=False)
    assert curves1 == curves2

def test_curves_ne():
    dofs = jnp.zeros((2, 3, 5))
    curves1 = Curves(dofs, stellsym=False)
    curves2 = Curves(dofs, stellsym=True)
    assert curves1 != curves2

def test_curves_iter():
    dofs = jnp.zeros((2, 3, 5))
    curves = Curves(dofs, stellsym=False)
    for curve in curves:
        assert curve.curves.shape == (1, 3, 5)

def test_two_coil_fields_share_jit_caches():
    """Coils carried its current scale as an array in pytree metadata, so the
    second BiotSavart traced under jit failed comparing it with the first."""
    from pathlib import Path
    from essos.fields import BiotSavart

    path = str(Path(__file__).resolve().parents[1] / "examples" / "input_files" / "ESSOS_biot_savart_LandremanPaulQA.json")
    first, second = BiotSavart(Coils.from_json(path)), BiotSavart(Coils.from_json(path))
    x = jnp.array([1.0, 0.1, 0.05])
    assert jnp.allclose(jax.jit(lambda p: first.AbsB(p))(x), jax.jit(lambda p: second.AbsB(p))(x))
    assert isinstance(first.coils._tree_flatten()[1][0], float)


def test_curves_pytree_round_trips_placeholder_leaves():
    """diffrax's implicit solvers unflatten the field with jax.ShapeDtypeStruct
    leaves; unflatten used to divide them by the mode scaling and failed."""
    from pathlib import Path

    path = str(Path(__file__).resolve().parents[1] / "examples" / "input_files" / "ESSOS_biot_savart_LandremanPaulQA.json")
    coils = Coils.from_json(path)
    leaves, treedef = jax.tree_util.tree_flatten(coils)
    structs = [jax.ShapeDtypeStruct(jnp.shape(leaf), jnp.result_type(leaf)) for leaf in leaves]
    assert jax.tree_util.tree_leaves(jax.tree_util.tree_unflatten(treedef, structs)) == structs
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert jnp.allclose(rebuilt.dofs_curves, coils.dofs_curves)
    assert jnp.allclose(rebuilt.gamma, coils.gamma)


def test_coil_tracer_unflatten_preserves_physical_scales():
    curves = Curves(jnp.arange(18.).reshape(2, 3, 3), stellsym=False,
                    scale_fixed=3., scaling_factor=0.4)
    coils = Coils(curves, jnp.array([3., 6.]), currents_scale=3.)
    leaves, tree = jax.tree_util.tree_flatten(coils)
    weights = jnp.arange(1., 19.).reshape(2, 3, 3)
    def physical_value(coefficients, currents):
        rebuilt = jax.tree_util.tree_unflatten(tree, [coefficients, currents])
        return jnp.sum(rebuilt.curves._dofs * weights) + jnp.sum(rebuilt.dofs_currents_raw**2)
    value, (geometry_grad, current_grad) = jax.jit(jax.value_and_grad(
        physical_value, argnums=(0, 1)))(*leaves)
    assert jnp.allclose(value, jnp.sum(curves._dofs * weights) + 45.)
    assert jnp.allclose(geometry_grad, weights / curves.scaling[None, None, :])
    assert jnp.allclose(current_grad, jnp.array([18., 36.]))


def test_coils_indexing_addition_and_exclusion():
    from essos.coils import CreateEquallySpacedCurves
    coils = Coils(CreateEquallySpacedCurves(2, 2, 1.0, 0.3, 32, 2, True), jnp.array([1e5, 2e5]))
    one, part = coils[3], coils[1:5]
    np.testing.assert_allclose(one.gamma[0], coils.gamma[3], atol=1e-14)
    np.testing.assert_allclose(one.currents, coils.currents[3:4])
    np.testing.assert_allclose(part.currents, coils.currents[1:5])
    both = coils + coils
    np.testing.assert_allclose(both.gamma, jnp.concatenate([coils.gamma] * 2), atol=1e-14)
    fewer = coils.__exclude_coil__(2)
    np.testing.assert_allclose(fewer.gamma, jnp.delete(coils.gamma, 2, axis=0), atol=1e-14)


def test_discretized_coils_copy_and_json_round_trip(tmp_path):
    from essos.coils import DiscretizedCoils
    t = jnp.linspace(0, 2 * jnp.pi, 32, endpoint=False)
    base = jnp.stack([jnp.stack([3 + .5 * jnp.cos(t), .2 * k + 0 * t, .5 * jnp.sin(t)], axis=1) for k in range(4)])
    coils = DiscretizedCoils(base, jnp.arange(1., 5.) * 1e5, nfp=2, stellsym=True)
    np.testing.assert_allclose(coils.copy().gamma, coils.gamma, atol=1e-12)
    coils.to_json(str(tmp_path / "c.json"))
    loaded = DiscretizedCoils.from_json(str(tmp_path / "c.json"))
    np.testing.assert_allclose(loaded.gamma, coils.gamma, atol=1e-12)


def test_zero_currents_give_finite_dofs():
    from essos.coils import CreateEquallySpacedCurves
    curves = CreateEquallySpacedCurves(n_curves=2, order=2, R=1.7, r=0.6, nfp=2, stellsym=True)
    coils = Coils(curves=curves, currents=[0.0, 0.0])
    assert jnp.all(jnp.isfinite(coils.dofs)) and jnp.all(jnp.isfinite(coils.currents))


def test_pointwise_curvature_gradient_matches_finite_differences():
    """Curvature at every fixed point of every coil is differentiable: AD (forward and
    reverse) must match central differences. Only a maximum over points is a kink."""
    from essos.coils import CreateEquallySpacedCurves
    curves = CreateEquallySpacedCurves(2, 3, 1.0, 0.3, n_segments=24, nfp=2, stellsym=True)
    coils = Coils(curves, np.ones(2))
    x0 = np.asarray(curves.dofs).ravel()
    x0 = jnp.asarray(x0 + 0.02 * np.random.default_rng(1).standard_normal(x0.size))
    currents = jnp.asarray(coils.dofs_currents)
    kappa = lambda x: coils.with_dofs(jnp.concatenate((x, currents))).curvature[:2]
    d = jnp.asarray(np.random.default_rng(2).standard_normal(x0.size))
    d = d / jnp.linalg.norm(d)
    jvp = jax.jvp(kappa, (x0,), (d,))[1]
    h = 1e-6
    fd = (kappa(x0 + h * d) - kappa(x0 - h * d)) / (2 * h)
    np.testing.assert_allclose(jvp, fd, rtol=1e-6, atol=1e-6 * float(jnp.abs(fd).max()))
    np.testing.assert_allclose(jax.jacfwd(kappa)(x0), jax.jacrev(kappa)(x0), rtol=1e-9, atol=1e-9)


def test_scales_are_concrete_metadata_so_jit_after_grad_works():
    """The current scale of Coils(Curves(d), currents) was a tracer when computed inside jit, even from concrete currents,
    and a jitted function that had run on the concrete object failed on its cache keys (the metadata of the pytree is
    compared with ==). The same held for scale_fixed of DiscretizedCoils(g) built under jax.grad."""
    from essos.coils import CreateEquallySpacedCurves, DiscretizedCoils
    from essos.fields import BiotSavart
    from essos.objective_functions import loss_coil_separation

    base = CreateEquallySpacedCurves(n_curves=2, order=3, R=5., r=1.5, n_segments=24, nfp=2, stellsym=True)
    d, currents = base.dofs, jnp.array([1e6, 1.2e6])

    def separation(d):
        return loss_coil_separation(Coils(Curves(d, n_segments=24, nfp=2, stellsym=True), currents=currents), 4.0)

    v = jnp.asarray(np.random.default_rng(0).standard_normal(d.shape))
    h = 1e-6
    fd = (separation(d + h * v) - separation(d - h * v)) / (2 * h)  # concrete calls first
    grad = jax.jit(jax.grad(separation))(d)
    np.testing.assert_allclose(jnp.vdot(grad, v), fd, rtol=1e-7)
    assert type(Coils(Curves(d), currents=[1e6, 1.2e6]).currents_scale) is float
    assert jax.jit(lambda d: Coils(Curves(d), currents=currents).currents_scale)(d) == 1.1e6

    gamma = DiscretizedCoils.from_Coils(Coils(base, currents=[1e6, 1.2e6])).gamma[:2]
    pts = jnp.array([5.2, 0.1, 0.3])

    def field_energy(g):
        return jnp.sum(BiotSavart(DiscretizedCoils(g, currents, nfp=2, stellsym=True)).B(pts) ** 2)

    w = jnp.asarray(np.random.default_rng(1).standard_normal(gamma.shape))
    fd = (field_energy(gamma + h * w) - field_energy(gamma - h * w)) / (2 * h)
    for grad in (jax.grad(field_energy), jax.jit(jax.grad(field_energy))):
        np.testing.assert_allclose(jnp.vdot(grad(gamma), w), fd, rtol=1e-7)


def test_discretized_scale_fixed_is_a_constant_of_the_gradient():
    """scale_fixed is computed once from max |gamma| and kept: where the maximum is attained twice (a symmetric curve)
    its derivative split the gradient of any loss of dofs_gamma, which differed from the finite difference at a fixed scale."""
    from essos.coils import CreateEquallySpacedCurves, DiscretizedCoils

    base = CreateEquallySpacedCurves(n_curves=2, order=3, R=5., r=1.5, n_segments=24, nfp=2, stellsym=True)
    gamma = DiscretizedCoils.from_Coils(Coils(base, currents=[1e6, 1.2e6])).gamma[:2]
    currents = jnp.array([1e6, 1.2e6])
    a = jnp.abs(gamma)
    assert int(jnp.sum(a >= a.max() * (1 - 1e-12))) == 2  # the tie
    scale = float(a.max())
    loss = lambda g, **kw: jnp.sum(DiscretizedCoils(g, currents, nfp=2, stellsym=True, **kw).dofs_gamma ** 2)
    w = jnp.asarray(np.random.default_rng(1).standard_normal(gamma.shape))
    h = 1e-6
    fd = (loss(gamma + h * w, scale_fixed=scale) - loss(gamma - h * w, scale_fixed=scale)) / (2 * h)
    np.testing.assert_allclose(jnp.vdot(jax.grad(loss)(gamma), w), fd, rtol=1e-7)


def test_jitted_coil_loss_gradient_reuses_cache_after_eager_call():
    from essos.coils import CreateEquallySpacedCurves
    from essos.fields import BiotSavart

    curves = CreateEquallySpacedCurves(1, 2, 1.7, 0.6, n_segments=16, nfp=1, stellsym=False)
    point = jnp.array([1.4, 0.1, 0.2])
    trace_count = 0

    def loss(log_scale):
        nonlocal trace_count
        trace_count += 1
        scale = jnp.exp(log_scale)
        scaled_curves = Curves(curves.dofs * scale, n_segments=16, stellsym=False,
                               scaling_factor=log_scale, scale_fixed=scale)
        coils = Coils(scaled_curves, [1.0e5], currents_scale=scale * 1.0e5)
        return jnp.sum(BiotSavart(coils).B(point) ** 2)

    args = jnp.array([0.0, 0.1])
    h = 1e-5
    expected = [(loss(arg + h) - loss(arg - h)) / (2 * h) for arg in args]
    trace_count = 0
    gradient = jax.jit(jax.grad(loss))
    for arg, derivative in zip(args, expected):
        np.testing.assert_allclose(gradient(arg), derivative, rtol=1e-7)
    assert trace_count == 1
