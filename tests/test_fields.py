import os
import numpy as np
import pytest
import numpy as np
from pathlib import Path
from essos.coils import Coils, Curves
from essos.fields import BiotSavart, Vmec, VMEC_WOUT_ARRAYS, _biot_savart
import jax
import jax.numpy as jnp
from jax import random, vmap

WOUT_FILE = os.path.join(os.path.dirname(__file__), "..", "examples", "input_files",
                         "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")

class MockCoils:
    def __init__(self):
        self.currents = jnp.array([1.0, 2.0, 3.0])
        self.gamma = random.uniform(random.PRNGKey(0), (3, 3, 3))
        self.gamma_dash = random.uniform(random.PRNGKey(0), (3, 3, 3))
        self.gamma_dashdash = random.uniform(random.PRNGKey(0), (3, 3, 3))
        self.dofs_curves = random.uniform(random.PRNGKey(0), (3, 3, 3))

def test_biot_savart_coil_chunks_match_direct_sum():
    coils = MockCoils()  # 3 coils: chunks of 2 pad, 3 fit in one step, 8 shrink to 3, None is the backend default
    point = jnp.array([0.3, -0.2, 0.5])
    dif = point - coils.gamma
    direct = 1e-7 * jnp.mean(jnp.einsum("i,iqk->qk", coils.currents, jnp.cross(coils.gamma_dash, dif)
                                        / jnp.linalg.norm(dif, axis=-1, keepdims=True)**3), axis=0)
    for chunk in (2, 3, 8, None):
        assert jnp.allclose(_biot_savart(point, coils.gamma, coils.gamma_dash, coils.currents, chunk), direct, rtol=1e-12)

def test_biot_savart_coil_chunks_have_the_gradient_of_the_direct_sum():
    # Reverse mode runs through the checkpointed scan: chunks of 2 pad the last step, chunk 3 is a single step.
    coils = MockCoils()
    point = jnp.array([0.3, -0.2, 0.5])
    def loss(gamma, gamma_dash, currents, chunk):
        return jnp.sum(_biot_savart(point, gamma, gamma_dash, currents, chunk)**2)
    args = (coils.gamma, coils.gamma_dash, coils.currents)
    reference = jax.grad(loss, argnums=(0, 1, 2))(*args, 3)
    for chunk in (1, 2):
        for got, ref in zip(jax.grad(loss, argnums=(0, 1, 2))(*args, chunk), reference):
            assert jnp.allclose(got, ref, rtol=1e-12, atol=1e-18)

@pytest.mark.parametrize("backend, n_coils, chunk, remaining", [
    ("cpu", 8, None, []), ("cpu", 9, None, []), ("cpu", 10, None, []),
    ("cpu", 11, None, [1]), ("cpu", 12, None, [1]), ("cpu", 16, None, [1]),
    ("cpu", 17, None, [2]),
    ("cpu", 10, 8, [1]), ("cpu", 11, 11, []), ("gpu", 11, None, []),
])
def test_biot_savart_coil_chunk_dispatch(monkeypatch, backend, n_coils, chunk, remaining):
    # The first chunk is evaluated outside the scan.
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    gamma = jnp.ones((n_coils, 4, 3))
    trace = jax.make_jaxpr(lambda g: _biot_savart(jnp.zeros(3), g, g, jnp.ones(n_coils), chunk))(gamma)
    assert [eq.params["length"] for eq in trace.jaxpr.eqns if eq.primitive.name == "scan"] == remaining

@pytest.mark.parametrize("n_coils, reference_chunk", [(9, 8), (10, 8), (11, 11), (17, 4)])
def test_biot_savart_default_coil_chunk_matches_other_chunks_in_value_jvp_and_vjp(n_coils, reference_chunk):
    keys = random.split(random.PRNGKey(1), 3)
    args = (random.uniform(keys[0], (n_coils, 16, 3), minval=-1.0, maxval=1.0),
            random.uniform(keys[1], (n_coils, 16, 3)), random.uniform(keys[2], (n_coils,), minval=0.5, maxval=1.5))
    point = jnp.array([2.1, -0.3, 0.4])
    field = lambda chunk: lambda *a: _biot_savart(point, *a, chunk)
    scale = float(jnp.max(jnp.abs(field(None)(*args))))
    np.testing.assert_allclose(field(None)(*args), field(reference_chunk)(*args), rtol=1e-13, atol=1e-14 * scale)
    for i in range(len(args)):
        tangents = tuple(jnp.ones_like(a) if i == j else jnp.zeros_like(a) for j, a in enumerate(args))
        np.testing.assert_allclose(jax.jvp(field(None), args, tangents)[1],
                                   jax.jvp(field(reference_chunk), args, tangents)[1],
                                   rtol=1e-12, atol=1e-13 * scale)
    loss = lambda chunk: lambda *a: jnp.sum(field(chunk)(*a) ** 2)
    for got, ref in zip(jax.grad(loss(None), argnums=(0, 1, 2))(*args), jax.grad(loss(reference_chunk), argnums=(0, 1, 2))(*args)):
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-13 * float(jnp.max(jnp.abs(ref))))

def test_biot_savart_coil_chunks_run_inside_shard_map():
    # A user's shard_map over points: the chunk sum varies over the mesh axis, so the scan carry must too.
    try:
        from jax import shard_map
    except ImportError:  # JAX < 0.7
        from jax.experimental.shard_map import shard_map
    from jax.sharding import Mesh, PartitionSpec as P
    coils, mesh = MockCoils(), Mesh(np.asarray(jax.devices()), ("d",))
    points = random.uniform(random.PRNGKey(1), (2 * len(jax.devices()), 3)) + 2.0
    field = jax.vmap(lambda p: _biot_savart(p, coils.gamma, coils.gamma_dash, coils.currents, 2))
    sharded = shard_map(field, mesh=mesh, in_specs=P("d"), out_specs=P("d"))
    np.testing.assert_allclose(jax.jit(sharded)(points), field(points), rtol=1e-13)

def test_biot_savart_initialization():
    coils = MockCoils()
    biot_savart = BiotSavart(coils)
    assert biot_savart.coils == coils
    assert jnp.allclose(biot_savart.coils.currents, coils.currents)
    assert jnp.allclose(biot_savart.coils.gamma, coils.gamma)
    assert jnp.allclose(biot_savart.coils.gamma_dash, coils.gamma_dash)


def test_biot_savart_cylindrical_interface_matches_cartesian_and_differentiates():
    dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(1.0).at[0, 1, 1].set(1.0)
    field = BiotSavart(Coils(Curves(dofs, n_segments=32, stellsym=False),
                              jnp.array([1.0e5])))
    R = jnp.array([[0.7, 0.8], [0.9, 1.0]])
    phi = jnp.array([[0.1, 0.2], [0.3, 0.4]])
    Z = jnp.array([[-0.2, -0.1], [0.1, 0.2]])
    br, bp, bz = field.b_cyl(R, phi, Z)
    xyz = jnp.stack((R * jnp.cos(phi), R * jnp.sin(phi), Z), axis=-1)
    B = jax.vmap(field.B)(xyz.reshape((-1, 3))).reshape(xyz.shape)
    expected = jnp.stack((B[..., 0] * jnp.cos(phi) + B[..., 1] * jnp.sin(phi),
                          -B[..., 0] * jnp.sin(phi) + B[..., 1] * jnp.cos(phi),
                          B[..., 2]))
    assert jnp.allclose(jnp.stack((br, bp, bz)), expected)
    derivative = jax.grad(lambda radius: jnp.sum(field.b_cyl(radius, phi, Z)[0]))(R)
    assert jnp.all(jnp.isfinite(derivative))


def test_section_flux_physical_measure_orientation_and_shape_derivative():
    from essos.fields import section_flux

    class Toroidal:
        def B(self, xyz):
            return 2.3 * jnp.array([-xyz[1], xyz[0], 0.0]) / (xyz[0]**2 + xyz[1]**2)

    polygon = jnp.array([[0.8, -0.2], [1.4, -0.2], [1.4, 0.5], [0.8, 0.5]])
    expected = 2.3 * np.log(1.4 / 0.8) * 0.7
    evaluate = jax.jit(lambda vertices: section_flux(Toroidal(), vertices, 0.37, order=12))
    np.testing.assert_allclose(evaluate(polygon), expected, rtol=2e-13)
    np.testing.assert_allclose(evaluate(polygon[::-1]), -expected, rtol=2e-13)
    # Move the two right vertices: the shape term is B_phi(R2) * height.
    direction = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    _, derivative = jax.jvp(evaluate, (polygon,), (direction,))
    np.testing.assert_allclose(derivative, 2.3 * 0.7 / 1.4, rtol=2e-12)
    np.testing.assert_allclose(jnp.sum(jax.grad(evaluate)(polygon) * direction), derivative, rtol=2e-12)
    np.testing.assert_allclose(jax.vmap(evaluate)(jnp.stack([polygon, polygon[::-1]])), [expected, -expected], rtol=2e-13)
    for invalid in (jnp.zeros((2, 2)), jnp.zeros((3, 3))):
        with pytest.raises(ValueError, match='vertices'):
            section_flux(Toroidal(), invalid)
    with pytest.raises(ValueError, match='order'):
        section_flux(Toroidal(), polygon, order=0)


def test_section_flux_concave_polygon_and_field_scaling():
    from essos.fields import section_flux

    polygon = jnp.array([[1., 0.], [3., 0.], [3., 1.], [2., 1.], [2., 2.], [1., 2.]])

    def flux(scale):
        class ConstantToroidal:
            def B(self, xyz):
                phi = jnp.arctan2(xyz[1], xyz[0])
                return scale * jnp.array([-jnp.sin(phi), jnp.cos(phi), 0.0])
        return section_flux(ConstantToroidal(), polygon, 0.63)

    np.testing.assert_allclose(jax.jit(jax.value_and_grad(flux))(2.0), [6.0, 3.0], atol=1e-13)
    np.testing.assert_allclose(flux(-2.0), -6.0, atol=1e-13)


def test_filament_potential_curl_and_closed_section_stokes():
    from essos.fields import section_flux
    # A tilted circular coil, away from the entire section polygon.
    dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(2.0).at[0, 2, 1].set(2.0)
    field = BiotSavart(Coils(Curves(dofs, n_segments=128, stellsym=False), jnp.array([1.0e5])))
    point = jnp.array([0.8, 0.2, 0.1])
    da = jax.jacfwd(field.A)(point)
    curl = jnp.array([da[2, 1]-da[1, 2], da[0, 2]-da[2, 0], da[1, 0]-da[0, 1]])
    np.testing.assert_allclose(curl, field.B(point), rtol=2e-13, atol=1e-14)
    polygon = jnp.array([[0.6, -0.2], [1.0, -0.2], [1.0, 0.2], [0.6, 0.2]])
    nodes, weights = np.polynomial.legendre.leggauss(16)
    first, delta = polygon, jnp.roll(polygon, -1, axis=0)-polygon
    locations = first[:, None, :] + (jnp.asarray(nodes)+1)[None, :, None] * delta[:, None, :] / 2
    xyz = jnp.stack([locations[..., 0], jnp.zeros_like(locations[..., 0]), locations[..., 1]], -1)
    potential = jax.vmap(field.A)(xyz.reshape(-1, 3)).reshape(xyz.shape)
    # CCW in R,Z has physical normal -e_phi, so the action has opposite sign.
    circulation = jnp.einsum('eqi,ei,q->', potential[..., jnp.array([0, 2])], delta, jnp.asarray(weights)/2)
    np.testing.assert_allclose(section_flux(field, polygon, order=12), -circulation, rtol=2e-12, atol=1e-14)
    # A smooth single-valued gauge chi=x^2*z+0.7*y^2 has zero closed circulation.
    gauge = jnp.stack([2*xyz[..., 0]*xyz[..., 2], 1.4*xyz[..., 1], xyz[..., 0]**2], -1)
    gauged = jnp.einsum('eqi,ei,q->', (potential+gauge)[..., jnp.array([0, 2])], delta, jnp.asarray(weights)/2)
    np.testing.assert_allclose(gauged, circulation, atol=1e-14)

# def test_biot_savart_B():
#     coils = MockCoils()
#     biot_savart = BiotSavart(coils)
#     points = jnp.array([0.5, 0.5, 0.5])
#     B = biot_savart.B(points)
#     assert jnp.allclose(B, jnp.array([3.55775012e-06, -2.32378352e-06, -1.23396660e-06]))

# def test_biot_savart_B_covariant():
#     coils = MockCoils()
#     biot_savart = BiotSavart(coils)
#     points = jnp.array([0.5, 0.5, 0.5])
#     B_covariant = biot_savart.B_covariant(points)
#     assert jnp.allclose(B_covariant, jnp.array([3.55775012e-06, -2.32378352e-06, -1.23396660e-06]))

# def test_biot_savart_B_contravariant():
#     coils = MockCoils()
#     biot_savart = BiotSavart(coils)
#     points = jnp.array([0.5, 0.5, 0.5])
#     B_contravariant = biot_savart.B_contravariant(points)
#     assert jnp.allclose(B_contravariant, jnp.array([3.55775012e-06, -2.32378352e-06, -1.23396660e-06]))

# def test_biot_savart_AbsB():
#     coils = MockCoils()
#     biot_savart = BiotSavart(coils)
#     points = jnp.array([0.5, 0.5, 0.5])
#     AbsB = biot_savart.AbsB(points)
#     assert jnp.allclose(AbsB, 4.42495529e-06)

# def test_biot_savart_dB_by_dX():
#     coils = MockCoils()
#     biot_savart = BiotSavart(coils)
#     points = jnp.array([0.5, 0.5, 0.5])
#     dB_by_dX = biot_savart.dB_by_dX(points)
#     assert jnp.allclose(dB_by_dX[0], jnp.array([6.80204469e-05, 2.29490027e-05, 7.88513155e-05]))

# def test_biot_savart_dAbsB_by_dX():
#     coils = MockCoils()
#     biot_savart = BiotSavart(coils)
#     points = jnp.array([0.5, 0.5, 0.5])
#     dAbsB_by_dX = biot_savart.dAbsB_by_dX(points)
#     assert jnp.allclose(dAbsB_by_dX, jnp.array([7.16688661e-05, 3.82872752e-05, 1.01490560e-04]))

def test_vmec_from_arrays_matches_wout_file():
    vmec = Vmec(WOUT_FILE)
    rebuilt = Vmec.from_arrays(nfp=np.int64(vmec.nfp), ns=jnp.asarray(vmec.ns),
                               **{name: getattr(vmec, name) for name in VMEC_WOUT_ARRAYS})
    points = jnp.array([[0.3, 0.4, 0.5], [0.7, 1.2, 0.2], [0.9, 3.0, 1.1]])

    assert (rebuilt.nfp, rebuilt.ns, rebuilt.mpol, rebuilt.ntor) == (vmec.nfp, vmec.ns, vmec.mpol, vmec.ntor)
    assert jnp.array_equal(vmap(rebuilt.B)(points), vmap(vmec.B)(points))
    assert jnp.array_equal(vmap(rebuilt.AbsB)(points), vmap(vmec.AbsB)(points))
    assert jnp.array_equal(rebuilt.surface.gamma, vmec.surface.gamma)

def test_vmec_guiding_center_quantities_are_fused_and_need_no_spline_solve():
    vmec = Vmec(WOUT_FILE, ntheta=8, nphi=8)
    for point in jnp.array([[1e-4, 0.4, 0.5], [0.7, 1.2, 0.2], [1.1, 3.0, 1.1]]):
        separate = (vmec.B_covariant(point), vmec.B_contravariant(point), vmec.AbsB(point), vmec.dAbsB_by_dX(point),
                    vmec.curl_b(point), vmec.kappa(point), vmec.sqrtg(point))
        for fused, single in zip(vmec.gc_quantities(point), separate):
            np.testing.assert_allclose(fused, single, rtol=1e-13, atol=1e-13 * float(jnp.max(jnp.abs(single))))
    # The spline nodes are pytree leaves: traced tables are solved once per field, not in every evaluation.
    assert "tridiagonal_solve" not in str(jax.make_jaxpr(lambda field: field.gc_quantities(point))(vmec))

def test_vmec_static_key_compares_numpy_jax_and_list_mode_numbers_by_value():
    from essos.fields import _VmecStatic
    mode = [0, 1, 1]
    keys = [_VmecStatic((("nfp", 2), ("xm", kind(mode))), ()) for kind in (np.asarray, jnp.asarray, list, tuple)]
    assert all(key == keys[0] and hash(key) == hash(keys[0]) for key in keys)
    assert keys[0] != _VmecStatic((("nfp", 2), ("xm", np.asarray([0, 1, 2]))), ())
    assert keys[0] != _VmecStatic((("nfp", 2), ("xm", np.asarray([[0, 1, 1]]))), ())
    assert _VmecStatic((("nfp", np.int64(2)),), ()) == _VmecStatic((("nfp", 2),), ())


def test_vmec_with_numpy_mode_numbers_traces_twice_through_the_same_jit():
    vmec = Vmec(WOUT_FILE, ntheta=8, nphi=8)

    def build(scale):
        arrays = {name: getattr(vmec, name) for name in VMEC_WOUT_ARRAYS}
        arrays.update({name: np.asarray(arrays[name]) for name in ("xm", "xn", "xm_nyq", "xn_nyq")},
                      bsupumnc=vmec.bsupumnc * scale, bsupvmnc=vmec.bsupvmnc * scale)  # |B| = sqrt(g_ij B^i B^j) is linear in B^contra
        return Vmec.from_arrays(nfp=vmec.nfp, ns=vmec.ns, ntheta=8, nphi=8, **arrays)

    absb = jax.jit(lambda field: field.AbsB(jnp.array([0.5, 0.3, 0.2])))
    first, second = absb(build(1.0)), absb(build(1.1))
    np.testing.assert_allclose(second, 1.1 * first, rtol=1e-10)


def test_vmec_from_an_in_memory_wout_matches_the_file():
    from types import SimpleNamespace
    vmec = Vmec(WOUT_FILE)
    wout = SimpleNamespace(nfp=vmec.nfp, ns=vmec.ns, lasym=False, rmns=jnp.ones(1),
                           **{name: getattr(vmec, name) for name in VMEC_WOUT_ARRAYS})
    memory = Vmec(wout)
    assert memory.wout_filename is None and memory.rmns is None
    point = jnp.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(memory.B_contravariant(point), vmec.B_contravariant(point), rtol=1e-14)


def test_vmec_from_arrays_is_differentiable_in_the_coefficients():
    vmec = Vmec(WOUT_FILE)
    arrays = {name: getattr(vmec, name) for name in VMEC_WOUT_ARRAYS}
    point = jnp.array([0.7, 1.2, 0.2])

    traced = []

    def AbsB_of_scale(scale):
        traced.append(scale)
        return Vmec.from_arrays(nfp=vmec.nfp, ns=vmec.ns, **{**arrays, 'bsupumnc': arrays['bsupumnc']*scale,
                                                            'bsupvmnc': arrays['bsupvmnc']*scale}).AbsB(point)

    evaluate = jax.jit(jax.value_and_grad(AbsB_of_scale))
    for scale in (1.0, 1.1):
        value, gradient = evaluate(scale)
        assert jnp.isclose(value, scale * vmec.AbsB(point))
        assert jnp.isclose(gradient, vmec.AbsB(point))
    assert len(traced) == 1

def test_combined_field_sums_correctly():
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import CombinedField

    curves = CreateEquallySpacedCurves(n_curves=2, order=1, R=1.0, r=0.3,
                                       n_segments=20, nfp=2, stellsym=True)
    field = BiotSavart(Coils(curves=curves, currents=[1e5] * 2))
    points = jnp.array([0.5, 0.5, 0.5])

    assert jnp.allclose(CombinedField(field, field).B(points), 2 * field.B(points))
    assert jnp.allclose(CombinedField(field, field, field).B(points), 3 * field.B(points))


def test_combined_field_requires_at_least_one_field():
    from essos.fields import CombinedField

    with pytest.raises(ValueError):
        CombinedField()


def _two_vmec_parts():
    """A wout and a copy with every Nyquist mode of its B tables reweighted: the sum is proportional to neither.

    The copy is an algebraic test object, not an equilibrium (its B_i, B^i and |B| no longer obey B_i = g_ij B^j).
    """
    vmec = Vmec(WOUT_FILE)
    arrays = {name: getattr(vmec, name) for name in VMEC_WOUT_ARRAYS}
    weight = 1 + 0.5 * np.cos(np.asarray(vmec.xm_nyq) + 0.3 * np.asarray(vmec.xn_nyq))
    for name in ("bsubsmns", "bsubumnc", "bsubvmnc", "bsupumnc", "bsupvmnc", "bmnc"):
        arrays[name] = arrays[name] * weight
    return vmec, Vmec.from_arrays(nfp=vmec.nfp, ns=vmec.ns, **arrays)


COMBINED_POINTS = jnp.array([[0.5, 0.3, 0.2], [0.2, 1.0, 0.4], [0.8, 2.5, 1.1]])


def test_combined_field_covariant_components_are_the_sum_of_its_parts():
    """B_i is linear in the field, so B_i of a sum in one coordinate system is the sum over its parts."""
    from essos.fields import CombinedField

    parts = _two_vmec_parts()
    combined = CombinedField(*parts)
    for x in COMBINED_POINTS:
        for name in ("B_covariant", "B_contravariant", "B"):
            expected = sum(getattr(f, name)(x) for f in parts)
            np.testing.assert_allclose(getattr(combined, name)(x), expected, rtol=1e-13, atol=1e-13 * jnp.linalg.norm(expected))


def test_combined_field_curvature_is_that_of_the_sum_of_its_parts():
    """kappa_i = b^j (d_j b_i - d_i b_j) with b_i = B_i/|B|, b^j = B^j/|B| (b . grad b = -b x curl b for b^2 = 1).

    The reference sums the parts' B_i, B^i and Cartesian B (|B| = |sum B|, the norm CombinedField uses) and
    differentiates by forward mode; it calls neither CombinedField nor curl b. Both sides are one expression
    in a different order over sums of Nyquist modes in double precision: 1e-12 relative is rounding. The
    approach follows pull request 129.
    """
    from essos.fields import CombinedField

    parts = _two_vmec_parts()
    combined = CombinedField(*parts)

    def b(x, components):
        B = (sum(f.B_covariant(x) for f in parts), sum(f.B_contravariant(x) for f in parts))[components]
        return B / jnp.linalg.norm(sum(f.B(x) for f in parts))

    def reference(x):
        db_cov = jax.jacfwd(b)(x, 0)  # [i, j] = d_j b_i
        return (db_cov - db_cov.T) @ b(x, 1)

    compiled = jax.jit(lambda field, x: field.kappa(x))
    for x in COMBINED_POINTS:
        kappa = reference(x)
        np.testing.assert_allclose(combined.kappa(x), kappa, rtol=1e-12, atol=1e-12 * jnp.linalg.norm(kappa))
        np.testing.assert_allclose(compiled(combined, x), kappa, rtol=1e-12, atol=1e-12 * jnp.linalg.norm(kappa))


def test_combined_field_covariant_gradient_is_the_sum_of_its_parts():
    """d/d(bsubumnc of the first part) of a functional of B_i of the sum equals that through the first part alone."""
    from essos.fields import CombinedField

    parts = _two_vmec_parts()
    x = COMBINED_POINTS[0]
    other = parts[1].B_covariant(x)

    def through_sum(first):
        return jnp.sum(CombinedField(first, parts[1]).B_covariant(x) ** 2)

    def by_hand(first):
        return jnp.sum((first.B_covariant(x) + other) ** 2)

    got, expected = jax.grad(through_sum)(parts[0]).bsubumnc, jax.grad(by_hand)(parts[0]).bsubumnc
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())


def test_combined_vmec_field_runs_through_the_guiding_centre_quantities():
    """The tracers call dynamics._gc_quantities; a Vmec-only combination must go through it.

    Tolerance: CombinedField keeps |B| = |sum B| (Cartesian), Vmec uses its bmnc table; on this wout the two
    differ so that the curvature differs by up to 2.5e-3 relative (median 2.2e-4) on a 9x12x6 grid. 1e-2 bounds that spectral
    difference, far below the O(1) error of a Cartesian B_i.
    """
    from essos.dynamics import _gc_quantities
    from essos.fields import CombinedField

    vmec = Vmec(WOUT_FILE)
    for x in COMBINED_POINTS:
        kappa = _gc_quantities(CombinedField(vmec), x)[5]
        np.testing.assert_allclose(kappa, vmec.kappa(x), rtol=1e-2, atol=1e-2 * jnp.linalg.norm(vmec.kappa(x)))


def test_combined_field_refuses_fields_in_different_coordinates():
    """Coils live in Cartesian x, y, z and VMEC in (s, theta, phi): a sum of their components means nothing."""
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import CombinedField

    curves = CreateEquallySpacedCurves(n_curves=2, order=1, R=1.0, r=0.3, n_segments=20, nfp=2, stellsym=True)
    coils = BiotSavart(Coils(curves=curves, currents=[1e5] * 2))
    with pytest.raises(ValueError, match="coordinates"):
        CombinedField(coils, Vmec(WOUT_FILE))
    with pytest.raises(ValueError, match="coordinates"):
        CombinedField(CombinedField(Vmec(WOUT_FILE)), coils)


def test_time_dependent_field_takes_a_bare_vmec_and_refuses_what_it_cannot_induce():
    """A bare Vmec is wrapped like a bare MagneticField; VMEC coordinates carry no vector potential, so Faraday's
    law needs inductive=False (the message says so), and a BoozerField, which has no B components, is refused."""
    from essos.boozer import BoozerField
    from essos.fields import TimeDependentField

    vmec = Vmec(WOUT_FILE)
    td = TimeDependentField(vmec, lambda t: jnp.array([2.0]), inductive=False)
    x = jnp.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(td.B_contravariant(x), 2 * vmec.B_contravariant(x), rtol=1e-14)
    with pytest.raises(ValueError, match="inductive=False") as error:
        TimeDependentField(vmec, lambda t: jnp.array([1.0]))
    assert "poincare" not in str(error.value)
    with pytest.raises(TypeError, match="BoozerField"):
        TimeDependentField(object.__new__(BoozerField), lambda t: jnp.array([1.0]))



WOUT_QA = str(Path(__file__).resolve().parents[1] / "examples" / "input_files"
              / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")


def test_vmec_fourier_modes_are_regular_on_the_axis():
    """Odd-m modes go as sqrt(s) near the axis; linear interpolation in s left
    them finite there, so |B| depended on theta on the axis itself."""
    from essos.fields import Vmec

    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    theta = jnp.linspace(0, 2 * jnp.pi, 32, endpoint=False)

    def on_circle(fun, s):
        points = jnp.stack([jnp.full_like(theta, s), theta, jnp.full_like(theta, 0.3)], 1)
        return jax.vmap(fun)(points)

    d_theta = [jnp.abs(on_circle(vmec.dAbsB_by_dX, s)[:, 1]).max() / jnp.sqrt(s) for s in (1e-8, 1e-4)]
    assert d_theta[0] < 1.1 * d_theta[1]
    axis = vmec.to_xyz(jnp.array([0.0, 0.0, 0.3]))
    radius = [jnp.linalg.norm(on_circle(vmec.to_xyz, s) - axis, axis=1).max() for s in (1e-6, 1e-4)]
    assert radius[0] / radius[1] == pytest.approx(0.1, rel=1e-2)
    AbsB = on_circle(vmec.AbsB, 1e-6)
    assert jnp.abs(jnp.linalg.norm(on_circle(vmec.B, 1e-6), axis=1) / AbsB - 1).max() < 0.05
    # sqrt(g) J^phi = d_s B_theta - d_theta B_s: its m = 1 part vanishes on the axis instead of
    # tending to a constant (linear interpolation) or growing as 1/sqrt(s) (inconsistent B_s).
    current = [jnp.abs(on_circle(lambda p: vmec.sqrtg(p) * vmec.curl_B(p)[2], s)).max() for s in (1e-8, 1e-4)]
    assert current[0] < 0.5 * current[1]


WOUT_ARIES = str(Path(WOUT_QA).parent / "wout_n3are_R7.75B5.7.nc")
WOUT_QH_BETA = str(Path(WOUT_QA).parent / "wout_QH_simple_finite_scaled.nc")


@pytest.mark.parametrize("wout, bmnc_bound", [(WOUT_QA, 1e-4), (WOUT_ARIES, 2.5e-4), (WOUT_QH_BETA, 1e-3)])
def test_vmec_abs_b_and_b_covariant_come_from_the_metric_and_b_contravariant(wout, bmnc_bound):
    """The guiding-centre equations conserve W = m v_par^2/2 + mu |B| (mu fixed) only if |B|^2 = B_cov.B^contra.
    VMEC2000 low-pass filters B_u, B_v to the geometry spectrum before writing the wout (jxbforce.f), so bmnc, bsub and
    bsup disagree by up to 1.3e-3 at the edge. B_cov is therefore g_ij B^j, with g_ij = e_i.e_j from the R, Z series,
    and |B| = sqrt(B_cov.B^contra): an identity to rounding, B_i = e_i.B with e_i the columns of d(xyz)/d(s, theta,
    phi). |B| then differs from bmnc by VMEC's own discretization, which depends on the equilibrium: on a 24 x 24 angle
    grid at s = 1, at most 4.4e-5 (QA), 2.1e-4 (ARIES-CS) and 7.4e-4 (QH, 5% beta); 2.2e-5, 4.5e-5 and 5.0e-4 here."""
    vmec = Vmec(wout, ntheta=8, nphi=8)
    k1, k2, k3 = random.split(random.key(0), 3)
    points = jnp.stack([jnp.r_[1e-4, 1.0, random.uniform(k1, (62,))], random.uniform(k2, (64,), maxval=2 * jnp.pi),
                        random.uniform(k3, (64,), maxval=2 * jnp.pi)], axis=1)
    B_contra, B_cov, AbsB = vmap(vmec.B_contravariant)(points), vmap(vmec.B_covariant)(points), vmap(vmec.AbsB)(points)
    assert jnp.abs(1 - jnp.sum(B_cov * B_contra, axis=1) / AbsB**2).max() < 1e-13
    e_dot_B = jnp.einsum('nki,nk->ni', vmap(jax.jacfwd(vmec.to_xyz))(points), vmap(vmec.B)(points))
    np.testing.assert_allclose(B_cov, e_dot_B, rtol=0, atol=1e-12 * jnp.abs(B_cov).max())
    bmnc = vmap(lambda p: vmec._nyquist_series(p)['bmnc'][0])(points)
    assert jnp.abs(AbsB / bmnc - 1).max() < bmnc_bound


@pytest.mark.parametrize("wout", [WOUT_QA, WOUT_ARIES])
def test_vmec_curvature_is_that_of_the_traced_field(wout):
    """kappa_i = e_i.(b.grad b) with b = B/|B| from the Cartesian Vmec.B (differential geometry, by automatic
    differentiation). With B_cov from the filtered bsub tables kappa differed from it by up to 8% at s = 0.9."""
    vmec = Vmec(wout, ntheta=8, nphi=8)
    b = lambda p: vmec.B(p) / jnp.linalg.norm(vmec.B(p))  # noqa: E731
    for point in (jnp.array([0.1, 0.3, 0.2]), jnp.array([0.5, 2.0, 1.0]), jnp.array([0.9, 4.0, 0.4])):
        b_dot_grad_b = jax.jacfwd(b)(point) @ (vmec.B_contravariant(point) / vmec.AbsB(point))
        expected = jax.jacfwd(vmec.to_xyz)(point).T @ b_dot_grad_b
        np.testing.assert_allclose(vmec.kappa(point), expected, rtol=1e-10, atol=1e-10 * jnp.abs(expected).max())


def test_vmec_radial_interpolation_keeps_grid_values_and_m0_modes():
    from essos.fields import Vmec, _radial_interp

    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    k = 7
    assert jnp.allclose(_radial_interp(vmec.s_half_grid[k], vmec.s_half_grid, vmec.bmnc, vmec.xm_nyq, half_grid=True),
                        vmec.bmnc[k + 1])
    assert jnp.allclose(_radial_interp(vmec.s_full_grid[k], vmec.s_full_grid, vmec.rmnc, vmec.xm),
                        vmec.rmnc[k])
    s = 0.3141
    m0 = vmec.xm == 0
    linear = jax.vmap(lambda row: jnp.interp(s, vmec.s_full_grid, row))(vmec.rmnc[:, m0].T)
    assert jnp.allclose(_radial_interp(s, vmec.s_full_grid, vmec.rmnc, vmec.xm)[m0], linear, rtol=1e-4, atol=1e-6)
    # The s derivative is continuous across a grid point (a jump there traps adaptive guiding-center steps).
    d = jax.jacfwd(lambda s: _radial_interp(s, vmec.s_full_grid, vmec.rmnc, vmec.xm))
    node = vmec.s_full_grid[k]
    assert jnp.allclose(d(node - 1e-9), d(node + 1e-9), rtol=1e-6, atol=1e-9)
    # So is the second one: a jump there gives the adaptive integrator an uncontrolled tangent error.
    d2 = jax.jacfwd(d)
    assert jnp.abs(d2(node - 1e-12) - d2(node + 1e-12)).max() < 1e-8 * jnp.abs(d2(node)).max()


def test_vmec_radial_interpolation_is_c2_across_the_last_half_grid_point_and_beyond():
    """A kink in the second derivative at the end of the half grid gives the adaptive integrator an uncontrolled tangent error."""
    from essos.fields import Vmec, _radial_interp

    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    d2 = jax.jacfwd(jax.jacfwd(lambda s: _radial_interp(s, vmec.s_half_grid, vmec.bmnc, vmec.xm_nyq, half_grid=True)))
    node = vmec.s_half_grid[-1]
    scale = jnp.abs(d2(node - 1e-9)).max()
    assert jnp.abs(d2(node - 1e-9) - d2(node + 1e-9)).max() < 1e-5 * scale
    assert jnp.isfinite(d2(1.0)).all()


def test_vmec_analytic_derivatives_match_automatic_differentiation():
    from essos.fields import Vmec

    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    for point in (jnp.array([0.3, 0.4, 0.5]), jnp.array([1e-3, 2.0, 1.0]), jnp.array([0.97, 5.0, 3.0])):
        assert jnp.allclose(vmec.dAbsB_by_dX(point), jax.grad(vmec.AbsB)(point), rtol=1e-12, atol=1e-12)
        expected = jax.jacfwd(vmec.B_covariant)(point)  # rounding, relative to the largest entry
        np.testing.assert_allclose(vmec.grad_B_covariant(point), expected, rtol=0, atol=1e-11 * jnp.abs(expected).max())


@pytest.mark.parametrize("make", [lambda: Vmec(WOUT_QA, ntheta=8, nphi=8),
                                  lambda: Vmec.from_arrays(**_asymmetric_vmec_arrays(0.37, 2), ntheta=8, nphi=8)],
                         ids=["QA", "asymmetric-nfp1"])
def test_vmec_basis_derivatives_match_forward_mode(make):
    """The analytic derivatives d_k e_i of the Jacobian columns, from the second derivatives of the R, Z series
    (radially, of their spline), equal forward-mode differentiation of the first-derivative series to rounding."""
    vmec = make()
    for point in (jnp.array([1e-4, 2.3, 7.1]), jnp.array([0.5, -1.0, 0.4]), jnp.array([1.0, 5.0, -3.0])):
        d_basis = vmec._basis(point)[1]
        expected = jax.jacfwd(lambda p: vmec._basis(p)[0])(point)
        np.testing.assert_allclose(d_basis, expected, rtol=0, atol=1e-14 * jnp.abs(expected).max())


def test_vmec_cartesian_field_derivatives_match_the_spectral_field():
    from essos.fields import Vmec
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    for point in (jnp.array([0.5, 0.7, 0.3]), jnp.array([0.37, 2.0, 0.3])):
        jacobian = jax.jacfwd(vmec.to_xyz)(point)
        B = vmec.B(point)
        np.testing.assert_allclose(jnp.linalg.solve(jacobian, B)[0], 0, atol=1e-12)  # B.grad s
        grad_absB = jax.grad(lambda x: jnp.linalg.norm(vmec.B(x)))(point)
        np.testing.assert_allclose(grad_absB[0], vmec.dAbsB_by_dX(point)[0], rtol=5e-3)
        div_B = jnp.trace(jax.jacfwd(vmec.B)(point) @ jnp.linalg.inv(jacobian))
        assert abs(div_B) * vmec.r_axis < 1e-2 * jnp.linalg.norm(B)


def test_vmec_mode_tolerance_keeps_the_field():
    from essos.fields import Vmec

    full = Vmec(WOUT_QA, ntheta=8, nphi=8)
    truncated = Vmec(WOUT_QA, ntheta=8, nphi=8, mode_tolerance=1e-3)
    assert truncated.len_xm_nyq < full.len_xm_nyq and len(truncated.xm) < len(full.xm)
    assert truncated.bmnc.shape == (full.bmnc.shape[0], truncated.len_xm_nyq)
    points = jnp.array([[0.2, 0.1, 0.3], [0.7, 2.0, 1.0]])
    for name in ("AbsB", "B_contravariant", "to_xyz"):
        a, b = jax.vmap(getattr(full, name))(points), jax.vmap(getattr(truncated, name))(points)
        assert jnp.abs(a - b).max() < 5e-3 * jnp.abs(a).max()
    rebuilt = Vmec.from_arrays(nfp=full.nfp, ns=full.ns, ntheta=8, nphi=8, mode_tolerance=1e-3,
                               **{name: getattr(full, name) for name in VMEC_WOUT_ARRAYS})
    assert jnp.array_equal(rebuilt.xm_nyq, truncated.xm_nyq) and jnp.array_equal(rebuilt.xm, truncated.xm)
    assert jnp.array_equal(jax.vmap(rebuilt.AbsB)(points), jax.vmap(truncated.AbsB)(points))


def test_vmec_flux_coordinates_gradient_in_the_surface_is_finite_in_reverse_mode():
    """Reverse mode used to give NaN at points where the Newton inversion converges exactly: its iterations were differentiated."""
    from essos.fields import Vmec

    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    arrays = {name: getattr(vmec, name) for name in VMEC_WOUT_ARRAYS}
    xyz = jnp.array([[10.547857968497258, -4.418389073898554, 0.15706857515147074],
                     [11.444576424285373, 0.0011546032999600522, 1.9023593019105387]])

    def flux(scale):
        rows = jnp.ones(vmec.ns).at[-1].set(scale)[:, None]
        field = Vmec.from_arrays(nfp=vmec.nfp, ns=vmec.ns, ntheta=8, nphi=8,
                                 **{**arrays, 'rmnc': arrays['rmnc'] * rows, 'zmns': arrays['zmns'] * rows})
        return jax.vmap(lambda x: field.flux_coordinates(x)[0])(xyz)

    reverse, forward = jax.jacrev(flux)(1.0), jax.jacfwd(flux)(1.0)
    finite_difference = (flux(1.0 + 1e-6) - flux(1.0 - 1e-6)) / 2e-6
    assert jnp.isfinite(reverse).all()
    np.testing.assert_allclose(reverse, forward, atol=1e-8)
    np.testing.assert_allclose(reverse, finite_difference, rtol=1e-4, atol=1e-6)


def test_vmec_flux_coordinates_invert_to_xyz_and_boundary_distance_is_signed():
    from essos.fields import Vmec

    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    rng = np.random.default_rng(0)
    points = jnp.asarray(np.c_[rng.uniform(1e-3, 1, 40)**2, rng.uniform(0, 2 * np.pi, 40), rng.uniform(0, 2 * np.pi, 40)])
    xyz = jax.vmap(vmec.to_xyz)(points)
    flux, residual = jax.vmap(vmec.flux_coordinates)(xyz)
    assert residual.max() < 1e-10
    assert jnp.allclose(flux[:, 0], points[:, 0], atol=1e-10)
    assert jnp.allclose(jax.vmap(vmec.to_xyz)(flux), xyz, atol=1e-10)
    lcfs = jax.vmap(vmec.to_xyz)(points.at[:, 0].set(1.0))
    axis = jax.vmap(vmec.to_xyz)(points.at[:, 0].set(0.0))
    distance = jax.vmap(vmec.boundary_distance)
    assert jnp.abs(distance(lcfs)).max() < 1e-10
    assert (distance(jax.vmap(vmec.to_xyz)(points.at[:, 0].set(0.8))) > 0).all()
    outward = (lcfs - axis) / jnp.linalg.norm(lcfs - axis, axis=1)[:, None]
    assert (distance(lcfs + 0.05 * outward) < 0).all()


def test_external_field_wraps_batched_sources():
    from essos.coils import Coils
    from essos.fields import ExternalField

    coils = BiotSavart(Coils.from_json(str(Path(__file__).resolve().parents[1] / "examples" / "input_files"
                                           / "ESSOS_biot_savart_LandremanPaulQA.json")))
    batched = lambda xyz: jax.vmap(coils.B)(xyz)  # noqa: E731

    class Cylindrical:
        def b_cyl(self, R, phi, Z):
            B = batched(jnp.stack([R * jnp.cos(phi), R * jnp.sin(phi), Z], axis=-1))
            return (B[:, 0] * jnp.cos(phi) + B[:, 1] * jnp.sin(phi),
                    -B[:, 0] * jnp.sin(phi) + B[:, 1] * jnp.cos(phi), B[:, 2])

    class Batched:
        B = staticmethod(batched)

    x = jnp.array([1.1, 0.2, 0.05])
    for source in (batched, Batched(), Cylindrical()):
        field = ExternalField(source)
        assert jnp.allclose(field.B(x), coils.B(x), rtol=1e-12) and jnp.array_equal(field.to_xyz(x), x)
        assert jnp.allclose(field.dAbsB_by_dX(x), jax.grad(coils.AbsB)(x), rtol=1e-9)
        assert jnp.allclose(field.curl_b(x), coils.curl_b(x), rtol=1e-8, atol=1e-12)
        assert jnp.allclose(field.kappa(x), coils.kappa(x), rtol=1e-8, atol=1e-12)


def test_fused_guiding_center_quantities_match_the_separate_methods():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart, MagneticField

    curves = CreateEquallySpacedCurves(n_curves=2, order=2, R=1.7, r=0.6, nfp=2, stellsym=True)
    field = BiotSavart(Coils(curves=curves, currents=[1.1e6, 0.9e6]))
    rng = np.random.default_rng(4)
    points = jnp.asarray(rng.normal(scale=0.2, size=(6, 3)) + np.array([1.7, 0.1, 0.05]))
    fused = jax.vmap(field.gc_quantities)(points)
    generic = jax.vmap(lambda p: MagneticField.gc_quantities(field, p))(points)
    for a, b in zip(fused, generic):
        np.testing.assert_allclose(np.broadcast_to(a, np.shape(b)), b, rtol=1e-9, atol=1e-12)


def test_surface_from_input_file_matches_the_wout_boundary():
    from essos.fields import Vmec
    from essos.surfaces import SurfaceRZFourier

    input_file = WOUT_QA.replace("wout_LandremanPaul2021_QA_reactorScale_lowres.nc",
                                 "input.LandremanPaul2021_QA_reactorScale_lowres")
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8, close=False)
    wout_surface = vmec.surface
    # The input lists m=5 coefficients that MPOL=5 excludes, as in VMEC.
    surface = SurfaceRZFourier.from_input_file(input_file, ntheta=8, nphi=8, close=False)
    assert (surface.nfp, surface.mpol, surface.ntor) == (2, 4, 5)
    assert jnp.abs(surface.gamma - wout_surface.gamma).max() < 2e-5
    full = SurfaceRZFourier.from_input_file(input_file, ntheta=8, nphi=8, close=False, mpol=5)
    assert jnp.abs(full.gamma - wout_surface.gamma).max() > 5e-4


def _circular_loop(radius=1.3, current=2.5e5, n_segments=64):
    """One counterclockwise circular filament in the xy plane."""
    dofs = jnp.zeros((1, 3, 3))
    dofs = dofs.at[0, 0, 2].set(radius)  # x = R cos(theta)
    dofs = dofs.at[0, 1, 1].set(radius)  # y = R sin(theta)
    return Coils(
        Curves(dofs, n_segments=n_segments, nfp=1, stellsym=False),
        jnp.array([current]),
    )


def _axis_field_derivatives(radius, current, z):
    """Bz and its first three z derivatives for an ideal circular loop."""
    # mu_0 / 2 in SI units; this is independent of ESSOS's quadrature kernel.
    coefficient = 2.0 * jnp.pi * 1.0e-7 * current * radius**2
    q = radius**2 + z**2
    field = coefficient * q**(-1.5)
    first = -3.0 * coefficient * z * q**(-2.5)
    second = -3.0 * coefficient * (radius**2 - 4.0 * z**2) * q**(-3.5)
    third = 15.0 * coefficient * z * (3.0 * radius**2 - 4.0 * z**2) * q**(-4.5)
    return field, first, second, third


def _axis_cartesian_tensors(radius, current, z):
    """Full Cartesian B derivative tensors through third order on the axis.

    The entries follow from the source-free axisymmetric expansion

      Bz = F - (x**2 + y**2) F'' / 4 + ...
      (Bx, By) = -(x, y) F' / 2
                 + (x, y) (x**2 + y**2) F''' / 16 + ... .
    """
    field, first, second, third = _axis_field_derivatives(radius, current, z)
    tensors = [jnp.array([0.0, 0.0, field])]

    d1 = jnp.zeros((3, 3))
    d1 = d1.at[0, 0].set(-first / 2).at[1, 1].set(-first / 2)
    d1 = d1.at[2, 2].set(first)
    tensors.append(d1)

    d2 = jnp.zeros((3, 3, 3))
    for output, radial in ((0, 0), (1, 1)):
        d2 = d2.at[output, radial, 2].set(-second / 2)
        d2 = d2.at[output, 2, radial].set(-second / 2)
    d2 = d2.at[2, 0, 0].set(-second / 2)
    d2 = d2.at[2, 1, 1].set(-second / 2)
    d2 = d2.at[2, 2, 2].set(second)
    tensors.append(d2)

    d3 = jnp.zeros((3, 3, 3, 3))
    for output, radial, transverse in ((0, 0, 1), (1, 1, 0)):
        for indices in ((radial, 2, 2), (2, radial, 2), (2, 2, radial)):
            d3 = d3.at[(output,) + indices].set(-third / 2)
        d3 = d3.at[output, radial, radial, radial].set(3 * third / 8)
        for indices in ((radial, transverse, transverse),
                        (transverse, radial, transverse),
                        (transverse, transverse, radial)):
            d3 = d3.at[(output,) + indices].set(third / 8)
    d3 = d3.at[2, 2, 2, 2].set(third)
    for radial in (0, 1):
        for indices in ((radial, radial, 2), (radial, 2, radial),
                        (2, radial, radial)):
            d3 = d3.at[(2,) + indices].set(-third / 2)
    tensors.append(d3)
    return tensors


def test_biot_savart_circular_loop_axis_derivative_tensors():
    radius, current, z = 1.3, 2.5e5, 0.4
    field = BiotSavart(_circular_loop(radius, current))
    point = jnp.array([0.0, 0.0, z])

    actual = [field.B(point)]
    derivative = field.B
    for _ in range(3):
        derivative = jax.jacfwd(derivative)
        actual.append(derivative(point))

    expected = _axis_cartesian_tensors(radius, current, z)
    for order, (result, reference) in enumerate(zip(actual, expected)):
        assert result.shape == (3,) * (order + 1)
        atol = 2e-12 * jnp.max(jnp.abs(reference))
        assert jnp.allclose(result, reference, rtol=2e-11, atol=atol), order


def test_biot_savart_circular_loop_current_and_radius_sensitivities():
    radius, current, z = 1.3, 2.5e5, 0.4
    coils = _circular_loop(radius, current)
    point = jnp.array([0.0, 0.0, z])

    def field_from_dofs(dofs):
        return BiotSavart(coils.with_dofs(dofs)).B(point)

    # The public current DOF is normalized; this tangent represents +1 ampere.
    current_index = coils.dof_names.index("coil[0].current")
    current_direction = jnp.zeros_like(coils.dofs).at[current_index].set(
        1.0 / coils.currents_scale)
    radius_direction = jnp.zeros_like(coils.dofs)
    for name in ("coil[0].xc(1)", "coil[0].ys(1)"):
        radius_direction = radius_direction.at[coils.dof_names.index(name)].set(1.0)
    _, current_tangent = jax.jvp(field_from_dofs, (coils.dofs,), (current_direction,))
    _, radius_tangent = jax.jvp(field_from_dofs, (coils.dofs,), (radius_direction,))

    axis_field = _axis_field_derivatives(radius, current, z)[0]
    expected_current = jnp.array([0.0, 0.0, axis_field / current])
    q = radius**2 + z**2
    expected_radius_z = (2.0 * jnp.pi * 1.0e-7 * current * radius
                         * (2.0 * z**2 - radius**2) * q**(-2.5))
    expected_radius = jnp.array([0.0, 0.0, expected_radius_z])
    current_atol = 2e-12 * jnp.max(jnp.abs(expected_current))
    radius_atol = 2e-12 * jnp.max(jnp.abs(expected_radius))
    assert jnp.allclose(
        current_tangent, expected_current, rtol=2e-11, atol=current_atol)
    assert jnp.allclose(
        radius_tangent, expected_radius, rtol=2e-11, atol=radius_atol)


NYQUIST_TABLES = ('bmnc', 'gmnc', 'bsubsmns', 'bsubumnc', 'bsubvmnc', 'bsupumnc', 'bsupvmnc')  # mode cutoff


def _asymmetric_vmec_arrays(phase=0.0, ntor=0):
    """Circular surfaces and a covariant field equal to e_phi + 0.06 e_Z."""
    s = jnp.linspace(0, 1, 5)
    half = jnp.r_[0.0, s[1:] - 0.125]
    r, rh = jnp.sqrt(s), jnp.sqrt(half)
    table = lambda constant, mode: jnp.stack([jnp.full_like(s, constant), mode], axis=1)
    arrays = dict(nfp=1, ns=5, xm=np.array([0, 1]), xn=np.array([0, ntor]),
                  xm_nyq=np.array([0, 1]), xn_nyq=np.array([0, ntor]), Aminor_p=1.0,
                  rmnc=table(3.0, r), zmns=table(0.0, r), bmnc=table(5.0, 0.2 * rh),
                  gmnc=table(-1.5, -0.5 * rh), bsubsmns=table(0.0, 0.03 / jnp.sqrt(jnp.where(s > 0, s, 1))),
                  bsubumnc=table(0.0, 0.06 * rh), bsubvmnc=table(3.0, (1 - 0.06 * ntor) * rh),
                  bsupumnc=table(0.1, 0.05 * rh), bsupvmnc=table(0.8, 0.1 * rh))
    from essos.fields import VMEC_WOUT_PARTNERS
    for name, partner in VMEC_WOUT_PARTNERS.items():
        cosine = name not in ('zmns', 'bsubsmns')
        coefficient = arrays[name][:, 1]
        arrays[partner] = table(0.0, coefficient * jnp.sin(phase) * (1 if cosine else -1))
        arrays[name] = arrays[name].at[:, 1].set(coefficient * jnp.cos(phase))
    return arrays


@pytest.mark.parametrize('ntor', [0, 2])
def test_asymmetric_vmec_cartesian_field_and_coordinate_derivatives(ntor):
    symmetric = Vmec.from_arrays(**_asymmetric_vmec_arrays(ntor=ntor), ntheta=8, nphi=8)
    shifted = Vmec.from_arrays(**_asymmetric_vmec_arrays(0.37, ntor), ntheta=8, nphi=8)
    for point in (jnp.array([0.35, 0.7, 0.25]), jnp.array([1e-8, 0.8, 0.3])):
        original = point.at[1].add(-0.37)
        for name in ('to_xyz', 'B', 'AbsB', 'B_covariant', 'B_contravariant', 'sqrtg', 'curl_B'):
            np.testing.assert_allclose(getattr(shifted, name)(point), getattr(symmetric, name)(original), rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(shifted.B(point), jax.jacfwd(shifted.to_xyz)(point) @ shifted.B_contravariant(point),
                                   rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(shifted.dAbsB_by_dX(point), jax.grad(shifted.AbsB)(point), rtol=1e-11, atol=1e-11)
        grad, jac = shifted.grad_B_covariant(point), jax.jacfwd(shifted.B_covariant)(point)
        # d_s B_s is zero here and enters neither curl B nor grad |B| (B^s = 0); near the axis both paths return
        # round-off of terms that grow as s^-3/2 (2e-5 at s = 1e-8). Every other entry keeps 1e-11.
        exact = np.ones((3, 3), bool)
        exact[0, 0] = False
        np.testing.assert_allclose(grad[exact], jac[exact], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(grad[0, 0], jac[0, 0], rtol=0, atol=1e-11 + 1e-16 * float(point[0])**-1.5)


def test_vmec_boundary_distance_gradient_on_the_lcfs_is_the_surface_normal():
    # The distance vanishes on the whole surface, so its gradient is normal to both tangents, and its part in the
    # phi = const plane has unit length and points inward.
    vmec = Vmec(WOUT_FILE, ntheta=4, nphi=4)
    theta, phi = jnp.meshgrid(jnp.linspace(0.1, 6.0, 17), jnp.linspace(0.0, 1.5, 7))
    q = jnp.stack([jnp.ones_like(theta), theta, phi], -1).reshape(-1, 3)
    xyz, tangents = vmap(vmec.to_xyz)(q), vmap(jax.jacfwd(vmec.to_xyz))(q)[:, :, 1:]
    gradient = vmap(jax.grad(vmec.boundary_distance))(xyz)
    np.testing.assert_allclose(jnp.einsum("ni,nij->nj", gradient, tangents), 0, atol=1e-8)
    e_phi = jnp.stack([-jnp.sin(q[:, 2]), jnp.cos(q[:, 2]), 0 * q[:, 2]], 1)
    in_plane = gradient - jnp.sum(gradient * e_phi, 1)[:, None] * e_phi
    np.testing.assert_allclose(jnp.linalg.norm(in_plane, axis=1), 1, rtol=1e-8)
    assert (vmap(vmec.boundary_distance)(xyz + 1e-3 * in_plane) > 0).all()


def test_asymmetric_vmec_boundary_distance_and_flux_coordinates():
    vmec = Vmec.from_arrays(**_asymmetric_vmec_arrays(0.37), ntheta=8, nphi=8)
    points = jnp.array([[0.25, 0.4, 0.3], [0.25, 2.9, 1.1]])
    xyz = jax.vmap(vmec.to_xyz)(points)
    np.testing.assert_allclose(jax.vmap(vmec.boundary_distance)(xyz), 0.5, atol=1e-12)
    np.testing.assert_allclose(jax.vmap(vmec.boundary_distance)(jax.vmap(vmec.to_xyz)(points.at[:, 0].set(1.0))), 0,
                               atol=1e-12)
    np.testing.assert_allclose(jax.vmap(vmec.flux_coordinates)(xyz)[0], points, atol=1e-10)


def test_vmec_certifies_flux_inverse_derivatives_only_in_the_interior():
    def shaped(phase):
        arrays = _asymmetric_vmec_arrays(phase, ntor=2)
        arrays['rmnc'] = arrays['rmnc'].at[:, 0].add(jnp.linspace(0, 0.12, arrays['ns']))
        arrays['zmns'] *= 1.4
        arrays['zmnc'] *= 1.4
        return Vmec.from_arrays(**arrays, ntheta=4, nphi=4)

    phase = 0.37
    field = shaped(phase)
    points = jnp.array([[0.35, 1.1, 0.2], [1e-8, 1.1, 0.2], [0.0, 1.1, 0.2], [1.0, 1.1, 0.2]])
    xyz = jax.vmap(field.to_xyz)(points)
    xyz = jnp.concatenate([xyz, (xyz[3] + 0.05 * (xyz[3] - xyz[2]))[None]])
    assert field.boundary_distance(xyz[-1]) < 0

    @jax.jit
    def inverse(phase, xyz):
        return jax.vmap(shaped(phase).flux_coordinates)(xyz)

    direction = jnp.broadcast_to(jnp.array([0.2, -0.3, 0.4]), xyz.shape)
    (flux, residual), (tangent, dr) = jax.jvp(inverse, (phase, xyz), (0.3, direction))
    np.testing.assert_allclose(flux[:2], points[:2], atol=1e-10)
    np.testing.assert_allclose(jax.vmap(field.to_xyz)(flux[:4]), xyz[:4], atol=1e-13)
    np.testing.assert_allclose(residual[:4], 0, atol=1e-13)
    np.testing.assert_allclose(flux[-1, 0], 1, atol=1e-14)
    np.testing.assert_allclose(residual[-1], jnp.linalg.norm(field.to_xyz(flux[-1]) - xyz[-1]), rtol=1e-12)
    assert residual[-1] > 0.01
    np.testing.assert_array_equal(tangent[2:, :2], 0)
    np.testing.assert_array_equal(dr, 0)

    # At s=1e-8 use a perturbation much smaller than the distance to the axis.
    h = 1e-8
    plus = inverse(phase + 0.3 * h, xyz + h * direction)[0]
    minus = inverse(phase - 0.3 * h, xyz - h * direction)[0]
    fd = (plus - minus) / (2 * h)
    np.testing.assert_allclose(tangent[:2], fd[:2], rtol=3e-6, atol=3e-8)
    np.testing.assert_allclose(tangent[2:, 2], fd[2:, 2], atol=3e-8)

    # Unused clipped lanes must not pollute the cotangent for the shared VMEC geometry.
    _, pullback = jax.vjp(inverse, phase, xyz)
    weights = jnp.zeros_like(flux).at[:2].set(jnp.array([[0.4, -0.1, 0.2], [0.3, 2e-4, -0.4]]))
    dphase, dxyz = pullback((weights, jnp.ones_like(residual)))
    np.testing.assert_array_equal(dxyz[2:], 0)
    np.testing.assert_allclose(dphase * 0.3 + jnp.vdot(dxyz, direction), jnp.vdot(weights, fd), rtol=3e-6, atol=3e-8)


def test_asymmetric_vmec_partner_gradients_and_sine_only_cutoff():
    point = jnp.array([0.35, 0.7, 0.25])
    def evaluate(phase):
        field = Vmec.from_arrays(**_asymmetric_vmec_arrays(phase, 2), ntheta=4, nphi=4)
        return jnp.r_[field.B(point), field.AbsB(point), field.to_xyz(point)]
    derivative = jax.jit(jax.jacfwd(evaluate))
    for phase in (0.0, 0.37):
        finite_difference = (evaluate(phase + 1e-5) - evaluate(phase - 1e-5)) / 2e-5
        np.testing.assert_allclose(derivative(phase), finite_difference, rtol=2e-8, atol=2e-9)
    arrays = _asymmetric_vmec_arrays(ntor=2)
    from essos.fields import VMEC_WOUT_PARTNERS
    plain = Vmec.from_arrays(**{k: v for k, v in arrays.items() if k not in VMEC_WOUT_PARTNERS.values()}, ntheta=4, nphi=4)
    assert all(getattr(plain, k) is None for k in VMEC_WOUT_PARTNERS.values())
    assert len(jax.tree_util.tree_leaves(plain.surface)) == 2 and plain.surface.dofs.size == 4
    np.testing.assert_allclose(plain.B(point), evaluate(0.0)[:3], atol=2e-14)
    for name in (*NYQUIST_TABLES, *[VMEC_WOUT_PARTNERS[name] for name in NYQUIST_TABLES]):
        arrays[name] = arrays[name].at[:, 1].set(0.0)
    arrays['bmns'] = arrays['bmns'].at[1:, 1].set(0.75)
    field = Vmec.from_arrays(**arrays, ntheta=4, nphi=4, mode_tolerance=0.1)
    assert len(field.xm_nyq) == 2
    assert float(field._nyquist_series(point)['bmnc'][0]) > 5.0
    with pytest.raises(ValueError, match='bmns must match'):
        Vmec.from_arrays(**{**arrays, 'bmns': jnp.zeros((2, 2))})
    with pytest.raises(TypeError, match='Unknown Fourier partner'):
        Vmec.from_arrays(**arrays, wrong_name=jnp.zeros((5, 2)))
    with pytest.raises(ValueError, match='bmns must match'):
        Vmec.from_arrays(**{**arrays, 'bmns': jnp.array([])})
    for invalid in ({'ns': 2}, {'mode_tolerance': 1.0}):
        with pytest.raises(ValueError, match='Require ns'):
            Vmec.from_arrays(**{**arrays, **invalid})


def test_asymmetric_surface_geometry_dofs_and_pytree():
    arrays = _asymmetric_vmec_arrays(0.37, 2)
    surface = Vmec.from_arrays(**arrays, ntheta=9, nphi=7, close=False).surface
    angle = surface.theta2d - 2 * surface.phi2d - 0.37
    R, Z = 3 + jnp.cos(angle), jnp.sin(angle)
    expected = jnp.stack([R * jnp.cos(surface.phi2d), R * jnp.sin(surface.phi2d), Z], axis=-1)
    np.testing.assert_allclose(surface.gamma, expected, atol=2e-14)
    np.testing.assert_allclose(surface.gammadash_theta[..., 2], jnp.cos(angle), atol=2e-14)
    np.testing.assert_allclose(surface.gammadash_phi[..., 2], -2 * jnp.cos(angle), atol=2e-14)
    rebuilt = jax.tree_util.tree_unflatten(*reversed(jax.tree_util.tree_flatten(surface)))
    np.testing.assert_allclose(rebuilt.gamma, expected, atol=2e-14)
    dofs = surface.dofs
    surface.dofs = dofs
    np.testing.assert_allclose(surface.gamma, expected, atol=2e-14)
    assert dofs.size == 8
    np.testing.assert_allclose(jax.jit(lambda value: value.gamma)(surface), expected, atol=2e-14)
    gradient = jax.grad(lambda value: value.gamma[2, 3, 2])(surface)
    np.testing.assert_allclose(gradient.zc, jnp.cos(surface.angles[:, 2, 3]), atol=2e-13)
    np.testing.assert_allclose(gradient.zs, jnp.sin(surface.angles[:, 2, 3]), atol=2e-13)
    placeholders = jax.tree_util.tree_map(lambda _: object(), surface)
    assert len(jax.tree_util.tree_leaves(placeholders)) == 4
    with pytest.raises(ValueError, match='dofs must contain'):
        surface.dofs = dofs[:-1]


@pytest.mark.filterwarnings("ignore:Setting the shape:DeprecationWarning")  # netCDF4 writer, NumPy 2.5
def test_asymmetric_vmec_wout_and_surface_loading(tmp_path, monkeypatch):
    from netCDF4 import Dataset
    from essos.fields import VMEC_WOUT_PARTNERS
    from essos.surfaces import SurfaceRZFourier
    arrays = _asymmetric_vmec_arrays(0.37)
    for missing in (False, True):
        filename = tmp_path / f'wout_asymmetric_{missing}.nc'
        with Dataset(filename, 'w') as nc:
            for dim, size in (('scalar', 1), ('s', 5), ('mn', 2)):
                nc.createDimension(dim, size)
            for name, array in {**arrays, 'lasym__logical__': 1}.items():
                if missing and name in ('bmns', 'rmns'):
                    continue
                array = np.asarray(array)
                dims = ('s', 'mn') if array.ndim == 2 else ('mn',) if array.ndim == 1 else ('scalar',)
                nc.createVariable(name, 'f8', dims)[:] = array
        if missing:
            handles = []
            def open_dataset(*args, **kwargs):
                handles.append(Dataset(*args, **kwargs))
                return handles[-1]
            monkeypatch.setattr('netCDF4.Dataset', open_dataset)
            with pytest.raises(ValueError, match='missing Fourier partner'):
                Vmec(filename)
            assert not handles[-1].isopen()
            with pytest.raises(ValueError, match='missing geometry partner'):
                SurfaceRZFourier.from_wout_file(filename)
            assert not handles[-1].isopen()
        else:
            field = Vmec(filename, ntheta=8, nphi=8)
            surface = SurfaceRZFourier.from_wout_file(filename, ntheta=8, nphi=8)
            reference = Vmec.from_arrays(**arrays, ntheta=8, nphi=8)
            for name in VMEC_WOUT_PARTNERS.values():
                np.testing.assert_array_equal(getattr(field, name), arrays[name])
            np.testing.assert_allclose(field.B(jnp.array([0.3, 0.4, 0.5])), reference.B(jnp.array([0.3, 0.4, 0.5])))
            np.testing.assert_allclose(surface.gamma, field.surface.gamma)
            for radial in (0.35, 1e-8):
                interior = SurfaceRZFourier.from_wout_file(filename, s=radial, ntheta=8, nphi=8)
                points = jnp.stack([jnp.full_like(interior.theta2d, radial), interior.theta2d, interior.phi2d], axis=-1)
                expected = vmap(reference.to_xyz)(points.reshape(-1, 3)).reshape(interior.gamma.shape)
                np.testing.assert_allclose(interior.gamma, expected, rtol=1e-12, atol=1e-12)


    from shutil import copyfile
    for malformed in ('shape', 'ns'):
        filename = tmp_path / f'wout_invalid_{malformed}.nc'
        copyfile(tmp_path / 'wout_asymmetric_False.nc', filename)
        with Dataset(filename, 'a') as nc:
            if malformed == 'shape':
                nc.renameVariable('bmns', 'old_bmns')
                nc.createDimension('short', 1)
                nc.createVariable('bmns', 'f8', ('s', 'short'))[:] = 1
            else:
                nc['ns'][:] = 2
        with pytest.raises(ValueError, match='must match|ns >= 3'):
            Vmec(filename)
        assert not handles[-1].isopen()
        if malformed == 'ns':
            with pytest.raises(ValueError, match='ns >= 3'):
                SurfaceRZFourier.from_wout_file(filename)
            assert not handles[-1].isopen()



def test_asymmetric_surface_sparse_input_coefficients(tmp_path):
    from essos.surfaces import SurfaceRZFourier
    filename = tmp_path / 'input.asymmetric'
    filename.write_text('&INDATA NFP=2, MPOL=2, NTOR=1, LASYM=.true., '
                        'RBC(0,0)=3, RBC(1,1)=.7, RBC(-1,0)=.1, RBC(1,0)=.2, RBC(2,1)=99, RBC(0,2)=88, '
                        'ZBS(0,1)=.8, ZBS(-1,0)=-.1, ZBS(1,0)=.2, '
                        'RBS(-1,1)=.2, RBS(-1,0)=.4, RBS(1,0)=.5, '
                        'ZBC(0,0)=.1, ZBC(-1,0)=.2, ZBC(1,0)=.1 /')
    surface = SurfaceRZFourier.from_input_file(filename, ntheta=5, nphi=7, close=False, mpol=1, ntor=1)
    np.testing.assert_allclose(surface.rc, [3, .3, 0, 0, .7], atol=1e-14)
    np.testing.assert_allclose(surface.zs, [0, .3, 0, .8, 0], atol=1e-14)
    np.testing.assert_allclose(surface.rs, [0, .1, .2, 0, 0], atol=1e-14)
    np.testing.assert_allclose(surface.zc, [.1, .3, 0, 0, 0], atol=1e-14)
    theta, phi = surface.theta2d, surface.phi2d
    R = 3 + .3 * jnp.cos(2 * phi) - .1 * jnp.sin(2 * phi) + .7 * jnp.cos(theta - 2 * phi) + .2 * jnp.sin(theta + 2 * phi)
    expected = jnp.stack([R * jnp.cos(phi), R * jnp.sin(phi), .8 * jnp.sin(theta) + .1 + .3 * jnp.cos(2 * phi) - .3 * jnp.sin(2 * phi)], axis=-1)
    np.testing.assert_allclose(surface.gamma, expected, atol=2e-14)

    filename.write_text('&INDATA MPOL=2, LASYM=.false., RBC(0,0)=3, RBC(0,1)=.7, '
                        'ZBS(0,1)=.8, RBS(0,1)=.2, ZBC(0,0)=.1 /')
    class DerivedSurface(SurfaceRZFourier):
        pass
    symmetric = DerivedSurface.from_input_file(filename)
    assert isinstance(symmetric, DerivedSurface)
    np.testing.assert_array_equal(symmetric.rc, [3, .7])
    np.testing.assert_array_equal(symmetric.zs, [0, .8])
    assert symmetric.rs is None and symmetric.zc is None
    assert (symmetric.nfp, symmetric.mpol, symmetric.ntor) == (1, 1, 0)
    filename.write_text('&INDATA RBC(0,0)=3 /')
    default = SurfaceRZFourier.from_input_file(filename)
    assert (default.nfp, default.mpol, default.ntor) == (1, 0, 0)
    np.testing.assert_array_equal(default.zs, np.zeros(1))
    filename.write_text('&INDATA MPOL=0, NTOR=0 /')
    with pytest.raises(ValueError, match='mpol must be a non-negative integer'):
        SurfaceRZFourier.from_input_file(filename, mpol=-1)


@pytest.mark.parametrize('phase', [0.0, 0.37])
def test_vmec_interior_surfaces_share_radial_interpolation_and_gradients(phase):
    from essos.fields import VMEC_WOUT_PARTNERS
    from essos.surfaces import SurfaceRZFourier
    arrays = _asymmetric_vmec_arrays(phase, 2)
    if phase == 0.0:
        arrays = {k: v for k, v in arrays.items() if k not in VMEC_WOUT_PARTNERS.values()}
    field = Vmec.from_arrays(**arrays, ntheta=9, nphi=7, close=False)
    def height(radial):
        return SurfaceRZFourier.from_vmec(field, s=radial, ntheta=9, nphi=7, close=False).gamma[2, 3, 2]
    evaluate = jax.jit(jax.value_and_grad(height))
    for radial in (1.0, 0.35, 1e-8):
        surface = SurfaceRZFourier.from_vmec(field, s=radial, ntheta=9, nphi=7, close=False)
        angle = surface.theta2d - 2 * surface.phi2d - phase
        R, Z = 3 + jnp.sqrt(radial) * jnp.cos(angle), jnp.sqrt(radial) * jnp.sin(angle)
        expected = jnp.stack([R * jnp.cos(surface.phi2d), R * jnp.sin(surface.phi2d), Z], axis=-1)
        np.testing.assert_allclose(surface.gamma, expected, rtol=1e-12, atol=1e-12)
        value, derivative = evaluate(radial)
        np.testing.assert_allclose(value, Z[2, 3], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(derivative, jnp.sin(angle[2, 3]) / (2 * jnp.sqrt(radial)), rtol=1e-12)


@pytest.mark.parametrize('asymmetric', [False, True])
def test_surface_vmec_export_preserves_multimode_geometry(tmp_path, asymmetric):
    from essos.surfaces import SurfaceRZFourier
    # Independent phases and m=0,1,2 modes make a genuinely 3D boundary.
    rc = jnp.array([3., .12, .03, .6, .07, .02, -.08, .04])
    zs = jnp.array([0., .09, -.02, .65, .06, .01, .07, -.03])
    partners = {'rs': jnp.array([0., .04, .01, -.08, .03, -.02, .01, .02]),
                'zc': jnp.array([.05, -.03, .02, .06, -.01, .01, .02, .04])} if asymmetric else {}
    surface = SurfaceRZFourier(rc, zs, nfp=2, mpol=2, ntor=1, ntheta=8, nphi=9, close=False, **partners)
    filename = tmp_path / 'input.surface'
    surface.to_vmec(filename)
    text = filename.read_text()
    assert f'LASYM = .{str(asymmetric).upper()}.' in text
    assert 'MPOL = 4' in text and 'NTOR = 3' in text and 'RBC(1,1)' in text
    rebuilt = SurfaceRZFourier.from_input_file(filename, ntheta=8, nphi=9, close=False)
    for name in ('rc', 'zs', 'rs', 'zc'):
        value = getattr(surface, name)
        if value is None:
            assert getattr(rebuilt, name) is None
        else:
            np.testing.assert_allclose(getattr(rebuilt, name), value, atol=1e-15)
    np.testing.assert_allclose(rebuilt.gamma, surface.gamma, atol=2e-14)
    np.testing.assert_allclose(rebuilt.gammadash_phi, surface.gammadash_phi, atol=2e-14)


def test_vmec_partner_cutoff_is_phase_invariant():
    from essos.fields import VMEC_WOUT_PARTNERS
    arrays = _asymmetric_vmec_arrays(.37)
    for name in NYQUIST_TABLES:
        arrays[name] = arrays[name].at[:, 1].set(0.)
        arrays[VMEC_WOUT_PARTNERS[name]] = jnp.zeros_like(arrays[name])
    arrays['bmnc'] = arrays['bmnc'].at[:, 0].set(5.).at[:, 1].set(.005)
    arrays['bmns'] = arrays['bmns'].at[:, 1].set(.005)
    for phase in (0., .71, 1.13):
        rotated = dict(arrays)
        c, q = arrays['bmnc'][:, 1], arrays['bmns'][:, 1]
        rotated['bmnc'] = arrays['bmnc'].at[:, 1].set(c * np.cos(phase) - q * np.sin(phase))
        rotated['bmns'] = arrays['bmns'].at[:, 1].set(c * np.sin(phase) + q * np.cos(phase))
        field = Vmec.from_arrays(**rotated, mode_tolerance=.01)
        np.testing.assert_array_equal(field.xm_nyq, [0])
    arrays['bmnc'] = arrays['bmnc'].at[:, 1].set(0.)
    arrays['bmns'] = arrays['bmns'].at[:, 1].set(.4)
    np.testing.assert_array_equal(Vmec.from_arrays(**arrays, mode_tolerance=.01).xm_nyq, [0, 1])
    arrays['bmns'] = jnp.zeros_like(arrays['bmns'])
    np.testing.assert_array_equal(Vmec.from_arrays(**arrays, mode_tolerance=.01).xm_nyq, [0])


def test_evaluate_maps_single_point_methods_over_point_arrays():
    from essos.coils import CreateEquallySpacedCurves
    from essos.fields import CombinedField, evaluate

    curves = CreateEquallySpacedCurves(n_curves=2, order=1, R=1.0, r=0.3, n_segments=20, nfp=2, stellsym=True)
    coils = BiotSavart(Coils(curves=curves, currents=[1e5] * 2))
    xyz = random.uniform(random.PRNGKey(1), (2, 4, 3), minval=-0.4, maxval=0.4) + jnp.array([0.8, 0.1, 0.0])
    looped = jnp.array([[coils.B(p) for p in row] for row in xyz])
    np.testing.assert_allclose(coils.evaluate(xyz), looped, rtol=1e-12)
    assert coils.evaluate(xyz, "dB_by_dX").shape == (2, 4, 3, 3)
    np.testing.assert_allclose(CombinedField(coils, coils).evaluate(xyz[0]), 2 * looped[0], rtol=1e-12)

    vmec = Vmec(WOUT_FILE)  # not a MagneticField subclass: use the function
    points = jnp.array([[0.3, 0.4, 0.5], [0.7, 1.2, 0.2], [0.9, 3.0, 1.1]])
    np.testing.assert_allclose(evaluate(vmec, points, "AbsB"), jnp.array([vmec.AbsB(p) for p in points]),
                               rtol=1e-12)
    with pytest.raises(ValueError, match="shape"):
        evaluate(coils, jnp.zeros((4, 2)))


def test_half_grid_interpolation_keeps_its_slope_up_to_the_lcfs():
    """Issue #111: the half grid ends at s = 1 - ds/2; beyond it the scaled table must not freeze."""
    from essos.fields import _radial_interp
    grid = (jnp.arange(100) + 0.5) / 100
    table = jnp.concatenate([jnp.zeros(1), 1 + grid])[:, None]   # the linear field 1 + s
    def f(s):
        return _radial_interp(s, grid, table, jnp.array([0]), half_grid=True)[0]
    for s in (0.994, 0.996, 0.999, 1.0):
        assert jnp.isclose(f(s), 1 + s, rtol=1e-12) and jnp.isclose(jax.grad(f)(s), 1.0, rtol=1e-9)


def test_surface_toroidal_flux_uses_filament_potential():
    from essos.fields import section_flux
    from essos.surfaces import surfacerzfourier_from_boundary, toroidal_flux
    dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(2.0).at[0, 2, 1].set(2.0)
    field = BiotSavart(Coils(Curves(dofs, n_segments=128, stellsym=False), jnp.array([1.0e5])))
    surface = surfacerzfourier_from_boundary([[0.8, 0.15]], [[0.0, 0.15]], 1, ntheta=64, nphi=4)
    gamma = surface.gamma[0]
    section = jnp.stack([jnp.hypot(gamma[:, 0], gamma[:, 1]), gamma[:, 2]], -1)
    np.testing.assert_allclose(toroidal_flux(surface, field), -section_flux(field, section), rtol=5e-3)


def test_external_field_params_are_differentiable_and_share_one_compile():
    import jax
    import jax.numpy as jnp
    from essos.fields import ExternalField

    source = lambda xyz, p: p[0] * jnp.stack([-xyz[:, 1], xyz[:, 0], p[1] * xyz[:, 2]], axis=-1) ** 2  # noqa: E731
    x = jnp.array([1.1, 0.2, 0.05])
    loss = lambda p: jnp.sum(ExternalField(source, p).dAbsB_by_dX(x) ** 2) + ExternalField(source, p).AbsB(x)  # noqa: E731
    p = jnp.array([1.3, 0.7])
    g = jax.grad(loss)(p)
    fd = jnp.array([(loss(p + 1e-6 * e) - loss(p - 1e-6 * e)) / 2e-6 for e in jnp.eye(2)])
    assert jnp.all(g != 0) and jnp.allclose(g, fd, rtol=1e-6)
    traces = []
    f = jax.jit(lambda fld: traces.append(1) or fld.AbsB(x))
    f(ExternalField(source, p)); f(ExternalField(source, 2 * p))
    assert len(traces) == 1


def test_combined_field_fused_gc_quantities_match_generic_path():
    import jax
    import jax.numpy as jnp
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart, CombinedField, ExternalField, MagneticField

    curves = CreateEquallySpacedCurves(n_curves=2, order=2, R=1.7, r=0.6, nfp=2, stellsym=True)
    bs = BiotSavart(Coils(curves=curves, currents=[1.1e6, 0.9e6]))
    ext = ExternalField(lambda xyz: 0.01 * jnp.stack([-xyz[:, 1], xyz[:, 0], xyz[:, 2] ** 2], axis=-1))
    x = jnp.array([1.7, 0.1, 0.05])
    combined = CombinedField(bs, ext)
    assert type(ext).gc_quantities is not MagneticField.gc_quantities  # every member is fused
    generic = MagneticField.gc_quantities(combined, x)
    for a, b in zip(CombinedField(bs, bs).gc_quantities(x), MagneticField.gc_quantities(CombinedField(bs, bs), x)):
        assert jnp.allclose(a, b, rtol=1e-9, atol=1e-12)
    assert all(jnp.allclose(a, b, rtol=1e-9, atol=1e-12) for a, b in zip(combined.gc_quantities(x), generic))
    assert all(jnp.allclose(a, b, rtol=1e-9, atol=1e-12) for a, b in zip(ext.gc_quantities(x), MagneticField.gc_quantities(ext, x)))


def test_biot_savart_from_gamma_on_axis_field_of_a_circular_loop():
    """Jackson (5.37): on the axis of a loop B_z = mu0 I a^2 / (2 (a^2 + z^2)^(3/2)); the FFT derivatives of
    the sampled loop are spectrally exact, so the quadrature agrees to rounding."""
    from essos.fields import BiotSavart_from_gamma
    a, I, n, centre = 0.8, 3.0e5, 128, jnp.array([0.3, 0.0, 0.2])
    t = 2 * jnp.pi * jnp.arange(n) / n
    gamma = (centre + jnp.stack([a * jnp.cos(t), a * jnp.sin(t), 0 * t], axis=1))[None]
    field = BiotSavart_from_gamma(gamma, currents=jnp.array([I]))
    np.testing.assert_allclose(field.gamma_dash[0, :, 1], a * jnp.cos(t) * 2 * jnp.pi, atol=1e-10)
    np.testing.assert_allclose(field.gamma_dashdash[0, :, 0], -a * jnp.cos(t) * (2 * jnp.pi) ** 2, atol=1e-8)
    np.testing.assert_allclose(field.coils_length, 2 * np.pi * a, rtol=1e-12)
    np.testing.assert_allclose(field.coils_curvature, 1 / a, rtol=1e-10)
    np.testing.assert_allclose([field.r_axis, field.z_axis], [0.3, 0.2], atol=1e-12)
    z = 0.7
    expected = 4e-7 * np.pi * I * a ** 2 / (2 * (a ** 2 + z ** 2) ** 1.5)
    B = field.B(centre + jnp.array([0.0, 0.0, z]))
    np.testing.assert_allclose(B, [0.0, 0.0, expected], rtol=1e-10, atol=1e-9)
    assert field.sqrtg(centre) == 1.0 and jnp.allclose(field.to_xyz(centre), centre)
    # a registered pytree: it passes through jit and tree maps, and the abstract base can be constructed
    import jax
    from essos.fields import MagneticField
    np.testing.assert_allclose(jax.jit(lambda f, x: f.B(x))(field, centre + jnp.array([0.0, 0.0, z])), B)
    assert len(jax.tree_util.tree_leaves(field)) >= 2  # gamma and currents, plus any derivatives already computed
    assert isinstance(MagneticField(), MagneticField)


def test_biot_savart_dof_passthrough_axis_position_and_removed_near_axis_stub():
    from essos.coils import CreateEquallySpacedCurves
    from essos.fields import near_axis
    coils = Coils(CreateEquallySpacedCurves(2, 1, 1.5, 0.3, 16, 2, True), jnp.array([1e5, 2e5]))
    field = BiotSavart(coils)
    np.testing.assert_allclose(field.dofs, coils.dofs)
    field.dofs = field.dofs * 1.0
    np.testing.assert_allclose(field.coils.dofs, coils.dofs)
    # the coils' Fourier constant terms are (R cos a, R sin a, 0): the mean radius is R and the height 0
    np.testing.assert_allclose([field.r_axis, field.z_axis], [1.5, 0.0], atol=1e-12)
    # CombinedField takes the coordinate helpers from its first member
    from essos.fields import CombinedField
    both = CombinedField(field, field)
    point = jnp.array([1.0, 2.0, 3.0])
    assert both.sqrtg(point) == field.sqrtg(point) and jnp.allclose(both.to_xyz(point), point)
    with pytest.raises(ImportError, match="NEARAX"):
        near_axis()


# Circular loop of radius R and current I (Jackson, Classical Electrodynamics, 3rd ed., sec. 5.5; Smythe 1950, sec. 7.10).
RADIUS, CURRENT, N = 1.3, 2.5e5, 64
MU0 = 4e-7 * np.pi


def _sampled_circle(n=N):
    t = jnp.arange(n) / n
    return jnp.stack([RADIUS * jnp.cos(2 * jnp.pi * t), RADIUS * jnp.sin(2 * jnp.pi * t), 0 * t], 1)[None]


@pytest.mark.parametrize('discretized', [False, True])
def test_biot_savart_accepts_a_singleton_current_scale(discretized):
    from essos.coils import DiscretizedCoils

    scale = jnp.array([CURRENT / 2])
    bz = MU0 * CURRENT / (2 * RADIUS)
    if discretized:
        coils = DiscretizedCoils(_sampled_circle(), jnp.array([CURRENT]), currents_scale=scale)
        bz *= np.sinc(2 / N)  # Central differences reduce the circle's tangent by this factor.
    else:
        curves = _circular_loop(RADIUS, CURRENT, N).curves
        coils = Coils(curves, jnp.array([CURRENT]), currents_scale=scale)

    field = BiotSavart(coils)
    np.testing.assert_allclose(coils.dofs_currents, [2.0])
    np.testing.assert_allclose(field.B(jnp.zeros(3)), [0, 0, bz], rtol=1e-6)
    coils.currents_scale = 2 * scale
    np.testing.assert_allclose(field.B(jnp.zeros(3)), [0, 0, 2 * bz], rtol=1e-6)


def test_discretized_circle_has_the_exact_central_difference_length_curvature_and_axis_field():
    """Central differences of a circle sampled at N points, step h = 2 pi / N, are exact in closed form:
    |gamma'| = R N sin(h), |gamma''| = 4 R N^2 sin^2(h/2), so the length is R N sin(h) and the curvature
    1 / (R cos^2(h/2)). The Biot-Savart sum on the axis then equals the loop field mu0 I R^2 / (2 (R^2+z^2)^(3/2))
    (Jackson eq. 5.40 limit) times N sin(h) / (2 pi). All three hold to rounding (1e-13 relative)."""
    from essos.coils import DiscretizedCoils
    coils = DiscretizedCoils(_sampled_circle(), jnp.array([CURRENT]))
    h = 2 * np.pi / N
    np.testing.assert_allclose(coils.length[0], RADIUS * N * np.sin(h), rtol=1e-13)
    np.testing.assert_allclose(coils.curvature[0], 1 / (RADIUS * np.cos(h / 2) ** 2), rtol=1e-13)
    field = BiotSavart(coils)
    for z in (0.0, 0.4):
        on_axis = MU0 * CURRENT * RADIUS**2 / (2 * (RADIUS**2 + z**2) ** 1.5)
        np.testing.assert_allclose(field.B(jnp.array([0.0, 0.0, z])), [0.0, 0.0, on_axis * N * np.sin(h) / (2 * np.pi)],
                                   rtol=1e-13, atol=1e-13 * on_axis)


def test_fourier_circle_field_off_the_axis_matches_the_elliptic_integral_form():
    """B_z and B_rho of a circular loop in closed form (Smythe 1950 section 7.10; they follow from A_phi, Jackson
    eq. 5.37, by B = curl A) with m = 4 R rho / ((R + rho)^2 + z^2). The coil quadrature is the periodic
    trapezoidal rule on an analytic integrand, which converges geometrically at a rate set by the distance to the
    filament (Trefethen and Weideman, SIAM Review 56, 2014, Theorem 3.2); at N = 64 and a distance of at least
    0.3 R the bound is below 1e-10, the tolerance. The length 2 pi R and curvature 1/R are exact for the Fourier
    circle."""
    from scipy.special import ellipe, ellipk
    coils = _circular_loop(RADIUS, CURRENT, N)
    np.testing.assert_allclose(coils.length, 2 * np.pi * RADIUS, rtol=1e-13)
    np.testing.assert_allclose(coils.curvature, 1 / RADIUS, rtol=1e-12)
    field, phi = BiotSavart(coils), 0.37
    for rho, z in ((0.5, 0.3), (0.9, -0.2), (2.0, 0.7)):
        a, d = np.hypot(RADIUS + rho, z), (RADIUS - rho) ** 2 + z**2
        m = 4 * RADIUS * rho / a**2
        Bz = MU0 * CURRENT / (2 * np.pi * a) * (ellipk(m) + (RADIUS**2 - rho**2 - z**2) / d * ellipe(m))
        Brho = MU0 * CURRENT * z / (2 * np.pi * rho * a) * (-ellipk(m) + (RADIUS**2 + rho**2 + z**2) / d * ellipe(m))
        expected = np.array([Brho * np.cos(phi), Brho * np.sin(phi), Bz])
        B = field.B(jnp.array([rho * np.cos(phi), rho * np.sin(phi), z]))
        np.testing.assert_allclose(B, expected, rtol=0, atol=1e-10 * np.abs(expected).max())


def test_fourier_fit_of_a_sampled_circle_recovers_its_radius():
    """The discrete Fourier transform of N equally spaced samples of R (cos, sin) is exact: the cos1 dof of x and
    the sin1 dof of y equal R and every other dof is zero, to rounding (1e-14 R), on both the arclength resampling
    path (equal chords, so the samples are kept) and the index path."""
    from essos.coils import fit_dofs_from_coils
    expected = np.zeros((1, 3, 5))
    expected[0, 0, 2] = expected[0, 1, 1] = RADIUS
    for uniform in (False, True):
        dofs, resampled = fit_dofs_from_coils(_sampled_circle(), 2, N, assume_uniform=uniform)
        np.testing.assert_allclose(dofs, expected, atol=1e-14 * RADIUS)
        np.testing.assert_allclose(resampled, _sampled_circle(), atol=1e-14 * RADIUS)


def test_time_dependent_field_validates_vector_potential_on_direct_and_nested_calls():
    from essos.fields import ExternalField, TimeDependentField

    ext = ExternalField(lambda xyz: jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), xyz.shape))
    td_no_ind = TimeDependentField([ext], lambda t: jnp.array([1.0 + 2.0 * t]), inductive=False)
    assert td_no_ind.gauge is None
    with pytest.raises(ValueError, match="gauge"):
        td_no_ind.A(jnp.array([0.5, 0.0, 0.0]), 0.0)
    with pytest.raises(ValueError, match="gauge"):
        TimeDependentField([td_no_ind], lambda t: jnp.array([1.0 + t]))
    td_poincare = TimeDependentField([ext], lambda t: jnp.array([1.0 + 2.0 * t]), gauge="poincare")
    np.testing.assert_allclose(td_poincare.A(jnp.array([0.5, 0.0, 0.0]), 0.0), [0.0, 0.25, 0.0], atol=1e-14)


def test_near_axis_field_uses_equilibrium_components():
    from types import SimpleNamespace
    from essos.dynamics import Tracing
    from essos.fields import NearAxisField

    # A circular axis with a radial normal and a vertical binormal gives an
    # analytic Cartesian map, including beyond the first toroidal period.
    phi = jnp.arange(8) * jnp.pi / 8
    one, zero = jnp.ones_like(phi), jnp.zeros_like(phi)
    qsc = SimpleNamespace(nfp=2, phi=phi, varphi=phi,
                          X1c_untwisted=one, X1s_untwisted=zero,
                          Y1c_untwisted=zero, Y1s_untwisted=one,
                          Frenet_to_cylindrical_1_point=lambda p, x, y: (1 + x[0], y[0], p),
                          B_covariant=lambda p: jnp.array([0., 0., (1 + p[0] * jnp.cos(p[1]))**2]),
                          B_contravariant=lambda p: jnp.array([0., 0., 1.]),
                          AbsB=lambda p: 1 + p[0] * jnp.cos(p[1]),
                          jacobian=lambda p: p[0] * (1 + p[0] * jnp.cos(p[1])))
    field = NearAxisField(qsc)
    point = jnp.array([0.1, 0.7, 4.0])
    r, theta, angle = point
    R = 1 + r * jnp.cos(theta)
    np.testing.assert_allclose(field.to_xyz(point), [R*jnp.cos(angle), R*jnp.sin(angle), r*jnp.sin(theta)])
    np.testing.assert_allclose(jax.jit(field.B)(point), [-R*jnp.sin(angle), R*jnp.cos(angle), 0.])
    np.testing.assert_allclose(field.B_covariant(point), [0., 0., R**2])
    np.testing.assert_allclose(field.AbsB(point), R)
    np.testing.assert_allclose(field.sqrtg(point), r * R)
    with pytest.raises(ValueError, match="Cartesian"):
        Tracing(field=field, model="FullOrbit")


def test_near_axis_field_preserves_custom_provider_with_helical_coefficients():
    from types import SimpleNamespace
    from essos.fields import NearAxisField

    # Having the same coefficients does not determine a provider's field model.
    q = SimpleNamespace(nfp=2, iotaN=2.5, iota=.5, G0=1., I2=.1, etabar=.4, B0=1., spsi=1,
                        AbsB=lambda x: 2 + x[0]**2,
                        B_covariant=lambda x: jnp.array([0., 0., 2 + x[0]**2]),
                        B_contravariant=lambda x: jnp.array([0., 0., 2 + x[0]**2]),
                        jacobian=lambda x: 3 * x[0])
    field = NearAxisField(q)
    x = jnp.array([.1, .3, .5])
    for actual, expected in ((field.AbsB, q.AbsB), (field.sqrtg, q.jacobian),
                             (field.B_covariant, q.B_covariant), (field.B_contravariant, q.B_contravariant)):
        np.testing.assert_allclose(jax.jit(actual)(x), expected(x))
    np.testing.assert_allclose(jax.grad(field.AbsB)(x), [0.2, 0., 0.])


@pytest.mark.parametrize("package", ["nearax", "pyqsc_jax"])
def test_near_axis_field_helical_basis_without_optional_solver(monkeypatch, package):
    import sys
    from types import SimpleNamespace
    from essos.fields import NearAxisField

    class Helix:
        nfp, iota, iotaN = 4, .5, -3.5
        B0, G0, I2, etabar, spsi = 2., -3., .25, -.5, -1

    monkeypatch.setitem(sys.modules, f"{package}.near_axis", SimpleNamespace(near_axis=Helix))
    field = NearAxisField(Helix())
    # theta - 4 varphi = pi/2, so B = B0 and dB/dvarphi = -4r.
    x = jnp.array([.1, jnp.pi / 2 + 1., .25])
    np.testing.assert_allclose(field.AbsB(x), 2.)
    np.testing.assert_allclose(jax.grad(field.AbsB)(x)[2], -.4)
    np.testing.assert_allclose(field.B_covariant(x), [0., .0025, -3.])
    factor = (-3. + .5 * .0025) / 4.
    np.testing.assert_allclose(field.B_contravariant(x), np.array([0., .5, 1.]) / factor)
    np.testing.assert_allclose(field.sqrtg(x), -.2 * factor)


def _near_axis_solver():
    """Return near_axis from the installed package, under its new or old name, or skip."""
    from importlib.util import find_spec
    name = "nearax" if find_spec("nearax") else "pyqsc_jax"
    return pytest.importorskip(f"{name}.near_axis").near_axis


def test_near_axis_field_with_pyqsc():
    near_axis = _near_axis_solver()
    from essos.fields import NearAxisField

    qsc = near_axis(rc=[1, 0.155, 0.0102], zs=[0, 0.154, 0.0111], etabar=0.64, nfp=2)
    field = NearAxisField(qsc)
    point = jnp.array([0.01, 0.4, 0.2])
    np.testing.assert_allclose(jnp.linalg.norm(field.B(point)), qsc.AbsB(point), rtol=0.02)
    lower, upper, mag = field.gc_quantities(point)[:3]
    np.testing.assert_allclose(upper[1], qsc.iota * upper[2])
    np.testing.assert_allclose(lower @ upper, mag**2)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("spsi,sG", [(-1, -1), (-1, 1), (1, -1), (1, 1)])
def test_near_axis_field_helical_current(sign, spsi, sG):
    near_axis = _near_axis_solver()
    from essos.fields import NearAxisField

    q = near_axis(rc=[1., .265], zs=[0., -.21*sign], nfp=4, etabar=-.9,
                  I2=.27, nphi=51, spsi=spsi, sG=sG)
    field = NearAxisField(q)
    x = jnp.array([.024, .37, .26])
    r, theta, phi = x
    n = q.iota - q.iotaN
    np.testing.assert_allclose(abs(n), 4)
    mag = q.B0 * (1 + r*q.etabar*jnp.cos(theta - n*phi))
    lower, upper = field.B_covariant(x), field.B_contravariant(x)
    np.testing.assert_allclose(field.AbsB(x), mag)
    np.testing.assert_allclose(lower, [0., q.I2*r**2, q.G0])
    np.testing.assert_allclose(lower @ upper, mag**2)
    np.testing.assert_allclose(upper[1], q.iota*upper[2])
    np.testing.assert_allclose(field.sqrtg(x)*upper[2], spsi*r*q.B0)
    np.testing.assert_allclose(field.B_contravariant(x.at[0].set(0))[2], q.B0**2/q.G0)

    # The provider's own components describe the same field in the helical angle theta - n phi.
    y = x.at[1].set(theta - n*phi)
    np.testing.assert_allclose(q.AbsB(y), field.AbsB(x))
    np.testing.assert_allclose(q.jacobian(y), field.sqrtg(x))
    np.testing.assert_allclose(q.B_contravariant(y) + jnp.array([0., n*upper[2], 0.]), upper, atol=1e-12)
    np.testing.assert_allclose(q.B_covariant(y) - jnp.array([0., 0., n*lower[1]]), lower, atol=1e-12)

    def objective(z):
        return field.B(x.at[2].set(z))[0]

    h = 1e-6
    fd = (objective(phi + h) - objective(phi - h))/(2*h)
    np.testing.assert_allclose(jax.grad(objective)(phi), fd, rtol=1e-6, atol=1e-8)


def test_time_dependent_vmec_preserves_field_direction_and_curvature():
    """A spatially uniform positive rescaling changes |B| and its gradient but preserves b, curl b and kappa."""
    from essos.fields import ExternalField, TimeDependentField

    vmec = Vmec(WOUT_FILE)
    x = jnp.array([0.5, 0.3, 0.2])
    def wave(t):
        return 1. + t

    field = TimeDependentField(vmec, [wave], inductive=False)
    for actual, base, factor in zip(field.gc_quantities(x, 0.5), vmec.gc_quantities(x), (1.5,)*4 + (1.,)*3):
        np.testing.assert_allclose(actual, factor*base, rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(field.E_inductive(x, 0.5), jnp.zeros(3))
    cartesian = ExternalField(lambda xyz: jnp.ones_like(xyz))
    with pytest.raises(ValueError, match="at least one"):
        TimeDependentField([], [])
    with pytest.raises(ValueError, match="same coordinates"):
        TimeDependentField([cartesian, vmec], [wave, wave])
    with pytest.raises(ValueError, match="waveforms length"):
        TimeDependentField(vmec, [wave, wave])
    with pytest.raises(ValueError, match="Cartesian"):
        TimeDependentField(vmec, [wave], gauge="poincare")


def test_electric_field_rejects_ambiguous_inputs():
    from essos.electric_field import ElectricField

    vec = jnp.array([2., -1., 0.])
    with pytest.raises(ValueError, match="shape"):
        ElectricField(field=vec[:2])
    with pytest.raises(ValueError, match="own params"):
        ElectricField(field=vec, params=vec)
    with pytest.raises(ValueError, match="scalar potential"):
        ElectricField(field=vec).potential(jnp.zeros(3))


def test_boundary_distance_outside_corrugated_section():
    # In the R,Z plane the radius about (3, 0) is 1 + 0.02 cos(13 theta).
    # An unrestricted Newton step jumps to the far side and reports this point inside.
    arrays = _asymmetric_vmec_arrays()
    arrays.update(xm=np.array([0, 1, 12, 14]), xn=np.zeros(4, dtype=int))
    ripple = 0.01 * jnp.linspace(0, 1, 5)**7
    for name, signs in (('rmnc', (1, 1)), ('zmns', (-1, 1)), ('rmns', (0, 0)), ('zmnc', (0, 0))):
        arrays[name] = jnp.column_stack((arrays[name], signs[0] * ripple, signs[1] * ripple))
    field = Vmec.from_arrays(**arrays, ntheta=8, nphi=8)
    point = jnp.array([4.28044, 0., 1.15008])
    # Bound the minimum by sampling the exact curve. The nearest point lies
    # no farther away than a sample and no closer than the outer circle.
    distance = -field.boundary_distance(point)
    theta = 0.84
    radius = 1 + 0.02 * jnp.cos(13 * theta)
    sample = jnp.hypot(point[0] - 3. - radius * jnp.cos(theta), point[2] - radius * jnp.sin(theta))
    assert jnp.hypot(point[0] - 3., point[2]) - 1.02 <= distance <= sample


def test_vmec_and_surface_read_xz_wout_and_nc_fallback_bit_for_bit(tmp_path):
    import lzma
    from essos.fields import VMEC_WOUT_ARRAYS, open_wout_dataset, wout_nc_path
    from essos.surfaces import SurfaceRZFourier

    source_xz = Path(f"{WOUT_QA}.xz") if not Path(WOUT_QA).exists() else None
    raw = lzma.decompress(source_xz.read_bytes()) if source_xz is not None else Path(WOUT_QA).read_bytes()
    plain_dir = tmp_path / "plain"
    xz_dir = tmp_path / "compressed"
    plain_dir.mkdir()
    xz_dir.mkdir()
    plain_path = plain_dir / "wout_case.nc"
    xz_path = xz_dir / "wout_case.nc.xz"
    fallback_path = xz_dir / "wout_case.nc"
    plain_path.write_bytes(raw)
    xz_path.write_bytes(lzma.compress(raw, preset=1))

    ref = Vmec(plain_path, ntheta=8, nphi=8)
    explicit = Vmec(xz_path, ntheta=8, nphi=8)
    fallback = Vmec(fallback_path, ntheta=8, nphi=8)
    try:
        point = jnp.array([0.4, 0.7, 0.2])
        for loaded in (explicit, fallback):
            assert loaded.nfp == ref.nfp and loaded.ns == ref.ns
            assert loaded.volavgB == ref.volavgB
            for name in VMEC_WOUT_ARRAYS:
                np.testing.assert_array_equal(np.asarray(getattr(loaded, name)), np.asarray(getattr(ref, name)))
            np.testing.assert_array_equal(np.asarray(loaded.B(point)), np.asarray(ref.B(point)))
            np.testing.assert_array_equal(np.asarray(loaded.AbsB(point)), np.asarray(ref.AbsB(point)))

        ref_surface = SurfaceRZFourier.from_wout_file(plain_path, ntheta=8, nphi=8)
        for path in (xz_path, fallback_path):
            loaded_surface = SurfaceRZFourier.from_wout_file(path, ntheta=8, nphi=8)
            np.testing.assert_array_equal(np.asarray(loaded_surface.gamma), np.asarray(ref_surface.gamma))

        with wout_nc_path(fallback_path) as unpacked:
            assert unpacked.is_file() and unpacked.suffix == ".nc"
            assert unpacked.read_bytes() == raw
        assert not unpacked.exists()

        with pytest.raises((FileNotFoundError, OSError)):
            open_wout_dataset(tmp_path / "does_not_exist.nc")
    finally:
        for field in (ref, explicit, fallback):
            if field.nc is not None and field.nc.isopen():
                field.nc.close()
