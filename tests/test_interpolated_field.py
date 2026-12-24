import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import vmap
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart, InterpolatedField, MagneticField

BOX = dict(R=(1.35, 2.05), Z=(-0.3, 0.3), nfp=2)


@pytest.fixture(scope="module")
def field():
    curves = CreateEquallySpacedCurves(n_curves=2, order=2, R=1.7, r=0.6, nfp=2, stellsym=True)
    return BiotSavart(Coils(curves=curves, currents=[1.1e6, 0.9e6]))


def _points(n=100, seed=0):
    rng = np.random.default_rng(seed)
    R, phi, Z = rng.uniform(1.45, 1.95, n), rng.uniform(-np.pi, np.pi, n), rng.uniform(-0.2, 0.2, n)
    return jnp.array(np.c_[R * np.cos(phi), R * np.sin(phi), Z])


def test_nodes_symmetry_and_save_load(field, tmp_path):
    full = InterpolatedField(field, nr=8, nz=8, nphi=12, stellsym=False, **BOX)
    half = InterpolatedField(field, nr=8, nz=8, nphi=12, stellsym=True, **BOX)
    np.testing.assert_allclose(half.table, full.table, atol=1e-12)
    grid = np.meshgrid(np.arange(12) * np.pi / 12, np.linspace(-0.3, 0.3, 8), np.linspace(1.35, 2.05, 8), indexing="ij")
    phi, z, r = (a.ravel() for a in grid)
    nodes = jnp.array(np.c_[r * np.cos(phi), r * np.sin(phi), z])
    np.testing.assert_allclose(vmap(full.B)(nodes), vmap(field.B)(nodes), rtol=1e-11, atol=1e-12)
    for name in ("table.npz", "table.nc"):
        full.save(tmp_path / name)
        np.testing.assert_allclose(InterpolatedField.load(tmp_path / name).coefficients, full.coefficients, atol=1e-12)
    with pytest.raises(ValueError):
        InterpolatedField(field, R=(1.4, 2.0), Z=(-0.2, 0.3), nphi=12, stellsym=True)


def test_stellsym_only_when_declared(field):
    c = jnp.array([1.9 * np.cos(0.4), 1.9 * np.sin(0.4), 0.1])  # a 5 cm, 1e-4 T bump breaks the symmetry locally
    bump = lambda xyz: vmap(field.B)(xyz) + 1e-4 * jnp.exp(-jnp.sum((xyz - c)**2, -1) / 0.05**2)[:, None] * jnp.array([1., 0., 0.])
    assert InterpolatedField(field, nr=6, nz=6, nphi=8, **BOX).stellsym
    assert not InterpolatedField(bump, nr=6, nz=6, nphi=8, **BOX).stellsym
    assert not InterpolatedField(field, nr=6, nz=6, nphi=7, **BOX).stellsym  # odd nphi: full period


def test_convergence_div_curl_and_fused_quantities(field):
    points = _points()
    B0, J0 = vmap(field.B)(points), vmap(field.dB_by_dX)(points)
    errors = []
    for n in (16, 32):
        f = InterpolatedField(field, nr=n, nz=n, nphi=4 * n, stellsym=True, **BOX)
        B, J = vmap(f.B)(points), vmap(f.dB_by_dX)(points)
        errors.append((jnp.max(jnp.abs(B - B0)), jnp.max(jnp.abs(J - J0)), jnp.max(jnp.abs(vmap(jnp.trace)(J))),
                       jnp.max(jnp.abs(vmap(f.curl_B)(points)))))
    (eB1, eJ1, div1, curl1), (eB2, eJ2, div2, curl2) = errors
    assert eB1 / eB2 > 2**3.5 and eJ1 / eJ2 > 2**2.5  # h^4 values, h^3 gradients
    assert div2 < 1e-2 * jnp.max(jnp.abs(J0)) and div1 / div2 > 2**2.5 and curl1 / curl2 > 2**2.5
    np.testing.assert_allclose(J, vmap(jax.jacfwd(f.B))(points), rtol=1e-9, atol=1e-12)
    fused, generic = vmap(f.gc_quantities)(points), vmap(lambda p: MagneticField.gc_quantities(f, p))(points)
    for a, b in zip(fused[:6], generic[:6]):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


def test_pytree_grad_and_tracing(field):
    f = InterpolatedField(field, nr=24, nz=24, nphi=48, stellsym=True, **BOX)
    leaves, tree = jax.tree_util.tree_flatten(f)
    point = jnp.array([1.7, 0.1, 0.05])
    # rtol, not ==: two compilations of the same sum may round differently (1 ulp on GPU with JAX 0.8.2)
    np.testing.assert_allclose(jax.jit(lambda g: g.AbsB(point))(jax.tree_util.tree_unflatten(tree, leaves)), f.AbsB(point),
                               rtol=1e-15)
    grad = jax.grad(lambda g: g.AbsB(point))(f).coefficients
    np.testing.assert_allclose(jnp.vdot(grad, f.coefficients), f.AbsB(point), rtol=1e-12)
    # births committed to one device while the orbits are split over several
    births = jax.device_put(jnp.array([[1.75, 0.0, 0.0], [1.8, 0.0, 0.0]]), jax.devices()[0])
    particles = Particles(initial_xyz=births, energy=3.5e6 * 1.602e-19 / 100)
    runs = [Tracing(field=g, model="GuidingCenterAdaptative", particles=particles, maxtime=2e-6, times_to_trace=20,
                    atol=1e-9, rtol=1e-9, devices=jax.devices()[:2]) for g in (field, f)]
    np.testing.assert_allclose(runs[1].trajectories[..., :3], runs[0].trajectories[..., :3], atol=1e-4)
    assert jnp.abs(runs[1].energy() / particles.energy - 1).max() < 1e-6


def test_vmec_wall_offset_and_box_around_it(field):
    from pathlib import Path
    from essos.fields import Vmec
    from essos.surfaces import SurfaceRZFourier
    inputs = Path(__file__).parents[1] / "examples" / "input_files"
    vmec = Vmec(str(inputs / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"))
    lcfs, wall = (SurfaceRZFourier.from_vmec(vmec, ntheta=16, nphi=8, offset=gap) for gap in (0.0, 0.3))
    np.testing.assert_allclose(np.linalg.norm(wall.gamma[0, 0] - lcfs.gamma[0, 0]), 0.3, rtol=1e-12)
    interpolated = InterpolatedField.around(field, wall, margin=0.1, n=8)
    g = np.asarray(wall.gamma)
    R = np.hypot(g[..., 0], g[..., 1])
    assert interpolated.table.shape == (16, 8, 8, 3) and interpolated.nfp == vmec.nfp
    np.testing.assert_allclose([interpolated.rmin, interpolated.rmax, interpolated.zmax],
                               [R.min() - 0.1, R.max() + 0.1, np.abs(g[..., 2]).max() + 0.1])


def test_a_batched_source_is_wrapped(field):
    batched = lambda xyz: jax.vmap(field.B)(xyz)  # xyz (n, 3) -> B (n, 3), e.g. a VMEX VmecExtender
    kwargs = dict(R=(1.5, 2.0), Z=(-0.2, 0.2), nr=6, nz=6, nphi=8)
    np.testing.assert_allclose(InterpolatedField(batched, **kwargs).table, InterpolatedField(field, **kwargs).table,
                               atol=1e-15)  # entries that vanish analytically are round-off


def test_queries_outside_the_box_are_nan_and_small_chunks_change_nothing(field):
    f = InterpolatedField(field, nr=8, nz=8, nphi=12, **BOX)
    inside, outside = jnp.array([1.7, 0.1, 0.05]), jnp.array([[2.1, 0.0, 0.0], [1.7, 0.0, 0.4], [1.2, 0.0, 0.0]])
    assert jnp.isfinite(f.B(inside)).all() and jnp.isfinite(f.dB_by_dX(inside)).all()
    assert jnp.isnan(vmap(f.B)(outside)).all() and jnp.isnan(vmap(f.dB_by_dX)(outside)).all()
    np.testing.assert_allclose(InterpolatedField(field, nr=8, nz=8, nphi=12, chunk_size=1, **BOX).table, f.table, atol=1e-12)


def test_a_table_of_a_field_that_jumps_across_a_surface_is_exact_outside_a_guard_band():
    a, R0 = 0.25, 1.7
    th, ph = np.linspace(0, 2 * np.pi, 48, endpoint=False), np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rho = (R0 + a * np.cos(th))[None] * np.ones((48, 1))
    torus = type("Torus", (), {"gamma": np.stack((rho * np.cos(ph)[:, None], rho * np.sin(ph)[:, None],
                                                   a * np.sin(th)[None] * np.ones((48, 1))), -1)})()

    def smooth(x):
        return jnp.array([jnp.sin(x[0]) * jnp.cos(x[1]), 0.3 * x[2] + x[0] * x[1], jnp.cos(x[2] + x[0])])

    class Jumping(MagneticField):  # the smooth field outside the torus, zero inside it
        def B(self, x):
            return jnp.where(jnp.hypot(jnp.hypot(x[0], x[1]) - R0, x[2]) < a, 0.0, smooth(x))

    f = InterpolatedField(Jumping(), R=(R0 - a - 0.2, R0 + a + 0.2), Z=(-a - 0.2, a + 0.2), nr=32, nz=32, nphi=48,
                          nfp=1, exclude=torus, guard=3)
    rng = np.random.default_rng(0)
    th, ph, d = rng.uniform(0, 2 * np.pi, 400), rng.uniform(0, 2 * np.pi, 400), rng.uniform(0, 0.2, 400)
    r = a + d
    xyz = jnp.array(np.c_[(R0 + r * np.cos(th)) * np.cos(ph), (R0 + r * np.cos(th)) * np.sin(ph), r * np.sin(th)])
    got, ref = vmap(f.B)(xyz), vmap(smooth)(xyz)
    ok = jnp.isfinite(got).all(1)
    h = 2 * (a + 0.2) / 31
    assert ok.all()  # the guard band is evaluated from the source, never NaN
    scale = float(jnp.abs(ref).max())
    assert float(jnp.abs(got - ref)[d < 2 * h].max()) < 1e-12 * scale  # exact in the guard band
    assert float(jnp.abs(got - ref)[d > 5 * h].max()) < 1e-3 * scale  # table beyond it
    np.testing.assert_allclose(vmap(f.dB_by_dX)(xyz[d < 2 * h]), vmap(jax.jacfwd(smooth))(xyz[d < 2 * h]), atol=1e-12)
    near = xyz[d < 2 * h]  # reverse mode through the guard band: the masked table branch must not leak NaN
    np.testing.assert_allclose(jax.grad(lambda p: vmap(f.B)(p).sum())(near), jax.grad(lambda p: vmap(smooth)(p).sum())(near), atol=1e-12)
    naive = InterpolatedField(Jumping(), R=(R0 - a - 0.2, R0 + a + 0.2), Z=(-a - 0.2, a + 0.2), nr=32, nz=32, nphi=48, nfp=1)
    assert float(jnp.abs(vmap(naive.B)(xyz) - ref)[d < 2 * h].max()) > 0.3 * scale  # a spline across the jump is wrong by O(1)
    assert jnp.isnan(f.B(jnp.array([R0 + a + 0.3, 0.0, 0.0]))).all()  # outside the box stays NaN
    assert jnp.abs(f.B(jnp.array([R0, 0.0, 0.0]))).max() == 0  # inside the surface: the source itself


def test_the_guard_band_evaluates_the_source_only_for_the_points_that_need_it():
    a, R0, calls, counting = 0.25, 1.7, [], [False]
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rho = (R0 + a * np.cos(th))[None] * np.ones((24, 1))
    torus = type("Torus", (), {"gamma": np.stack((rho * np.cos(th)[:, None], rho * np.sin(th)[:, None], a * np.sin(th)[None] * np.ones((24, 1))), -1)})()

    class Jumping(MagneticField):
        def B(self, x):
            if counting[0]:
                jax.debug.callback(lambda v: calls.append(np.size(v) // 3), x)
            return jnp.where(jnp.hypot(jnp.hypot(x[0], x[1]) - R0, x[2]) < a, 0.0, jnp.array([x[0], x[1] * x[2], x[0] - x[2]]))

    f = InterpolatedField(Jumping(), R=(R0 - a - 0.4, R0 + a + 0.4), Z=(-a - 0.4, a + 0.4), nr=24, nz=24, nphi=24, nfp=1, exclude=torus, guard=3, chunk_size=64)
    counting[0] = True
    ph = np.linspace(0, 2 * np.pi, 104, endpoint=False)
    r = np.where(np.arange(104) < 40, a + 0.01, a + 0.3)  # 40 points in the guard band, 64 beyond it
    xyz = jnp.array(np.c_[(R0 + r) * np.cos(ph), (R0 + r) * np.sin(ph), 0 * r])
    got = vmap(f.B)(xyz).block_until_ready()
    jax.effects_barrier()
    assert sum(calls) == 64  # two batches of 32, not 104 points
    np.testing.assert_allclose(got[:40], vmap(Jumping().B)(xyz[:40]), atol=1e-12)
    assert jnp.isfinite(got).all()
    calls.clear()
    vmap(f.B)(xyz[40:]).block_until_ready()
    jax.effects_barrier()
    assert sum(calls) == 0
    np.testing.assert_allclose(jax.jacfwd(lambda x: vmap(f.B)(x)[:, 0].sum())(xyz[:40]), np.tile([1.0, 0, 0], (40, 1)), atol=1e-12)  # forward mode through the gather


@pytest.mark.parametrize("guard", [0, 1, 3])
def test_periodic_exclusion_fill_and_both_cell_faces(monkeypatch, guard):
    inside = np.zeros((16, 6, 6), dtype=bool)
    inside[:3] = True
    table = np.broadcast_to(np.arange(16.)[:, None, None, None], (*inside.shape, 3))
    monkeypatch.setattr("essos.fields._inside", lambda *args: inside)
    field = InterpolatedField(table=table, exclude=object(), guard=guard)
    # The unique nearest exterior node to plane zero is across the periodic seam.
    np.testing.assert_allclose(field.table[0], table[-1], rtol=1e-13)
    valid = np.ones(16)
    valid[:3 + guard] = 0
    valid[-1 - guard:] = 0
    np.testing.assert_array_equal(field.valid[:, 2, 2], valid)
    phi = -np.pi / 16
    assert np.isnan(field.B(jnp.array([1.5 * np.cos(phi), 1.5 * np.sin(phi), 0.]))).all()


def test_invalid_exclusion_grid(monkeypatch):
    monkeypatch.setattr("essos.fields._inside", lambda *args: np.ones((6, 6, 6), dtype=bool))
    with pytest.raises(ValueError, match="nonnegative"):
        InterpolatedField(exclude=object(), guard=-1)
    with pytest.raises(ValueError, match="exterior grid nodes"):
        InterpolatedField(exclude=object())


def test_spline_updates_and_node_gradients(field, tmp_path):
    import equinox as eqx

    f = InterpolatedField(field, nr=8, nz=8, nphi=12, **BOX)
    point = jnp.array([1.7, 0.1, 0.05])
    moved = eqx.tree_at(lambda g: g.coefficients, f, 2*f.coefficients)
    moved.save(tmp_path / "moved.npz")
    loaded = InterpolatedField.load(tmp_path / "moved.npz")
    np.testing.assert_allclose(loaded.B(point), moved.B(point), rtol=1e-12, atol=1e-14)
    with pytest.raises(AttributeError):
        f.table = 2*f.table

    def loss(nodes):
        return InterpolatedField(table=nodes, **BOX).AbsB(point)

    nodes = f.table
    direction = jax.random.normal(jax.random.key(0), nodes.shape)
    h = 1.e-5
    fd = (loss(nodes + h*direction) - loss(nodes - h*direction))/(2*h)
    assert abs(fd) > 1.e-5
    np.testing.assert_allclose(jnp.vdot(jax.jit(jax.grad(loss))(nodes), direction), fd, rtol=1e-8)
