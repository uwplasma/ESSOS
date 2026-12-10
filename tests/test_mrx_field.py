import sys
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos.constants import ONE_EV
from essos.dynamics import Particles, Tracing
from essos.fields import MRXField


class TorusBasis:
    def contract(self, raw, logical):
        r, theta, zeta = logical
        return raw * jnp.array([0.1 * jnp.sin(2 * jnp.pi * (theta - zeta)), 0.4 + r, 1 + 0.2 * r**2])


def torus_map(logical):
    r, theta, zeta = logical
    theta, phi = 2 * jnp.pi * theta, 2 * jnp.pi * zeta / 3
    radius = 1 + 0.3 * r * jnp.cos(theta)
    return jnp.array([radius * jnp.cos(phi), radius * jnp.sin(phi), -0.3 * r * jnp.sin(theta)])


@pytest.fixture
def field():
    return MRXField(jnp.array([1., 1., 1.]), TorusBasis(), jax.tree_util.Partial(torus_map), nfp=3)


def test_mrx_field_components_and_periodicity(field):
    points = jnp.array([[0.4, 0.7, 0.3], [0.8, 4.0, 5.9], [0.1, 2.5, -3.1]])
    derivative = jax.vmap(jax.jacfwd(field.to_xyz))(points)
    magnetic_field = jax.jit(lambda f, p: jax.vmap(f.B)(p))(field, points)
    contravariant = jax.vmap(field.B_contravariant)(points)
    covariant = jax.vmap(field.B_covariant)(points)
    np.testing.assert_allclose(jnp.einsum("nij,nj->ni", derivative, contravariant), magnetic_field, rtol=1e-12)
    np.testing.assert_allclose(jnp.einsum("nij,ni->nj", derivative, magnetic_field), covariant, rtol=1e-12)
    np.testing.assert_allclose(jnp.linalg.det(derivative), jax.vmap(field.sqrtg)(points), rtol=1e-12)

    period = 2 * jnp.pi / field.nfp
    shifted = points.at[:, 2].add(period)
    cos, sin = jnp.cos(period), jnp.sin(period)
    rotation = jnp.array([[cos, -sin, 0.], [sin, cos, 0.], [0., 0., 1.]])
    np.testing.assert_allclose(jax.vmap(field.B)(shifted), magnetic_field @ rotation.T, rtol=1e-12)

    # Each logical 2-form component is independent of its own coordinate.
    flux_derivative = jax.jacfwd(lambda p: field.sqrtg(p) * field.B_contravariant(p))
    np.testing.assert_allclose(jax.vmap(lambda p: jnp.trace(flux_derivative(p)))(points), 0, atol=1e-12)


def test_mrx_field_coefficient_derivative(field):
    point = jnp.array([0.4, 0.7, 0.3])

    def field_energy(raw):
        updated = MRXField(raw, field.basis, field.Phi, field.nfp)
        return updated.AbsB(point)**2

    perturbation = jnp.array([0.2, -0.1, 0.3])
    step = 1e-5
    finite_difference = (field_energy(field.raw + step * perturbation)
                         - field_energy(field.raw - step * perturbation)) / (2 * step)
    np.testing.assert_allclose(jax.grad(field_energy)(field.raw) @ perturbation, finite_difference, rtol=1e-8)


def test_mrx_traces_field_lines_and_guiding_centers(field):
    starts = jnp.array([[0.4, 0.7, 0.3]])
    lines = Tracing(field=field, model="FieldLineToroidal", initial_conditions=starts, maxtime=0.2,
                    times_to_trace=3, progress=False)
    np.testing.assert_allclose(lines.trajectories[0, -1, 2], 0.5)
    particles = Particles(initial_xyz=starts, initial_vparallel_over_v=[0.9], energy=ONE_EV)
    guiding_centers = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles,
                              maxtime=1e-7, times_to_trace=3, progress=False)
    for trace in (lines, guiding_centers):
        assert not np.any(trace.failed)
        assert np.isfinite(trace.trajectories_xyz).all()
        np.testing.assert_allclose(trace.trajectories_xyz[0, 0], field.to_xyz(starts[0]))
    with pytest.raises(ValueError, match="Cartesian"):
        Tracing(field=field, model="FullOrbit", particles=particles)


def test_mrx_stops_a_field_line_at_the_outer_boundary(field):
    starting_point = jnp.array([[0.999, 0.5 * jnp.pi, 0.3]])
    trace = Tracing(field=field, model="FieldLineToroidal", initial_conditions=starting_point,
                    maxtime=0.2, times_to_trace=3, progress=False)
    assert trace.stopped[0]
    assert not trace.failed[0]


@pytest.mark.parametrize("checkpoint", [False, True], ids=["vacuum", "checkpoint"])
@pytest.mark.parametrize("legacy", [False, True], ids=["sequence", "sequence-and-operators"])
def test_mrx_loads_two_form_coefficients(monkeypatch, tmp_path, checkpoint, legacy):
    extraction = np.array([[1., 2.], [0., 3.]])
    dofs = np.array([3., 4.])
    basis = SimpleNamespace(raw_blocks=lambda coefficients: coefficients)
    odd = SimpleNamespace(basis_2=basis, E=lambda k: {2: extraction}[k],
                          nullspace=lambda k: {2: [dofs]}[k], l2_norm=lambda v, k: np.linalg.norm(v))
    sequence = SimpleNamespace(odd=odd, map=jax.tree_util.Partial(torus_map), nfp=3)
    build = Mock(return_value=(sequence, None) if legacy else sequence)
    compute = Mock()
    mesh = dict(ns=(5, 6, 7), p=2, nfp=3, knots=None, symmetry="stellarator")
    if not legacy:
        mesh.update(graded=True, map_theta=3)
    attrs = dict(mesh, step=5)
    monkeypatch.setitem(sys.modules, "mrx.geometry", SimpleNamespace(build_sequence=build))
    monkeypatch.setitem(sys.modules, "mrx.nullspace", SimpleNamespace(compute_nullspaces=compute))
    monkeypatch.setitem(sys.modules, "mrx.relaxation.loop", SimpleNamespace(checkpoint_attrs=lambda path: attrs))
    monkeypatch.delenv("MRX_DTYPE", raising=False)

    if checkpoint:
        h5py = pytest.importorskip("h5py")
        path = tmp_path / "state.h5"
        with h5py.File(path, "w") as state:
            state["B_n"] = dofs
        options = {} if legacy else dict(zeta="phi")
        loaded = MRXField.from_mrx("geometry.nc", path, **options)
        build.assert_called_once_with("geometry.nc", **mesh, **options)
        compute.assert_not_called()
    else:
        loaded = MRXField.from_mrx("geometry.nc", resolution=[4, 5, 6], degree=2)
        build.assert_called_once_with("geometry.nc", ns=(4, 5, 6), p=2)
        compute.assert_called_once_with(sequence)
        dofs = dofs / 5
    np.testing.assert_allclose(loaded.raw, extraction.T @ dofs)
    assert loaded.basis is basis and loaded.Phi is sequence.map and loaded.nfp == 3
