import dataclasses
import unittest
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import numpy as np
import pytest
import jax.numpy as jnp

import essos.objective_functions as objf
from essos.constants import ALPHA_PARTICLE_CHARGE, FUSION_ALPHA_PARTICLE_ENERGY
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec, VMEC_WOUT_ARRAYS


class DummyCoils:
    def __init__(self):
        self.length = jnp.array([3.0, 4.0])
        self.curvature = jnp.ones((2, 5))

    def copy(self):
        return DummyCoils()


@jax.tree_util.register_pytree_node_class
class DummyField:
    def __init__(self, R0=None, Z0=None, phi=None, B_axis=None, grad_B_axis=None,
                 iota=0.4, elongation=None, r_axis=1.0, z_axis=0.0, coils=None):
        self.R0 = jnp.array([1.0, 1.0]) if R0 is None else R0
        self.Z0 = jnp.array([0.0, 0.0]) if Z0 is None else Z0
        self.phi = jnp.array([0.0, jnp.pi / 2]) if phi is None else phi
        # B_axis matches nearax (formerly pyqsc_jax) external module shape (3, n); function applies .T
        self.B_axis = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]) if B_axis is None else B_axis
        self.grad_B_axis = jnp.ones((3, 3, 2)) if grad_B_axis is None else grad_B_axis
        self.iota = iota
        self.elongation = jnp.array([1.0, 1.2]) if elongation is None else elongation
        self.r_axis = r_axis
        self.z_axis = z_axis
        self.coils = DummyCoils() if coils is None else coils

    def AbsB(self, points):
        return 5.7 + 0.1 * jnp.sum(points)

    def B(self, points):
        return jnp.array([1.0 + 0.1 * points[0], 0.5, 0.25])

    def dB_by_dX(self, points):
        return jnp.eye(3)

    def B_covariant(self, points):
        return jnp.array([1.0, 0.5, 0.25])

    def copy(self):
        return DummyField()

    def tree_flatten(self):
        children = (self.R0, self.Z0, self.phi, self.B_axis, self.grad_B_axis,
                    self.iota, self.elongation, self.r_axis, self.z_axis)
        return children, {}

    @classmethod
    def tree_unflatten(cls, aux, children):
        (R0, Z0, phi, B_axis, grad_B_axis, iota, elongation, r_axis, z_axis) = children
        return cls(R0=R0, Z0=Z0, phi=phi, B_axis=B_axis, grad_B_axis=grad_B_axis,
                   iota=iota, elongation=elongation, r_axis=r_axis, z_axis=z_axis)



def _circular_coils(radii, n_segments=64):
    from essos.coils import Coils, Curves
    dofs = jnp.zeros((len(radii), 3, 3))
    dofs = dofs.at[:, 0, 2].set(jnp.array(radii)).at[:, 1, 1].set(jnp.array(radii))
    return Coils(Curves(dofs, n_segments, nfp=1, stellsym=False), jnp.ones(len(radii)))


def test_coil_length_loss_is_a_two_sided_target():
    coils = _circular_coils([1.0, 2.0])
    target = 3 * jnp.pi
    loss = objf.loss_coil_length(coils, max_coil_length=float(target))
    np.testing.assert_allclose(loss, 2 * (1 / 3) ** 2, rtol=1e-5)
    assert objf.loss_coil_length(coils, max_coil_length=0) == 0.0


def test_coil_curvature_loss_is_scalar():
    loss = objf.loss_coil_curvature(_circular_coils([1.0, 2.0]), max_coil_curvature=0.75)
    assert loss.shape == ()
    np.testing.assert_allclose(loss, 0.25 ** 2 * 2 * jnp.pi, rtol=1e-5)


def test_normB_axis_samples_one_full_period_without_duplicates():
    field = DummyField(r_axis=1.0)
    np.testing.assert_allclose(objf.loss_normB_axis_average(field, npoints=4, target_B=5.7), 0.0, atol=1e-12)


class DummyParticles:
    def __init__(self):
        self.energy = 1.0
        self.mass = 1.0
        self.charge = 1.0
        self.total_speed = 1.0

    def to_full_orbit(self, field):
        return None


class DummyTracing:
    def __init__(self, *args, **kwargs):
        xyz = jnp.array(
            [
                [[1.0, 0.0, 0.0], [1.1, 0.0, 0.05], [1.2, 0.0, 0.1], [1.3, 0.0, 0.15]],
                [[1.0, 0.0, 0.0], [1.05, 0.0, 0.04], [1.1, 0.0, 0.08], [1.15, 0.0, 0.12]],
            ],
            dtype=jnp.float64,
        )
        self.trajectories = xyz
        self.field = kwargs.get("field", DummyField())
        self.loss_fractions = jnp.array([0.1, 0.2, 1.0])
        self.times_to_trace = 4
        self.maxtime = 1e-5


@jax.tree_util.register_pytree_node_class
class DummySurface:
    def __init__(self, gamma=None, unitnormal=None, stellsym=False, nfp=1):
        self.gamma = jnp.zeros((2, 3, 3), dtype=jnp.float64) if gamma is None else gamma
        self.unitnormal = jnp.ones((2, 3, 3), dtype=jnp.float64) if unitnormal is None else unitnormal
        self.stellsym = stellsym
        self.nfp = nfp

    def tree_flatten(self):
        return (self.gamma, self.unitnormal), (self.stellsym, self.nfp)

    @classmethod
    def tree_unflatten(cls, aux, children):
        gamma, unitnormal = children
        stellsym, nfp = aux
        return cls(gamma=gamma, unitnormal=unitnormal, stellsym=stellsym, nfp=nfp)


@jax.tree_util.register_pytree_node_class
class PytreeCoils:
    def __init__(self, gamma, gamma_dash, gamma_dashdash, currents, quadpoints, length, curvature, base_curves, order=1, nfp=1, stellsym=False):
        self.gamma = gamma
        self.gamma_dash = gamma_dash
        self.gamma_dashdash = gamma_dashdash
        self.currents = currents
        self.length = length
        self.curvature = curvature
        self.order = order
        self.nfp = nfp
        self.stellsym = stellsym
        self.curves = SimpleNamespace(quadpoints=quadpoints, curves=base_curves)

    def __len__(self):
        return self.gamma.shape[0]

    def copy(self):
        return PytreeCoils(
            self.gamma,
            self.gamma_dash,
            self.gamma_dashdash,
            self.currents,
            self.curves.quadpoints,
            self.length,
            self.curvature,
            self.curves.curves,
            order=self.order,
            nfp=self.nfp,
            stellsym=self.stellsym,
        )

    def tree_flatten(self):
        children = (
            self.gamma,
            self.gamma_dash,
            self.gamma_dashdash,
            self.currents,
            self.curves.quadpoints,
            self.length,
            self.curvature,
            self.curves.curves,
        )
        aux = {"order": self.order, "nfp": self.nfp, "stellsym": self.stellsym}
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, **aux)


@jax.tree_util.register_pytree_node_class
class PytreeSurface:
    def __init__(self, gamma, unitnormal, stellsym=False, nfp=1):
        self.gamma = gamma
        self.unitnormal = unitnormal
        self.stellsym = stellsym
        self.nfp = nfp

    def tree_flatten(self):
        return (self.gamma, self.unitnormal), (self.stellsym, self.nfp)

    @classmethod
    def tree_unflatten(cls, aux, children):
        gamma, unitnormal = children
        stellsym, nfp = aux
        return cls(gamma, unitnormal, stellsym=stellsym, nfp=nfp)


class TestObjectiveFunctions(unittest.TestCase):
    def setUp(self):
        self.field = DummyField()
        self.field_nearaxis = DummyField()
        self.particles = DummyParticles()
        self.surface = DummySurface()
        self.sampler = MagicMock(name="sampler")
        self.keys = jnp.array([0, 1], dtype=jnp.int32)
        self.coils = PytreeCoils(
            gamma=jnp.arange(2 * 5 * 3, dtype=jnp.float64).reshape(2, 5, 3) / 10.0,
            gamma_dash=jnp.ones((2, 5, 3), dtype=jnp.float64),
            gamma_dashdash=jnp.ones((2, 5, 3), dtype=jnp.float64) * 0.1,
            currents=jnp.ones(2, dtype=jnp.float64),
            quadpoints=jnp.linspace(0.0, 1.0, 5),
            length=jnp.array([3.0, 4.0], dtype=jnp.float64),
            curvature=jnp.ones((2, 5), dtype=jnp.float64),
            base_curves=jnp.arange(2 * 3 * 3, dtype=jnp.float64).reshape(2, 3, 3) / 10.0,
        )
        self.pytree_surface = PytreeSurface(
            gamma=jnp.arange(2 * 3 * 3, dtype=jnp.float64).reshape(2, 3, 3) / 20.0,
            unitnormal=jnp.ones((2, 3, 3), dtype=jnp.float64),
        )

    def test_near_axis_gradient_preserves_component_and_coordinate(self):
        # A nonzero curl distinguishes dB_i/dx_j from its transpose.
        matrix = jnp.array([[0., 2., 0.], [-1., 0., 0.], [0., 0., 0.]])
        field = SimpleNamespace(dB_by_dX=jax.jacfwd(lambda x: matrix @ x))
        target = DummyField(grad_B_axis=jnp.stack([matrix, matrix], axis=-1))
        self.assertEqual(objf.loss_gradB_difference_coils_near_axis(field, target), 0.0)

    def test_near_axis_second_derivatives_of_coils(self):
        from essos.coils import Coils, CreateEquallySpacedCurves
        from essos.fields import BiotSavart
        curves = CreateEquallySpacedCurves(n_curves=2, order=2, R=1.0, r=0.4, n_segments=48, nfp=2, stellsym=True)
        coils = Coils(curves=curves, currents=jnp.full(2, 1.e5))
        phi = jnp.array([0.1, 0.7])
        axis = DummyField(R0=jnp.array([1.0, 1.05]), Z0=jnp.array([0.02, -0.03]), phi=phi)
        points = objf.near_axis_field_quantities(axis)[0].T
        gradient, h = BiotSavart(coils).dB_by_dX, 1.e-4
        steps = h * jnp.eye(3)
        hessian = jnp.stack([jnp.stack([(gradient(x + e) - gradient(x - e)) / (2 * h) for e in steps], axis=-1)
                             for x in points])
        self.assertLess(objf.loss_hessB_difference_coils_near_axis(BiotSavart(coils), axis, hessian), 1.e-12)

        # The derivative with respect to the coils, against a central difference
        x = coils.dofs
        direction = jnp.cos(jnp.arange(x.size, dtype=float)) * jnp.where(jnp.arange(x.size) < x.size - 2, 1.0, 0.0)
        loss = lambda dofs: objf.loss_hessB_difference_coils_near_axis(BiotSavart(coils.with_dofs(dofs)), axis, 1.2 * hessian)
        slope = jnp.vdot(jax.grad(loss)(x), direction)
        difference = (loss(x + h * direction) - loss(x - h * direction)) / (2 * h)
        self.assertAlmostEqual(float(slope / difference), 1.0, places=5)

    def test_near_axis_losses(self):
        points, B_nearaxis, gradB_nearaxis = objf.near_axis_field_quantities(self.field_nearaxis)
        self.assertEqual(points.shape, (3, 2))
        self.assertEqual(B_nearaxis.shape, (2, 3))
        self.assertEqual(gradB_nearaxis.shape, (2, 3, 3))
        self.assertTrue(jnp.isfinite(objf.loss_B_difference_coils_near_axis(self.field, self.field_nearaxis)))
        self.assertTrue(jnp.isfinite(objf.loss_gradB_difference_coils_near_axis(self.field, self.field_nearaxis)))
        self.assertTrue(jnp.isfinite(objf.loss_iota_near_axis(self.field_nearaxis)))
        self.assertTrue(jnp.isfinite(objf.loss_r0_near_axis(self.field_nearaxis)))

    @patch("essos.objective_functions.Tracing", side_effect=DummyTracing)
    def test_particle_losses(self, tracing):
        self.assertTrue(jnp.isfinite(objf.loss_particle_radial_drift(self.field, self.particles)))
        self.assertTrue(jnp.isfinite(objf.loss_particle_radial_drift_fullorbit(self.field, self.particles)))
        self.assertTrue(jnp.isfinite(objf.loss_particle_alpha_drift(self.field, self.particles)))
        self.assertTrue(jnp.isfinite(objf.loss_particle_drift_angle(self.field, self.particles)))
        self.assertTrue(jnp.isfinite(objf.loss_particle_rcross_final(self.field, self.particles)))
        self.assertTrue(jnp.isfinite(objf.loss_particle_Br(self.field, self.particles)))
        self.assertTrue(jnp.isfinite(objf.loss_particle_iota(self.field, self.particles)))

    @patch("essos.objective_functions.BdotN_over_B", return_value=jnp.ones((2, 3), dtype=jnp.float64))
    def test_surface_losses(self, bdotn):
        self.assertTrue(jnp.isfinite(objf.normB_axis(self.field)).all())
        self.assertTrue(jnp.isfinite(objf.loss_normB_axis_average(self.field)))
        self.assertTrue(jnp.isfinite(objf.loss_BdotN(self.field, self.surface)))
        self.assertTrue(jnp.isfinite(objf.loss_BdotN_constraint(self.field, self.surface)))

    def test_copy_coils_from_field(self):
        copied = objf.copy_coils_from_field(self.field)
        self.assertIsInstance(copied, DummyCoils)

    @patch("essos.objective_functions.BiotSavart", return_value=DummyField())
    @patch("essos.objective_functions.perturb_curves_systematic")
    @patch("essos.objective_functions.perturb_curves_statistic")
    def test_perturbed_field_from_field(self, statistical, systematic, biot_savart):
        systematic.side_effect = lambda coils, sampler, key=None: coils
        statistical.side_effect = lambda coils, sampler, key=None: coils
        field = objf.perturbed_field_from_field(self.field, 0, self.sampler)
        self.assertIsInstance(field, DummyField)
        systematic.assert_called_once()
        statistical.assert_called_once()

    @patch("essos.objective_functions.BdotN_over_B", return_value=jnp.ones((2, 3), dtype=jnp.float64))
    @patch("essos.objective_functions.perturbed_field_from_field", return_value=DummyField())
    def test_stochastic_surface_losses(self, perturbed_field, bdotn):
        self.assertTrue(jnp.isfinite(objf.loss_bdotn_stochastic(self.field, self.surface, self.sampler, self.keys)))
        self.assertTrue(jnp.isfinite(objf.constraint_bdotn_stochastic(self.field, self.surface, self.sampler, self.keys)))

    def test_coil_length_and_curvature_losses(self):
        self.assertTrue(jnp.isfinite(objf.loss_coil_length(self.coils, max_coil_length=4.0)).all())
        self.assertTrue(jnp.isfinite(objf.loss_coil_curvature(self.coils, max_coil_curvature=2.0)).all())

    def test_compute_candidates(self):
        i_vals, j_vals = objf.compute_candidates(self.coils, min_separation=10.0)
        self.assertEqual(i_vals.ndim, 1)
        self.assertEqual(j_vals.ndim, 1)

    def test_blockwise_losses_with_non_divisible_blocks(self):
        separation = objf.loss_coil_separation(self.coils, 0.5, block_size=3)
        surface_distance = objf.loss_coil_surface_distance(self.coils, self.pytree_surface, 0.5, block_size=4)
        linking = objf.loss_linkingnumber(self.coils, block_size=4)
        self.assertTrue(jnp.isfinite(separation))
        self.assertTrue(jnp.isfinite(surface_distance))
        self.assertTrue(jnp.isfinite(linking))
        self.assertAlmostEqual(float(separation), float(objf.loss_coil_separation.__wrapped__(self.coils, 0.5, block_size=3)))
        self.assertAlmostEqual(float(surface_distance), float(objf.loss_coil_surface_distance.__wrapped__(self.coils, self.pytree_surface, 0.5, block_size=4)))
        self.assertAlmostEqual(float(linking), float(objf.loss_linkingnumber.__wrapped__(self.coils, block_size=4)))

    def test_clearance_loss_gradients_match_finite_difference(self):
        def displaced_coils(displacement):
            gamma = self.coils.gamma.at[0, :, 0].add(displacement)
            return PytreeCoils(
                gamma, self.coils.gamma_dash, self.coils.gamma_dashdash,
                self.coils.currents, self.coils.curves.quadpoints,
                self.coils.length, self.coils.curvature,
                self.coils.curves.curves)

        losses = (
            lambda displacement: objf.loss_coil_separation(
                displaced_coils(displacement), 3.0, block_size=3),
            lambda displacement: objf.loss_coil_surface_distance(
                displaced_coils(displacement), self.pytree_surface, 3.0,
                block_size=4),
        )
        step = 1.0e-5
        for loss in losses:
            exact = jax.grad(loss)(0.0)
            finite_difference = (loss(step) - loss(-step)) / (2 * step)
            self.assertTrue(jnp.isfinite(exact))
            self.assertAlmostEqual(float(exact), float(finite_difference), places=6)

    @patch("essos.objective_functions.BiotSavart_from_gamma")
    def test_loss_lorentz_force_coils(self, biot_savart_from_gamma):
        class DummyBS:
            def B(self, point):
                return jnp.zeros(3)

        biot_savart_from_gamma.return_value = DummyBS()
        force_loss = objf.loss_lorentz_force_coils(self.coils, threshold=1e6, block_size=2, conductor_radius=0.05)
        self.assertTrue(jnp.isfinite(force_loss))
        self.assertAlmostEqual(
            float(force_loss),
            float(objf.loss_lorentz_force_coils.__wrapped__(self.coils, threshold=1e6, block_size=2, conductor_radius=0.05)),
        )

    def test_regularization_helpers(self):
        rc_prime = jnp.ones((10, 3))
        rc_prime_prime = jnp.ones((10, 3))
        gamma = jnp.ones((10, 3)) * 4.0
        gammadash = jnp.ones((10, 3))
        gammadashdash = jnp.ones((10, 3))
        quadpoints = jnp.linspace(0, 1, 10)
        self.assertTrue(jnp.isfinite(objf.B_regularized_singularity_term(rc_prime, rc_prime_prime, 1.0)).all())
        self.assertTrue(jnp.isfinite(objf.B_regularized_pure(gamma, gammadash, gammadashdash, quadpoints, 1.0, 1.0)).all())
        self.assertTrue(objf.regularization_circ(2.0) > 0)
        self.assertTrue(jnp.isfinite(objf.regularization_rect(2.0, 1.0)))
        self.assertTrue(jnp.isfinite(objf.rectangular_xsection_k(2.0, 1.0)))
        self.assertTrue(jnp.isfinite(objf.rectangular_xsection_delta(2.0, 1.0)))


def test_composite_loss_value_and_grad():
    from essos.losses import custom_loss
    loss = (custom_loss(lambda a, b: jnp.sum(a**2 * b), "a", "b") + custom_loss(lambda a: jnp.sum(jnp.sin(a)), "a"))
    loss.dependencies = {"a": jnp.array([0.3, -1.2]), "b": jnp.array([2.0, 0.5])}
    dofs = loss.starting_dofs
    value, grad = loss.value_and_grad(dofs)
    a, b = dofs[:2], dofs[2:]
    assert jnp.isclose(value, loss(dofs)) and jnp.isclose(value, jnp.sum(a**2 * b) + jnp.sum(jnp.sin(a)))
    assert jnp.allclose(grad, jnp.concatenate([2 * a * b + jnp.cos(a), a**2])) and jnp.allclose(grad, loss.grad(dofs))


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class _Quadrature:
    quadpoints: jnp.ndarray


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class _LoopCoils:
    gamma: jnp.ndarray
    gamma_dash: jnp.ndarray
    gamma_dashdash: jnp.ndarray
    currents: jnp.ndarray
    curves: _Quadrature


def _two_distant_loops(n, radius=1.3, current=2.0e6, separation=1.0e5):
    """Two coaxial circular loops so far apart that their mutual force is negligible."""

    theta = jnp.arange(n) / n
    phase = 2 * jnp.pi * theta
    ring = jnp.stack([radius * jnp.cos(phase), radius * jnp.sin(phase), jnp.zeros(n)], axis=1)
    ring_dash = 2 * jnp.pi * jnp.stack([-radius * jnp.sin(phase), radius * jnp.cos(phase), jnp.zeros(n)], axis=1)
    ring_dashdash = -(2 * jnp.pi) ** 2 * ring.at[:, 2].set(0.0)
    offset = jnp.asarray([0.0, 0.0, separation])
    return _LoopCoils(
        gamma=jnp.stack([ring, ring + offset]),
        gamma_dash=jnp.stack([ring_dash, ring_dash]),
        gamma_dashdash=jnp.stack([ring_dashdash, ring_dashdash]),
        currents=jnp.asarray([current, current]),
        curves=_Quadrature(quadpoints=theta),
    ), radius, current


def test_biot_savart_from_gamma_constructs_and_measures_length():
    from essos.fields import BiotSavart_from_gamma

    coils, radius, _ = _two_distant_loops(64)
    field = BiotSavart_from_gamma(coils.gamma, coils.gamma_dash, coils.gamma_dashdash, coils.currents)
    np.testing.assert_allclose(field.coils_length, 2 * np.pi * radius, rtol=1e-12)


@pytest.mark.parametrize("a_over_r", [0.01, 0.1])
def test_lorentz_force_loss_matches_the_analytic_hoop_force(a_over_r):
    coils, radius, current = _two_distant_loops(128)
    a = a_over_r * radius
    mu0 = 4e-7 * np.pi
    hoop = mu0 * current**2 / (4 * np.pi * radius) * (np.log(8 * radius / a) - 0.75)
    loss = objf.loss_lorentz_force_coils(coils, p=1, threshold=0.0, conductor_radius=a)
    # Two identical loops, threshold 0, p = 1: J = 2 * (force per length).
    np.testing.assert_allclose(float(loss), 2 * hoop, rtol=1e-6)


def test_lorentz_force_loss_is_independent_of_quadrature_resolution():
    values = [
        float(objf.loss_lorentz_force_coils(_two_distant_loops(n)[0], p=2, threshold=1e5, conductor_radius=0.05))
        for n in (64, 128, 256)
    ]
    np.testing.assert_allclose(values, values[0], rtol=1e-8)


def test_lorentz_force_loss_requires_a_conductor_radius():
    with pytest.raises(ValueError, match="conductor_radius"):
        objf.loss_lorentz_force_coils(_two_distant_loops(16)[0])


def test_particle_iota_uses_the_poloidal_angle_gradient(monkeypatch):
    import types
    import essos.objective_functions as of
    B = jnp.array([.3, 1.1, .4])
    xyz = jnp.array([[[1.3, .4, .2], [.9, -.5, -.1]]])
    field = types.SimpleNamespace(r_axis=1.0, z_axis=0.0, B_covariant=lambda x: B)
    monkeypatch.setattr(of, "Tracing", lambda **kw: types.SimpleNamespace(trajectories=xyz, field=field))
    theta = lambda x: jnp.arctan2(x[2], jnp.hypot(x[0], x[1]) - 1.0)
    phi = lambda x: jnp.arctan2(x[1], x[0])
    iota = jnp.array([jax.grad(theta)(x) @ B / (jax.grad(phi)(x) @ B) for x in xyz[0]])
    loss = of.loss_particle_iota(field, None, target_iota=10.)
    np.testing.assert_allclose(loss, jnp.sum(10. - iota), rtol=1e-9)


def _spiral(turns, gain, r0=0.1, scale=1.0, n=41):
    """Offsets (R, Z) of a guiding centre circling the axis by ``turns`` (negative: clockwise) while its minor radius
    grows linearly from ``r0`` by ``gain``."""
    u = jnp.linspace(0.0, 1.0, n)
    alpha, r = 2 * jnp.pi * turns * u, (r0 + gain * u) * scale
    return (r * jnp.cos(alpha))[None], (r * jnp.sin(alpha))[None]


@pytest.mark.parametrize("turns", [0.25, -0.25, 0.9, -0.9, 1.0, -2.5])
@pytest.mark.parametrize("gain", [0.0, 1e-3, 2e-2])
def test_drift_angle_is_the_angle_between_the_drift_and_the_poloidal_arc(monkeypatch, turns, gain):
    """For r = r0 + g u and alpha = 2 pi T u the mean radial step is g / N and the mean arc r dalpha is
    2 pi |T| (r0 + g / 2) / N (the midpoint rule is exact for linear r), so the value is
    (2 / pi) atan(g / (2 pi |T| (r0 + g / 2))) in either direction, across the atan2 cut and in any length unit."""
    import essos.objective_functions as of
    expected = 2 / np.pi * np.arctan(gain / (2 * np.pi * abs(turns) * (0.1 + gain / 2)))
    for scale in (1.0, 1e3):
        monkeypatch.setattr(of, "_orbit", lambda field, particles, **kw: (None, None, *_spiral(turns, gain, scale=scale)))
        assert float(of.loss_particle_drift_angle(None, None)) == pytest.approx(expected, rel=1e-10, abs=1e-14)


def test_drift_angle_is_one_for_a_radial_drift_and_has_the_analytic_gradient(monkeypatch):
    import essos.objective_functions as of
    radial = (jnp.linspace(0.1, 0.2, 41)[None] * np.cos(0.3), jnp.linspace(0.1, 0.2, 41)[None] * np.sin(0.3))
    monkeypatch.setattr(of, "_orbit", lambda field, particles, **kw: (None, None, *radial))
    assert float(of.loss_particle_drift_angle(None, None)) == pytest.approx(1.0, rel=1e-14)
    # the gain as the traced parameter: d/dg (2 / pi) atan(g / (2 pi T (r0 + g / 2))) for T = -0.6, r0 = 0.1
    monkeypatch.setattr(of, "_orbit", lambda gain, particles, **kw: (None, None, *_spiral(-0.6, gain)))
    loss = lambda g: of.loss_particle_drift_angle(g, None)
    exact = lambda g: 2 / jnp.pi * jnp.arctan(g / (2 * jnp.pi * 0.6 * (0.1 + g / 2)))
    g = 4e-3
    expected = float(jax.grad(exact)(g))
    assert float(jax.grad(loss)(g)) == pytest.approx(expected, rel=1e-9)
    assert float(jax.jvp(loss, (g,), (1.0,))[1]) == pytest.approx(expected, rel=1e-9)
    assert float(jax.vjp(loss, g)[1](1.0)[0]) == pytest.approx(expected, rel=1e-9)


def test_drift_angle_of_a_stationary_orbit_is_zero_with_a_zero_gradient(monkeypatch):
    import essos.objective_functions as of
    monkeypatch.setattr(of, "_orbit", lambda scale, particles, **kw: (None, None, scale * jnp.full((1, 41), 0.1),
                                                                       scale * jnp.full((1, 41), 0.05)))
    assert float(of.loss_particle_drift_angle(1.0, None)) == 0.0
    assert float(jax.grad(of.loss_particle_drift_angle)(1.0, None)) == 0.0


def test_alpha_drift_steps_do_not_jump_at_the_atan2_cut(monkeypatch):
    """A uniform circle through alpha = pi has mean step 2 pi T / (N - 1), with no 2 pi jump."""
    import essos.objective_functions as of
    monkeypatch.setattr(of, "_orbit", lambda field, particles, **kw: (None, None, *_spiral(0.9, 0.0)))
    assert float(of.loss_particle_alpha_drift(None, None)) == pytest.approx((2 * np.pi * 0.9 / 40) ** 2, rel=1e-12)


def test_bdotn_constraint_gradient_is_zero_not_nan_when_satisfied(monkeypatch):
    import essos.objective_functions as of
    monkeypatch.setattr(of, "BdotN_over_B", lambda surface, field: field)
    g = jax.grad(lambda b: of.loss_BdotN_constraint(b, None, target_tol=1e-6))(jnp.array([1e-4, 2e-4]))
    np.testing.assert_array_equal(g, 0.)
    g = jax.grad(lambda b: of.loss_BdotN_constraint(b, None, target_tol=1e-6))(jnp.array([1e-2, 2e-4]))
    assert jnp.isfinite(g).all() and g[0] > 0



def _circles(centers, radius, n_segments=64, plane="xy"):
    """ESSOS curves of circles of ``radius`` about ``centers`` (x, y, z), in the xy or xz plane (no symmetry)."""
    from essos.coils import Curves

    dofs = np.zeros((len(centers), 3, 3))
    dofs[:, :, 0] = centers
    dofs[:, 0, 2] = radius                       # x = x0 + r cos(t)
    dofs[:, 1 if plane == "xy" else 2, 1] = radius  # y or z = r sin(t)
    return Curves(jnp.asarray(dofs), n_segments=n_segments, nfp=1, stellsym=False)


def test_coil_coil_distances_of_coaxial_circles_are_their_spacing():
    curves = _circles([(0.0, 0.0, 0.0), (0.0, 0.0, 0.3)], 1.0)
    distances = objf.coil_coil_distances(curves)
    assert distances.shape == (2, 64)
    np.testing.assert_allclose(distances, 0.3, rtol=1e-12)
    gradient = jax.grad(lambda dofs: jnp.min(objf.coil_coil_distances(curves.with_dofs(dofs))))(curves.dofs)
    assert np.all(np.isfinite(gradient))


def test_coil_self_distances_of_a_polygon_circle_are_one_chord():
    curves = _circles([(0.0, 0.0, 0.0)], 1.0, n_segments=32)
    np.testing.assert_allclose(objf.coil_self_distances(curves), 2 * np.sin(np.pi / 32), rtol=1e-12)


def test_segment_distances_include_segment_interiors():
    a = jnp.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # a closed two-point polygon: the x axis segment, twice
    b = jnp.asarray([[0.0, -1.0, 0.5], [0.0, 1.0, 0.5]])  # crosses above its midpoint, no vertex nearby
    np.testing.assert_allclose(objf.segment_distances(a, b), 0.5, rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-18, 1e-7, 1.0, 1e7])
def test_segment_distances_scale_with_the_geometry(scale):
    a = scale * jnp.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    b = scale * jnp.asarray([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    crossing = objf.segment_distances(a, b)
    np.testing.assert_allclose(crossing / scale, 0.0, atol=1e-14)
    np.testing.assert_allclose(objf.segment_distances(a, b.at[:, 2].set(0.5 * scale)) / scale, 0.5, rtol=1e-12)
    np.testing.assert_allclose(objf.segment_distances(jnp.zeros_like(a), b) / scale, 0.0, atol=1e-14)


def _line(scale, p, q):
    return scale * jnp.asarray([p, q], dtype=float)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_segment_distances_special_configurations_scale_exactly(scale):
    base = _line(1, [0, 0, 0], [2, 0, 0])
    cases = [([1, -1, 0], [1, 1, 0], 0.0),  # crossing
             ([2, 0, 0], [3, 1, 0], 0.0),  # touching at an endpoint
             ([0.5, 1, 0], [1.5, 1, 0], 1.0),  # parallel, offset
             ([0.5, 1, 0], [-1.5, 1, 0], 1.0),  # antiparallel, offset
             ([1, 0, 0], [3, 0, 0], 0.0),  # collinear, overlapping
             ([3, 0, 0], [5, 0, 0], 1.0)]  # collinear, separated
    for p, q, expected in cases:
        d = objf.segment_distances(scale * base, _line(scale, p, q))
        assert np.all(np.isfinite(d))
        np.testing.assert_allclose(d / scale, expected, atol=1e-12)


def test_segment_distances_have_finite_gradients_for_parallel_and_collinear_segments():
    base = _line(1, [0, 0, 0], [2, 0, 0])
    for p, q in (([0.5, 1, 0], [1.5, 1, 0]), ([1, 0, 0], [3, 0, 0]), ([3, 0, 0], [5, 0, 0])):
        other = _line(1, p, q)
        loss = lambda a, b: jnp.sum(objf.segment_distances(a, b))
        for g in jax.grad(loss, argnums=(0, 1))(base, other):
            assert np.all(np.isfinite(g))


def test_segment_distances_use_finite_ad_at_zero():
    a = jnp.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    b = jnp.asarray([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    loss = lambda x: jnp.sum(objf.segment_distances(x, b))
    np.testing.assert_array_equal(jax.jit(jax.grad(loss))(a), 0.0)


def test_coil_surface_distances_of_a_poloidal_coil_are_its_clearance():
    from essos.surfaces import surfacerzfourier_from_boundary

    rbc, zbs = np.zeros((1, 2)), np.zeros((1, 2))
    rbc[0], zbs[0, 1] = (3.0, 0.5), 0.5
    surface = surfacerzfourier_from_boundary(jnp.asarray(rbc), jnp.asarray(zbs), 1, ntheta=64, nphi=64)
    coil = _circles([(3.0, 0.0, 0.0)], 0.8, plane="xz")  # around the torus' cross-section at phi = 0
    distances = np.asarray(objf.coil_surface_distances(coil, surface))
    assert distances.shape == (1, 64)
    assert np.all(distances >= 0.3 - 1e-12) and np.all(distances < 0.3 + 1e-2)


def test_coil_mean_squared_curvature_of_a_circle():
    np.testing.assert_allclose(objf.coil_mean_squared_curvature(_circles([(0.0, 0.0, 0.0)], 2.0)), 0.25,
                               rtol=1e-10)


# Frozen-orbit drift measure.

R0, A, B0 = 5.0, 1.0, 5.0
LOW_RES_QA = "examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
B_TABLES = ("bmnc", "bsubsmns", "bsubumnc", "bsubvmnc", "bsupumnc", "bsupvmnc")


def circular_tokamak(ns=21, modes=8):
    """Vacuum toroidal field B = B0 R0 / R in a circular torus, as live VMEC tables (sqrt(g) < 0, as in a wout)."""
    s = np.linspace(0, 1, ns)
    half = np.r_[0.0, 0.5 * (s[1:] + s[:-1])]
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)

    def cosine_modes(f, grid):
        r = A * np.sqrt(grid)[:, None]
        c = np.fft.rfft(f(R0 + r * np.cos(theta)), axis=1).real[:, :modes + 1] / 32
        c[:, 0] /= 2
        return jnp.asarray(c)

    zero = jnp.zeros((ns, modes + 1))
    root = jnp.asarray(A * np.sqrt(s))
    return Vmec.from_arrays(
        nfp=1, ns=ns, bmnc=cosine_modes(lambda R: B0 * R0 / R, half), xm=jnp.array([0., 1.]), xn=jnp.zeros(2),
        rmnc=jnp.stack([R0 * jnp.ones(ns), root], 1), zmns=jnp.stack([jnp.zeros(ns), root], 1),
        bsubsmns=zero, bsubumnc=zero, bsubvmnc=zero + B0 * R0 * (jnp.arange(modes + 1) == 0),
        bsupumnc=zero, bsupvmnc=cosine_modes(lambda R: B0 * R0 / R**2, half),
        gmnc=cosine_modes(lambda R: -R * A**2 / 2, half), xm_nyq=jnp.arange(modes + 1.), xn_nyq=jnp.zeros(modes + 1),
        Aminor_p=A, ntheta=8, nphi=8)


def alphas(s, theta, phi, pitch):
    return Particles(initial_xyz=jnp.stack([jnp.asarray(s), jnp.asarray(theta), jnp.asarray(phi)], axis=1),
                     initial_vparallel_over_v=jnp.asarray(pitch))


def scaled_field(field, scale):
    """The same VMEC field with |B| and its components multiplied by ``scale``."""
    arrays = {name: getattr(field, name) for name in VMEC_WOUT_ARRAYS}
    return Vmec.from_arrays(nfp=field.nfp, ns=field.ns, **{**arrays, **{n: arrays[n] * scale for n in B_TABLES}})


@pytest.mark.parametrize("theta0", [0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
def test_radial_drift_rate_matches_vertical_grad_b_drift_in_a_toroidal_field(theta0):
    # In B = B0 R0 / R the guiding centre drifts upward at v_d = E (1 + xi^2) / (q B0 R0), independent of R. From z0 = r sin(theta0)
    # at fixed R, s(t) = s0 + (2 z0 v_d t + v_d^2 t^2) / a^2, whose least-squares slope over [0, W] is (2 z0 v_d + v_d^2 W) / a^2.
    pitch, window, s0 = np.array([0.2, 0.5, -0.5, 0.8]), 2e-6, 0.3
    rate = objf.radial_drift_rate(circular_tokamak(), alphas(np.full(4, s0), np.full(4, theta0), np.zeros(4), pitch),
                                  window=window, num_points=41)
    v_d = FUSION_ALPHA_PARTICLE_ENERGY * (1 + pitch**2) / (ALPHA_PARTICLE_CHARGE * B0 * R0)
    expected = (2 * A * np.sqrt(s0) * np.sin(theta0) * v_d + v_d**2 * window) / A**2
    np.testing.assert_allclose(rate, expected, rtol=1e-5)


def test_radial_drift_rate_is_the_least_squares_slope_of_the_traced_s():
    field = Vmec(LOW_RES_QA)
    rng = np.random.default_rng(1)
    particles = alphas(rng.uniform(0.3, 0.7, 12), rng.uniform(0, 2 * np.pi, 12), rng.uniform(0, np.pi, 12), rng.uniform(-1, 1, 12))
    window, num_points = 2e-5, 41
    rate = objf.radial_drift_rate(field, particles, window=window, num_points=num_points)
    traced = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles, maxtime=window, timestep=1e-8,
                     times_to_trace=num_points, atol=1e-6, rtol=1e-6, stopping_criteria=objf.inside_lcfs,
                     max_steps=256, progress=False).trajectories
    kept = np.asarray(traced[..., 0] < 0.95).all(axis=1)
    slope = np.polyfit(np.linspace(0, window, num_points), np.asarray(traced[..., 0]).T, 1)[0]
    # Quadrature of ds/dt against the kernel versus the fit of the saved samples (orbits that stay inside s < 0.95).
    assert kept.sum() >= 8
    assert np.sqrt(np.mean((rate - slope)[kept]**2) / np.mean(slope[kept]**2)) < 0.05


def test_radial_drift_rate_drops_states_near_the_edge_and_rejects_even_samples():
    field = circular_tokamak()
    outside = alphas([0.97, 0.99], [0.0, 1.0], [0.0, 0.0], [0.3, -0.3])
    np.testing.assert_array_equal(objf.radial_drift_rate(field, outside, window=2e-6, num_points=11), 0.0)
    with pytest.raises(ValueError, match="odd"):
        objf.radial_drift_rate(field, outside, num_points=10)


def test_radial_drift_rate_gradient_flows_through_the_field_at_frozen_orbits():
    # With the orbits frozen, scaling every |B| table by c scales the drift by 1/c exactly in the toroidal field (grad-B and
    # curvature forces are unchanged while q B grows), so d rate / dc = -rate at c = 1.
    field = circular_tokamak()
    particles = alphas(np.full(3, 0.3), [0.0, 2.0, 4.0], np.zeros(3), [0.2, 0.5, -0.5])
    options = dict(window=2e-6, num_points=21, orbit_field=field)
    rate = objf.radial_drift_rate(field, particles, **options)
    gradient = jax.jacfwd(lambda c: objf.radial_drift_rate(scaled_field(field, c), particles, **options))(1.0)
    np.testing.assert_allclose(gradient, -rate, rtol=1e-6)


def test_frozen_drift_loss_gradient_matches_finite_differences_of_the_same_measure():
    field = Vmec(LOW_RES_QA)
    rng = np.random.default_rng(2)
    particles = alphas(rng.uniform(0.3, 0.7, 8), rng.uniform(0, 2 * np.pi, 8), rng.uniform(0, np.pi, 8), rng.uniform(-1, 1, 8))
    loss = jax.jit(lambda c: objf.loss_particle_frozen_drift(scaled_field(field, c), particles, window=2e-5, num_points=41,
                                                            orbit_field=field))
    value, gradient = jax.value_and_grad(loss)(1.0)
    step = 1e-4
    difference = (loss(1 + step) - loss(1 - step)) / (2 * step)
    assert value > 0 and abs(gradient) > 1e-3
    np.testing.assert_allclose(gradient, difference, rtol=1e-6)


def test_loss_algebra_values_gradients_and_errors():
    """custom_loss / composite_loss: sums, scalar multiples and gradients against the hand derivatives."""
    from essos.losses import base_loss, composite_loss, custom_loss
    deps = {"x": jnp.asarray(2.0), "y": jnp.array([1.0, 3.0])}
    a = custom_loss(lambda x, y, k: k * x ** 2 + jnp.sum(y ** 2), "x", "y", k=3.0)
    b = custom_loss(lambda y: jnp.sum(y), "y")
    a.dependencies = deps
    b.dependencies = deps
    d0 = jnp.array([2.0, 1.0, 3.0])  # ravel order of the dict: x, then y
    np.testing.assert_allclose(a.starting_dofs, d0)
    np.testing.assert_allclose(a(d0), 3 * 4 + 10)
    np.testing.assert_allclose(a.grad(d0), [12.0, 2.0, 6.0])  # (2 k x, 2 y)
    value, grad = a.value_and_grad(d0)
    np.testing.assert_allclose([value, *grad], [22.0, 12.0, 2.0, 6.0])
    np.testing.assert_allclose(a.call_pytree({"x": 1.0, "y": jnp.zeros(2)}), 3.0)
    np.testing.assert_allclose(a.call_pytree((1.0, jnp.zeros(2))), 3.0)
    g = a.grad_pytree((jnp.asarray(2.0), jnp.array([1.0, 3.0])))
    np.testing.assert_allclose(g["x"], 12.0)
    np.testing.assert_allclose(a.dofs_to_pytree(d0)["y"], [1.0, 3.0])
    assert jax.tree_util.tree_leaves(a.dependencies_buffer)[0] == 0.0  # zeros_like buffer

    total = 2.0 * a + b  # __rmul__ then __add__
    assert isinstance(total, composite_loss) and list(total) == total.losses
    np.testing.assert_allclose(total.starting_dofs, d0)
    np.testing.assert_allclose(total(d0), 2 * 22.0 + 4.0)
    np.testing.assert_allclose(total.grad(d0), [24.0, 4.0 + 1.0, 12.0 + 1.0])
    np.testing.assert_allclose(total.dofs_to_pytree(d0)["x"], 2.0)
    total.dependencies = {"x": jnp.asarray(1.0), "y": jnp.array([0.0, 0.0])}  # clears the caches
    np.testing.assert_allclose(total.starting_dofs, [1.0, 0.0, 0.0])

    with pytest.raises(TypeError):
        a + 1.0
    with pytest.raises(TypeError):
        a * jnp.ones(2)
    with pytest.raises(NotImplementedError):
        base_loss() * 2.0
    with pytest.raises(AssertionError):
        a.dependencies = [1.0]
    with pytest.raises(AssertionError):
        total.dependencies = 3


def test_coil_pair_losses_use_the_base_coils_and_match_all_pairs():
    from essos.coils import Coils, Curves
    rng = np.random.default_rng(1)
    dofs = jnp.zeros((2, 3, 5)).at[:, 0, 0].set([1.0, 1.1]).at[:, 0, 2].set(0.3).at[:, 2, 1].set(0.3)
    dofs = dofs.at[:, 1, 0].set([0.2, 0.6]) + 0.02 * rng.standard_normal((2, 3, 5))
    sym = Coils(curves=Curves(dofs, 24, 3, True), currents=jnp.array([1e6, 1.2e6]))
    as_all = lambda x: Coils(curves=Curves(Curves(x, 24, 3, True).curves, 24, 1, False), currents=sym.currents)
    as_sym = lambda x: Coils(curves=Curves(x, 24, 3, True), currents=sym.dofs_currents * sym.currents_scale)
    for loss in (lambda c: objf.loss_lorentz_force_coils(c, p=2, threshold=1e4, conductor_radius=0.05),
                 lambda c: objf.loss_coil_separation(c, 1.0),
                 lambda c: objf.loss_linkingnumber(c)):
        np.testing.assert_allclose(loss(as_sym(dofs)), loss(as_all(dofs)), rtol=1e-9, atol=1e-14)
        g_all = jax.grad(lambda x: loss(as_all(x)))(dofs)
        np.testing.assert_allclose(jax.grad(lambda x: loss(as_sym(x)))(dofs), g_all, atol=1e-6 * float(jnp.abs(g_all).max()))


def test_map_blocks_matches_vmap_over_more_than_one_batch():
    # 150 items: two batches of 64 and a remainder of 22, in value and in reverse mode.
    xs = jnp.linspace(0.1, 1.0, 150 * 3).reshape(150, 3)
    valid = jnp.arange(150) % 7 != 0
    fn = lambda x, v: v * jnp.sum(jnp.sin(x) ** 2, axis=-1)
    np.testing.assert_allclose(objf._map_blocks(fn, xs, valid), jax.vmap(fn)(xs, valid), rtol=1e-14)
    got = jax.grad(lambda a: jnp.sum(objf._map_blocks(fn, a, valid)))(xs)
    np.testing.assert_allclose(got, jax.grad(lambda a: jnp.sum(jax.vmap(fn)(a, valid)))(xs), rtol=1e-14)


@pytest.mark.skipif(len(jax.devices()) < 2, reason="needs two devices")
def test_coil_terms_split_over_the_devices_match_one_device(monkeypatch):
    """3 base coils and 51 pairs do not divide by two devices, and the single pair is fewer items than devices."""
    from jax.sharding import Mesh
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.surfaces import SurfaceRZFourier
    coils = Coils(curves=CreateEquallySpacedCurves(3, 2, 1.0, 0.6, n_segments=20, nfp=3, stellsym=True), currents=[1e6, 8e5, 9e5])
    surface = SurfaceRZFourier(jnp.array([1.0, 0.2]), jnp.array([0.0, 0.2]), nfp=3, mpol=1, ntor=0, ntheta=7, nphi=6)
    one_pair = (jnp.array([0]), jnp.array([1]))
    terms = {}
    for block in (None, 6):  # 6: the points of an item in four blocks, a map inside the split one
        terms |= {
            f"separation {block}": lambda c, b=block: objf.loss_coil_separation(c, 0.8, block_size=b),
            f"one pair {block}": lambda c, b=block: objf.loss_coil_separation(c, 0.8, candidates=one_pair, block_size=b),
            f"surface {block}": lambda c, b=block: objf.loss_coil_surface_distance(c, surface, 0.8, block_size=b),
            f"distance {block}": lambda c, b=block: objf.coil_separation(c, block_size=b),
            f"linking {block}": lambda c, b=block: objf.loss_linkingnumber(c, block_size=b),
            f"force {block}": lambda c, b=block: objf.loss_lorentz_force_coils(c, p=2, threshold=1e4, block_size=b, conductor_radius=0.05),
        }
    found = {}
    for mesh in (None, Mesh(np.asarray(jax.devices()[:2]), ("points",))):
        monkeypatch.setattr(objf, "_device_mesh", lambda: mesh)
        jax.clear_caches()
        for name, term in terms.items():
            of_dofs = lambda x: term(coils.with_dofs(x))
            splits = str(jax.make_jaxpr(of_dofs)(coils.dofs)).count("shard_map")
            assert splits == (mesh is not None), name  # the outermost map alone
            found.setdefault(name, []).append(jax.jit(jax.value_and_grad(of_dofs))(coils.dofs))
    jax.clear_caches()
    for name, ((value, gradient), (split_value, split_gradient)) in found.items():
        np.testing.assert_allclose(split_value, value, rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(split_gradient, gradient, rtol=1e-9, atol=1e-12 * float(jnp.abs(gradient).max()), err_msg=name)
    assert float(found["separation None"][0][0]) > 0 and float(found["surface None"][0][0]) > 0


def test_linking_number_is_the_integer_gauss_linking_number():
    from essos.coils import Coils, Curves, DiscretizedCoils
    # unit circle in the xy plane; unit circles in the xz plane centred at x = 1 (Hopf link with it) and x = 3.5 (unlinked)
    dofs = jnp.zeros((3, 3, 3)).at[:, 0, 2].set(1).at[0, 1, 1].set(1).at[1:, 2, 1].set(1).at[1:, 0, 0].set(jnp.array([1, 3.5]))
    linking = lambda d: objf.loss_linkingnumber(Coils(Curves(d, 32, 1, False), jnp.ones(3)))
    assert linking(dofs) == 1
    np.testing.assert_array_equal(jax.grad(linking)(dofs), 0)  # topological invariant: no gradient
    t = 2 * jnp.pi * jnp.arange(64)[:, None] / 64
    torus = lambda a: jnp.hstack([(2 + jnp.cos(2 * t + a)) * jnp.cos(t), (2 + jnp.cos(2 * t + a)) * jnp.sin(t), jnp.sin(2 * t + a)])
    assert objf.loss_linkingnumber(DiscretizedCoils(jnp.stack([torus(0), torus(jnp.pi)]), jnp.ones(2))) == 2  # (2,4) torus link


def test_linking_number_is_exact_for_coils_closer_than_the_quadrature_spacing():
    from essos.coils import Coils, Curves, DiscretizedCoils
    # As above with the second circle centred at x = 2 -+ 0.01: 0.01 from the first, 1/20 of the spacing 2 pi / 32
    dofs = jnp.zeros((2, 3, 3)).at[:, 0, 2].set(1).at[0, 1, 1].set(1).at[1, 2, 1].set(1)
    for x, linked in ((1.99, 1), (2.01, 0)):
        assert objf.loss_linkingnumber(Coils(Curves(dofs.at[1, 0, 0].set(x), 32, 1, False), jnp.ones(2))) == linked
    # Squares whose edges pass 0.01 apart, away from every vertex: linked on one side, unlinked on the other
    square = jnp.array([[1., -1, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 0]])
    for x, linked in ((0.99, 1), (1.01, 0)):
        other = jnp.array([[x, 0, -1], [x + 2, 0, -1], [x + 2, 0, 1], [x, 0, 1]])
        coils = DiscretizedCoils(jnp.stack([square, other]), jnp.ones(2))
        assert objf.loss_linkingnumber(coils) == linked
        np.testing.assert_allclose(objf.coil_separation(coils), 0.01, rtol=1e-12)  # vertices are sqrt(2) apart


def test_coil_separation_is_the_exact_polyline_distance():
    d2 = lambda *s: objf._segment_distance_squared(*map(jnp.array, s))
    o, x = [0., 0, 0], [1., 0, 0]
    np.testing.assert_allclose(d2(o, x, [.5, 1, -1], [.5, 1, 1]), 1)  # skew, interior closest points
    np.testing.assert_allclose(d2(o, x, [.5, 2, 0], [2, 2, 0]), 4)  # parallel and overlapping
    np.testing.assert_allclose(d2(o, x, [2, 1, 0], [3, 5, 0]), 2)  # closest at two endpoints
    np.testing.assert_allclose(d2(o, x, [.5, -1, 0], [.5, 1, 0]), 0, atol=1e-30)  # crossing
    np.testing.assert_allclose(d2(o, x, [.5, 1, 0], [.5, 1, 0]), 1)  # a point
    from essos.coils import Coils, Curves, DiscretizedCoils
    # Unit circles in z = 0 and z = 0.5, 0.3 apart in x: their 16-gons cross in projection, so they are 0.5 apart
    dofs = jnp.zeros((2, 3, 3)).at[:, 0, 2].set(1).at[:, 1, 1].set(1).at[1, 0, 0].set(0.3).at[1, 2, 0].set(0.5)
    separation = lambda d: objf.coil_separation(Coils(Curves(d, 16, 1, False), jnp.ones(2)))
    np.testing.assert_allclose(separation(dofs), 0.5, rtol=1e-12)
    key, other = jax.random.split(jax.random.PRNGKey(0))
    dofs = dofs + 0.05 * jax.random.normal(key, dofs.shape)  # a single closest pair of segments
    direction = jax.random.normal(other, dofs.shape)
    step = 1e-6
    fd = (separation(dofs + step * direction) - separation(dofs - step * direction)) / (2 * step)
    np.testing.assert_allclose(jnp.vdot(jax.grad(separation)(dofs), direction), fd, rtol=1e-6)
    # Crossing squares: separation 0 with a finite gradient
    square = jnp.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    crossing = jnp.array([[.5, 0, -1], [.5, 0, 1], [.5, -1, 1], [.5, -1, -1]])
    touching = lambda g: objf.coil_separation(DiscretizedCoils(g, jnp.ones(2)))
    assert touching(jnp.stack([square, crossing])) == 0
    assert jnp.isfinite(jax.grad(touching)(jnp.stack([square, crossing]))).all()


def test_alpha_loss_objective_closed_form():
    """Eq. (9) of Landreman et al. (2026): both branches, their continuity at L(tmax) = M, and the gradient."""
    import numpy as np
    from essos.objective_functions import alpha_loss_objective
    t = np.full(100, -1.0)
    t[:4] = [0.01, 0.02, 0.03, np.nan]  # NaN: failed, not lost
    assert float(alpha_loss_objective(t)) == pytest.approx(-np.log10(0.03))  # L reaches 0.02 at the third loss
    assert float(alpha_loss_objective(t[1:])) == pytest.approx(  # 99 particles, two lost: L(tmax) < M
        np.log10((np.exp(-0.2) + np.exp(-0.3)) / 99 + 1 / 25000) + 1 - np.log10(0.02 + 1 / 25000))
    # one of 50 lost at tmax without decay: L(tmax) = M, where both branches give -log10(tmax)
    assert float(alpha_loss_objective(np.r_[0.1, -np.ones(49)], tau=1e9)) == pytest.approx(1.0)
    at, below = (float(alpha_loss_objective([0.05], target=np.exp(-0.5) + d)) for d in (0, 1e-12))
    assert (at, below) == pytest.approx((-np.log10(0.05), 1.0))  # the forms differ at equality unless t_M = tmax
    g = jax.grad(alpha_loss_objective)(jnp.asarray(t))
    assert float(g[2]) == pytest.approx(-1 / (0.03 * np.log(10)))


def _ellipse(a, b, n=64):
    from essos.coils import Coils, Curves
    dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(a).at[0, 1, 1].set(b)
    return Coils(curves=Curves(dofs, n, 1, False), currents=jnp.array([1.0]))


def test_arclength_variation_and_mean_squared_curvature_of_an_ellipse_and_a_circle():
    from scipy.special import ellipe
    a, b = 2.0, 1.0
    length = 4 * a * ellipe(1 - b**2 / a**2)
    mean_square_speed = (2 * np.pi) ** 2 * (a**2 + b**2) / 2  # <|gamma'|^2> over t in [0, 1)
    np.testing.assert_allclose(objf.loss_arclength_variation(_ellipse(a, b)), mean_square_speed - length**2, rtol=1e-12)
    assert abs(float(objf.loss_arclength_variation(_ellipse(b, b)))) < 1e-12
    np.testing.assert_allclose(objf.loss_mean_squared_curvature(_ellipse(b, b), threshold=0.25), 0.5 * 0.75**2, rtol=1e-12)
    assert float(objf.loss_mean_squared_curvature(_ellipse(b, b), threshold=1.5)) == 0.0


def test_net_force_between_coaxial_loops_matches_the_elliptic_integral_formula():
    from scipy.special import ellipe, ellipk
    radius, current, z = 1.3, 2.0e6, 0.7
    coils, _, _ = _two_distant_loops(256, radius, current, separation=z)
    m = 4 * radius**2 / (4 * radius**2 + z**2)
    # Attraction of two coaxial loops with equal currents (e.g. Babic and Akyel, IEEE Trans. Magn. 44, 445 (2008)).
    exact = 4e-7 * np.pi * current**2 * z / np.sqrt(4 * radius**2 + z**2) * (
        -ellipk(m) + (2 * radius**2 + z**2) / z**2 * ellipe(m))
    force, torque = objf.coil_net_force_torque(coils)
    np.testing.assert_allclose(force[0], [0, 0, exact], atol=1e-9 * exact)
    np.testing.assert_allclose(force[1], [0, 0, -exact], atol=1e-9 * exact)
    np.testing.assert_allclose(torque, 0, atol=1e-9 * exact)


_Points = namedtuple("_Points", "gamma")


@pytest.mark.parametrize("stellsym", [True, False])
@pytest.mark.parametrize("range_torus", ["half period", "full torus"])
def test_coil_surface_loss_sees_the_images_of_a_coil_across_the_symmetry_plane(range_torus, stellsym):
    """A tilted, off-midplane base coil at phi = -30 degrees is farther than the limit from the half period
    0 < phi < 90 degrees, but one image is not: the loss is the explicit sum over all images."""
    from essos.coils import Coils, Curves
    from essos.surfaces import SurfaceRZFourier
    surface = SurfaceRZFourier(jnp.array([1.0, 0.2]), jnp.array([0.0, 0.2]), nfp=2, mpol=1, ntor=0, ntheta=24, nphi=24,
                               range_torus=range_torus)
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    dofs = jnp.array([[[c, 0.0, 0.42 * c], [-s, 0.0, -0.42 * s], [0.03, 0.42, 0.05]]])
    coils = lambda d: Coils(Curves(d, 40, 2, stellsym), jnp.ones(1))
    base, speed = np.asarray(coils(dofs).gamma[0]), np.linalg.norm(coils(dofs).gamma_dash[0], axis=-1)
    images = [base * [a, a * b, b] for a in (1, -1) for b in (1, -1)]
    points = np.asarray(surface.gamma).reshape(-1, 3)
    distances = np.linalg.norm(np.array(images)[:, :, None] - points, axis=-1)
    assert distances.min() < 0.25 and (range_torus == "full torus" or distances[0].min() > 0.3)
    used = distances if range_torus == "half period" else distances[:1]
    expected = np.sum(np.mean(np.maximum(0.3 - used, 0) ** 2 * speed[:, None], axis=(1, 2)))
    loss = jax.jit(lambda d: objf.loss_coil_surface_distance(coils(d), surface, 0.3))
    assert expected > 0
    np.testing.assert_allclose(loss(dofs), expected, rtol=1e-12)
    step = 1e-6 * jnp.cos(jnp.arange(dofs.size)).reshape(dofs.shape)
    np.testing.assert_allclose(jnp.vdot(jax.grad(loss)(dofs), step), (loss(dofs + step) - loss(dofs - step)) / 2, rtol=1e-6)


def test_coil_surface_loss_refuses_a_half_period_without_stellarator_symmetry():
    from essos.surfaces import SurfaceRZFourier
    surface = lambda range_torus: SurfaceRZFourier(
        jnp.array([1.0, 0.2]), jnp.array([0.0, 0.2]), nfp=2, mpol=1, ntor=0, ntheta=8, nphi=8, range_torus=range_torus,
        rs=jnp.array([0.0, 0.05]), zc=jnp.array([0.1, 0.0]))
    assert jnp.isfinite(objf.loss_coil_surface_distance(_ellipse(1.0, 1.0), surface("full torus"), 0.3))
    for measure in (lambda *a: objf.loss_coil_surface_distance(*a, 0.3), objf.coil_surface_distance, objf.coil_surface_distances):
        with pytest.raises(ValueError, match="full torus"):
            measure(_ellipse(1.0, 1.0), surface("half period"))


@pytest.mark.parametrize("stellsym", [True, False])
@pytest.mark.parametrize("nfp", [2, 3])
def test_half_period_clearance_equals_that_of_the_whole_torus(nfp, stellsym):
    """Midpoint grids of the half period and of the torus have the same points, so all three measures agree."""
    from essos.coils import Coils, Curves
    from essos.surfaces import SurfaceRZFourier
    half = SurfaceRZFourier(jnp.array([1.0, 0.2]), jnp.array([0.0, 0.2]), nfp=nfp, mpol=1, ntor=0, ntheta=16, nphi=12,
                            range_torus="half period", close=False)
    theta, phi = np.meshgrid(np.arange(16) * np.pi / 8, (np.arange(24 * nfp) + 0.5) * np.pi / (12 * nfp))
    R = 1 + 0.2 * np.cos(theta)
    torus = _Points(jnp.asarray(np.stack([R * np.cos(phi), R * np.sin(phi), 0.2 * np.sin(theta)], axis=-1)))
    c, s = np.cos(np.pi / (2 * nfp)), np.sin(np.pi / (2 * nfp))
    dofs = jnp.array([[[c, 0.0, 0.42 * c], [-s, 0.0, -0.42 * s], [0.03, 0.42, 0.05]]])
    coils = Coils(Curves(dofs, 40, nfp, stellsym), jnp.ones(1))
    distances = np.linalg.norm(np.asarray(coils.gamma)[:, :, None] - np.asarray(torus.gamma).reshape(-1, 3), axis=-1).min(axis=2)
    np.testing.assert_allclose(objf.coil_surface_distances(coils, half), distances, rtol=1e-12)
    np.testing.assert_allclose(objf.coil_surface_distance(coils, half), distances.min(), rtol=1e-12)
    np.testing.assert_allclose(objf.loss_coil_surface_distance(coils, half, 0.3),
                               2 * nfp * objf.loss_coil_surface_distance(coils, torus, 0.3), rtol=1e-12)


def test_coil_surface_distance_is_the_closest_point_distance():
    coils = _ellipse(1.0, 1.0)
    surface = SimpleNamespace(gamma=jnp.array([[[4.0, 0.0, 0.0], [0.0, 0.0, 2.5]]]))
    np.testing.assert_allclose(objf.coil_surface_distance(coils, surface), np.hypot(1.0, 2.5), rtol=1e-12)


def test_fullorbit_radial_drift_is_the_guiding_centre_drift_whatever_the_gyrophase_and_step():
    """B = B0 R0 / R along phi: the guiding centre rises at v_d = m (v_par^2 + v_perp^2 / 2) / (q B R0), so after T the
    distance to the axis circle is v_d T and the loss is the sum of (v_d T / (n - 1))^2 over the particles. The distance
    of the particle itself moves by a gyroradius (4 cm), which changed the loss by 3.4x with the gyrophase."""
    from essos.constants import ALPHA_PARTICLE_CHARGE as q, ALPHA_PARTICLE_MASS as m
    from essos.dynamics import Particles

    B0, R0, T, n = 5.7, 7.74, 1e-6, 5

    class Toroidal:
        r_axis, z_axis = R0, 0.0

        def to_xyz(self, xyz):
            return xyz

        def B_contravariant(self, xyz):
            return B0 * R0 * jnp.array([-xyz[1], xyz[0], 0.0]) / (xyz[0] ** 2 + xyz[1] ** 2)

    pitch = jnp.array([-0.9, -0.3, 0.0, 0.5, 0.95])
    xyz = jnp.tile(jnp.array([R0, 0.0, 0.0]), (len(pitch), 1))
    speed2 = 2 * Particles(initial_xyz=xyz).energy / m
    v_d = m * speed2 * (pitch**2 + (1 - pitch**2) / 2) / (q * B0 * R0)
    expected = float(jnp.sum((v_d * T / (n - 1)) ** 2))
    gyroperiod = 2 * jnp.pi * m / (q * B0)
    losses = {}
    for phase in (0.0, jnp.pi / 2, jnp.pi, 3 * jnp.pi / 2):
        for steps in (20, 40):
            losses[phase, steps] = float(objf.loss_particle_radial_drift_fullorbit(
                Toroidal(), Particles(initial_xyz=xyz, initial_vparallel_over_v=pitch, phase_angle_full_orbit=phase),
                timestep=float(gyroperiod / steps), maxtime=T, num_steps=n, model="FullOrbit_Boris"))
    values = np.array(list(losses.values()))
    np.testing.assert_allclose(values, expected, rtol=0.03)
    assert values.max() / values.min() < 1.02


def test_fixed_axis_example_gradient(monkeypatch):
    from pathlib import Path

    pytest.importorskip("nearax.near_axis")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "convergence_tests"))
    from _fixed_axis import setup

    _, coils, evaluate = setup(3, 3, 3, [1.0, 0.045], [0.0, -0.045], -0.9, 4.0, 6.0)
    x = coils.dofs
    direction = jnp.sin(jnp.arange(x.size) + 1.0).reshape(x.shape)
    direction /= jnp.linalg.norm(direction)
    (_, _), grad = evaluate(x)
    h = 1e-6
    fd = (evaluate(x + h * direction)[0][0] - evaluate(x - h * direction)[0][0]) / (2 * h)
    assert abs(fd) > 1e-6
    np.testing.assert_allclose(jnp.vdot(grad, direction), fd, rtol=1e-6, equal_nan=False)


def test_joint_nearaxis_coil_optimization_example(monkeypatch):
    import runpy
    from pathlib import Path

    import matplotlib.pyplot as plt

    pytest.importorskip("nearax.near_axis")
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    example = Path(__file__).resolve().parents[1] / "examples" / "coil_optimization" / "optimize_coils_and_nearaxis.py"
    ns = runpy.run_path(str(example))
    plt.close("all")

    loss = ns["L_total"]
    x0 = loss.starting_dofs
    direction = jnp.sin(jnp.arange(x0.size) + 1.0)
    direction = direction / jnp.linalg.norm(direction)
    _, grad = loss.value_and_grad(x0)
    h = 1e-6
    fd = (loss(x0 + h * direction) - loss(x0 - h * direction)) / (2 * h)
    assert abs(float(fd)) > 1e-6
    np.testing.assert_allclose(jnp.vdot(grad, direction), fd, rtol=1e-6, equal_nan=False)

    res = ns["res"]
    assert np.all(np.isfinite(res.x))
    assert np.isfinite(res.fun)
    assert res.success
    assert res.status == 0

    opt_axis = ns["opt_field_nearaxis"]
    opt_coils = ns["opt_coils"]
    assert abs(float(opt_axis.iota) - float(ns["IOTA_TARGET"])) < 0.01
    assert float(ns["B_difference_optimized"]) < 0.05
    assert float(ns["gradB_difference_optimized"]) < 1.0
    assert float(jnp.max(opt_axis.elongation)) < 3.0
    assert float(objf.coil_separation(opt_coils)) > 0.1
    assert round(float(objf.loss_linkingnumber(opt_coils))) == 0
    assert float(opt_axis.B0) == 1.0
    assert float(opt_axis.sigma0) == 0.0
    assert float(opt_axis.I2) == 0.0
