import os
import subprocess
import sys
import warnings
import pytest
from pathlib import Path
import jax
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from essos.constants import ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE, FUSION_ALPHA_PARTICLE_ENERGY,ELECTRON_MASS,PROTON_MASS
from essos.dynamics import (
    FieldLine,
    FieldLineArclength,
    FieldLineToroidal,
    GuidingCenter,
    Lorentz,
    Particles,
    Tracing,
    LevelsetStoppingCriterion,
    trace_field_lines,
    connection_length,
    _axis_regular,
    _from_axis_regular,
    _to_axis_regular,
    _VMEC_GUIDING_CENTER_MODELS,
)
from essos.background_species import BackgroundSpecies
from essos.fields import Vmec
from essos.surfaces import SurfaceClassifier, SurfaceRZFourier

def test_particles_initialization_all_params():
    nparticles = 100
    initial_xyz = jnp.array([[1.0, 0.0, 0.0]] * nparticles)
    initial_vparallel_over_v = jnp.linspace(-1, 1, nparticles)
    charge = ALPHA_PARTICLE_CHARGE
    mass = ALPHA_PARTICLE_MASS
    energy = FUSION_ALPHA_PARTICLE_ENERGY

    particles = Particles(initial_xyz, initial_vparallel_over_v, charge, mass, energy)

    assert particles.nparticles == nparticles
    assert particles.charge == charge
    assert particles.mass == mass
    assert particles.energy == energy
    assert jnp.allclose(particles.initial_xyz, initial_xyz)
    assert jnp.allclose(particles.initial_vparallel_over_v, initial_vparallel_over_v)

def test_particles_initialization_default_params():
    nparticles = 100
    particles = Particles(jnp.array([[1.0, 0.0, 0.0]] * nparticles))

    assert particles.nparticles == nparticles
    assert particles.charge == ALPHA_PARTICLE_CHARGE
    assert particles.mass == ALPHA_PARTICLE_MASS
    assert particles.energy == FUSION_ALPHA_PARTICLE_ENERGY
    assert particles.initial_xyz.shape == (nparticles, 3)
    assert particles.initial_vparallel_over_v.shape == (nparticles,)

def test_particles_initialization_with_initial_conditions():
    initial_xyz = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    initial_vparallel_over_v = jnp.array([0.5, -0.5])
    particles = Particles(initial_xyz=initial_xyz, initial_vparallel_over_v=initial_vparallel_over_v)

    assert particles.nparticles == 2
    assert jnp.allclose(particles.initial_xyz, initial_xyz)
    assert jnp.allclose(particles.initial_vparallel_over_v, initial_vparallel_over_v)

def test_particles_computed_attributes():
    nparticles = 100
    particles = Particles(jnp.array([[1.0, 0.0, 0.0]] * nparticles))
    v = jnp.sqrt(2 * particles.energy / particles.mass)
    expected_vparallel = v * particles.initial_vparallel_over_v
    expected_vperpendicular = jnp.sqrt(v**2 - expected_vparallel**2)

    assert jnp.allclose(particles.initial_vparallel, expected_vparallel)
    assert jnp.allclose(particles.initial_vperpendicular, expected_vperpendicular)

class MockField:
    def B_covariant(self, points):
        return jnp.array([1.0, 0.0, 0.0])
    
    def B_contravariant(self, points):
        return jnp.array([1.0, 0.0, 0.0])
    
    def sqrtg(self,points):
        return 1.0
    
    def AbsB(self, points):
        return 1.0
    
    def dAbsB_by_dX(self, points):
        return jnp.array([0.0, 0.0, 1.0])
    
    
    def grad_B_covariant(self, points):
        return jnp.array([0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0])   
 

    def curl_B(self, points):
        return jnp.array([0.0,0.0,0.0])
    
    
    def curl_b(self, points):
        return jnp.array([0.0,0.0,0.0])

    def kappa(self, points):
        return jnp.array([0.0,0.0,0.0])


    def to_xyz(self, points):
        return points


def test_arclength_fieldline_has_unit_speed_without_changing_direction():
    class ScaledField(MockField):
        def B_contravariant(self, points):
            return jnp.array([3.0, 4.0, 0.0])

        def AbsB(self, points):
            return 5.0

    derivative = FieldLineArclength(0.0, jnp.zeros(3), ScaledField())
    assert jnp.allclose(derivative, jnp.array([0.6, 0.8, 0.0]))

    tracing = Tracing(
        field=ScaledField(), model="FieldLineArclength",
        initial_conditions=jnp.zeros((1, 3)), maxtime=2.0,
        timestep=0.1, times_to_trace=11)
    assert jnp.allclose(
        tracing.trajectories[0, -1], jnp.array([1.2, 1.6, 0.0]))


def test_arclength_in_flux_coordinates_follows_the_metric_norm():
    """dx^i/dl = B^i/|B| is a unit step in space: mapped to Cartesian by the Jacobian of to_xyz it has length 1. In the
    QA reactor field at (s, theta, phi) = (0.5, 1, 0.3) a 10 um trace advances phi by B^phi/|B| = 0.0823 per metre
    (the coordinate norm of B^i gave 0.915)."""
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    point = jnp.array([0.5, 1.0, 0.3])
    step = FieldLineArclength(0.0, point, vmec)
    assert float(jnp.linalg.norm(jax.jacfwd(vmec.to_xyz)(point) @ step)) == pytest.approx(1.0, rel=1e-10)
    line = trace_field_lines(vmec, point[None], length=1e-5, samples=2, tolerance=1e-10, progress=False, label=None)
    assert float(line.trajectories[0, -1, 2] - point[2]) / 1e-5 == pytest.approx(float(step[2]), rel=1e-4)
    gradient = jax.grad(lambda p: FieldLineArclength(0.0, p, vmec)[2])(point)
    assert bool(jnp.all(jnp.isfinite(gradient)))


def test_guiding_center_particle_parameter_gradients():
    """The drift and parallel motion depend on all three particle parameters."""
    field = MockField()

    def endpoint(params):
        mass, charge, energy = params
        particles = Particles(jnp.zeros((1, 3)), jnp.array([0.4]), mass=mass, charge=charge, energy=energy)
        tracing = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles,
                          maxtime=0.1, timestep=0.01, times_to_trace=3, max_steps=64, progress=False)
        return tracing.trajectories[0, -1, :2].sum()

    x = jnp.array([1.2, 1.5, 2.])
    evaluate = jax.jit(endpoint)
    grad = jax.jit(jax.grad(endpoint))(x)
    h = 1e-5
    fd = jnp.stack([(evaluate(x + h*d) - evaluate(x - h*d))/(2*h) for d in jnp.eye(3)])
    assert jnp.all(jnp.abs(fd) > 1e-4)
    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-9)


def test_tracing_is_differentiable_in_its_initial_conditions():
    """Tracing inside jax.grad, as in the coil-optimization losses, must not move
    traced initial conditions to the host."""
    class ScaledField(MockField):
        def B_contravariant(self, points):
            return jnp.array([3.0, 4.0, 0.0])

        def AbsB(self, points):
            return 5.0

    def end_x(x0):
        tracing = Tracing(field=ScaledField(), model="FieldLineArclength", initial_conditions=x0,
                          maxtime=2.0, timestep=0.1, times_to_trace=11)
        return tracing.trajectories[0, -1, 0]

    assert jnp.allclose(jax.grad(end_x)(jnp.zeros((1, 3))), jnp.array([[1.0, 0.0, 0.0]]))


def test_toroidal_fieldline_uses_third_coordinate_as_parameter():
    class FluxField(MockField):
        def B_contravariant(self, points):
            return jnp.array([0.0, 2.0, 4.0])

        def toroidal_angle_batch(self, points):
            return points[:, 2]

    derivative = FieldLineToroidal(0.0, jnp.zeros(3), FluxField())
    assert jnp.allclose(derivative, jnp.array([0.0, 0.5, 1.0]))

    tracing = Tracing(
        field=FluxField(), model="FieldLineToroidal",
        initial_conditions=jnp.zeros((1, 3)), maxtime=2.0,
        timestep=0.1, times_to_trace=11)
    assert jnp.allclose(tracing.trajectories[0, -1], jnp.array([0.0, 1.0, 2.0]))
    assert jnp.allclose(tracing.toroidal_angles[0], tracing.trajectories[0, :, 2])


@pytest.mark.parametrize("atol", [1e-8, 0])
def test_periodic_fieldline_accuracy_is_independent_of_angle_origin(atol):
    class PeriodicField(MockField):
        def B_contravariant(self, point):
            return jnp.array([0., 1. / (1. + .3*jnp.cos(point[1])), 1.])

    offsets = 2*jnp.pi*jnp.array([0., 10000.])
    seeds = jnp.tile(jnp.array([.5, .2, .3]), (2, 1)).at[:, 1:].add(offsets[:, None])
    tracing = Tracing(field=PeriodicField(), model="FieldLineToroidal", initial_conditions=seeds,
                      maxtime=20*jnp.pi, timestep=.1, times_to_trace=65,
                      rtol=1e-7, atol=atol, progress=False)
    theta = tracing.trajectories[:, :, 1] - offsets[:, None]
    # Exact first integral: theta + epsilon*sin(theta) - phi is constant.
    residual = theta + .3*jnp.sin(theta) - (.2 + .3*jnp.sin(.2)) - tracing.times[None, :]
    assert float(jnp.max(jnp.abs(residual))) < 3e-6
    np.testing.assert_allclose(theta[0], theta[1], rtol=0, atol=3e-6)


def _tolerance_controller(model, axis_regular, flag=False, atol=1e-8, size=4):
    import diffrax

    tracing = Tracing.__new__(Tracing)
    tracing.model, tracing._axis_regular, tracing.field = model, axis_regular, None
    tracing.initial_conditions = jnp.ones((1, size))
    tracing.rtol, tracing.atol = 1e-7, atol
    tracing.timestep, tracing.solver = .1, None
    tracing.ODE_term = diffrax.ODETerm(lambda t, y, args: jnp.ones_like(y))
    return tracing, tracing._terms(None, flag=flag)


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("angle_name", ["phi", "Theta"])
@pytest.mark.parametrize("atol", [1e-8, 0])
@pytest.mark.parametrize("size", [4, 5])
def test_vmec_controller_error_budget_is_independent_of_phi_and_theta_winding(flag, angle_name, atol, size):
    tracing, (terms, solver, controller) = _tolerance_controller("GuidingCenterAdaptative", True, flag, atol, size)
    angle = 2 if angle_name == "phi" else size
    y = jnp.array([.5, .3, .2, .7] + ([.9] if size == 5 else []) + [.4] + ([0.] if flag else []))
    error = jnp.zeros_like(y).at[angle].set(1e-5)

    def adapt(state):
        _, controller_state = controller.init(terms, 0., .1, state, .1, None, solver.func, 9.)
        return controller.adapt_step_size(0., .1, state, state, None, error, 9., controller_state)

    original = adapt(y)
    shifted = adapt(y.at[angle].add(2000*jnp.pi))
    assert not bool(original[0]) and not bool(shifted[0])
    assert jnp.isfinite(original[2]) and jnp.isfinite(shifted[2])
    np.testing.assert_allclose(original[2], shifted[2], rtol=1e-13, atol=0)
    # Theta is before the optional failure flag; v_parallel keeps relative control.
    assert float(controller.rtol[3]) == tracing.rtol
    np.testing.assert_allclose(controller.atol[angle], tracing.atol + tracing.rtol)


def test_angular_tolerance_change_preserves_cartesian_and_fixed_step_paths(monkeypatch):
    import diffrax

    tracing, (_, _, controller) = _tolerance_controller("FullOrbitAdaptative", False)
    assert controller.rtol is tracing.rtol and controller.atol is tracing.atol
    tracing.model, tracing._axis_regular = "GuidingCenter", True
    def unexpected(*args):
        raise AssertionError("fixed-step paths must not construct adaptive tolerances")
    monkeypatch.setattr(tracing, "_adaptive_tolerances", unexpected)
    assert isinstance(tracing._terms(None)[2], diffrax.ConstantStepSize)


def test_trace_field_lines_selects_clear_physical_parameterizations(capsys):
    class FluxField(MockField):
        def B_contravariant(self, points):
            return jnp.array([0.0, 2.0, 4.0])

        def toroidal_angle_batch(self, points):
            return points[:, 2]

    arclength = trace_field_lines(
        MockField(), jnp.zeros((1, 3)), length=2.0, samples=11,
        tolerance=1.0e-8, progress=False, label="Cartesian test")
    toroidal = trace_field_lines(
        FluxField(), jnp.zeros((1, 3)), toroidal_turns=0.5, samples=11,
        tolerance=1.0e-8, progress=False, label=None)

    assert arclength.model == "FieldLineArclength"
    assert toroidal.model == "FieldLineToroidal"
    assert float(arclength.maxtime) == pytest.approx(2.0)
    assert float(toroidal.maxtime) == pytest.approx(float(jnp.pi))
    assert "Tracing Cartesian test" in capsys.readouterr().out


def test_trace_field_lines_reports_stops_and_uses_batched_coordinates(capsys):
    class BatchedField(MockField):
        def to_xyz_batch(self, points):
            return points

    class PlaneClassifier:
        def evaluate_xyz(self, xyz):
            return 0.2 - xyz[0]

    result = trace_field_lines(
        BatchedField(), jnp.zeros((1, 3)), length=1.0, samples=11,
        stopping_criteria=LevelsetStoppingCriterion(PlaneClassifier()),
        progress=False, label="bounded test")
    assert result.boundary_hits.tolist() == [True]
    assert "1/1 lines reached a stopping event" in capsys.readouterr().out


@pytest.mark.parametrize("kwargs", ({}, {"length": 1.0, "toroidal_turns": 1.0}))
def test_trace_field_lines_requires_one_extent(kwargs):
    with pytest.raises(ValueError, match="exactly one"):
        trace_field_lines(MockField(), jnp.zeros((1, 3)), progress=False, **kwargs)


@pytest.mark.parametrize("kwargs, message", (
    ({"length": 1.0, "samples": 1}, "samples"),
    ({"length": 0.0}, "length"),
    ({"toroidal_turns": 0.0}, "toroidal_turns"),
))
def test_trace_field_lines_validates_positive_extent_and_samples(kwargs, message):
    with pytest.raises(ValueError, match=message):
        trace_field_lines(MockField(), jnp.zeros((1, 3)), progress=False, **kwargs)


class MockVmec(MockField, Vmec):
    def __init__(self):
        pass

    def B_contravariant(self, points):
        return jnp.array([-1.0, 0.0, 0.0])

    def dAbsB_by_dX(self, points):
        return jnp.zeros(3)
    

@pytest.fixture
def particles():
    return Particles(jnp.array([[1.0, 0.0, 0.0]] * 10))

@pytest.fixture
def field():
    return MockField()

@pytest.fixture
def electric_field():
    from essos.electric_field import Electric_field_zero
    return Electric_field_zero()

def test_particles_initialization(particles):
    assert particles.nparticles == 10
    assert particles.charge == ALPHA_PARTICLE_CHARGE
    assert particles.mass == ALPHA_PARTICLE_MASS
    assert particles.energy == FUSION_ALPHA_PARTICLE_ENERGY
    assert particles.initial_xyz.shape == (10, 3)
    assert particles.initial_vparallel.shape == (10,)
    assert particles.initial_vperpendicular.shape == (10,)

def test_guiding_center(field, particles,electric_field):
    initial_conditions = jnp.array([1.0, 0.0, 0.0, 1])
    t = 0.0
    result = GuidingCenter(t, initial_conditions, (field, particles,electric_field))
    assert result.shape == (4,)

def test_lorentz(field, particles):
    initial_condition = jnp.array([1.0, 0.0, 0.0, 0.1, 0.1, 0.1])
    t = 0.0
    result = Lorentz(t, initial_condition, (field, particles))
    assert result.shape == (6,)

def test_field_line(field):
    initial_condition = jnp.array([1.0, 0.0, 0.0])
    t = 0.0
    result = FieldLine(t, initial_condition, field)
    assert result.shape == (3,)


def test_axis_regular_chart_round_trip():
    state = jnp.array([0.25, 2.0, 0.3, 1.0, 0.5])
    regular = _to_axis_regular(state)
    assert regular.shape == (6,)
    assert jnp.allclose(regular[:2], 0.5 * jnp.array([jnp.cos(2.0), jnp.sin(2.0)]))
    assert jnp.allclose(_from_axis_regular(regular), state)
    assert jnp.allclose(_from_axis_regular(regular.at[-1].set(1.0))[1], 3.0)
    assert jnp.isinf(_from_axis_regular(jnp.full(6, jnp.inf))).all()


def test_axis_regular_vector_field_maps_back_to_the_flux_field():
    def flux_field(t, y, args):
        s, theta = y[0], y[1]
        drift = jnp.array([s * jnp.sin(theta) + 0.3 * jnp.sqrt(s), 1.0 + jnp.cos(theta), 0.2, -0.1])
        return jnp.stack([drift, 2 * drift]).T  # a diffusion-like matrix

    for y in (jnp.array([0.3, -0.2, 0.1, 0.5, 0.7]), jnp.array([0.01, 0.02, 0.1, 0.5, -2.0])):
        regular = _axis_regular(flux_field)(0.0, y, None)
        pushed = jnp.stack([jax.jvp(_from_axis_regular, (y,), (column,))[1] for column in regular.T]).T
        assert jnp.allclose(pushed, flux_field(0.0, _from_axis_regular(y), None))
    on_axis = _axis_regular(flux_field)(0.0, jnp.array([0.0, 0.0, 0.1, 0.5, 0.0]), None)
    assert jnp.isfinite(on_axis).all()


def test_vmec_axis_events_cover_every_guiding_center_stepper():
    assert _VMEC_GUIDING_CENTER_MODELS == {
        "GuidingCenter",
        "GuidingCenterAdaptative",
        "GuidingCenterCollisions",
        "GuidingCenterCollisionsMuFixed",
        "GuidingCenterCollisionsMuAdaptative",
    }
    assert "FullOrbit" not in _VMEC_GUIDING_CENTER_MODELS
    assert "FullOrbitAdaptative" not in _VMEC_GUIDING_CENTER_MODELS
    assert "FullOrbit_Boris" not in _VMEC_GUIDING_CENTER_MODELS


@pytest.mark.parametrize("model, tolerances, warns", [
    ("FieldLine", {}, False), ("FieldLine", {"rtol": 1e-8}, False), ("FieldLine", {"rtol": 1e-6}, True),
    ("FieldLine", {"atol": 1e-8}, True), ("FieldLineAdaptative", {"rtol": 1e-6, "atol": 1e-6}, False)])
def test_a_tolerance_given_to_a_fixed_step_model_warns(model, tolerances, warns):
    """The fixed steps give the same orbit at any tolerance, so a tolerance scan with such a model shows nothing."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Tracing(field=MockField(), model=model, initial_conditions=jnp.array([[1., 2., 3.]]), maxtime=1.,
                timestep=1e-2, times_to_trace=3, **tolerances)
    assert any("ignores rtol and atol" in str(w.message) for w in caught) == warns


def test_per_component_tolerances_are_honoured_or_rejected():
    """A tolerance per state component used to fail on the extra entry of the failure flag. With B = x_hat a field line is
    x = x0 + t exactly, whatever the steps."""
    def steps(atol, rtol=1e-6, model="FieldLineAdaptative"):
        tracing = Tracing(field=MockField(), model=model, initial_conditions=jnp.array([[1., 2., 3.]]), maxtime=1.,
                          timestep=1e-3, times_to_trace=3, rtol=rtol, atol=atol, max_steps=10_000)
        assert not tracing.failed.any()
        np.testing.assert_allclose(tracing.trajectories[0, -1], [2., 2., 3.], rtol=1e-6)

    steps(jnp.array([1e-6, 1e-6, 1e-6]))
    steps(1e-6, rtol=jnp.array([1e-6, 1e-6, 1e-6]))
    with pytest.raises(ValueError, match=r"atol must be a scalar or have one entry per state component \(3 for FieldLineAdaptative\), got shape \(4,\)"):
        steps(jnp.ones(4))
    # the array reaches the controller with the flag's entry appended (the largest)
    tracing = Tracing(field=MockField(), model="FieldLineAdaptative", initial_conditions=jnp.zeros((1, 3)), maxtime=1.,
                      atol=jnp.array([1e-9, 1e-6, 1e-3]))
    np.testing.assert_array_equal(tracing._adaptive_tolerances(flag=True)[1], [1e-9, 1e-6, 1e-3, 1e-3])
    np.testing.assert_array_equal(tracing._adaptive_tolerances(flag=True)[0], [1e-8] * 4)
    # guiding centers: x, y, z, v_parallel
    kwargs = dict(field=MockField(), model="GuidingCenterAdaptative", particles=Particles(jnp.array([[1., 0., 0.]])),
                  maxtime=1e-6, times_to_trace=3)
    scalar = Tracing(**kwargs, atol=1e-8).trajectories
    array = Tracing(**kwargs, atol=jnp.array([1e-8, 1e-8, 1e-8, 1e-8])).trajectories
    np.testing.assert_allclose(array, scalar, rtol=1e-6)


def test_levelset_stopping_criterion_stops_and_fills_field_line():
    class PlaneClassifier:
        def evaluate_xyz(self, xyz):
            return 1.5 - xyz[0]

    criterion = LevelsetStoppingCriterion(PlaneClassifier(), maximum_distance=0.2)
    tracing = Tracing(
        field=MockField(), model="FieldLineAdaptative",
        initial_conditions=jnp.array([[1.0, 0.0, 0.0]]),
        maxtime=1.0, timestep=0.01, times_to_trace=21,
        stopping_criteria=criterion,
    )

    assert tracing.boundary_hits.tolist() == [True]
    assert tracing.progress is False  # ESSOS_PROGRESS=0 in conftest
    assert jnp.isfinite(tracing.trajectories).all()
    assert jnp.max(tracing.trajectories[0, :, 0]) <= 1.7 + 1e-8
    assert jnp.allclose(tracing.trajectories[0, -1], tracing.trajectories[0, -2])
    raw_trajectories, event_mask = tracing.trace()
    assert raw_trajectories.shape == tracing.trajectories.shape
    np.testing.assert_array_equal(event_mask, tracing.event_mask)


def test_poincare_plot_unwraps_toroidal_crossings_and_accepts_line_colors():
    phase = jnp.linspace(0.0, 4.0 * jnp.pi, 101)
    first = jnp.stack((jnp.cos(phase), jnp.sin(phase), 0.1 * jnp.sin(phase)), axis=1)
    second = first.at[:, :2].multiply(1.1)
    tracing = Tracing.__new__(Tracing)
    tracing.times = phase
    tracing.trajectories_xyz = jnp.stack((first, second))

    figure, axis = plt.subplots()
    sections = tracing.poincare_plot(
        shifts=[0.0], ax=axis, show=False, color=["tab:blue", "tab:orange"])
    plt.close(figure)

    assert len(sections) == 2
    assert all(len(section[0]) == 2 for section in sections)
    assert all(jnp.allclose(section[1], 0.0, atol=1e-12) for section in sections)

    figure, axis = plt.subplots()
    z_sections = tracing.poincare_plot(
        shifts=[0.0], orientation="z", ax=axis, show=False, color="time")
    plt.close(figure)
    assert any(len(section[0]) > 0 for section in z_sections)

    with pytest.raises(ValueError, match="orientation"):
        tracing.poincare_plot(shifts=[0.0], orientation="x", show=False)


def test_poincare_plot_prefers_continuous_native_toroidal_angle():
    phase = jnp.linspace(0.0, 4.0 * jnp.pi, 101)
    # Deliberately give Cartesian points an unrelated azimuth: native flux
    # coordinates must define the section for a VMEC tracing adapter.
    trace = jnp.stack((1.0 + 0.001 * phase, jnp.zeros_like(phase),
                       0.001 * phase + 0.1 * jnp.sin(phase)), axis=1)
    tracing = Tracing.__new__(Tracing)
    tracing.times = phase
    tracing.trajectories_xyz = trace[None]
    tracing.toroidal_angles = phase[None]

    figure, axis = plt.subplots()
    sections = tracing.poincare_plot(shifts=[0.0], ax=axis, show=False)
    plt.close(figure)
    assert len(sections[0][0]) == 2


def test_levelset_stopping_criterion_validates_inputs():
    with pytest.raises(ValueError, match="non-negative"):
        LevelsetStoppingCriterion(MockField(), maximum_distance=-0.1)
    with pytest.raises(TypeError, match="evaluate_xyz"):
        LevelsetStoppingCriterion(object())
    with pytest.raises(ValueError, match="condition or stopping_criteria"):
        Tracing(field=MockField(), model="FieldLine", initial_conditions=jnp.ones((1, 3)),
                condition=lambda *args: False, stopping_criteria=lambda *args: False)
    with pytest.raises(ValueError, match="callable criteria"):
        Tracing(field=MockField(), model="FieldLine", initial_conditions=jnp.ones((1, 3)),
                stopping_criteria=[])
    with pytest.raises(ValueError, match="at least one"):
        Tracing(field=MockField(), model="FieldLine", initial_conditions=jnp.ones((1, 3)),
                devices=[])


def test_surface_classifier_signed_distance_for_circular_torus():
    surface = SurfaceRZFourier(
        rc=jnp.array([1.0, 0.2]), zs=jnp.array([0.0, 0.2]),
        nfp=1, mpol=1, ntor=0, ntheta=16, nphi=16, close=False)
    classifier = SurfaceClassifier(surface, h=0.1, padding=0.4)
    assert classifier.evaluate_xyz(jnp.array([1.0, 0.0, 0.0])) > 0.0
    assert classifier.evaluate_xyz(jnp.array([1.5, 0.0, 0.0])) < 0.0
    with pytest.raises(ValueError, match="padding"):
        SurfaceClassifier(surface, h=0.1, padding=0.0)


def test_joining_particle_sets_concatenates_and_requires_matching_species():
    a = Particles(initial_xyz=jnp.zeros((2, 3)), initial_vparallel_over_v=jnp.array([0.1, 0.2]))
    b = Particles(initial_xyz=jnp.ones((3, 3)), initial_vparallel_over_v=jnp.array([0.3, 0.4, 0.5]))
    both = a.join(b)
    assert both.nparticles == 5 and both.energy == a.energy and both.charge == a.charge
    np.testing.assert_allclose(both.initial_vparallel_over_v, [0.1, 0.2, 0.3, 0.4, 0.5])
    np.testing.assert_allclose(both.initial_xyz[2:], 1.0)
    for other in (Particles(initial_xyz=jnp.ones((1, 3)), charge=-1.0 * a.charge),
                  Particles(initial_xyz=jnp.ones((1, 3)), mass=2 * a.mass),
                  Particles(initial_xyz=jnp.ones((1, 3)), energy=2 * a.energy)):
        with pytest.raises(AssertionError):
            a.join(other)
    with pytest.raises(AssertionError, match="non-Particles"):
        a.join(object())


def test_surface_classifier_tabulates_half_a_period_of_a_symmetric_surface():
    import types
    surface = SurfaceRZFourier.from_wout_file(str(Path(__file__).resolve().parents[1] / "examples" / "input_files"
                                                  / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"), ntheta=32, nphi=64)
    half = SurfaceClassifier(surface, h=0.2)
    full = SurfaceClassifier(types.SimpleNamespace(gamma=surface.gamma, unitnormal=surface.unitnormal), h=0.2)
    assert (half.stellsym, half.period, full.stellsym, full.period) == (True, np.pi, False, 2 * np.pi)
    assert half.dist.values.shape[1] * 3 < full.dist.values.shape[1]
    rng = np.random.default_rng(0)
    r, phi, z = rng.uniform(8.5, 12.5, 2000), rng.uniform(0, 2 * np.pi, 2000), rng.uniform(-2.3, 2.3, 2000)
    xyz = jnp.array(np.c_[r * np.cos(phi), r * np.sin(phi), z])
    a, b = jax.vmap(half.evaluate_xyz)(xyz), jax.vmap(full.evaluate_xyz)(xyz)
    np.testing.assert_array_equal(jnp.sign(a)[jnp.abs(b) > 0.4], jnp.sign(b)[jnp.abs(b) > 0.4])
    assert float(jnp.median(jnp.abs(a - b))) < 0.01  # both interpolate the same distance on grids of equal spacing
    np.testing.assert_allclose(jax.vmap(half.evaluate_xyz)(xyz * jnp.array([1., -1., -1.])), a, atol=1e-12)


def test_vmec_fieldline_uses_the_lcfs_event():
    tracing = Tracing(
        field=MockVmec(), model="FieldLineArclength",
        initial_conditions=jnp.array([[0.5, 0.0, 0.0]]),
        maxtime=0.01, timestep=0.001, times_to_trace=3)
    assert callable(tracing.condition)


WOUT_QA = str(Path(__file__).resolve().parents[1] / "examples" / "input_files"
              / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")


def _near_axis_particles():
    # 3.5 MeV alphas: four born at s = 0.01 whose orbits pass within s ~ 1e-4 of the
    # axis, and one born at s = 1e-7, next to it.
    theta = jnp.array([3, 4, 5, 0, 1]) * jnp.pi / 4
    xyz = jnp.stack([jnp.array([0.01, 0.01, 0.01, 0.01, 1e-7]), theta, jnp.zeros(5)], axis=1)
    return Particles(initial_xyz=xyz, initial_vparallel_over_v=jnp.array([0.9, 0.9, 0.9, -0.9, 0.9]))


class _LinearPotential:
    """Electrostatic potential Phi(s) = PHI0 s, PHI0 = 100 kV; E_covariant = -grad Phi = (-PHI0, 0, 0) in V."""
    PHI0 = 1e5

    def E_covariant(self, points):
        return jnp.array([-self.PHI0, 0.0, 0.0])


class _QuadraticPotential:
    """Electrostatic potential Phi(x) = PHI0 |x|^2 / (1 m^2), PHI0 = 100 V; E = -grad Phi = -2 PHI0 x in V/m."""
    PHI0 = 100.0

    def E_covariant(self, points):
        return -2 * self.PHI0 * points


def _alphas_at_s03(n=4):
    xyz = jnp.array([[0.3] * n, jnp.linspace(0, 2 * jnp.pi, n, endpoint=False), jnp.zeros(n)]).T
    return Particles(initial_xyz=xyz, initial_vparallel_over_v=jnp.linspace(-0.8, 0.8, n))


@pytest.mark.parametrize("model, tol", [("GuidingCenter", None), ("GuidingCenterAdaptative", 1e-10)])
def test_guiding_center_conserves_kinetic_plus_potential_energy(model, tol):
    """With mu fixed, dx/dt = v_par b + B x F / (q B.B*), dv_par/dt = -B* . F |B| / (m B.B*), F = mu grad|B|
    + m v_par^2 kappa + q grad Phi conserve W = m v_par^2 / 2 + mu |B| + q Phi exactly (B.kappa = 0,
    curl b = tau b + b x kappa). Holding the kinetic energy fixed instead drifts W by q dPhi.
    5 keV protons in the QA coil field (Biot-Savart, exact derivatives), 1e-5 s; Dopri8 at a fixed 1e-8 s
    step or at rtol = atol = 1e-10. Analytic result: W constant; tolerance 1e-8 relative (plan step E4)."""
    from essos.coils import Coils
    from essos.constants import ELEMENTARY_CHARGE, ONE_EV
    from essos.fields import BiotSavart
    field = BiotSavart(Coils.from_json(str(Path(WOUT_QA).parent / "ESSOS_biot_savart_LandremanPaulQA.json")))
    xyz = jnp.array([[1.23, 0.0, 0.0], [1.2, 0.05, 0.02], [1.25, -0.05, 0.0], [1.22, 0.0, -0.03]])
    particles = Particles(initial_xyz=xyz, mass=PROTON_MASS, charge=ELEMENTARY_CHARGE, energy=5000 * ONE_EV,
                          initial_vparallel_over_v=jnp.linspace(-0.8, 0.8, 4), field=field)
    tracing = Tracing(field=field, electric_field=_QuadraticPotential(), model=model, particles=particles,
                      maxtime=1e-5, timestep=1e-8, times_to_trace=11, rtol=tol, atol=tol)
    q_phi = particles.charge * _QuadraticPotential.PHI0 * np.sum(np.asarray(tracing.trajectories[:, :, :3])**2, axis=-1)
    total = np.asarray(tracing.energy()) + q_phi
    assert np.max(np.abs(q_phi - q_phi[:, :1])) > 1e-2 * particles.energy  # the kinetic energy does change
    assert np.max(np.abs(total / total[:, :1] - 1)) < 1e-8


def test_zero_valued_user_electric_field_gives_mu_state():
    """Any electric-field object but Electric_field_zero selects the state (x, v_par, mu); at E = 0 the positions agree
    with those of Electric_field_zero to rounding (QA coil field, W exact; fixed 1e-8 s Dopri8 step, 1e-6 s)."""
    from essos.coils import Coils
    from essos.constants import ELEMENTARY_CHARGE, ONE_EV
    from essos.fields import BiotSavart
    field = BiotSavart(Coils.from_json(str(Path(WOUT_QA).parent / "ESSOS_biot_savart_LandremanPaulQA.json")))
    particles = Particles(initial_xyz=jnp.array([[1.23, 0.0, 0.0], [1.2, 0.05, 0.02]]), mass=PROTON_MASS,
                          charge=ELEMENTARY_CHARGE, energy=5000 * ONE_EV, initial_vparallel_over_v=jnp.array([-0.5, 0.5]), field=field)
    kwargs = {"field": field, "model": "GuidingCenter", "particles": particles, "maxtime": 1e-6, "timestep": 1e-8,
              "times_to_trace": 3}
    zero = Tracing(**kwargs).trajectories
    user = Tracing(electric_field=type("ZeroField", (), {"E_covariant": lambda self, x: 0 * x})(), **kwargs).trajectories
    assert zero.shape == (2, 3, 4) and user.shape == (2, 3, 5)
    np.testing.assert_allclose(user[:, :, :4], zero, rtol=1e-12, atol=1e-12)


def test_electric_field_flux_reads_er_and_maps_to_s():
    """E_s = Er a / (2 rho) at s = rho^2 (chain rule, Er = -dPhi/dr, r = a rho), using the bundled Er.h5."""
    pytest.importorskip("h5py")
    from essos.electric_field import Electric_field_flux
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    efield = Electric_field_flux(str(Path(WOUT_QA).parent / "Er.h5"), vmec)
    rho, Er = np.asarray(efield.rho), np.asarray(efield.Er)
    E_s = [float(efield.E_covariant(jnp.array([r**2, 0.3, 0.1]))[0]) for r in rho[[0, 10, 40]]]
    samples = Er[1:] * vmec.Aminor_p / (2 * rho[1:])
    axis = samples[0] - rho[1]**2 * (samples[1] - samples[0]) / (rho[2]**2 - rho[1]**2)
    np.testing.assert_allclose(E_s, [axis, samples[9], samples[39]], rtol=1e-12)
    # left='extrapolate' is JAX's extension of np.interp: linear below the first sample; above the last, the edge value.
    s_grid, E_grid = np.asarray(efield.rho) ** 2, np.asarray(efield.Es)
    below = E_grid[0] - 0.01 * (E_grid[1] - E_grid[0]) / (s_grid[1] - s_grid[0])
    got = [float(efield.E_covariant(jnp.array([s, 0.3, 0.1]))[0]) for s in (-0.01, 1.2)]
    np.testing.assert_allclose(got, [below, E_grid[-1]], rtol=1e-12)


@pytest.mark.parametrize("radii", [[0., .1, .3, 1.], [.1, .3, 1.], [0., .5]])
def test_electric_field_flux_regular_limit(tmp_path, radii):
    from types import SimpleNamespace
    from essos.electric_field import Electric_field_flux

    h5py = pytest.importorskip("h5py")
    rho = np.array(radii)
    slope = 0. if len(rho) == 2 else -3.
    path = tmp_path / "profile.h5"
    with h5py.File(path, "w") as f:
        f["rho"] = rho
        f["Er"] = 2 * rho * (4 + slope * rho**2) / 1.7
    field = Electric_field_flux(path, SimpleNamespace(Aminor_p=1.7))

    def value(s):
        return field.E_covariant(jnp.array([s, 0., 0.]))[0]

    for s in (0., .005, .01, .04):
        assert float(value(s)) == pytest.approx(4 + slope * s)
    h = 1e-6
    fd = (value(.005 + h) - value(.005 - h)) / (2 * h)
    assert float(jax.grad(value)(.005)) == pytest.approx(float(fd), abs=1e-8)


def test_electric_field_flux_rejects_duplicate_radii(tmp_path):
    from types import SimpleNamespace
    from essos.electric_field import Electric_field_flux

    h5py = pytest.importorskip("h5py")
    path = tmp_path / "duplicate.h5"
    with h5py.File(path, "w") as f:
        f["rho"] = [0., 0., 1.]
        f["Er"] = [0., 0., 1.]
    with pytest.raises(ValueError, match="increasing"):
        Electric_field_flux(path, SimpleNamespace(Aminor_p=1.))


def test_vmec_guiding_center_energy_with_electric_potential():
    """In the QA reactor VMEC field, 3.5 MeV alphas, Phi(s) = 100 kV s, 2e-5 s, rtol = atol = 1e-10, W + q Phi is
    conserved to the 1e-8 gate of plan step E4 (W drifted by 4.4e-4 with the kinetic energy held fixed). It needs
    |B|^2 = B_cov.B^contra: with |B| from bmnc and B_cov from the filtered bsub tables it was 6.6e-6."""
    particles = _alphas_at_s03()
    tracing = Tracing(field=Vmec(WOUT_QA, ntheta=8, nphi=8), electric_field=_LinearPotential(),
                      model="GuidingCenterAdaptative", particles=particles, maxtime=2e-5, timestep=1e-8,
                      times_to_trace=11, rtol=1e-10, atol=1e-10)
    s = np.asarray(tracing.trajectories[:, :, 0])
    total = np.asarray(tracing.energy()) + particles.charge * _LinearPotential.PHI0 * s
    assert (tracing.status == 0).all()
    assert particles.charge * _LinearPotential.PHI0 * np.max(np.abs(s - s[:, :1])) > 1e-3 * particles.energy
    assert np.max(np.abs(total / total[:, :1] - 1)) < 1e-8


WOUT_ARIES = str(Path(WOUT_QA).parent / "wout_n3are_R7.75B5.7.nc")


@pytest.mark.parametrize("wout", [WOUT_QA, WOUT_ARIES])
@pytest.mark.parametrize("tol, bound", [(None, 3e-8), (1e-10, 1e-8), (1e-12, 1e-10)])
def test_vmec_guiding_center_energy_follows_the_tolerance(wout, tol, bound):
    """With mu fixed the guiding-centre equations conserve W = m v_par^2/2 + mu |B| exactly (B.kappa = 0 and
    |B|^2 = B_cov.B^contra), so the error is the integrator's and falls with rtol. Two passing (v_par/v = +-0.9) and two
    trapped (0.1, -0.2) 3.5 MeV alphas at s = 0.3, 2e-5 s. With |B| from bmnc and B_cov from the bsub tables the error
    was 1.2e-6 to 5.7e-6 at both tolerances in QA and ARIES-CS; with the consistent field the study measured 3.3e-10
    and 2.9e-10 at rtol 1e-10, 7.4e-12 and 2.5e-12 at 1e-12. At the default rtol = atol = 1e-8 it is 1.6e-8 and
    3.8e-9 (5.2e-8 and 4.2e-8 at the former 1e-7)."""
    particles = Particles(initial_xyz=jnp.array([[0.3, 0.0, 0.0], [0.3, 1.0, 0.5], [0.3, 0.0, 0.0], [0.3, 2.0, 0.3]]),
                          initial_vparallel_over_v=jnp.array([0.9, -0.9, 0.1, -0.2]))
    tracing = Tracing(field=Vmec(wout, ntheta=8, nphi=8), model="GuidingCenterAdaptative", particles=particles,
                      maxtime=2e-5, timestep=1e-9, times_to_trace=21, **({} if tol is None else dict(rtol=tol, atol=tol)))
    assert (tracing.status == 0).all()
    assert np.max(np.abs(np.asarray(tracing.energy()) / particles.energy - 1)) < bound


# (s, theta, phi, v_par [m/s]) at 1e-6 s of the two alphas of test_guiding_center_without_electric_field_is_unchanged,
# with |B| and B_cov from the R, Z metric and the bsup tables (they moved by 5e-4 from ac3168b, which used bmnc and bsub)
REFERENCE = np.array([[2.9661877452006663e-01, 5.9175596565161053e+00, -8.3959818501394701e-01, -1.0411716042920845e+07],
                      [2.9540396060593832e-01, 3.4463446720162714e+00, 9.0889653987391072e-01, 1.0438723057837857e+07]])


def test_guiding_center_without_electric_field_is_unchanged():
    """Regression: with no electric field the traced state is (x, v_par), as before, and the values match the pinned
    REFERENCE (fixed 1e-8 s Dopri8 step, 1e-6 s) to 1e-11 relative, i.e. to rounding."""
    from essos.electric_field import Electric_field_zero
    kwargs = {"field": Vmec(WOUT_QA, ntheta=8, nphi=8), "model": "GuidingCenter", "particles": _alphas_at_s03(2),
              "maxtime": 1e-6, "timestep": 1e-8, "times_to_trace": 2}
    default = Tracing(**kwargs).trajectories
    zero = Tracing(electric_field=Electric_field_zero(), **kwargs).trajectories
    assert default.shape == (2, 2, 4)
    np.testing.assert_array_equal(default, zero)
    np.testing.assert_allclose(default[:, -1], REFERENCE, rtol=1e-11)


def test_step_at_dtmin_is_kept_although_t0_plus_dtmin_minus_t0_exceeds_dtmin():
    """diffrax 0.7.0 rejected such a step forever (with force_dtmin, until max_steps); 0.7.1 and later accept it after
    one retry. The collisional adaptive models run with dtmin = timestep and meet it whenever the error exceeds the
    tolerance there."""
    from essos.dynamics import _EventSteps

    dtmin = 1e-8
    t0 = next(t for t in np.linspace(1e-6, 1e-4, 4001) if (t + dtmin) - t > dtmin)
    controller = _EventSteps(rtol=1e-8, atol=1e-8, dtmin=dtmin, force_dtmin=True, pcoeff=0.1, icoeff=0.3, dcoeff=0.0)
    y0, y1 = jnp.ones(3), 1.1 * jnp.ones(3)
    t1 = t0 + dtmin
    state = controller.init(None, t0, t1, y0, dtmin, None, None, 5)[1]
    for attempt in range(1, 4):  # the error is far above the tolerance: only the dtmin rule can keep the step
        keep, t0_next, t1_next, _, state, _ = controller.adapt_step_size(t0, t1, y0, y1, None, jnp.ones(3), 5, state)
        if keep:
            break
        t0, t1 = t0_next, t1_next
    assert keep and attempt <= 2
    assert float(t1_next - t0_next) == pytest.approx(dtmin, rel=1e-9)


def test_step_at_dtmin_is_kept_with_the_two_tuple_state_of_diffrax_0_7_0(monkeypatch):
    """The parent controller of diffrax 0.7.0 returns a two-tuple state and rejects the step at dtmin."""
    from diffrax import RESULTS, PIDController
    from essos.dynamics import _EventSteps

    dtmin = 1e-8
    t0 = next(t for t in np.linspace(1e-6, 1e-4, 4001) if (t + dtmin) - t > dtmin)
    t1 = t0 + dtmin  # t1 - t0 exceeds dtmin by the rounding of t0
    monkeypatch.setattr(PIDController, "adapt_step_size",
                        lambda self, t0, t1, *a: (jnp.array(False), t0, t1, False, (1.0, 1.0), RESULTS.successful))
    controller = _EventSteps(rtol=1e-8, atol=1e-8, dtmin=dtmin, force_dtmin=True)
    keep, t0_next, t1_next, *_ = controller.adapt_step_size(t0, t1, jnp.ones(3), jnp.ones(3), None, None, 5, (1.0, 1.0))
    assert keep and t0_next == t1 and t1_next == pytest.approx(t1 + (t1 - t0))

def test_orbit_that_closes_on_a_singularity_stops_the_batch_early():
    """dx/dt = x^2 blows up at t = 1/x0 (x = x0 / (1 - x0 t)), the finite-time singularity a guiding center meets at a
    coil filament. The step size shrinks with the distance to it until time cannot resolve the step. That orbit used
    to reject steps until max_steps and hold every particle of the batch; now it fails within a few hundred steps and
    the others of the batch are untouched."""
    import diffrax
    from essos.dynamics import _EventSteps

    def solve(x0, singular):
        rhs = lambda t, y, args: jnp.where(singular, y**2, -y)
        return diffrax.diffeqsolve(
            diffrax.ODETerm(rhs), diffrax.Dopri8(), 0.0, 2.0, 1e-3, x0,
            stepsize_controller=_EventSteps(rtol=1e-8, atol=1e-8, pcoeff=0.4, icoeff=0.3, dcoeff=0),
            max_steps=100_000, throw=False, saveat=diffrax.SaveAt(t1=True))

    x0 = jnp.linspace(0.5, 1.5, 8)
    healthy = jax.vmap(solve)(x0, jnp.zeros(8, bool))
    mixed = jax.vmap(solve)(jnp.append(x0, 1.0), jnp.append(jnp.zeros(8, bool), True))
    steps = mixed.stats["num_steps"]
    ok, stalled = mixed.result == diffrax.RESULTS.successful, mixed.result == diffrax.RESULTS.dt_min_reached
    assert ok[:8].all() and stalled[8]
    assert int(steps.max()) < 1000
    assert float(mixed.ts[8][0]) == pytest.approx(1.0, abs=1e-9)  # the blow-up time 1 / x0
    np.testing.assert_array_equal(mixed.ys[:8], healthy.ys)
    np.testing.assert_allclose(healthy.ys[:, 0], x0 * np.exp(-2.0), rtol=1e-6)


def test_full_orbit_collisions_keep_a_maxwellian_at_the_background_temperature():
    """Without the noise-induced drift sigma_ik d_j sigma_jk / 2 a thermal
    ensemble heated to <E> ~ 1.35 (3T/2) within two slowing-down times."""
    from essos.background_species import nu_s_ab
    from essos.constants import ELEMENTARY_CHARGE
    temperature = 1e3 * ELEMENTARY_CHARGE
    species = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([1e20]), jnp.array([1e3]))
    vth = np.sqrt(temperature / PROTON_MASS)
    nu = float(nu_s_ab(PROTON_MASS, ELEMENTARY_CHARGE, 0, vth, jnp.zeros(3), species))
    n = 200
    xyz = jnp.tile(jnp.array([1., 0., 0.]), (n, 1))
    particles = Particles(initial_xyz=xyz, initial_xyz_fullorbit=xyz, mass=PROTON_MASS, charge=ELEMENTARY_CHARGE,
                          initial_vxvyvz=vth * jax.random.normal(jax.random.key(0), (n, 3)))
    trace = Tracing(field=_UniformField((0., 0., 1.), magnitude=1e-6), particles=particles, species=species,
                    model="FullOrbitCollisions", maxtime=2 / nu, timestep=1e-2 / nu, times_to_trace=6,
                    rtol=1e-4, atol=1e-4)
    energy = 0.5 * PROTON_MASS * jnp.sum(trace.trajectories[:, :, 3:]**2, axis=-1) / (1.5 * temperature)
    error = np.sqrt(2 / 3 / n)
    assert np.all(np.abs(energy.mean(axis=0) - 1) < 4 * error)


@pytest.mark.parametrize("coordinates, model", [("cartesian", "GuidingCenterCollisions"), ("near-axis", "GuidingCenterCollisions"),
                                               ("vmec", "FullOrbitCollisions")])
def test_species_profiles_on_s_are_rejected_where_the_first_coordinate_is_not_s(coordinates, model):
    """With a radial_grid the profile is read at points[0], which is s only for a guiding centre in a VMEC or MRX field;
    elsewhere it is x or r in metres (density 0 at 1 m for profiles on s in [0, 1]), so Tracing refuses it."""
    field = _UniformField((0., 0., 1.), magnitude=1e-3)
    field.coordinates = coordinates
    profile = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([[1e18, 0.]]), jnp.array([[1e3, 1e3]]),
                                radial_grid=jnp.array([0., 1.]))
    with pytest.raises(ValueError, match="first coordinate is s"):
        Tracing(field=field, model=model, species=profile, initial_conditions=jnp.zeros((1, 5)), maxtime=1e-7)


def test_vmec_guiding_centers_cross_the_magnetic_axis(monkeypatch):
    """The orbit born at s = 1e-7 used to stop at once, at s <= axis_threshold = 1e-6. Over 4e-5 s every orbit ends at
    least 8 times above its closest pass (measured 12.6 to 739); energy 4.9e-9 with |B|^2 = B_cov.B^contra."""
    monkeypatch.delenv("ESSOS_PROGRESS")  # default progress must not break the vmapped segment loop
    particles = _near_axis_particles()
    tracing = Tracing(field=Vmec(WOUT_QA, ntheta=8, nphi=8), model="GuidingCenterAdaptative",
                      particles=particles, maxtime=4e-5, timestep=1e-9, times_to_trace=400,
                      atol=1e-9, rtol=1e-9)
    s = tracing.trajectories[:, :, 0]
    assert not tracing.axis_hits.any() and not tracing.boundary_hits.any()
    assert jnp.isfinite(tracing.trajectories).all()
    assert (s.min(axis=1) < 1e-3).all()
    assert (s[:, -1] > 1.5 * s.min(axis=1)).all()
    assert jnp.all((tracing.trajectories[:, :, 1] >= 0) & (tracing.trajectories[:, :, 1] < 2 * jnp.pi))
    assert jnp.abs(tracing.energy() / particles.energy - 1).max() < 1e-7


def test_vmec_guiding_center_condition_sees_flux_coordinates():
    def below(t, y, args, **kwargs):
        return y[0] < 5e-3

    tracing = Tracing(field=Vmec(WOUT_QA, ntheta=8, nphi=8), model="GuidingCenterAdaptative",
                      particles=_near_axis_particles(), maxtime=2e-5, timestep=1e-9, times_to_trace=200,
                      atol=1e-9, rtol=1e-9, condition=below)
    s = tracing.trajectories[:, :, 0]
    stopped = ~jnp.isfinite(s[:, -1])
    assert stopped.all()
    assert (jnp.where(jnp.isfinite(s), s, 1.0).min(axis=1) > 4e-3).all()


@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
def test_vmec_collisional_guiding_centers_cross_the_magnetic_axis(model):
    species = BackgroundSpecies(number_species=2, mass_array=jnp.array([ELECTRON_MASS / PROTON_MASS, 2.0]),
                                charge_array=jnp.array([-1.0, 1.0]), n_array=jnp.array([1e20, 1e20]),
                                T_array=jnp.array([1e4, 1e4]))
    field = Vmec(WOUT_QA, ntheta=8, nphi=8)
    kwargs = dict(field=field, particles=_near_axis_particles(), maxtime=2e-5, timestep=1e-8, times_to_trace=100)
    tracing = Tracing(model=model, species=species, **kwargs)
    s = tracing.trajectories[:, :, 0]
    assert not tracing.axis_hits.any()
    assert jnp.isfinite(tracing.trajectories).all()
    assert (s.min(axis=1) < 2e-3).all()
    # Collisions slow 3.5 MeV alphas over about 0.1 s, so over 2e-5 s the orbit is the collisionless one: in the
    # axis-regular coordinates sqrt(s) (cos theta, sin theta) it stays within 1e-3 of GuidingCenter.
    reference = Tracing(model="GuidingCenter", **kwargs).trajectories

    def chart(y):
        return jnp.sqrt(y[..., 0]) * jnp.stack([jnp.cos(y[..., 1]), jnp.sin(y[..., 1])])
    assert jnp.abs(chart(tracing.trajectories) - chart(reference)).max() < 1e-3


def test_tracing_initialization(field, particles,electric_field):
    x = jnp.linspace(1, 2, particles.nparticles)
    y = jnp.zeros(particles.nparticles)
    z = jnp.zeros(particles.nparticles)
    initial_conditions =jnp.array([x, y, z]).T
    tracing = Tracing(initial_conditions=initial_conditions, field=field,electric_field=electric_field, model='GuidingCenter', particles=particles, times_to_trace=200)
    assert tracing.field == field
    assert tracing.model == 'GuidingCenter'
    assert tracing.initial_conditions.shape == (particles.nparticles, 4)
    assert tracing.times.shape == (200,)

def test_tracing_trace(field, particles,electric_field):
    x = jnp.linspace(1, 2, particles.nparticles)
    y = jnp.zeros(particles.nparticles)
    z = jnp.zeros(particles.nparticles)
    initial_conditions =jnp.array([x, y, z]).T
    tracing = Tracing(initial_conditions=initial_conditions, field=field,electric_field=electric_field, model='GuidingCenter', particles=particles, times_to_trace=200)
    trajectories = tracing.trace()
    assert trajectories.shape == (particles.nparticles, 200, 4)

def test_tracing_trace_adaptative(field, particles,electric_field):
    x = jnp.linspace(1, 2, particles.nparticles)
    y = jnp.zeros(particles.nparticles)
    z = jnp.zeros(particles.nparticles)
    initial_conditions =jnp.array([x, y, z]).T
    tracing = Tracing(initial_conditions=initial_conditions, field=field,electric_field=electric_field, model='GuidingCenterAdaptative', particles=particles, times_to_trace=200)
    trajectories = tracing.trace()
    assert trajectories.shape == (particles.nparticles, 200, 4)


def test_tracing_trace_collisions_fixed(field, particles,electric_field):
    x = jnp.linspace(1, 2, particles.nparticles)
    y = jnp.zeros(particles.nparticles)
    z = jnp.zeros(particles.nparticles)
    initial_conditions =jnp.array([x, y, z]).T
    #Initialize background species
    number_species=1  #(electrons,deuterium)
    mass_array=jnp.array([1.,ELECTRON_MASS/PROTON_MASS])    #mass_over_mproton
    charge_array=jnp.array([1.,-1])    #mass_over_mproton
    T0=1.e+3  #eV
    n0=1e+20  #m^-3
    n_array=jnp.array([n0,n0])
    T_array=jnp.array([T0,T0])
    species = BackgroundSpecies(number_species=number_species, mass_array=mass_array, charge_array=charge_array, n_array=n_array, T_array=T_array)
    tracing = Tracing(initial_conditions=initial_conditions, field=field,electric_field=electric_field, model='GuidingCenterCollisionsMuFixed', particles=particles, times_to_trace=200,maxtime=1.e-6,species=species)
    trajectories = tracing.trace()
    assert species.mass.shape == (2,)
    assert species.charge.shape == (2,)
    assert trajectories.shape == (particles.nparticles, 200, 5)

def test_tracing_trace_collisions_ito(field, particles,electric_field):
    x = jnp.linspace(1, 2, particles.nparticles)
    y = jnp.zeros(particles.nparticles)
    z = jnp.zeros(particles.nparticles)
    initial_conditions =jnp.array([x, y, z]).T
    #Initialize background species
    number_species=1  #(electrons,deuterium)
    mass_array=jnp.array([1.,ELECTRON_MASS/PROTON_MASS])    #mass_over_mproton
    charge_array=jnp.array([1.,-1])    #mass_over_mproton
    T0=1.e+3  #eV
    n0=1e+20  #m^-3
    n_array=jnp.array([n0,n0])
    T_array=jnp.array([T0,T0])
    species = BackgroundSpecies(number_species=number_species, mass_array=mass_array, charge_array=charge_array, n_array=n_array, T_array=T_array)
    tracing = Tracing(initial_conditions=initial_conditions, field=field,electric_field=electric_field, model='GuidingCenterCollisionsMuIto', particles=particles, times_to_trace=200,maxtime=1.e-6,species=species)
    trajectories = tracing.trace()
    assert species.mass.shape == (2,)
    assert species.charge.shape == (2,)
    assert trajectories.shape == (particles.nparticles, 200, 5)
    assert tracing.model == 'GuidingCenterCollisionsMuFixed'  # another name for the same split step

def test_tracing_trace_collisions_adaptative(field, particles,electric_field):
    x = jnp.linspace(1, 2, particles.nparticles)
    y = jnp.zeros(particles.nparticles)
    z = jnp.zeros(particles.nparticles)
    initial_conditions =jnp.array([x, y, z]).T
    #Initialize background species
    number_species=1  #(electrons,deuterium)
    mass_array=jnp.array([1.,ELECTRON_MASS/PROTON_MASS])    #mass_over_mproton
    charge_array=jnp.array([1.,-1])    #mass_over_mproton
    T0=1.e+3  #eV
    n0=1e+20  #m^-3
    n_array=jnp.array([n0,n0])
    T_array=jnp.array([T0,T0])
    species = BackgroundSpecies(number_species=number_species, mass_array=mass_array, charge_array=charge_array, n_array=n_array, T_array=T_array)
    tracing = Tracing(initial_conditions=initial_conditions, field=field,electric_field=electric_field, model='GuidingCenterCollisionsMuAdaptative', particles=particles, times_to_trace=200,maxtime=1.e-6,species=species)
    trajectories = tracing.trace()
    assert species.mass.shape == (2,)
    assert species.charge.shape == (2,)
    assert trajectories.shape == (particles.nparticles, 200, 5)

def test_tracing_max_steps_is_configurable_and_bounded():
    """The Diffrax ceiling used to be 1e10, so a trace that could not finish ran
    until the process was killed rather than returning."""
    import inspect

    from essos.dynamics import Tracing

    default = inspect.signature(Tracing).parameters["max_steps"].default
    assert default == 1_000_000

    source = inspect.getsource(Tracing)
    assert "max_steps=10000000000" not in source
    assert source.count("max_steps=self.max_steps") == 1  # every solve goes through Tracing._solve

    # An adaptive solve cut short by max_steps is reported as failed, not as a finished orbit.
    tracing = Tracing(field=MockField(), model="FieldLineAdaptative", initial_conditions=jnp.zeros((2, 3)),
                      maxtime=1., timestep=1e-3, times_to_trace=3, max_steps=2, progress=False)
    assert tracing.failed.tolist() == [True, True] and int(tracing.total_particles_unresolved) == 2
    assert (tracing.rtol, tracing.atol) == (1e-8, 1e-8)  # atol follows rtol by default




class _UniformField:
    def __init__(self, direction, magnitude=2.5):
        direction = jnp.asarray(direction, dtype=float)
        self.vector = magnitude * direction / jnp.linalg.norm(direction)

    def B_contravariant(self, xyz):
        return self.vector

    B = B_contravariant

    def to_xyz(self, xyz):
        return xyz


@pytest.mark.parametrize("stop", [False, True])
def test_full_orbit_collisions_traces_with_solver_tolerances_and_stops(stop):
    """FullOrbitCollisions passed a four-element args tuple to drift and
    diffusion terms that unpack three, and energy()/v_perp() rejected it."""
    field = _UniformField((0., 0., 1.), magnitude=1e-3)
    particles = Particles([[1., 0., 0.]], [.5], field=field)
    species = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]),
                                jnp.array([1e18]), jnp.array([1e3]))
    ceiling = 0.75 * float(particles.initial_vparallel[0]) * 1e-5
    def below_ceiling(t, y, args, **kwargs):
        return ceiling - y[2]
    trace = Tracing(field=field, particles=particles, species=species,
                    model="FullOrbitCollisions", maxtime=1e-5, timestep=1e-7,
                    times_to_trace=3, rtol=1e-6, atol=1e-7,
                    stopping_criteria=below_ceiling if stop else None)
    assert trace.trajectories.shape == (1, 3, 6)
    assert jnp.all(jnp.isfinite(trace.trajectories))
    np.testing.assert_allclose(trace.energy()[0, 0], particles.energy, rtol=1e-12)
    np.testing.assert_allclose(trace.v_perp()[0, 0], particles.initial_vperpendicular[0], rtol=1e-12)
    if stop:
        assert bool(trace.boundary_hits[0])
        assert float(jnp.max(trace.trajectories[0, :, 2])) < ceiling
        np.testing.assert_array_equal(trace.trajectories[0, -1], trace.trajectories[0, -2])


def test_tracing_pytree_round_trip_and_jit():
    """Unflatten re-ran __init__ with times as times_to_trace, passed both
    condition and stopping_criteria, and dropped species and boundary."""
    field = _UniformField((0., 0., 1.), magnitude=1e-3)
    particles = Particles([[1., 0., 0.]], [.5], field=field)
    species = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([1e18]), jnp.array([1e3]))

    def below_ceiling(t, y, args, **kwargs):
        return 1.0 - y[2]
    trace = Tracing(field=field, particles=particles, species=species, model="FullOrbitCollisions",
                    maxtime=1e-6, timestep=1e-7, times_to_trace=3, stopping_criteria=below_ceiling)
    leaves, treedef = jax.tree_util.tree_flatten(trace)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.species is species and rebuilt.times_to_trace == 3
    assert rebuilt.stopping_criteria == trace.stopping_criteria and rebuilt.condition is trace.condition
    np.testing.assert_array_equal(rebuilt.times, trace.times)
    np.testing.assert_array_equal(rebuilt.trajectories, trace.trajectories)
    np.testing.assert_allclose(jax.jit(lambda tr: tr.energy())(trace), trace.energy(), rtol=1e-12)


class _MuField:
    def AbsB(self, x):
        return 2.0

    def B_contravariant(self, x):
        return jnp.array([0.0, 0.0, 2.0])

    B_covariant = B_contravariant

    def dAbsB_by_dX(self, x):
        return jnp.zeros(3)

    kappa = curl_b = dAbsB_by_dX

    def sqrtg(self, x):
        return 1.0


def _mu_collision_setup(v, xi):
    from essos.constants import SPEED_OF_LIGHT
    from essos.dynamics import Electric_field_zero
    m = PROTON_MASS
    particles = type("P", (), {"mass": m, "charge": 1.602176634e-19})()
    species = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([1e20]), jnp.array([1e3]))
    scale = jnp.array([SPEED_OF_LIGHT, SPEED_OF_LIGHT**2 * m])
    z = jnp.array([xi * v, m * v**2 * (1 - xi**2) / 4.0])
    state = jnp.concatenate([jnp.array([1., 0., 0.]), z / scale])
    return state, scale, (_MuField(), particles, Electric_field_zero(), species, 1.0)


def _enable_x64():
    try:
        from jax import enable_x64
    except ImportError:  # jax < 0.7
        from jax.experimental import enable_x64
    return enable_x64


@pytest.mark.parametrize("xi", [0., .3, 1., -1.])
def test_zero_density_mu_collisions_have_zero_noise_and_collisionless_drift(xi):
    from essos.dynamics import (GuidingCenterCollisionsDiffusionMu,
                                GuidingCenterCollisionsDriftMuIto,
                                GuidingCenterCollisionsDriftMuStratonovich)
    with _enable_x64()():
        state, scale, args = _mu_collision_setup(1e5, xi)
        absent = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]),
                                   jnp.array([0.]), jnp.array([1e3]))
        args = (*args[:3], absent, args[4])
        noise = lambda y: GuidingCenterCollisionsDiffusionMu(0., y, args)
        sigma, tangent = jax.jvp(noise, (state,), (jnp.ones(5),))
        np.testing.assert_array_equal(sigma, np.zeros((5, 5)))
        np.testing.assert_array_equal(tangent, np.zeros((5, 5)))
        batch = jnp.stack([state, state])
        sigma, tangent = jax.jvp(jax.vmap(noise), (batch,), (jnp.ones_like(batch),))
        np.testing.assert_array_equal(sigma, np.zeros((2, 5, 5)))
        np.testing.assert_array_equal(tangent, np.zeros((2, 5, 5)))
        expected = np.array([0., 0., state[3]*scale[0], 0., 0.])
        for drift in (GuidingCenterCollisionsDriftMuIto, GuidingCenterCollisionsDriftMuStratonovich):
            np.testing.assert_allclose(drift(0., state, args), expected, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(jax.vmap(lambda y: drift(0., y, args))(batch),
                                       np.stack([expected, expected]), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("v,xi", [(1e5, 0.0), (1e6, 0.0), (1e5, 0.3), (1e5, 1.0), (1e6, -1.0)])
def test_mu_collision_noise_is_finite_and_matches_the_diffusion_tensor(v, xi):
    """The eigenvectors were 0/0 at xi = 0, and jnp.select returned zero noise
    when rounding put |xi| just above 1."""
    enable_x64 = _enable_x64()
    from essos.dynamics import GuidingCenterCollisionsDiffusionMu, GuidingCenterCollisionsDriftMuStratonovich
    from essos.background_species import nu_D_ab, nu_par_ab
    with enable_x64():
        state, scale, args = _mu_collision_setup(v, xi)
        sigma = GuidingCenterCollisionsDiffusionMu(0., state, args)[3:, 3:] * scale[:, None]
        m, species = args[1].mass, args[3]
        speed = jnp.sqrt((state[3] * scale[0])**2 + 4 * state[4] * scale[1] / m)
        nus = [f(m, args[1].charge, 0, speed, state[:3], species) for f in (nu_par_ab, nu_D_ab)]
        vvec = jnp.array([speed * jnp.sqrt(jnp.maximum(1 - xi**2, 0.)), 0., xi * speed])
        P = jnp.outer(vvec, vvec) / speed**2
        Dv = speed**2 / 2 * (nus[0] * P + nus[1] * (jnp.eye(3) - P))
        J = jnp.array([[0., 0., 1.], [m * vvec[0] / 2.0, 0., 0.]])  # d(vpar, mu)/dv
        D = J @ Dv @ J.T
        np.testing.assert_allclose(sigma @ sigma.T / 2, D, rtol=1e-9, atol=1e-12 * float(jnp.abs(D).max()))
        assert jnp.all(jnp.isfinite(GuidingCenterCollisionsDriftMuStratonovich(0., state, args)))
        # Milstein differentiates the noise; sqrt(mu) must not give an infinite slope at |xi| = 1
        assert jnp.all(jnp.isfinite(jax.jvp(lambda y: GuidingCenterCollisionsDiffusionMu(0., y, args), (state,), (jnp.ones(5),))[1]))


@pytest.mark.parametrize("v,xi", [(1e5, 0.3), (1e6, 0.3), (1e5, 1e-3), (1e6, 0.9)])
def test_mu_collision_stratonovich_correction_matches_noise_derivative(v, xi):
    """Stratonovich minus Ito drift is -1/2 sigma_jk d_j sigma_ik; the hand-coded
    derivatives disagreed with the noise at generic xi."""
    enable_x64 = _enable_x64()
    from essos.dynamics import (GuidingCenterCollisionsDiffusionMu, GuidingCenterCollisionsDriftMuIto,
                                GuidingCenterCollisionsDriftMuStratonovich)
    with enable_x64():
        state, scale, args = _mu_collision_setup(v, xi)
        z = state[3:] * scale

        def sigma(z):
            return GuidingCenterCollisionsDiffusionMu(0., jnp.concatenate([state[:3], z / scale]), args)[3:, 3:] * scale[:, None]
        steps = 1e-4 * jnp.array([v, args[1].mass * v**2 / 4.0])
        dsigma = jnp.stack([(sigma(z + e) - sigma(z - e)) / (2 * e.sum()) for e in jnp.diag(steps)], axis=-1)
        expected = -0.5 * jnp.einsum('jk,ikj->i', sigma(z), dsigma)
        drift = (GuidingCenterCollisionsDriftMuStratonovich(0., state, args)
                 - GuidingCenterCollisionsDriftMuIto(0., state, args))[3:] * scale
        np.testing.assert_allclose(drift, expected, rtol=1e-5, atol=1e-8 * float(jnp.abs(expected).max()))



class _UniformParallelE:
    """E = (0, 0, E0) V/m, parallel to the field of _MuField."""

    def __init__(self, E0):
        self.E0 = E0

    def E_covariant(self, x):
        return jnp.array([0.0, 0.0, 1.0]) * self.E0


def _absent_bath():
    return BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([0.]), jnp.array([1e3]))


@pytest.mark.parametrize("xi", [0.6, 0.0, 1.0, -1.0])
def test_speed_pitch_guiding_center_gains_the_work_of_a_parallel_electric_field(xi):
    """Without collisions, a guiding centre in uniform B with E parallel to B has dv_par/dt = qE/m and constant
    v_perp, so dv/dt = qE xi/m and dxi/dt = qE (1 - xi^2)/(m v), zero at |xi| = 1 (5.2 keV proton,
    v = 1e6 m/s, E = 1 kV/m). Analytic result; tolerance 1e-12 relative."""
    from essos.dynamics import GuidingCenterCollisionsDrift
    q, m, v, E0 = 1.602176634e-19, PROTON_MASS, 1e6, 1e3
    particles = type("P", (), {"mass": m, "charge": q})()
    with _enable_x64()():
        drift = lambda E0, y: GuidingCenterCollisionsDrift(
            0., y, (_MuField(), particles, _UniformParallelE(E0), _absent_bath(), 1.0))
        y = jnp.array([1., 0., 0., v, xi])
        rates = drift(E0, y)
        np.testing.assert_allclose(rates[3], q * E0 * xi / m, rtol=1e-12, atol=1e-12 * q * E0 / m)
        np.testing.assert_allclose(rates[4], q * E0 * (1 - xi**2) / (m * v), rtol=1e-12, atol=1e-12 * q * E0 / (m * v))
        # d(dv/dt)/dE = q xi/m in forward and reverse mode
        tangent = jax.jvp(lambda E: drift(E, y)[3], (E0,), (1.0,))[1]
        np.testing.assert_allclose([tangent, jax.grad(lambda E: drift(E, y)[3])(E0)], q * xi / m, rtol=1e-12,
                                   atol=1e-12 * q / m)


def _circular_tokamak(xyz):
    """B = B0 R0/R phi_hat + B0 r/(q0 R) theta_hat about the circle R = R0, z = 0 (B0 = 2 T, R0 = 1.2 m, q0 = 2).
    R B_theta does not depend on theta, so div B = 0. xyz has shape (n, 3)."""
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    R = jnp.sqrt(x**2 + y**2)
    toroidal = 2.0 * 1.2 / R
    poloidal = 2.0 / (2.0 * R)  # B_theta / r
    B_R, B_z = -poloidal * z, poloidal * (R - 1.2)
    return jnp.stack([(B_R * x - toroidal * y) / R, (B_R * y + toroidal * x) / R, B_z], axis=-1)



def test_speed_pitch_rates_take_their_limit_at_rest():
    """At v = 0 the (v, xi) rates are 0/0. With E parallel to a uniform B, dv/dt -> q E xi/m as v -> 0, the rate at
    1e-6 m/s; the code returns that limit at v = 0 (1e-12 relative), a zero pitch rate, and finite derivatives."""
    from essos.dynamics import _gc_rates_speed_pitch
    q, m, E0, xi = 1.602176634e-19, PROTON_MASS, 1e3, 0.6
    particles = type("P", (), {"mass": m, "charge": q})()
    with _enable_x64()():
        args = (_MuField(), particles, _UniformParallelE(E0), _absent_bath(), 1.0)
        rates = lambda v: _gc_rates_speed_pitch(0., jnp.array([1., 0., 0., v, xi]), args)
        np.testing.assert_allclose(rates(0.)[3], q * E0 * xi / m, rtol=1e-12)
        np.testing.assert_allclose(rates(0.)[3], rates(1e-6)[3], rtol=1e-12)
        assert rates(0.)[4] == 0.0
        assert np.all(np.isfinite(jax.jacfwd(rates)(0.))) and np.all(np.isfinite(jax.jacrev(rates)(0.)))

@pytest.mark.slow
def test_speed_pitch_guiding_center_conserves_kinetic_plus_potential_energy():
    """The collisionless (v, xi) rates are the mu-fixed guiding-centre equations written in speed and pitch, so
    W = m v^2/2 + q Phi is constant (Cary and Brizard 2009). 5 keV protons in a circular tokamak field with
    Phi = 10 kV |x|^2 / m^2, empty bath, Dopri8 at a fixed 1e-8 s step for 1e-6 s, whose truncation
    error at this step is below rounding. Analytic result: W constant; tolerance 1e-12 relative, and 1e-10 for the
    reverse-mode derivative dW/dv0 = m v0."""
    import diffrax
    from essos.constants import ELEMENTARY_CHARGE
    from essos.dynamics import GuidingCenterCollisionsDrift
    from essos.fields import ExternalField
    potential = type("Potential", (_QuadraticPotential,), {"PHI0": 1e4})()
    particles = type("P", (), {"mass": PROTON_MASS, "charge": ELEMENTARY_CHARGE})()
    args = (ExternalField(_circular_tokamak), particles, potential, _absent_bath(), 1.0)
    v0 = float(np.sqrt(2 * 5000 * ELEMENTARY_CHARGE / PROTON_MASS))
    xyz = jnp.array([[1.23, 0.0, 0.0], [1.2, 0.05, 0.02], [1.25, -0.05, 0.0], [1.22, 0.0, -0.03]])
    y0 = jnp.concatenate([xyz, jnp.full((4, 1), v0), jnp.linspace(-0.8, 0.8, 4)[:, None]], axis=1)

    def energy(y):
        return 0.5 * PROTON_MASS * y[..., 3]**2 + ELEMENTARY_CHARGE * potential.PHI0 * jnp.sum(y[..., :3]**2, -1)

    def solve(y):
        saveat = diffrax.SaveAt(ts=jnp.linspace(0, 1e-6, 11))
        return diffrax.diffeqsolve(diffrax.ODETerm(GuidingCenterCollisionsDrift), diffrax.Dopri8(), 0., 1e-6, 1e-8, y,
                                   args=args, saveat=saveat, max_steps=101).ys

    def final_energy(v, y):
        ys = solve(y.at[3].set(v))
        return energy(ys[-1]), ys

    (_, ys), slope = jax.jit(jax.vmap(jax.value_and_grad(final_energy, has_aux=True)))(y0[:, 3], y0)
    work = np.asarray(0.5 * PROTON_MASS * (ys[..., 3]**2 - ys[..., :1, 3]**2))
    total = np.asarray(energy(ys))
    assert np.max(np.abs(work)) > 1e-2 * 0.5 * PROTON_MASS * v0**2  # the kinetic energy does change
    assert np.max(np.abs(total / total[:, :1] - 1)) < 1e-12
    assert np.all(np.abs(np.asarray(ys[..., 4])) <= 1)
    # W(t) = W(0) = m v0^2/2 + q Phi(x0), so dW(t)/dv0 = m v0
    np.testing.assert_allclose(slope, PROTON_MASS * v0, rtol=1e-10)


def _legacy_positive_charge_start(field, xyz, vpar, total_speed, mass, charge, phase):
    """The pre-fix construction, correct for a positive charge and B not along z."""
    b = field.B_contravariant(xyz) / jnp.linalg.norm(field.B_contravariant(xyz))
    p2 = jnp.array([0.0, 0.0, 1.0])
    p3 = -jnp.cross(b, p2)
    p3 /= jnp.linalg.norm(p3)
    q2 = p2 - jnp.dot(b, p2) * b
    q2 /= jnp.linalg.norm(q2)
    q3 = p3 - jnp.dot(b, p3) * b - jnp.dot(q2, p3) * q2
    q3 /= jnp.linalg.norm(q3)
    speed_perp = jnp.sqrt(total_speed**2 - vpar**2)
    rg = mass * speed_perp / (abs(charge) * jnp.linalg.norm(field.B_contravariant(xyz)))
    return xyz + rg * (jnp.sin(phase) * q2 + jnp.cos(phase) * q3)


@pytest.mark.parametrize("charge_sign", [1.0, -1.0])
@pytest.mark.parametrize("direction", [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.3, -0.2, 0.9), (1.0, 0.0, 0.0)])
@pytest.mark.parametrize("phase", [0.0, 1.1, 2.9])
def test_gc_to_fullorbit_recovers_the_guiding_center(charge_sign, direction, phase):
    from essos.dynamics import gc_to_fullorbit

    field = _UniformField(direction)
    mass, charge, total_speed = 6.64e-27, charge_sign * 3.2e-19, 1.3e7
    centers = jnp.asarray([[1.0, 0.2, -0.3], [0.5, -1.0, 0.25]])
    vpar = jnp.asarray([0.4e7, -0.9e7])
    positions, velocities = gc_to_fullorbit(field, centers, vpar, total_speed, mass, charge, phase)
    b = field.vector / jnp.linalg.norm(field.vector)
    omega = charge * jnp.linalg.norm(field.vector) / mass
    implied = positions - jnp.cross(b, velocities) / omega
    assert jnp.all(jnp.isfinite(positions)) and jnp.all(jnp.isfinite(velocities))
    np.testing.assert_allclose(implied, centers, rtol=0, atol=1e-12)
    np.testing.assert_allclose(velocities @ b, vpar, rtol=1e-12)
    np.testing.assert_allclose(jnp.linalg.norm(velocities, axis=1), total_speed, rtol=1e-12)
    if charge_sign > 0 and abs(b[2]) < 0.9:
        legacy = jnp.stack([
            _legacy_positive_charge_start(field, x, v, total_speed, mass, charge, phase)
            for x, v in zip(centers, vpar)
        ])
        np.testing.assert_allclose(positions, legacy, rtol=0, atol=1e-13)


def test_particles_honours_the_full_orbit_phase_argument():
    from essos.dynamics import Particles

    particles = Particles(initial_xyz=jnp.zeros((2, 3)), phase_angle_full_orbit=0.7)
    assert particles.phase_angle_full_orbit == 0.7


class HelicalSlabField:
    """B = (-y, x, pitch): helices of constant radius between walls z = +-1."""

    def __init__(self, pitch):
        self.pitch = pitch

    def B_contravariant(self, xyz):
        return jnp.array([-xyz[1], xyz[0], self.pitch])


def test_connection_length_matches_helical_slab_closed_form():
    pitch, max_length = 0.5, 20.0
    seeds = jnp.array([[1.0, 0.0, 0.2], [0.0, 0.5, -0.6], [12.0, 0.0, 0.0]])
    result = connection_length(HelicalSlabField(pitch), seeds,
                               lambda xyz: 1.0 - xyz[2] ** 2, max_length=max_length)
    r = jnp.hypot(seeds[:, 0], seeds[:, 1])
    speed = jnp.hypot(r, pitch)
    for direction, sign in enumerate((1.0, -1.0)):
        s = (1.0 - sign * seeds[:, 2]) * speed / pitch
        angle = jnp.arctan2(seeds[:, 1], seeds[:, 0]) + sign * s / speed
        expected = jnp.stack([r * jnp.cos(angle), r * jnp.sin(angle),
                              jnp.full_like(r, sign)], axis=1)
        capped = s > max_length
        assert jnp.allclose(result["hit"][:, direction], ~capped)
        assert jnp.allclose(result["lengths"][:, direction],
                            jnp.minimum(s, max_length), rtol=1e-7)
        assert jnp.allclose(result["strike_points"][~capped, direction],
                            expected[~capped], atol=1e-7)
    assert jnp.allclose(result["connection_length"], result["lengths"].sum(axis=1))


def test_connection_length_requires_positive_cap():
    with pytest.raises(ValueError, match="max_length"):
        connection_length(HelicalSlabField(1.0), jnp.zeros((1, 3)), lambda x: 1.0, max_length=0.0)


def test_connection_length_flags_outside_seeds_and_step_exhaustion():
    wall = lambda xyz: 1.0 - xyz[2] ** 2  # noqa: E731
    result = connection_length(HelicalSlabField(0.5), jnp.array([[1.0, 0.0, 1.5]]), wall, max_length=20.0)
    assert jnp.all(result["lengths"] == 0.0) and jnp.all(result["hit"])
    result = connection_length(HelicalSlabField(0.5), jnp.array([[1.0, 0.0, 0.2]]), wall,
                               max_length=20.0, max_steps=3)
    assert jnp.all(jnp.isnan(result["lengths"])) and not jnp.any(result["hit"])


def test_connection_length_on_two_devices_matches_one_device_and_chunks_match_to_the_tolerance(monkeypatch):
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("needs two devices")
    seeds = jnp.array([[1.0, 0.0, 0.2], [0.0, 0.5, -0.6], [12.0, 0.0, 0.0], [0.3, 0.3, 0.1], [1.0, 0.0, 1.5]])
    trace = lambda **kwargs: connection_length(HelicalSlabField(0.5), seeds, lambda xyz: 1.0 - xyz[2] ** 2,  # noqa: E731
                                               max_length=20.0, **kwargs)
    constraints = []
    constrain = jax.lax.with_sharding_constraint
    monkeypatch.setattr(jax.lax, "with_sharding_constraint",
                        lambda x, s: constraints.append((x.shape, s.mesh.devices.tolist(), tuple(s.spec))) or constrain(x, s))
    one = trace(devices=devices[:1])
    # Each seed follows the same steps on either device, so the results differ only by the rounding of the CPU
    # kernels for another batch size: eps |L| = 4e-15 per step for lengths up to max_length = 20, summed over the
    # steps. macOS arm64 gives identical results and Linux x86 with jax 0.10.2 7e-15.
    two = trace(devices=devices[:2])
    for key in ("lengths", "strike_points"):
        np.testing.assert_allclose(two[key], one[key], rtol=0, atol=1e-12)
    # A chunk is a different batch, which can change the accepted steps and the event iterations, so the results agree
    # to the solver tolerance (1e-8) rather than to rounding: 3e-13 in lengths and 5e-12 in strike points with jax
    # 0.12.1 on macOS arm64.
    for kwargs in ({"devices": devices[:2], "chunk_size": 3}, {"devices": devices[:1], "chunk_size": 2}):
        result = trace(**kwargs)
        for key in ("lengths", "strike_points"):
            np.testing.assert_allclose(result[key], one[key], rtol=0, atol=1e-8)
        assert (result["hit"] == one["hit"]).all()
        assert result["lengths"].devices() == {devices[0]}
    assert (two["hit"] == one["hit"]).all() and two["lengths"].devices() == {devices[0]}
    # 5 seeds in chunks of at most 3 over 2 devices: 2 chunks of 4 (3 padded seeds), each chunk over both devices
    assert constraints == [((2, 4, 3), list(devices[:2]), (None, "dev"))]
    with pytest.raises(ValueError, match="chunk_size"):
        trace(chunk_size=0)


def test_connection_length_in_chunks_differentiates_to_the_closed_form():
    # forward length (1 - z) |B| / pitch, so d/dz = -|B| / pitch for seeds that hit the wall
    pitch, seeds = 0.5, jnp.array([[1.0, 0.0, 0.2], [0.0, 0.5, -0.6], [0.3, 0.3, 0.1]])
    loss = lambda z: jnp.sum(connection_length(  # noqa: E731
        HelicalSlabField(pitch), seeds.at[:, 2].set(z), lambda xyz: 1.0 - xyz[2] ** 2, max_length=20.0,
        chunk_size=2)["lengths"][:, 0])
    np.testing.assert_allclose(jax.grad(loss)(seeds[:, 2]), -jnp.hypot(jnp.hypot(seeds[:, 0], seeds[:, 1]), pitch) / pitch,
                               rtol=1e-5)  # the adaptive steps differentiate to about 1e-6


@jax.tree_util.register_pytree_node_class
class PytreeHelicalSlabField(HelicalSlabField):
    def tree_flatten(self):
        return (self.pitch,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


class SlabWall:
    def __init__(self, height):
        self.height = height

    def evaluate_xyz(self, xyz):
        return self.height**2 - xyz[2] ** 2


def test_connection_length_sees_fields_and_walls_changed_in_place():
    seeds = jnp.array([[1.0, 0.0, 0.2], [0.0, 0.5, -0.3]])
    lengths = lambda field, wall: connection_length(field, seeds, wall, max_length=20.0)["lengths"]  # noqa: E731
    expected = lambda pitch, height: (  # noqa: E731
        (height - seeds[:, 2]) * jnp.hypot(jnp.hypot(seeds[:, 0], seeds[:, 1]), pitch) / pitch)
    field, wall = HelicalSlabField(0.5), SlabWall(1.0)
    for pitch, height in ((0.5, 1.0), (0.25, 1.0), (0.25, 0.5)):  # a plain field and wall, compiled on every call
        field.pitch, wall.height = pitch, height
        np.testing.assert_allclose(lengths(field, wall)[:, 0], expected(pitch, height), rtol=1e-7)
    field = PytreeHelicalSlabField(jnp.array(0.5))  # pytree field and closure-free wall: compiled once, pitch traced
    for pitch in (0.5, 0.25):
        field.pitch = jnp.array(pitch)
        np.testing.assert_allclose(lengths(field, lambda xyz: 1.0 - xyz[2] ** 2)[:, 0], expected(pitch, 1.0), rtol=1e-7)


def _summed_lengths(z, chunk):
    seeds = jnp.stack([jnp.linspace(0.2, 1.0, 16), jnp.linspace(1.0, 0.2, 16), z], axis=1)
    return jnp.sum(connection_length(HelicalSlabField(0.5), seeds, lambda xyz: 1.0 - xyz[2] ** 2, max_length=20.0,
                                     chunk_size=chunk)["lengths"])


def test_connection_length_chunks_bound_reverse_mode_memory():
    z = jnp.linspace(-0.5, 0.5, 16)
    temp = lambda chunk: jax.jit(jax.grad(_summed_lengths), static_argnums=1).lower(  # noqa: E731
        z, chunk).compile().memory_analysis().temp_size_in_bytes
    assert temp(2) < temp(None) / 4


def test_connection_length_gradients_in_one_batch_and_in_chunks_agree_to_rounding():
    z = jnp.linspace(-0.5, 0.5, 16)
    grads = [jax.grad(_summed_lengths)(z, chunk) for chunk in (None, 5)]
    # The summed lengths are 2 |B| / pitch for every seed, so the exact gradient is zero and each computed one is the
    # difference of two terms of size |B| / pitch < 2.3. Under grad every call runs on one device, and 16 seeds in
    # one batch or in chunks of 4 differ only in the rounding of the CPU kernels: eps |B| / pitch = 5e-16 per step,
    # summed over the steps. Linux x86 with jax 0.10.2 gives 5e-14 to 1.3e-13 for tolerances 1e-6 to 1e-10;
    # macOS arm64 gives identical gradients.
    np.testing.assert_allclose(grads[1], grads[0], rtol=0, atol=1e-12)


def test_trace_field_lines_in_batches_matches_one_batch():
    seeds = jnp.array([[0.1, 0.0, 0.0], [0.2, 0.1, 0.0], [0.0, 0.3, 0.1]])
    lines = [trace_field_lines(MockField(), seeds, length=1.0, samples=11, progress=False, label=None,
                               particle_batch_size=size).trajectories for size in (None, 2)]
    np.testing.assert_allclose(lines[1], lines[0], rtol=1e-12)


class _UniformCartesianField:
    def __init__(self, direction, magnitude=1.0):
        direction = jnp.asarray(direction, dtype=float)
        self.vector = magnitude * direction / jnp.linalg.norm(direction)

    def B_contravariant(self, xyz):
        return self.vector

    def to_xyz(self, point):
        return point

    def AbsB(self, point):
        return jnp.linalg.norm(self.vector)


def _boris(maxtime, timestep, times_to_trace=None, stopping_criteria=None):
    from essos.dynamics import Particles, Tracing

    field = _UniformCartesianField((0.0, 0.0, 1.0), magnitude=1.0)
    mass, charge = 1.6726e-27, 1.602e-19
    v_par, v_perp = 2.0e5, 3.0e5
    particles = Particles(
        initial_xyz=jnp.zeros((1, 3)), mass=mass, charge=charge,
        initial_xyz_fullorbit=jnp.zeros((1, 3)),
        initial_vxvyvz=jnp.asarray([[v_perp, 0.0, v_par]]),
    )
    tracing = Tracing(
        field=field, particles=particles, model="FullOrbit_Boris", maxtime=maxtime,
        timestep=timestep, times_to_trace=times_to_trace, stopping_criteria=stopping_criteria,
    )
    period = 2 * np.pi * mass / (charge * 1.0)
    return tracing, v_par, v_perp, period


def test_boris_integrates_the_whole_requested_time_span():
    period = 2 * np.pi * 1.6726e-27 / 1.602e-19
    tracing, v_par, v_perp, _ = _boris(maxtime=200 * period, timestep=period / 50, times_to_trace=11)
    trajectory = tracing.trajectories[0]
    assert trajectory.shape[0] == 11
    np.testing.assert_allclose(trajectory[-1, 2], v_par * 200 * period, rtol=1e-10)
    speeds = jnp.linalg.norm(trajectory[:, 3:], axis=1)
    np.testing.assert_allclose(speeds, np.hypot(v_par, v_perp), rtol=1e-12)
    # The perpendicular motion stays on the gyro-circle (diameter 2 rho).
    rho = v_perp * period / (2 * np.pi)
    excursion = jnp.linalg.norm(trajectory[:, :2] - trajectory[:1, :2], axis=1)
    assert float(jnp.max(excursion)) <= 2.0 * rho * (1 + 1e-6)


def test_boris_gyrates_at_the_cyclotron_frequency_in_the_sense_of_the_charge():
    """Uniform B z, proton at v_perp x0: v(t) = v_perp (cos W t, -sin W t), x(t) = rho (sin W t, cos W t - 1) with
    W = q B / m. Read at 7.3 gyro-periods, so that a wrong frequency (charge x2 or x0.5) or rotation sense (charge sign)
    is off by order one. The Boris rotation angle per step is 2 arctan(W dt / 2), a phase lag of (W dt)^3 / 12 per step
    (tan of half the angle is W dt / 2; Birdsall & Langdon, Plasma Physics via Computer Simulation, 1991, ch. 4): 3.8e-3 of v_perp after 1460 steps."""
    from essos.dynamics import Particles, Tracing

    mass, charge, v_perp = 1.6726e-27, 1.602e-19, 3.0e5
    omega = charge / mass
    steps, maxtime = 1460, 7.3 * 2 * np.pi / omega
    particles = Particles(initial_xyz=jnp.zeros((1, 3)), mass=mass, charge=charge, initial_xyz_fullorbit=jnp.zeros((1, 3)),
                          initial_vxvyvz=jnp.asarray([[v_perp, 0.0, 2.0e5]]))
    end = Tracing(field=_UniformCartesianField((0.0, 0.0, 1.0), magnitude=1.0), particles=particles, model="FullOrbit_Boris",
                  maxtime=maxtime, timestep=maxtime / steps, times_to_trace=2).trajectories[0, -1]
    phase, lag = omega * maxtime, steps * (omega * maxtime / steps) ** 3 / 12
    np.testing.assert_allclose(end[3:5], v_perp * np.array([np.cos(phase), -np.sin(phase)]), rtol=0, atol=1.5 * lag * v_perp)
    rho = v_perp / omega
    np.testing.assert_allclose(end[:2], rho * np.array([np.sin(phase), np.cos(phase) - 1]), rtol=0, atol=0.03 * rho)


@pytest.mark.parametrize("detuning", [0.0, 1 / 16, 2.0], ids=["resonant", "detuned", "opposite"])
def test_boris_gains_the_cyclotron_resonant_velocity_of_a_rotating_electric_field(detuning):
    """Proton at rest, B = 1.25 T along z and E = E0 (cos w t, -sin w t, 0) with w = W - D, W = q B / m. The linear
    equation of motion gives v_x + i v_y = (q E0 / m) exp(-i W t) (exp(i D t) - 1) / (i D): a speed q E0 t / m on
    resonance (D = 0) and at most 2 q E0 / (m D) off it. D = 2 W is the field that turns against the ion."""
    from essos.electric_field import ElectricField

    mass, charge, E0, saves, periods = 1.6726e-27, 1.602e-19, 1e3, 27, 20.25
    omega = charge * 1.25 / mass
    D, maxtime = detuning * omega, periods * 2 * np.pi / omega
    wave = ElectricField(time_dependent=True, field=lambda x, t: E0 * jnp.array(
        [jnp.cos((omega - D) * t), -jnp.sin((omega - D) * t), 0.0]))
    particles = Particles(initial_xyz=jnp.zeros((1, 3)), mass=mass, charge=charge, initial_xyz_fullorbit=jnp.zeros((1, 3)),
                          initial_vxvyvz=jnp.zeros((1, 3)))
    t = np.linspace(0, maxtime, saves + 1)
    exact = charge * E0 / mass * np.exp(-1j * omega * t) * (t if D == 0 else (np.exp(1j * D * t) - 1) / (1j * D))

    def error(steps):
        v = np.asarray(Tracing(field=_UniformCartesianField((0.0, 0.0, 1.0), magnitude=1.25), electric_field=wave,
                               particles=particles, model="FullOrbit_Boris", maxtime=maxtime,
                               timestep=maxtime / steps, times_to_trace=saves + 1).trajectories)[0, :, 3:]
        assert np.all(v[:, 2] == 0)
        return np.max(np.abs(v[:, 0] + 1j * v[:, 1] - exact)) / np.max(np.abs(exact))

    coarse, fine = error(120 * saves), error(240 * saves)
    assert fine < 0.01
    assert coarse / fine == pytest.approx(4, rel=0.05)


def test_boris_honours_stopping_criteria_with_an_event_mask():
    period = 2 * np.pi * 1.6726e-27 / 1.602e-19
    ceiling = 0.5 * 2.0e5 * 100 * period

    def below_ceiling(t, y, args, **kwargs):
        return ceiling - y[2]

    tracing, *_ = _boris(maxtime=100 * period, timestep=period / 40, times_to_trace=21,
                         stopping_criteria=below_ceiling)
    trajectory = tracing.trajectories[0]
    assert bool(tracing.boundary_hits[0])
    assert float(jnp.max(trajectory[:, 2])) < ceiling
    np.testing.assert_allclose(trajectory[-1], trajectory[-2], rtol=0, atol=0)


def _edge_tracing(model, s0, times_to_trace, **kwargs):
    from pathlib import Path
    wout = Path(__file__).resolve().parents[1] / "examples" / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    n = 16
    particles = Particles(initial_xyz=jnp.stack([jnp.full(n, s0), jnp.linspace(0, 6, n), jnp.zeros(n)], axis=1),
                          initial_vparallel_over_v=jnp.linspace(-0.9, 0.9, n))
    return Tracing(field=Vmec(str(wout), ntheta=8, nphi=8), model=model, particles=particles, maxtime=1e-5,
                   timestep=1e-8, times_to_trace=times_to_trace, **kwargs)


def test_vmec_losses_are_counted_at_the_lcfs():
    """Orbits born at s = 0.993 used to count as lost at t = 0 (r_max = 0.99)."""
    tracing = _edge_tracing("GuidingCenterAdaptative", 0.993, 50, atol=1e-9, rtol=1e-9)
    assert 0 < tracing.boundary_hits.sum() < 16
    assert tracing.total_particles_lost == tracing.boundary_hits.sum()
    assert jnp.all((tracing.lost_times > 0) == tracing.boundary_hits)


def test_vmec_lost_energies_come_from_the_last_finite_state():
    """With coarse saves the first sample after a loss is infinite, and the lost
    energies and positions used to be read there; now they are the crossing state."""
    species = BackgroundSpecies(number_species=2, mass_array=jnp.array([ELECTRON_MASS / PROTON_MASS, 2.0]),
                                charge_array=jnp.array([-1.0, 1.0]), n_array=jnp.array([1e20, 1e20]),
                                T_array=jnp.array([1e4, 1e4]))
    tracing = _edge_tracing("GuidingCenterCollisionsMuFixed", 0.975, 4, species=species)
    lost = tracing.boundary_hits
    assert lost.any()
    assert jnp.isfinite(tracing.lost_energies).all() and jnp.isfinite(tracing.lost_positions).all()
    assert jnp.allclose(tracing.lost_energies[lost], tracing.particles.energy, rtol=1e-2)
    # The LCFS crossing is root-found, so the lost position is on it.
    assert jnp.allclose(tracing.lost_positions[lost, 0], 1.0, atol=1e-9)


def test_particle_batches_report_completed_particles_and_match_one_batch(capsys, monkeypatch):
    """Batches of 6 (the last one padded) give the orbits, events and losses of one batch."""
    whole = _edge_tracing("GuidingCenterAdaptative", 0.993, 50, atol=1e-9, rtol=1e-9)
    capsys.readouterr()
    monkeypatch.delenv("ESSOS_PROGRESS")
    batched = _edge_tracing("GuidingCenterAdaptative", 0.993, 50, atol=1e-9, rtol=1e-9,
                            particle_batch_size=6)
    progress = capsys.readouterr().err
    assert "Tracing particles" in progress and "16/16" in progress
    # The adaptive steps of a vmapped solve depend on the batch in the last bits.
    both = jnp.isfinite(batched.trajectories) & jnp.isfinite(whole.trajectories)
    assert both[:, :2].all()
    np.testing.assert_allclose(batched.trajectories[both], whole.trajectories[both], rtol=1e-6, atol=1e-7)
    assert jnp.array_equal(batched.boundary_hits, whole.boundary_hits)
    assert np.array_equal(batched.status, whole.status)
    np.testing.assert_allclose(batched.lost_times, whole.lost_times, rtol=1e-6)
    assert jnp.array_equal(batched.loss_fractions, whole.loss_fractions)


@pytest.mark.parametrize("batch_size", [0, -2, 1.5, True])
def test_particle_batch_size_is_validated(batch_size):
    with pytest.raises(ValueError, match="particle_batch_size"):
        Tracing(field=MockField(), model="FieldLineAdaptative", initial_conditions=jnp.array([[1.0, 0.0, 0.0]]),
                maxtime=1.0, timestep=0.01, particle_batch_size=batch_size)


def test_particle_batches_are_bypassed_under_jit():
    def final(y0, batch):
        return Tracing(field=MockField(), model="FieldLineAdaptative", initial_conditions=y0, maxtime=1.0,
                       timestep=0.01, times_to_trace=3, particle_batch_size=batch).trajectories
    y0 = jnp.array([[1.0, 0.0, 0.0], [1.1, 0.0, 0.1], [0.9, 0.1, 0.0]])
    np.testing.assert_allclose(jax.jit(final, static_argnums=1)(y0, 2), final(y0, None), rtol=1e-12)
    np.testing.assert_allclose(final(y0, 2), final(y0, None), rtol=1e-12)


def test_custom_loss_grad_through_adaptive_guiding_center_matches_finite_difference():
    # custom_loss jits its value and gradient, so Tracing.trace sees tracer
    # initial conditions and must not pull them back to the host.
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart
    from essos.losses import custom_loss

    curves = CreateEquallySpacedCurves(n_curves=2, order=1, R=1.0, r=0.4, n_segments=24, nfp=2, stellsym=True)
    coils = Coils(curves=curves, currents=jnp.array([1e6, 1e6]))
    R0 = jnp.linspace(0.95, 1.05, 2)
    particles = Particles(initial_xyz=jnp.array([R0, 0 * R0, 0 * R0]).T)

    def final_position(field, particles):
        tracing = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles,
                          maxtime=1e-7, times_to_trace=4, atol=1e-10, rtol=1e-10)
        xyz = tracing.trajectories[:, -1, :3]
        return jnp.sum(jnp.sqrt(xyz[:, 0]**2 + xyz[:, 1]**2)) + jnp.sum(xyz[:, 2])

    loss = custom_loss(final_position, "field", particles=particles)
    loss.dependencies = {"field": BiotSavart(coils)}
    dofs = loss.starting_dofs

    gradient = loss.grad(dofs)
    direction = jax.random.normal(jax.random.key(0), dofs.shape)
    step = 1e-4 * jnp.linalg.norm(dofs) / jnp.linalg.norm(direction)
    finite_difference = (loss(dofs + step * direction) - loss(dofs - step * direction)) / (2 * step)

    assert jnp.all(jnp.isfinite(gradient))
    np.testing.assert_allclose(gradient @ direction, finite_difference, rtol=1e-6)


def test_vmec_guiding_centers_seeded_on_the_axis_leave_it():
    """Seeds at s = 0 used to stay there: the VMEC Jacobian vanishes on the axis."""
    from essos.constants import PROTON_MASS, ELEMENTARY_CHARGE

    wout = str(Path(__file__).resolve().parents[1] / "examples" / "input_files"
               / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
    vmec = Vmec(wout, ntheta=8, nphi=8)
    particles = Particles(initial_xyz=jnp.array([[0.0, 0.0, 0.3], [0.0, 1.0, 1.0]]),
                          initial_vparallel_over_v=jnp.array([0.9, -0.5]), mass=PROTON_MASS,
                          charge=ELEMENTARY_CHARGE, energy=5e3 * ELEMENTARY_CHARGE)
    tracing = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles,
                      maxtime=2e-5, timestep=1e-8, times_to_trace=5)
    s = tracing.trajectories[:, :, 0]
    assert jnp.all(jnp.isfinite(s)) and jnp.all(s[:, -1] > 1e-8)


def _exterior_tracing(xyz, vpar_over_v, maxtime, model="GuidingCenterAdaptative", wall_gap=0.05, **kwargs):
    """Alphas in the bundled reactor-scale QA; outside, its coils scaled to it (|B| agrees to 0.2% on the LCFS)."""
    from essos.coils import Coils, Curves
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    qa = Coils.from_json(str(Path(WOUT_QA).parent / "ESSOS_biot_savart_LandremanPaulQA.json"))
    coils = Coils(Curves(qa.dofs_curves * 10.127, qa.curves.n_segments, qa.nfp, qa.stellsym),
                  qa.dofs_currents_raw * -19.62 * 10.127)
    options = dict(timestep=1e-9, atol=1e-8, rtol=1e-8) if model == "GuidingCenterAdaptative" else dict(timestep=2e-8)
    options.update(dict(exterior_field=coils, wall=lambda x: vmec.boundary_distance(x) + wall_gap), **kwargs)
    particles = Particles(initial_xyz=jnp.asarray(xyz), initial_vparallel_over_v=jnp.asarray(vpar_over_v))
    return Tracing(field=vmec, model=model, particles=particles, maxtime=maxtime, times_to_trace=40, **options)


# Four orbits that cross the LCFS and strike a wall 5 cm outside it within 3 us.
STRIKING = ([[0.9732, 2.2941, 5.0876], [0.9821, 0.6628, 3.5216], [0.9554, 0.7221, 0.494], [0.9535, 2.7819, 2.1633]],
            [-0.9872, 0.5453, 0.747, -0.8145])


@pytest.mark.slow
def test_wall_given_as_a_gap_or_a_surface():
    from essos.surfaces import SurfaceRZFourier
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    surface = SurfaceRZFourier.from_vmec(vmec, ntheta=64, nphi=128, offset=0.3)
    point = jnp.asarray(surface.gamma[0, 0]) * 1.001
    from essos.dynamics import _wall_function
    walls = [_wall_function(vmec, w) for w in (0.3, surface)]
    assert walls[0](point) == walls[1](point) and abs(walls[0](point)) < 0.05
    assert _wall_function(vmec, None) is None


def test_vmec_lcfs_crossings_are_exact():
    tracing = _edge_tracing("GuidingCenterAdaptative", 0.975, 50, atol=1e-9, rtol=1e-9)
    crossed = jnp.isfinite(tracing.lcfs_times)
    assert crossed.any() and jnp.all(crossed == tracing.boundary_hits)
    assert jnp.all(tracing.status[crossed] == 1) and jnp.all(tracing.status[~crossed] == 0)
    assert jnp.abs(jax.vmap(tracing.field.boundary_distance)(jnp.asarray(tracing.lcfs_positions[crossed]))).max() < 1e-10
    assert jnp.allclose(tracing.lcfs_states[crossed, 0], 1.0, atol=1e-10)
    assert jnp.allclose(tracing.lost_times[crossed], tracing.lcfs_times[crossed])
    assert jnp.all(tracing.lost_times[~crossed] == -1)
    # The saved samples stop at the crossing; the trajectory is not frozen at the last save.
    assert jnp.all(tracing.region[crossed, -1] == -1)


def test_vmec_orbits_continue_outside_and_strike_the_wall_exactly():
    tracing = _exterior_tracing(*STRIKING, maxtime=3e-6)
    struck = tracing.wall_hits
    assert struck.all()
    assert jnp.abs(jax.vmap(tracing.field.boundary_distance)(jnp.asarray(tracing.wall_positions)) + 0.05).max() < 1e-10
    assert jnp.abs(tracing.wall_energies / tracing.particles.energy - 1).max() < 1e-5
    assert jnp.all(tracing.wall_times > tracing.lcfs_times) and jnp.allclose(tracing.lost_times, tracing.wall_times)
    for i in range(4):
        region, inside = tracing.region[i], tracing.region[i] == 0
        assert region[0] == 0 and (region == 1).any() and region[-1] == -1
        assert jnp.isfinite(tracing.trajectories[i][inside]).all() and jnp.isinf(tracing.trajectories[i][~inside]).all()
        assert jnp.isfinite(tracing.trajectories_xyz[i][region >= 0]).all()


@pytest.mark.slow
def test_vmec_orbits_that_come_back_inside_return_to_flux_coordinates():
    xyz, vpar = [[0.9037, 1.2536, 3.6827]], [0.9639]
    tracing = _exterior_tracing(xyz, vpar, maxtime=5e-6)
    assert tracing.returns[0] == 1 and tracing.status[0] == 0
    region = np.asarray(tracing.region[0])
    changes = np.flatnonzero(np.diff(region))
    assert list(region[np.r_[changes[:2], changes[1] + 1]]) == [0, 1, 0]
    # Inside again, the flux-coordinate trajectory resumes with its energy.
    later = region[changes[1] + 1:] == 0
    assert jnp.abs(tracing.energy()[0][changes[1] + 1:][later] / tracing.particles.energy - 1).max() < 1e-5
    capped = _exterior_tracing(xyz, vpar, maxtime=5e-6, max_returns=0)
    assert capped.status[0] == 5 and capped.returns[0] == 0


@pytest.mark.parametrize("model", ["GuidingCenterCollisionsMuFixed", "GuidingCenterCollisions"])
def test_vmec_collisional_orbits_continue_outside(model):
    species = BackgroundSpecies(number_species=2, mass_array=jnp.array([ELECTRON_MASS / PROTON_MASS, 1.0]),
                                charge_array=jnp.array([-1.0, 1.0]), n_array=jnp.array([1e19, 1e19]),
                                T_array=jnp.array([300.0, 300.0]))
    tracing = _exterior_tracing(*STRIKING, maxtime=3e-6, model=model, species=species)
    struck = tracing.wall_hits
    assert struck.any() and not tracing.failed.any()
    assert jnp.all(tracing.wall_times[struck] > tracing.lcfs_times[struck])
    assert jnp.isfinite(tracing.lost_energies[struck]).all()


def test_vmec_non_finite_steps_are_reported():
    """An exterior field that turns non-finite above the midplane stops those orbits as failed."""
    def toroidal(xyz):
        R2 = xyz[:, 0]**2 + xyz[:, 1]**2
        return jnp.where(xyz[:, 2:] > 0.0, jnp.nan, 60.0 * jnp.stack([-xyz[:, 1] / R2, xyz[:, 0] / R2, 0 * R2], 1))

    tracing = _exterior_tracing(*STRIKING, maxtime=3e-6, exterior_field=toroidal, wall=None)
    failed = tracing.failed
    assert failed.any() and jnp.all(tracing.status[failed] == 4)
    assert jnp.all(tracing.failure_times[failed] >= tracing.lcfs_times[failed])
    assert jnp.isinf(tracing.failure_times[~failed]).all()
    # a failed orbit is neither lost nor confined: fractions are over the orbits resolved at each time
    assert tracing.total_particles_unresolved == failed.sum() and jnp.isnan(tracing.lost_times[failed]).all()
    resolved = len(failed) - jnp.sum(tracing.failure_times[:, None] <= tracing.times, axis=0)
    lost = (tracing.lost_times[:, None] >= 0) & (tracing.lost_times[:, None] <= tracing.times)
    assert jnp.allclose(tracing.loss_fractions, jnp.sum(lost, axis=0) / resolved, equal_nan=True)


def test_vmec_wall_already_crossed_at_the_exit_point_is_a_hit_at_the_exit_time():
    tracing = _exterior_tracing(*STRIKING, maxtime=3e-6, wall_gap=-1e-3)
    assert tracing.wall_hits.all() and jnp.allclose(tracing.wall_times, tracing.lcfs_times, rtol=1e-12)


def _toroidal_source(xyz, params):
    R2 = xyz[:, 0]**2 + xyz[:, 1]**2
    return jnp.stack([-params[0] * xyz[:, 1] / R2, params[0] * xyz[:, 0] / R2, params[1] + 0 * R2], 1)


@pytest.mark.slow
def test_vmec_wall_trace_differentiates_in_both_modes_with_respect_to_launch_and_field_parameters():
    """A strike, an orbit that re-enters twice and one that never leaves: jax.jvp, jax.grad and jit agree with finite differences."""
    import diffrax
    from essos.fields import ExternalField
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    finite = lambda x: jnp.sum(jnp.where(jnp.isfinite(x), x, 0.0))

    def objective(s, params, adjoint=None):
        xyz = jnp.stack([s, jnp.array([2.2941, 0.6628, 1.0]), jnp.array([5.0876, 3.5216, 1.0])], 1)
        particles = Particles(initial_xyz=xyz, initial_vparallel_over_v=jnp.array([-0.9872, 0.5453, 0.3]))
        tracing = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=3e-6, timestep=1e-9,
                          times_to_trace=4, atol=1e-8, rtol=1e-8, exterior_field=ExternalField(_toroidal_source, params),
                          wall=0.05, max_returns=2, adjoint=adjoint)
        return 1e6 * (finite(tracing.wall_times) + finite(tracing.lcfs_times)) + finite(tracing.wall_positions[:, 2])

    s, params = jnp.array([0.9732, 0.9821, 0.5]), jnp.array([60.0, 0.5])
    ds, dparams = jnp.array([1.0, -0.5, 0.3]) * 1e-4, jnp.array([1.0, 0.05])
    tracing = Tracing(field=vmec, model="GuidingCenterAdaptative", maxtime=3e-6, timestep=1e-9, times_to_trace=4, atol=1e-8,
                      rtol=1e-8, exterior_field=ExternalField(_toroidal_source, params), wall=0.05, max_returns=2,
                      particles=Particles(initial_xyz=jnp.array([[0.9732, 2.2941, 5.0876], [0.9821, 0.6628, 3.5216], [0.5, 1.0, 1.0]]),
                                          initial_vparallel_over_v=jnp.array([-0.9872, 0.5453, 0.3])))
    assert list(tracing.status) == [5, 3, 0] and list(tracing.returns) == [2, 0, 0]
    h = 0.1
    finite_difference = (objective(s + h * ds, params + h * dparams) - objective(s - h * ds, params - h * dparams)) / (2 * h)
    forward = jax.jvp(lambda s, p: objective(s, p, diffrax.ForwardMode()), (s, params), (ds, dparams))[1]
    np.testing.assert_allclose(forward, finite_difference, rtol=1e-3)
    grad_s, grad_p = jax.jit(jax.grad(objective, (0, 1)))(s, params)
    assert jnp.isfinite(grad_s).all() and jnp.isfinite(grad_p).all() and grad_s[2] == 0.0
    np.testing.assert_allclose(grad_s @ ds + grad_p @ dparams, forward, rtol=1e-5)


@pytest.mark.slow
def test_vmec_launch_derivative_of_the_exit_time_is_dual_in_both_modes_for_an_orbit_crossing_radial_nodes():
    """The orbit starts inside the last two half-grid nodes of the radial interpolation and crosses them on its way out: with
    a second derivative that jumps there, the forward and reverse programs take different steps and disagree at 1e-8."""
    import diffrax
    from essos.constants import ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    assert 0.97 < 0.9786 < float(vmec.s_half_grid[-1]) < 0.99

    def exit_time(eps, adjoint=None):
        particles = Particles(initial_xyz=jnp.array([[0.9786 + 1e-3 * eps, 2.3925, 5.5137]]), initial_vparallel_over_v=jnp.array([0.1781]),
                              mass=PROTON_MASS, charge=ELEMENTARY_CHARGE, energy=1e6 * ONE_EV)
        return Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=3.3e-6, timestep=1e-9, times_to_trace=2,
                       atol=1e-8, rtol=1e-8, adjoint=adjoint).lcfs_times[0]

    forward = jax.jvp(lambda eps: exit_time(eps, diffrax.ForwardMode()), (0.0,), (1.0,))[1]
    reverse = jax.grad(exit_time)(0.0)
    central = lambda h: (exit_time(h) - exit_time(-h)) / (2 * h)
    np.testing.assert_allclose(forward, (4 * central(0.5) - central(1.0)) / 3, rtol=1e-6)
    np.testing.assert_allclose(reverse, forward, rtol=1e-9)


@pytest.mark.slow
def test_vmec_non_finite_exterior_field_has_a_finite_masked_gradient_in_both_modes():
    """Orbits stopped by a non-finite exterior field contribute exactly zero to the gradient, as in forward mode."""
    import diffrax
    from essos.fields import ExternalField
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    above = lambda xyz, params: _toroidal_source(xyz, params) * jnp.where(xyz[:, 2:] > 0.0, jnp.nan, 1.0)

    def objective(params, adjoint=None):
        particles = Particles(initial_xyz=jnp.asarray(STRIKING[0]), initial_vparallel_over_v=jnp.asarray(STRIKING[1]))
        tracing = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=3e-6, timestep=1e-9,
                          times_to_trace=4, atol=1e-8, rtol=1e-8, exterior_field=ExternalField(above, params), wall=0.05,
                          adjoint=adjoint)
        assert tracing.failed.any() and not tracing.failed.all()
        return 1e6 * jnp.sum(jnp.where(jnp.isfinite(tracing.wall_times), tracing.wall_times, 0.0))

    params = jnp.array([60.0, 0.5])
    reverse = jax.grad(objective)(params)
    forward = jax.jvp(lambda p: objective(p, diffrax.ForwardMode()), (params,), (jnp.array([0.0, 1.0]),))[1]
    assert jnp.isfinite(reverse).all()
    np.testing.assert_allclose(reverse[1], forward, rtol=1e-5)


@pytest.mark.slow
def test_vmec_wall_trace_gradient_with_respect_to_the_surface_is_finite_in_reverse_mode():
    """Saves of orbits that are not in a segment must not put NaN partials into the VMEC coefficient gradients."""
    import diffrax
    from essos.dynamics import _wall_function
    from essos.fields import ExternalField, VMEC_WOUT_ARRAYS
    if tuple(map(int, diffrax.__version__.split(".")[:3])) < (0, 7, 1):
        pytest.skip("diffrax 0.7.0 (the last for Python 3.10) cannot differentiate its checkpointed loop through traced field coefficients")
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    arrays = {name: getattr(vmec, name) for name in VMEC_WOUT_ARRAYS}
    wall = _wall_function(vmec, 0.05)  # a wall is built from concrete fields

    def objective(scale):
        rows = jnp.ones(vmec.ns).at[-1].set(scale)[:, None]
        field = Vmec.from_arrays(nfp=vmec.nfp, ns=vmec.ns, ntheta=8, nphi=8,
                                 **{**arrays, 'rmnc': arrays['rmnc'] * rows, 'zmns': arrays['zmns'] * rows})
        particles = Particles(initial_xyz=jnp.array([[0.9732, 2.2941, 5.0876], [0.5, 1.0, 1.0]]),
                              initial_vparallel_over_v=jnp.array([-0.9872, 0.3]))
        tracing = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles, maxtime=1e-6, timestep=1e-9,
                          times_to_trace=4, atol=1e-8, rtol=1e-8, exterior_field=ExternalField(_toroidal_source, jnp.array([60.0, 0.5])),
                          wall=wall, max_returns=1)
        return jnp.sum(jnp.where(jnp.isfinite(tracing.trajectories_xyz), tracing.trajectories_xyz, 0.0))

    assert jnp.isfinite(jax.grad(objective)(1.0))


@pytest.mark.slow
def test_vmec_lcfs_crossing_time_gradient_stays_finite_near_a_grazing_orbit():
    """Trapped protons whose radial excursion just reaches the LCFS (pitch 0.0757233) cross, graze or stay inside.
    Regression values: the pitch is 1.3e-4 above the critical pitch found by bisection, 0.0756919 (the same offset
    as before the field became consistent), and 2.310564e-5 s is the crossing time traced with it.

    Every pitch from -1e-6 up crosses, at the time the orbit reaches the surface whatever the margin (a shallow excursion
    through the LCFS inside one step is not skipped); the gradients are finite."""
    from essos.constants import ELEMENTARY_CHARGE
    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    pitch = jnp.concatenate([jnp.zeros(1), 0.0757233 + jnp.array([-1e-6, 1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 0.2])])

    def crossing_times(s):
        xyz = jnp.stack([s, jnp.full_like(s, 0.3), jnp.full_like(s, 0.2)], 1)
        particles = Particles(initial_xyz=xyz, initial_vparallel_over_v=pitch, mass=PROTON_MASS, charge=ELEMENTARY_CHARGE,
                              energy=1e6 * ELEMENTARY_CHARGE)
        return Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=1e-4, timestep=1e-9,
                       times_to_trace=3, atol=1e-10, rtol=1e-10).lcfs_times

    objective = lambda s: jnp.sum(jnp.where(jnp.isfinite(t := crossing_times(s)), t, 0.0))
    s = jnp.full(8, 0.9)
    times, gradient = crossing_times(s), jax.grad(objective)(s)
    assert jnp.isinf(times[0]) and jnp.isfinite(times[1:]).all() and jnp.isfinite(gradient).all()
    np.testing.assert_allclose(times[2:4], 2.310564e-5, rtol=1e-5)
    h = jnp.zeros(8).at[-1].set(1e-6)
    np.testing.assert_allclose(gradient[-1], (objective(s + h) - objective(s - h)) / 2e-6, rtol=1e-4)


def test_exterior_arguments_are_validated():
    particles = Particles(initial_xyz=jnp.array([[0.5, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="exterior_field"):
        Tracing(field=MockField(), model="GuidingCenter", particles=particles, exterior_field=MockField())
    with pytest.raises(ValueError, match="wall needs"):
        Tracing(field=Vmec(WOUT_QA, ntheta=8, nphi=8), model="GuidingCenter", particles=particles, wall=lambda x: 1.0)


def test_guiding_center_mu_matches_guiding_center():
    from essos.dynamics import GuidingCenterMu
    from essos.electric_field import Electric_field_zero

    field, particles = MockField(), Particles(jnp.array([[1.0, 0.0, 0.0]]))
    y = jnp.array([1.0, 0.2, 0.1, 3e6])
    mu = (particles.energy - 0.5 * particles.mass * y[3]**2) / field.AbsB(y[:3])
    args = (field, particles, Electric_field_zero())
    assert jnp.allclose(GuidingCenterMu(0.0, jnp.append(y, mu), args)[:4], GuidingCenter(0.0, y, args))
    assert GuidingCenterMu(0.0, jnp.append(y, mu), args)[4] == 0.0


def test_full_orbit_collision_noise_is_parallel_plus_perpendicular():
    """Velocity noise amplitude sqrt(2 D_par) v v^T/v^2 + sqrt(2 D_perp) (I - v v^T/v^2)."""
    from essos.dynamics import LorentzCollisionsDiffusion
    from essos.background_species import nu_D_ab, nu_par_ab
    field = _UniformField((0., 0., 1.), magnitude=1.)
    particles = Particles([[1., 0., 0.]], [.5], field=field)
    species = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([1e20]), jnp.array([1e3]))
    v = jnp.array([3e6, -1e6, 2e6])
    block = LorentzCollisionsDiffusion(0., jnp.concatenate([jnp.ones(3), v]), (field, particles, species))[3:, 3:]
    m, q, speed = particles.mass, particles.charge, jnp.linalg.norm(v)
    nu_D = nu_D_ab(m, q, 0, speed, jnp.ones(3), species)
    nu_par = nu_par_ab(m, q, 0, speed, jnp.ones(3), species)
    P = jnp.outer(v, v) / speed**2
    np.testing.assert_allclose(block, speed * (jnp.sqrt(nu_par) * P + jnp.sqrt(nu_D) * (jnp.eye(3) - P)), rtol=1e-12)


@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
def test_collisional_guiding_center_launch_energy_and_v_perp(model):
    species = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([1e18]), jnp.array([1e3]))
    particles = _near_axis_particles()
    trace = Tracing(field=Vmec(WOUT_QA, ntheta=8, nphi=8), model=model, particles=particles,
                    maxtime=1e-9, timestep=1e-10, times_to_trace=2, species=species)
    np.testing.assert_allclose(trace.v_perp()[:, 0], particles.initial_vperpendicular, rtol=1e-10)
    np.testing.assert_allclose(trace.energy()[:, 0], particles.energy, rtol=1e-10)


def test_mu_collision_models_accept_coils_as_the_field(monkeypatch):
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.constants import SPEED_OF_LIGHT
    from essos.fields import BiotSavart
    coils = Coils(CreateEquallySpacedCurves(1, 1, 1.0, 0.4, 8, 1, False), [1e6])
    species = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([1e18]), jnp.array([1e3]))
    particles = Particles([[1.05, 0., 0.]], [.5])
    monkeypatch.setattr(Tracing, "_trace", lambda self: (
        jnp.zeros((1, 2, 5)), jnp.array([False]), self.times[-1:],
        jnp.zeros((1, 5)), jnp.array([False]),
    ))  # only the setup is tested
    trace = Tracing(field=coils, model="GuidingCenterCollisionsMuFixed", particles=particles,
                    maxtime=1e-9, timestep=1e-10, times_to_trace=2, species=species)
    B = BiotSavart(coils).AbsB(particles.initial_xyz[0])
    mu = particles.initial_vperpendicular[0]**2 / (2 * B * SPEED_OF_LIGHT**2)
    np.testing.assert_allclose(trace.initial_conditions[0, 4], mu, rtol=1e-6)


def test_collision_losses_between_saves_report_the_crossing_state():
    """Saves after a stop are infinite; the energy and position of a loss are those of the root-found crossing."""
    from essos.coils import Coils, CreateEquallySpacedCurves
    coils = Coils(CreateEquallySpacedCurves(1, 1, 1.0, 0.4, 8, 1, False), [1e6])
    species = BackgroundSpecies(1, jnp.array([1.]), jnp.array([1.]), jnp.array([1e18]), jnp.array([1e3]))
    particles = Particles([[1.05, 0., 0.], [1.05, 0., 0.]], [.9, -.9])

    class Slab:  # |y| < 0.02
        def evaluate_xyz(self, xyz):
            return 0.02 - jnp.abs(xyz[1])

    trace = Tracing(field=coils, model="GuidingCenterCollisionsMuFixed", particles=particles, maxtime=4e-9,
                    timestep=1e-10, times_to_trace=2, species=species, progress=False,
                    condition=lambda t, y, args, **kwargs: Slab().evaluate_xyz(y[:3]))
    fractions, count, times, energies, positions = trace.loss_fraction(Slab())
    assert int(count) == 2 and jnp.all((times > 0) & (times < trace.times[1]))
    np.testing.assert_allclose(jnp.abs(positions[:, 1]), 0.02, atol=1e-9)
    np.testing.assert_allclose(energies, particles.energy, rtol=1e-2)  # 1 keV background, a few ns


def test_loss_fraction_of_analytic_gyro_orbits():
    """Gyro-orbits of radius rho about guiding centres at distance d are lost
    iff d + rho > R, at the first sample where the orbit crosses R."""
    class Sphere:
        evaluate_xyz = staticmethod(lambda xyz: 1.0 - jnp.linalg.norm(xyz))
    rho, d = 0.1, jnp.array([0.0, 0.5, 0.85, 1.5])
    times = jnp.linspace(0.0, 2.0 * jnp.pi, 65)
    xyz = d[:, None, None] * jnp.array([1.0, 0.0, 0.0]) + rho * jnp.stack(
        (jnp.cos(times), jnp.sin(times), 0.0 * times), axis=-1)
    tracing = Tracing.__new__(Tracing)
    tracing.times, tracing.trajectories, tracing.model = times, xyz, "Lorentz"
    tracing.failed, tracing.failure_times = jnp.zeros(4, bool), jnp.full(4, jnp.inf)

    fractions, n_lost, lost_times = tracing.loss_fraction(Sphere())
    # d=0.85 only reaches 0.95 < 1 and stays confined; d=1.5 starts outside
    assert n_lost == 1 and fractions[0] == 0.25 and fractions[-1] == 0.25
    assert jnp.array_equal(lost_times, jnp.array([-1.0, -1.0, -1.0, 0.0]))
    assert tracing.loss_fraction(r_max=0.9)[1] == 2  # x >= 0.9 also by d=0.85


def test_tracings_with_the_same_shapes_share_one_compiled_solve():
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart
    from essos.constants import ONE_EV
    from essos.dynamics import _compiled_solver

    def trace(currents, shift):
        coils = Coils(curves=CreateEquallySpacedCurves(n_curves=2, order=2, R=1.0, r=0.4, nfp=2, stellsym=True), currents=currents)
        particles = Particles(initial_xyz=jnp.array([[1.1 + shift, 0., 0.], [1.2 + shift, 0., 0.]]), energy=1e3 * ONE_EV)
        return Tracing(field=BiotSavart(coils), model='GuidingCenter', particles=particles, maxtime=1e-6, timestep=1e-8,
                       times_to_trace=10, progress=False).trajectories

    _compiled_solver.cache_clear()
    first, second = trace([1e6, 2e6], 0.), trace([2e6, 1e6], 0.01)
    info = _compiled_solver.cache_info()
    assert (info.misses, info.hits) == (1, 1)
    _compiled_solver.cache_clear()
    np.testing.assert_array_equal(second, trace([2e6, 1e6], 0.01))  # a fresh compilation gives the same orbits
    assert not np.allclose(first, second)


def test_vmec_tracings_share_one_compiled_solve():
    from essos.dynamics import _compiled_solver
    from essos.fields import VMEC_WOUT_ARRAYS

    vmec = Vmec(WOUT_QA, ntheta=8, nphi=8)
    scaled = Vmec.from_arrays(vmec.nfp, vmec.ns, *(getattr(vmec, n) * (1.1 if n in ('bsupumnc', 'bsupvmnc') else 1)
                                                   for n in VMEC_WOUT_ARRAYS), ntheta=8, nphi=8)  # same shapes, 10% stronger |B|
    compiles = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda event, duration, **kw: compiles.append(event) if event.endswith('backend_compile_duration') else None)

    def trace(field):
        return Tracing(field=field, model="GuidingCenterAdaptative", particles=_near_axis_particles(), maxtime=1e-7,
                       timestep=1e-9, times_to_trace=5, progress=False).trajectories

    _compiled_solver.cache_clear()
    first = trace(vmec)
    n = len(compiles)
    again = trace(vmec)
    assert len(compiles) == n  # no compilation after the first
    other = trace(scaled)
    info = _compiled_solver.cache_info()
    assert (info.misses, info.hits) == (1, 2)
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


def test_implicit_solver_guiding_center_trace():
    """Kvaerno5 (implicit) guiding-centre trace in a coil field; lineax 0.0.8 failed to trace its Newton solve."""
    import diffrax
    from essos.coils import Coils
    from essos.constants import ONE_EV
    from essos.fields import BiotSavart
    coils = Coils.from_json(str(Path(__file__).parent.parent / "examples" / "input_files" / "ESSOS_biot_savart_LandremanPaulQA.json"))
    field = BiotSavart(coils)
    particles = Particles(initial_xyz=jnp.array([[1.23, 0, 0]]), mass=PROTON_MASS, energy=5000 * ONE_EV,
                          initial_vparallel_over_v=[0.8], field=field)
    tracing = Tracing(field=field, model='GuidingCenterAdaptative', particles=particles, maxtime=1e-7,
                      timestep=5e-8, times_to_trace=2, atol=1e-4, rtol=1e-4, solver=diffrax.Kvaerno5())
    assert tracing.trajectories.shape == (1, 2, 4)
    assert jnp.isfinite(tracing.trajectories).all()


@pytest.mark.parametrize("boundary", [True, False])
def test_loss_fraction_counts_particles_stopped_at_the_boundary(boundary):
    # Unit-speed lines along x from x0 reach the wall x = 1.5 at t = 1.5 - x0: two of five before t = 1.
    class Plane:
        def evaluate_xyz(self, xyz):
            return 1.5 - xyz[0]

    tracing = Tracing(
        field=MockField(), model="FieldLineAdaptative",
        initial_conditions=jnp.array([[x0, 0.0, 0.0] for x0 in (0.0, 0.2, 0.4, 0.67, 0.93)]),
        maxtime=1.0, timestep=0.01, times_to_trace=11,
        stopping_criteria=LevelsetStoppingCriterion(Plane()))
    fractions, lost, times = tracing.loss_fraction(Plane() if boundary else None, r_max=1.5)
    assert tracing.boundary_hits.tolist() == [False, False, False, True, True]
    assert float(fractions[-1]) == pytest.approx(0.4) and float(lost) == pytest.approx(2.0)
    assert float(fractions[-1]) == pytest.approx(float(jnp.mean(tracing.boundary_hits)))
    # The loss time is the crossing, not the next save at 0.9 and 0.6, and it differentiates.
    assert times.tolist() == pytest.approx([-1, -1, -1, 0.83, 0.57], abs=1e-9)
    if boundary:
        lost_time = lambda x0: Tracing(
            field=MockField(), model="FieldLineAdaptative", initial_conditions=jnp.array([[x0, 0., 0.]]),
            maxtime=1.0, timestep=0.01, times_to_trace=11, stopping_criteria=LevelsetStoppingCriterion(Plane()),
        ).loss_fraction(Plane())[2][0]
        assert float(jax.grad(lost_time)(0.93)) == pytest.approx(-1.0)


def test_loss_fraction_distinguishes_wall_stop_failure_and_completed_trace():
    class Plane:
        def evaluate_xyz(self, xyz):
            return 1.5 - xyz[0]

    class FailingField(MockField):
        def B_contravariant(self, point):
            speed = jnp.where((point[2] > 0.5) & (point[0] > 0.25), jnp.nan, 1.0)
            return jnp.array([speed, 0., 0.])

    plane = Plane()
    criteria = (
        LevelsetStoppingCriterion(plane),
        # A boolean criterion is checked at step ends only, so it fires at the end of the first step: with t >= 0.2
        # a single step from before 0.2 to past the wall at 0.57 (on GPU at rtol 1e-8) ended the orbit at the wall.
        lambda t, y, args, **kwargs: (y[1] > 0.5) & (t > 0.),
    )

    @jax.jit
    def trace(starts):
        tracing = Tracing(
            field=FailingField(), model="FieldLineAdaptative", initial_conditions=starts,
            maxtime=1., timestep=0.01, times_to_trace=11, stopping_criteria=criteria,
            max_steps=80,
        )
        return (*tracing.loss_fraction(plane), tracing.stopped, tracing.failed,
                tracing.total_particles_unresolved, tracing.failure_times)

    fractions, count, times, stopped, failed, unresolved, failure_times = trace(jnp.array([
        [0.93, 0., 0.],  # physical wall
        [0.93, 1., 0.],  # user stop before reaching the same wall
        [0., 0., 1.],    # non-finite integration
        [0., 0., 0.],    # completed without crossing
    ]))
    assert stopped.tolist() == [True, True, False, False]
    assert failed.tolist() == [False, False, True, False]
    assert int(unresolved) == 1
    assert 0. < failure_times[2] < 1.
    assert np.isinf(np.asarray(failure_times)[[0, 1, 3]]).all()
    np.testing.assert_allclose(times, [0.57, -1., np.nan, -1.], equal_nan=True)
    # The failed orbit leaves the count of resolved orbits at its failure time.
    assert float(count) == 1. and float(fractions[-1]) == pytest.approx(1 / 3) and float(fractions[0]) == 0.


def test_lost_orbit_that_then_fails_is_lost_and_not_unresolved():
    """A stop 0.1 m beyond the boundary leaves a band where the field is non-finite: the orbit that reaches it has
    crossed the boundary first, so it is lost at the crossing time (as in SIMPLE's times_lost) and not unresolved."""
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart

    class Field(BiotSavart):  # unit B along +x; non-finite in two places
        def B_contravariant(self, point):
            band = (boundary.evaluate_xyz(point) < -0.05) & (point[1] < 0.5)  # outside the boundary, away from orbit C
            window = (jnp.abs(point[0] - 1.055) < 0.005) & (point[2] > 0.05)  # inside the boundary, orbit B only
            return jnp.where(band | window, jnp.nan, 1.0) * jnp.array([1., 0., 0.])

    jax.tree_util.register_pytree_node(Field, lambda f: ((f.coils,), None), lambda _, c: Field(*c))
    surface = SurfaceRZFourier(rc=jnp.array([1.0, 0.2]), zs=jnp.array([0.0, 0.2]), nfp=1, mpol=1, ntor=0,
                               ntheta=16, nphi=16, close=False)
    boundary = SurfaceClassifier(surface, h=0.05, padding=0.4)
    coils = Coils(CreateEquallySpacedCurves(n_curves=1, order=1, R=1., r=0.3, n_segments=8, nfp=1, stellsym=False), [1.])
    # A crosses the boundary at x = 1.2 and fails in the band; B fails before reaching it; C is lost cleanly
    start = jnp.array([[1.0, 0., 0.], [1.0, 0., 0.1], [0.6, 0.8, 0.]])
    tracing = Tracing(field=Field(coils), model="FieldLineAdaptative", initial_conditions=start, maxtime=0.4,
                      timestep=0.01, times_to_trace=21, boundary=boundary, rtol=1e-6,
                      stopping_criteria=LevelsetStoppingCriterion(boundary, maximum_distance=0.1))
    lost_times = np.asarray(tracing.lost_times)
    assert tracing.failed.tolist() == [False, True, False] and int(tracing.total_particles_unresolved) == 1
    assert int(tracing.total_particles_lost) == 2 and np.isnan(lost_times[1])
    np.testing.assert_allclose(lost_times[[0, 2]], [0.2, 0.2942], atol=2e-2)
    failure = np.asarray(tracing.failure_times)
    assert 0. < failure[1] < 0.2 and np.isinf(failure[[0, 2]]).all()
    # the fractions are over the orbits resolved at each time: B leaves the count when it fails
    expected = jnp.sum((tracing.lost_times[:, None] >= 0) & (tracing.lost_times[:, None] <= tracing.times), axis=0) \
        / (3 - jnp.sum(tracing.failure_times[:, None] <= tracing.times, axis=0))
    np.testing.assert_allclose(tracing.loss_fractions, expected)
    assert float(tracing.loss_fractions[-1]) == 1.0


@pytest.mark.parametrize("external", [False, True])
def test_orbit_stopped_by_the_boundary_is_lost_when_the_crossing_root_find_does_not_converge(external):
    """Newton cycles on sign(d) sqrt|d| (the kinks of an interpolated signed distance do the same): the solve ends with
    nonlinear_max_steps_reached inside the step that crosses the boundary. The orbit has reached it, so it is lost at
    that time and not failed. 39 of 128 alphas born at s = 0.8 in fitted coils ended like this."""
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart

    class Field(BiotSavart):  # unit B along +x
        def B_contravariant(self, point):
            return jnp.array([1., 0., 0.])

    class Kinked(SurfaceClassifier):  # the boundary is the plane x = 1.2
        def __init__(self):
            pass

        def evaluate_xyz(self, xyz):
            d = 1.2 - xyz[0]
            return jnp.sign(d) * jnp.sqrt(jnp.abs(d))

    jax.tree_util.register_pytree_node(Field, lambda f: ((f.coils,), None), lambda _, c: Field(*c))
    coils = Coils(CreateEquallySpacedCurves(n_curves=1, order=1, R=1., r=0.3, n_segments=8, nfp=1, stellsym=False), [1.])
    from essos.fields import ExternalField

    boundary = Kinked()
    field = ExternalField(lambda xyz: jnp.broadcast_to(jnp.array([1., 0., 0.]), xyz.shape)) if external else Field(coils)
    tracing = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=jnp.array([[1., 0., 0.], [0., 0., 0.]]),
                      maxtime=0.4, timestep=0.01, times_to_trace=21, boundary=boundary, rtol=1e-6)
    assert tracing.stopped.tolist() == [True, False] and tracing.failed.tolist() == [False, False]
    assert int(tracing.total_particles_lost) == 1 and int(tracing.total_particles_unresolved) == 0
    assert float(tracing.lost_times[0]) == pytest.approx(0.2, abs=0.05) and float(tracing.lost_times[1]) == -1.
    assert float(tracing.loss_fractions[-1]) == 0.5


def test_loss_fraction_of_boris_wall_uses_event_state():
    period = 2 * np.pi * 1.6726e-27 / 1.602e-19
    ceiling = 0.5 * 2.0e5 * 100 * period

    class Plane:
        def evaluate_xyz(self, xyz):
            return ceiling - xyz[2]

    plane = Plane()
    tracing, *_ = _boris(
        maxtime=100 * period, timestep=period / 40, times_to_trace=21,
        stopping_criteria=LevelsetStoppingCriterion(plane),
    )
    assert float(tracing.trajectories[0, -1, 2]) < ceiling
    assert bool(tracing.stopped[0]) and not bool(tracing.failed[0])
    fractions, count, times = tracing.loss_fraction(plane)
    assert float(fractions[-1]) == float(count) == 1.
    assert float(times[0]) > 0.


def test_electric_field_exb_drift_energy_conservation_and_grad():
    """ElectricField(potential=...) and ElectricField(field=...) give exact E x B / B^2 drift across
    FullOrbit_Boris, FullOrbitAdaptative, and GuidingCenterAdaptative, conserve 1/2 m v^2 + q Phi,
    and differentiate with respect to potential parameters."""
    from essos.constants import ELEMENTARY_CHARGE
    from essos.electric_field import ElectricField

    B0, E0 = 2.0, 4.0e3  # v_ExB = (E_y * B_z) / B_z^2 = 2000 m/s along +x
    field = _MuField()
    field.to_xyz = lambda x: x
    field.B = field.B_contravariant
    ef_vec = ElectricField(field=jnp.array([0.0, E0, 0.0]))
    ef_pot = ElectricField(potential=lambda x, p: -p[0] * x[1], params=jnp.array([E0]))
    np.testing.assert_allclose(ef_vec.E(jnp.zeros(3)), ef_pot.E(jnp.zeros(3)), rtol=1e-13)
    with pytest.raises(ValueError, match="Specify exactly one"):
        ElectricField()
    with pytest.raises(ValueError, match="own params"):
        ElectricField(field=[0.0, 0.0, 100.0], params=jnp.array([5.0, 6.0, 7.0]))
    with pytest.raises(ValueError, match="positional arguments"):
        ElectricField(field=lambda x, time=0.0: jnp.array([time, 1.0, 0.0]))
    ramped = ElectricField(field=lambda x, t, p: jnp.array([p * t, 0.0, 0.0]), params=3.0, time_dependent=True)
    np.testing.assert_allclose(ramped.E(jnp.zeros(3), 2.0), [6.0, 0.0, 0.0])

    particles = Particles(
        initial_xyz=jnp.zeros((1, 3)),
        initial_xyz_fullorbit=jnp.zeros((1, 3)),
        initial_vxvyvz=jnp.array([[2.0e3, 0.0, 5.0e3]]),
        initial_vparallel_over_v=jnp.array([1.0]),
        mass=PROTON_MASS,
        charge=ELEMENTARY_CHARGE,
        energy=0.5 * PROTON_MASS * 5.0e3**2,
    )
    period = 2.0 * np.pi * PROTON_MASS / (ELEMENTARY_CHARGE * B0)
    tmax = 10.0 * period
    boris = Tracing(field=field, electric_field=ef_pot, particles=particles, model="FullOrbit_Boris",
                    maxtime=tmax, timestep=period / 80.0, times_to_trace=11, progress=False)
    gc = Tracing(field=field, electric_field=ef_pot, particles=particles, model="GuidingCenterAdaptative",
                 maxtime=tmax, timestep=period / 20.0, times_to_trace=11, rtol=1e-9, atol=1e-9, progress=False)
    np.testing.assert_allclose(boris.trajectories[0, -1, 0] / tmax, E0 / B0, rtol=1e-4)
    np.testing.assert_allclose(gc.trajectories[0, -1, 0] / tmax, E0 / B0, rtol=1e-6)

    # 3D harmonic electrostatic trap + uniform B_z: H = 1/2 m v^2 + q Phi(x) conserved.
    trap = ElectricField(potential=lambda x, k: 0.5 * k * (x[0] ** 2 + x[1] ** 2 + 2.0 * x[2] ** 2), params=5.0e4)
    p_trap = Particles(
        initial_xyz=jnp.array([[0.05, 0.0, 0.04]]),
        initial_xyz_fullorbit=jnp.array([[0.05, 0.0, 0.04]]),
        initial_vxvyvz=jnp.array([[0.0, 1.5e4, 1.0e4]]),
        mass=PROTON_MASS,
        charge=ELEMENTARY_CHARGE,
    )
    for model, rtol_h in (("FullOrbitAdaptative", 1e-8), ("FullOrbit_Boris", 2e-5)):
        tr = Tracing(field=field, electric_field=trap, particles=p_trap, model=model,
                     maxtime=4.0 * period, timestep=period / 100.0, times_to_trace=9,
                     rtol=1e-10, atol=1e-10, progress=False)
        phi = jax.vmap(trap.potential)(tr.trajectories[0, :, :3])
        total = tr.energy()[0] + ELEMENTARY_CHARGE * phi
        assert float(jnp.max(jnp.abs(total / total[0] - 1.0))) < rtol_h

    # Differentiability wrt ElectricField.params.
    def final_x(e_val):
        ef = ElectricField(potential=lambda x, p: -p * x[1], params=e_val)
        return Tracing(field=field, electric_field=ef, particles=particles, model="FullOrbit_Boris",
                       maxtime=2.0 * period, timestep=period / 40.0, times_to_trace=3, progress=False).trajectories[0, -1, 0]

    g_ad = float(jax.grad(final_x)(E0))
    g_fd = float((final_x(E0 + 1.0) - final_x(E0 - 1.0)) / 2.0)
    assert g_ad == pytest.approx(g_fd, rel=1e-5)

    # The adaptive path: jax.grad by default; jax.jacfwd needs adjoint=diffrax.ForwardMode() and gives the same.
    # The particle gyrates: one launched at exactly v_ExB moves on a straight line, the step control sees no error and
    # takes steps longer than a gyro-period, and the derivative (a gyration) is then unresolved (11% off at rtol 1e-10).
    gyrating = Particles(initial_xyz=jnp.zeros((1, 3)), initial_xyz_fullorbit=jnp.zeros((1, 3)),
                         initial_vxvyvz=jnp.array([[3.0e3, 0.0, 5.0e3]]), mass=PROTON_MASS, charge=ELEMENTARY_CHARGE)

    def final_x_adaptive(e_val, adjoint=None, tol=1e-10):
        ef = ElectricField(potential=lambda x, p: -p * x[1], params=e_val)
        return Tracing(field=field, electric_field=ef, particles=gyrating, model="FullOrbitAdaptative",
                       maxtime=2.0 * period, timestep=period / 40.0, times_to_trace=3, rtol=tol, atol=tol,
                       progress=False, adjoint=adjoint).trajectories[0, -1, 0]

    import diffrax
    g_rev = float(jax.grad(final_x_adaptive)(E0))
    # Over whole gyro-periods dx/dE = t / B exactly (measured 9e-13 at rtol 1e-10, 1e-14 at 1e-12).
    assert g_rev == pytest.approx(2.0 * period / B0, rel=1e-11)
    assert float(jax.grad(lambda e: final_x_adaptive(e, tol=1e-12))(E0)) == pytest.approx(2.0 * period / B0, rel=1e-13)
    g_fwd = float(jax.jacfwd(lambda e: final_x_adaptive(e, diffrax.ForwardMode()))(E0))
    assert g_rev == pytest.approx(g_fwd, rel=1e-10)
    with pytest.raises(TypeError, match="custom_vjp"):
        jax.jacfwd(final_x_adaptive)(E0)


def test_full_orbit_collisions_zero_bath_and_langevin_townsend_mobility():
    """Zero-density bath has finite zero diffusion/noise-drift (no 0/0 in jacfwd), and ions in a
    polarization/Maxwell-molecule neutral gas under uniform E_z relax to Townsend mobility q E_z / (m nu_m)."""
    from essos.background_species import nu_D_ab, nu_s_ab
    from essos.constants import ELEMENTARY_CHARGE
    from essos.dynamics import LorentzCollisionsDiffusion, LorentzCollisionsDrift
    from essos.electric_field import ElectricField

    field = _UniformField((0.0, 0.0, 1.0), magnitude=0.5)
    ef = ElectricField(field=jnp.array([0.0, 0.0, 2400.0]))
    absent = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([0.0]), jnp.array([0.05]), cross_sections=["Ar"])
    m_ar = 39.948 * PROTON_MASS
    p1 = Particles(initial_xyz=jnp.zeros((1, 3)), initial_xyz_fullorbit=jnp.zeros((1, 3)),
                   initial_vxvyvz=jnp.array([[1e3, 0.0, 2e3]]), mass=m_ar, charge=ELEMENTARY_CHARGE)
    y0 = jnp.array([0.0, 0.0, 0.0, 1e3, 0.0, 2e3])
    args_zero = (field, p1, absent, ef)
    diff_val, diff_tan = jax.jvp(lambda y: LorentzCollisionsDiffusion(0.0, y, args_zero), (y0,), (jnp.ones(6),))
    np.testing.assert_array_equal(diff_val, np.zeros((6, 6)))
    np.testing.assert_array_equal(diff_tan, np.zeros((6, 6)))
    drift_zero = LorentzCollisionsDrift(0.0, y0, args_zero)
    expected_acc = ELEMENTARY_CHARGE / m_ar * (ef.E(y0[:3]) + jnp.cross(y0[3:], field.B(y0[:3])))
    np.testing.assert_allclose(drift_zero[3:], expected_acc, rtol=1e-13)

    # Langevin / Maxwell-molecule neutral gas: sigma(E) = sigma_0 * (E / 1 eV)^(-1/2) => constant nu_m.
    from essos.background_species import nu_par_ab
    e_grid = np.geomspace(0.01, 1e4, 17)
    gas = BackgroundSpecies(
        1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([2e22]), jnp.array([0.05]),
        cross_sections=[(e_grid, 5.0e-19 * e_grid ** (-0.5))],
    )
    nu_m = float(nu_D_ab(m_ar, ELEMENTARY_CHARGE, 0, 1e3, jnp.zeros(3), gas)
                 + nu_s_ab(m_ar, ELEMENTARY_CHARGE, 0, 1e3, jnp.zeros(3), gas)
                 - nu_par_ab(m_ar, ELEMENTARY_CHARGE, 0, 1e3, jnp.zeros(3), gas))
    v_townsend = ELEMENTARY_CHARGE * 2400.0 / (m_ar * nu_m)
    n_ens = 256
    xyz = jnp.zeros((n_ens, 3))
    ens = Particles(initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=jnp.zeros((n_ens, 3)),
                    mass=m_ar, charge=ELEMENTARY_CHARGE)
    tr = Tracing(field=_UniformField((0.0, 0.0, 1.0), magnitude=1e-6), electric_field=ef, particles=ens,
                 species=gas, model="FullOrbitCollisions", maxtime=6.0 / nu_m, timestep=0.02 / nu_m,
                 times_to_trace=4, rtol=1e-3, atol=1e-3, progress=False)
    mean_vz = float(jnp.mean(tr.trajectories[:, -1, 5]))
    expected_vz = v_townsend * (1.0 - np.exp(-6.0))
    assert mean_vz == pytest.approx(expected_vz, rel=0.10)
    # Wannier (1953) ion-transport energy theorem: <1/2 m_a v^2> = 3/2 k_B T_n + 1/2 (m_a + m_n) v_d^2.
    mean_ke = float(jnp.mean(tr.energy()[:, -1]))
    wannier_ke = 1.5 * 0.05 * ELEMENTARY_CHARGE + 0.5 * (m_ar + m_ar) * v_townsend**2
    assert mean_ke == pytest.approx(wannier_ke, rel=0.12)


def test_full_orbit_collisions_ions_relax_to_the_gas_temperature():
    """Ar+ ions injected at 1 eV into Ar gas at T_n = 0.0259 eV thermalize to <1/2 m v^2> = 3/2 T_n."""
    from essos.background_species import _neutral_nu_mt
    from essos.constants import ELEMENTARY_CHARGE

    m_ar, t_n, n_ens = 39.948 * PROTON_MASS, 0.0259, 256
    gas = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([2e22]), jnp.array([t_n]), cross_sections=["Ar"])
    nu = float(_neutral_nu_mt(m_ar, 0, 1e3, jnp.zeros(3), gas))
    xyz = jnp.zeros((n_ens, 3))
    v0 = np.sqrt(ELEMENTARY_CHARGE / m_ar) * jax.random.normal(jax.random.key(0), (n_ens, 3))
    ions = Particles(initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=v0, mass=m_ar, charge=ELEMENTARY_CHARGE)
    tr = Tracing(field=_UniformField((0.0, 0.0, 1.0), magnitude=1e-6), particles=ions, species=gas,
                 model="FullOrbitCollisions", maxtime=20.0 / nu, timestep=0.02 / nu, times_to_trace=3,
                 rtol=1e-3, atol=1e-3, progress=False)
    ke = np.asarray(jnp.mean(tr.energy(), axis=0)) / (1.5 * t_n * ELEMENTARY_CHARGE)
    assert ke[0] > 30.0 and ke[-1] == pytest.approx(1.0, abs=0.15)  # sampling 1-sigma 0.05


def test_full_orbit_collisions_ar_ion_low_field_mobility():
    """Ar+ in Ar at 300 K and E/N = 15 Td drifts with the measured reduced mobility K0 = 1.52 cm^2/(V s)
    (Ellis et al. 1976, At. Data Nucl. Data Tables 17, 177). The drift comes from the mean displacement of
    512 ions over 300 collision times. Twelve seeds (velocity seed and the collision keys, which Particles fixes
    at key(42), so changing only the velocity seed repeats the same kicks) give 1.551 +- 0.027, 1.75% one-sigma
    and +2.1% above Ellis. Four seeds of 2048 ions
    over 1000 collision times give 1.573 +- 0.008, +3.5%, the same at timestep 0.05/nu: the offset is the
    Fokker-Planck model of large-angle charge exchange, not the step. The mean energy follows Wannier's
    3/2 T_n + (m + M) v_d^2 / 2. The drift is differentiable with respect to the field along a fixed random path."""
    from essos.background_species import _neutral_nu_mt
    from essos.constants import ELEMENTARY_CHARGE
    from essos.electric_field import ElectricField

    m_ar, t_n, n_gas, n_ens, loschmidt = 39.948 * PROTON_MASS, 0.0259, 2e22, 512, 2.687e25
    gas = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([n_gas]), jnp.array([t_n]),
                            cross_sections=["Ar"])
    nu, e_z = float(_neutral_nu_mt(m_ar, 0, 300.0, jnp.zeros(3), gas)), 15e-21 * n_gas
    xyz = jnp.zeros((n_ens, 3))
    v0 = np.sqrt(t_n * ELEMENTARY_CHARGE / m_ar) * jax.random.normal(jax.random.key(1), (n_ens, 3))
    ions = Particles(initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=v0, mass=m_ar, charge=ELEMENTARY_CHARGE)
    tr = Tracing(field=_UniformField((0.0, 0.0, 1.0), magnitude=1e-6), electric_field=ElectricField(field=jnp.array([0, 0, e_z])),
                 particles=ions, species=gas, model="FullOrbitCollisions", maxtime=300.0 / nu, timestep=0.2 / nu,
                 times_to_trace=11, rtol=1e-3, atol=1e-3, progress=False)
    z, t = np.asarray(tr.trajectories[:, :, 2]), np.asarray(tr.times)
    v_d = float(np.mean(z[:, -1] - z[:, 2]) / (t[-1] - t[2]))  # after 60 collision times of transient
    assert v_d / e_z * n_gas / loschmidt * 1e4 == pytest.approx(1.52, rel=0.07)  # +2.1% + 2.8 sigma; nu 10% off fails
    wannier = 1.5 * t_n * ELEMENTARY_CHARGE + m_ar * v_d**2
    assert float(jnp.mean(tr.energy()[:, -1])) == pytest.approx(wannier, rel=0.06)  # sampling 1-sigma 3.6%

    def mean_vz(field_z):
        efield = ElectricField(field=lambda x, p: jnp.array([0.0, 0.0, p]), params=field_z)
        few = Particles(initial_xyz=xyz[:8], initial_xyz_fullorbit=xyz[:8], initial_vxvyvz=v0[:8], mass=m_ar,
                        charge=ELEMENTARY_CHARGE)
        return jnp.mean(Tracing(field=_UniformField((0.0, 0.0, 1.0), magnitude=1e-6), electric_field=efield,
                                particles=few, species=gas, model="FullOrbitCollisions", maxtime=10.0 / nu,
                                timestep=0.2 / nu, times_to_trace=2).trajectories[:, -1, 5])
    assert float(jax.grad(mean_vz)(e_z)) == pytest.approx(float(mean_vz(e_z * 1.001) - mean_vz(e_z * 0.999)) / (0.002 * e_z),
                                                         rel=1e-4)

def test_time_dependent_field_faraday_induction_and_grad():
    """TimeDependentField satisfies curl(E_inductive) = -dB/dt for BiotSavart coils and accelerates
    a charged ring orbit according to Faraday's law, with exact jax.grad wrt waveform parameters."""
    from essos.coils import Coils, Curves
    from essos.constants import ELEMENTARY_CHARGE
    from essos.fields import BiotSavart, TimeDependentField

    dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(1.0).at[0, 1, 1].set(1.0)
    base = BiotSavart(Coils(Curves(dofs, n_segments=96, nfp=1, stellsym=False), jnp.array([1.0e5])))
    td = TimeDependentField([base], lambda t, rate: jnp.array([1.0 + rate * t]), params=250.0, inductive=True)
    pt = jnp.array([0.3, -0.2, 0.15])
    jac_e = jax.jacfwd(lambda x: td.E_inductive(x, 0.01))(pt)
    curl_e = jnp.array([jac_e[2, 1] - jac_e[1, 2], jac_e[0, 2] - jac_e[2, 0], jac_e[1, 0] - jac_e[0, 1]])
    db_dt = jax.jacfwd(lambda tau: td.B(pt, tau))(0.01)
    np.testing.assert_allclose(curl_e, -db_dt, rtol=1e-5, atol=1e-9)
    # The coil's own A fixes the induced field: moving the coil 0.5 m moves it unchanged. A field without A
    # needs an explicit gauge, since the Poincare gauge depends on the origin.
    shift = jnp.array([0.5, 0.0, 0.0])
    moved = BiotSavart(Coils(Curves(dofs.at[0, 0, 0].add(0.5), n_segments=96, nfp=1, stellsym=False), jnp.array([1.0e5])))
    td_moved = TimeDependentField([moved], lambda t, rate: jnp.array([1.0 + rate * t]), params=250.0)
    np.testing.assert_allclose(td_moved.E_inductive(pt + shift, 0.01), td.E_inductive(pt, 0.01), rtol=1e-10, atol=1e-14)
    from essos.fields import ExternalField
    with pytest.raises(ValueError, match="gauge"):
        TimeDependentField([ExternalField(lambda xyz: jax.vmap(base.B)(xyz))], lambda t: jnp.array([1.0 + t]))

    particles = Particles(
        initial_xyz=jnp.array([[0.3, 0.0, 0.0]]),
        initial_xyz_fullorbit=jnp.array([[0.3, 0.0, 0.0]]),
        initial_vxvyvz=jnp.zeros((1, 3)),
        mass=PROTON_MASS,
        charge=ELEMENTARY_CHARGE,
    )

    def end_vy(rate):
        f_td = TimeDependentField([base], lambda t, r: jnp.array([1.0 + r * t]), params=rate, inductive=True)
        tr = Tracing(field=f_td, particles=particles, model="FullOrbit_Boris",
                     maxtime=1e-6, timestep=5e-8, times_to_trace=3, progress=False)
        return tr.trajectories[0, -1, 4]

    # From rest in the locally uniform B_z and E_y = -rate A_y, the proton gyrates about the E x B drift:
    # v_y = E_y / B_z sin(n theta) after n Boris steps of angle theta = 2 atan(omega dt / 2), with B_z taken
    # at mid-run since the waveform raises it by rate * t.
    b_z = float(base.B(particles.initial_xyz[0])[2]) * (1.0 + 250.0 * 0.5e-6)
    e_y = -250.0 * float(base.A(particles.initial_xyz[0])[1])
    theta = 2.0 * np.arctan(ELEMENTARY_CHARGE * b_z / PROTON_MASS * 5e-8 / 2.0)
    assert float(end_vy(250.0)) == pytest.approx(e_y / b_z * np.sin(20 * theta), rel=1e-3)
    assert float(jax.grad(end_vy)(250.0)) == pytest.approx(float((end_vy(251.0) - end_vy(249.0)) / 2.0), rel=1e-5)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="needs diffrax>=0.7.1 (Python>=3.11)")
def test_guiding_center_db_dt_drift_and_parallel_work_in_time_dependent_fields():
    """A uniform B whose direction turns at rate Omega gives the guiding centre the drift
    (m v_par / q B) b x db/dt = -m v_par Omega / (q B) y-hat, which the full orbit follows; and a parallel E
    accelerates the (v, xi) collisional guiding centre as q E t / m."""
    from essos.constants import ELEMENTARY_CHARGE
    from essos.electric_field import ElectricField
    from essos.fields import ExternalField, TimeDependentField

    def Uniform(direction, magnitude):
        vector = magnitude * jnp.asarray(direction, dtype=float)
        return ExternalField(lambda xyz: jnp.broadcast_to(vector, xyz.shape))

    b0, v_par = 1.0, 1.0e5
    omega_c = ELEMENTARY_CHARGE * b0 / PROTON_MASS
    turn = 1e-3 * omega_c
    rotating = TimeDependentField([Uniform((1, 0, 0), b0), Uniform((0, 0, 1), b0)],
                                  lambda t: jnp.array([jnp.cos(turn * t), jnp.sin(turn * t)]),
                                  inductive=False)  # isolates the db/dt drift from the E x B of the induced field
    tmax = 0.5 * np.pi / turn
    particles = Particles(initial_xyz=jnp.zeros((1, 3)), initial_xyz_fullorbit=jnp.zeros((1, 3)),
                          initial_vxvyvz=jnp.array([[v_par, 0.0, 0.0]]), initial_vparallel_over_v=jnp.array([1.0]),
                          mass=PROTON_MASS, charge=ELEMENTARY_CHARGE, energy=0.5 * PROTON_MASS * v_par**2)
    y_drift = -PROTON_MASS * v_par * turn / (ELEMENTARY_CHARGE * b0) * tmax
    gc = Tracing(field=rotating, particles=particles, model="GuidingCenterAdaptative", maxtime=tmax,
                 timestep=tmax / 200, times_to_trace=2, rtol=1e-10, atol=1e-12, progress=False)
    fo = Tracing(field=rotating, particles=particles, model="FullOrbit_Boris", maxtime=tmax,
                 timestep=2 * np.pi / omega_c / 40, times_to_trace=2, progress=False)
    assert float(gc.trajectories[0, -1, 1]) == pytest.approx(y_drift, rel=1e-6)
    assert float(fo.trajectories[0, -1, 1]) == pytest.approx(y_drift, rel=2e-3)

    e_par = 1.0e3
    static = TimeDependentField([Uniform((1, 0, 0), b0)], lambda t: jnp.array([1.0]), inductive=False)
    tenuous = BackgroundSpecies(1, jnp.array([1.0]), jnp.array([1.0]), jnp.array([1.0]), jnp.array([1.0]))
    oblique = Particles(initial_xyz=jnp.zeros((1, 3)), initial_vparallel_over_v=jnp.array([0.6]), mass=PROTON_MASS,
                        charge=ELEMENTARY_CHARGE, energy=0.5 * PROTON_MASS * v_par**2)
    tr = Tracing(field=static, electric_field=ElectricField(field=jnp.array([e_par, 0.0, 0.0])), particles=oblique,
                 species=tenuous, model="GuidingCenterCollisions", maxtime=1e-6, timestep=2.5e-9, times_to_trace=2,
                 progress=False)
    v_par_end = 0.6 * v_par + ELEMENTARY_CHARGE * e_par / PROTON_MASS * 1e-6
    v_end = np.hypot(0.8 * v_par, v_par_end)
    # The fixed-step scheme is first order: the error is 1.5e-3 at timestep 1e-8 and 3.8e-4 at 2.5e-9.
    np.testing.assert_allclose(tr.trajectories[0, -1, 3:], [v_end, v_par_end / v_end], rtol=5e-4)


def test_full_orbit_collisions_hold_electron_energy_and_relax_at_the_exchange_rate():
    """The split step keeps |v| through Boris gyration and pitch-angle rotation: a collisionless electron at
    20 steps per gyration keeps its energy to 1e-13, and thermal electrons in Ar gas at 1 eV keep theirs over
    100 collision times at timestep 0.1/nu (the old explicit step multiplied it by 930 in 20 at 0.04/nu). In a
    Maxwell-molecule gas, sigma ~ E^-1/2 and constant nu_mt, the temperature relaxes as
    T_b + (T_0 - T_b) exp(-2 nu_s t), nu_s = m_e M / (m_e + M)^2 nu_mt, with a timestep of 100 collision times."""
    import warnings
    from essos.background_species import _neutral_nu_mt, nu_s_ab
    from essos.constants import ELEMENTARY_CHARGE
    from essos.dynamics import _warn_unresolved_full_orbit_collisions

    n_ens, t_b = 512, 1.0
    vt = np.sqrt(t_b * ELEMENTARY_CHARGE / ELECTRON_MASS)
    v0 = vt * jax.random.normal(jax.random.key(2), (n_ens, 3))
    xyz = jnp.zeros((n_ens, 3))
    electrons = Particles(initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=v0, mass=ELECTRON_MASS,
                          charge=-ELEMENTARY_CHARGE)
    gyration = 2 * np.pi * ELECTRON_MASS / (ELEMENTARY_CHARGE * 0.1)
    nobody = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([0.0]), jnp.array([t_b]),
                               cross_sections=["Ar"])
    free = Tracing(field=_UniformField((0.0, 0.0, 1.0), magnitude=0.1), particles=electrons, species=nobody,
                   model="FullOrbitCollisions", maxtime=100 * gyration, timestep=gyration / 20, times_to_trace=2)
    np.testing.assert_allclose(free.energy()[:, -1], free.energy()[:, 0], rtol=1e-13)

    gas = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([1e22]), jnp.array([t_b]),
                            cross_sections=["Ar"])
    nu = float(_neutral_nu_mt(ELECTRON_MASS, 0, np.sqrt(3) * vt, jnp.zeros(3), gas))
    held = Tracing(field=_UniformField((0.0, 0.0, 1.0), magnitude=1e-6), particles=electrons, species=gas,
                   model="FullOrbitCollisions", maxtime=100 / nu, timestep=0.1 / nu, times_to_trace=2)
    ke = np.asarray(jnp.mean(held.energy(), axis=0))
    assert ke[-1] / ke[0] == pytest.approx(1.0, abs=0.015)  # sampling 1-sigma about 0.4%

    e_grid = np.geomspace(1e-3, 1e4, 15)
    maxwell = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([1e22]), jnp.array([t_b]),
                                cross_sections=[(e_grid, 1e-19 * e_grid ** (-0.5))])
    nu_s = float(nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, vt, jnp.zeros(3), maxwell))
    hot = Particles(initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=np.sqrt(2) * v0, mass=ELECTRON_MASS,
                    charge=-ELEMENTARY_CHARGE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nu_m timestep = 100 resolves the relaxation, not a drift
        relax = Tracing(field=_UniformField((0.0, 0.0, 1.0), magnitude=1e-6), particles=hot, species=maxwell,
                        model="FullOrbitCollisions", maxtime=1 / nu_s, timestep=1 / (200 * nu_s), times_to_trace=5)
    t_e = np.asarray(jnp.mean(relax.energy(), axis=0)) / (1.5 * t_b * ELEMENTARY_CHARGE)
    excess = (t_e - 1) / (t_e[0] - 1)
    np.testing.assert_allclose(excess, np.exp(-2 * nu_s * np.asarray(relax.times)), atol=0.06)  # 1-sigma 0.02

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_unresolved_full_orbit_collisions(_UniformField((0.0, 0.0, 1.0), magnitude=1e-6), electrons, gas, 0.1 / nu)
    with pytest.warns(UserWarning, match="nu_m"):
        _warn_unresolved_full_orbit_collisions(_UniformField((0.0, 0.0, 1.0), magnitude=1e-6), electrons, gas, 1 / nu)
    with pytest.warns(UserWarning, match="omega_c"):
        _warn_unresolved_full_orbit_collisions(_UniformField((0.0, 0.0, 1.0), magnitude=0.1), electrons, nobody,
                                               gyration / 10)

    from essos.dynamics import _warn_relativistic
    fast = Particles(initial_xyz=xyz[:1], initial_xyz_fullorbit=xyz[:1], initial_vxvyvz=jnp.array([[8.4e7, 0.0, 0.0]]),
                     mass=ELECTRON_MASS, charge=-ELEMENTARY_CHARGE)  # 20 keV
    with pytest.warns(UserWarning, match="non-relativistic"):
        _warn_relativistic(fast, "FullOrbitCollisions")
    from essos.dynamics import _warn_electron_table_range
    with pytest.warns(UserWarning, match="0.01-12 eV"):
        _warn_electron_table_range(fast, gas, "FullOrbitCollisions")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_relativistic(Particles(initial_xyz=xyz[:1]), "GuidingCenter")  # 3.5 MeV alpha


def test_ramped_field_heats_and_compresses_orbits_by_faraday_induction():
    """B_z ramped from 1 to 2 T over 200 gyro-periods, with the induced E of the Poincare gauge
    (-(dB/dt / 2) z x r, right for a field symmetric about the axis): an off-axis proton keeps mu, so v_perp^2 doubles, and its guiding centre
    drifts inwards by E x B keeping the flux r^2 B, so r falls by sqrt(2), in the full orbit and the guiding
    centre alike. A zero electric field gives the same Boris orbit as none."""
    from essos.constants import ELEMENTARY_CHARGE
    from essos.electric_field import ElectricField
    from essos.fields import ExternalField, TimeDependentField

    b0, v_perp, r0 = 1.0, 1.0e5, 0.01
    omega = ELEMENTARY_CHARGE * b0 / PROTON_MASS
    tmax = 200 * 2 * np.pi / omega
    ramp = TimeDependentField([ExternalField(lambda xyz: jnp.broadcast_to(jnp.array([0.0, 0.0, b0]), xyz.shape))],
                              lambda t: jnp.array([1.0 + t / tmax]), gauge="poincare")  # symmetric about the axis
    rho = v_perp / omega
    particles = Particles(initial_xyz=jnp.array([[r0, 0.0, 0.0]]), initial_xyz_fullorbit=jnp.array([[r0 + rho, 0.0, 0.0]]),
                          initial_vxvyvz=jnp.array([[0.0, -v_perp, 0.0]]), initial_vparallel_over_v=jnp.array([0.0]),
                          mass=PROTON_MASS, charge=ELEMENTARY_CHARGE, energy=0.5 * PROTON_MASS * v_perp**2)
    fo = Tracing(field=ramp, particles=particles, model="FullOrbit_Boris", maxtime=tmax, timestep=tmax / 8000,
                 times_to_trace=2)
    gc = Tracing(field=ramp, particles=particles, model="GuidingCenterAdaptative", maxtime=tmax, timestep=tmax / 100,
                 times_to_trace=2, rtol=1e-10, atol=1e-10)
    x, v = fo.trajectories[0, -1, :3], fo.trajectories[0, -1, 3:]
    centre = x - PROTON_MASS / (ELEMENTARY_CHARGE * (2 * b0)**2) * jnp.cross(jnp.array([0.0, 0.0, 2 * b0]), v)
    assert float(jnp.sum(v[:2]**2)) / v_perp**2 == pytest.approx(2.0, rel=2e-3)
    assert float(jnp.hypot(centre[0], centre[1])) / r0 == pytest.approx(2**-0.5, rel=2e-3)
    assert float(gc.energy()[0, -1] / gc.energy()[0, 0]) == pytest.approx(2.0, rel=1e-8)
    assert float(jnp.hypot(*gc.trajectories[0, -1, :2])) / r0 == pytest.approx(2**-0.5, rel=1e-6)

    static = ExternalField(lambda xyz: jnp.broadcast_to(jnp.array([0.0, 0.0, b0]), xyz.shape))
    none, zero = (Tracing(field=static, electric_field=e, particles=particles, model="FullOrbit_Boris",
                          maxtime=10 * 2 * np.pi / omega, timestep=2 * np.pi / omega / 20, times_to_trace=2)
                  for e in (None, ElectricField(field=jnp.zeros(3))))
    np.testing.assert_array_equal(none.trajectories, zero.trajectories)

def test_collisional_guiding_center_keeps_the_gas_maxwellian_and_relaxes_at_the_exchange_rate():
    """The (v, xi) guiding centre in Ar gas keeps a Maxwellian at T_n (<E> = 3/2 T_n, <xi^2> = 1/3) over 50 collision
    times with v >= 0 and |xi| <= 1 (the states used to leave both ranges), and in a Maxwell-molecule gas,
    constant nu_mt, Ar+ relaxes as T_n + (T_0 - T_n) exp(-2 nu_s t) with nu_s = nu_mt / 4."""
    from essos.background_species import _neutral_nu_mt, nu_s_ab
    from essos.constants import ELEMENTARY_CHARGE
    from essos.fields import ExternalField

    field = ExternalField(lambda xyz: jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), xyz.shape))
    m_ar, t_n, n = 39.948 * PROTON_MASS, 0.0259, 512
    energy = jax.random.gamma(jax.random.key(3), 1.5, (n,)) * t_n * ELEMENTARY_CHARGE
    xi0 = jax.random.uniform(jax.random.key(5), (n,), minval=-1, maxval=1)
    gas = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([2e22]), jnp.array([t_n]),
                            cross_sections=["Ar"])
    nu = float(_neutral_nu_mt(m_ar, 0, np.sqrt(3 * t_n * ELEMENTARY_CHARGE / m_ar), jnp.zeros(3), gas))
    ions = Particles(initial_xyz=jnp.zeros((n, 3)), initial_vparallel_over_v=xi0, mass=m_ar, charge=ELEMENTARY_CHARGE,
                     energy=energy)
    tr = Tracing(field=field, particles=ions, species=gas, model="GuidingCenterCollisions", maxtime=50 / nu,
                 timestep=0.05 / nu, times_to_trace=11)
    v, xi = np.asarray(tr.trajectories[:, :, 3]), np.asarray(tr.trajectories[:, :, 4])
    assert (v >= 0).all() and (np.abs(xi) <= 1).all()
    assert np.mean(np.asarray(tr.energy())[:, 1:]) / (1.5 * t_n * ELEMENTARY_CHARGE) == pytest.approx(1.0, abs=0.04)
    assert np.mean(xi[:, 1:]**2) == pytest.approx(1 / 3, abs=0.03)
    from essos.dynamics import _warn_unresolved_gc_collisions
    with pytest.warns(UserWarning, match="above 0.03"):
        _warn_unresolved_gc_collisions(ions, gas, 0.1 / nu)
    with pytest.raises(ValueError, match="neutral species"):
        Tracing(field=field, particles=ions, species=gas, model="GuidingCenterCollisionsMuFixed", maxtime=1 / nu,
                timestep=0.05 / nu)

    e_grid = np.geomspace(1e-4, 1e4, 15)
    maxwell = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([2e22]), jnp.array([t_n]),
                                cross_sections=[(e_grid, 1e-18 * e_grid ** (-0.5))])
    nu_s = float(nu_s_ab(m_ar, ELEMENTARY_CHARGE, 0, 300.0, jnp.zeros(3), maxwell))
    hot = Particles(initial_xyz=jnp.zeros((n, 3)), initial_vparallel_over_v=xi0, mass=m_ar, charge=ELEMENTARY_CHARGE,
                    energy=2 * energy)
    relax = Tracing(field=field, particles=hot, species=maxwell, model="GuidingCenterCollisions", maxtime=1 / nu_s,
                    timestep=0.0125 / nu_s, times_to_trace=5)
    t_i = np.asarray(jnp.mean(relax.energy(), axis=0)) / (1.5 * t_n * ELEMENTARY_CHARGE)
    np.testing.assert_allclose((t_i - 1) / (t_i[0] - 1), np.exp(-2 * nu_s * np.asarray(relax.times)), atol=0.08)

    # Zero-density background species and v = 0 / |xi| = 1 states stay finite under StratonovichMilstein.
    from essos.dynamics import GuidingCenterCollisionsDiffusion, GuidingCenterCollisionsDrift
    from essos.electric_field import Electric_field_zero

    absent = BackgroundSpecies(1, jnp.array([1.0]), jnp.array([1.0]), jnp.array([0.0]), jnp.array([1.0]))
    tr_zero = Tracing(field=field, particles=ions, species=absent, model="GuidingCenterCollisions",
                      maxtime=1 / nu, timestep=0.05 / nu, times_to_trace=3, progress=False)
    assert jnp.isfinite(tr_zero.trajectories).all()
    args_gc = (field, Particles(initial_xyz=jnp.zeros((1, 3)), initial_vparallel_over_v=jnp.zeros(1),
                                mass=m_ar, charge=ELEMENTARY_CHARGE, energy=t_n * ELEMENTARY_CHARGE),
               Electric_field_zero(), gas, 1.0)
    for y_edge in (jnp.array([0.0, 0.0, 0.0, 0.0, 0.5]), jnp.array([0.0, 0.0, 0.0, 300.0, 1.0])):
        assert jnp.isfinite(GuidingCenterCollisionsDrift(0.0, y_edge, args_gc)).all()
        assert jnp.isfinite(GuidingCenterCollisionsDiffusion(0.0, y_edge, args_gc)).all()
        assert jnp.isfinite(jax.jacfwd(lambda y: GuidingCenterCollisionsDiffusion(0.0, y, args_gc))(y_edge)).all()


def test_guiding_centre_in_a_vacuum_toroidal_field_drifts_at_the_analytic_speed():
    """In B = B0 R0 / R along phi, a guiding centre keeps R, v_par and mu and drifts along z at
    v_d = m (v_par^2 + v_perp^2 / 2) / (q B R) (grad-B plus curvature drift in a vacuum field, Chen eqs. 2.24
    and 2.52), so z(T) = v_d T exactly. The integrator runs at rtol = atol = 1e-10; over the few hundred accepted
    steps the global error stays below 1e-8 relative, the tolerance for z, R and the energy."""
    from essos.constants import ELEMENTARY_CHARGE, ONE_EV
    from essos.fields import ExternalField
    B0, R0, energy, maxtime = 1.0, 1.0, 1e3 * ONE_EV, 1e-5
    xi = np.array([0.5, -0.8])

    def toroidal(xyz):
        R2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
        return jnp.stack([-B0 * R0 * xyz[:, 1] / R2, B0 * R0 * xyz[:, 0] / R2, 0 * R2], 1)

    particles = Particles(initial_xyz=jnp.array([[R0, 0.0, 0.0]] * 2), initial_vparallel_over_v=jnp.array(xi),
                          charge=ELEMENTARY_CHARGE, mass=PROTON_MASS, energy=energy)
    tracing = Tracing(field=ExternalField(toroidal), model="GuidingCenterAdaptative", particles=particles,
                      maxtime=maxtime, timestep=1e-8, times_to_trace=11, atol=1e-10, rtol=1e-10, progress=False)
    y = np.asarray(tracing.trajectories)
    v = np.sqrt(2 * energy / PROTON_MASS)
    drift = PROTON_MASS * v**2 * (xi**2 + (1 - xi**2) / 2) / (ELEMENTARY_CHARGE * B0 * R0)
    np.testing.assert_allclose(y[:, :, 2], drift[:, None] * np.asarray(tracing.times)[None], rtol=1e-8,
                               atol=1e-8 * drift.max() * maxtime)
    np.testing.assert_allclose(np.hypot(y[:, :, 0], y[:, :, 1]), R0, rtol=1e-8)
    np.testing.assert_allclose(y[:, :, 3], np.broadcast_to(v * xi[:, None], y.shape[:2]), rtol=1e-12)
    energies = np.asarray(tracing.energy())
    np.testing.assert_allclose(energies, np.broadcast_to(energies[:, :1], energies.shape), rtol=1e-8)


def test_full_orbit_in_a_uniform_field_gyrates_at_the_cyclotron_frequency_and_larmor_radius():
    """A charge in uniform B z-hat moves on x - X = Rot(-Omega t)(x0 - X), z = z0 + v_par t, with
    Omega = q B / m and |x0 - X| = m v_perp / (q B). The start built by Particles from the guiding centre has the
    Larmor radius to rounding; the orbit over three gyro-periods at rtol = 1e-11 agrees to 1e-7 of the radius
    (the global error of an adaptive Runge-Kutta run grows about linearly with the ~1e3 steps), and the kinetic
    energy to 1e-7 relative."""
    from essos.constants import ELEMENTARY_CHARGE, ONE_EV
    from essos.fields import ExternalField
    B0, energy = 2.0, 1e3 * ONE_EV
    xi = np.array([0.3, -0.6])
    centres = np.array([[1.0, 0.0, 0.0], [0.5, 0.2, -0.1]])
    field = ExternalField(lambda xyz: jnp.stack([0 * xyz[:, 0], 0 * xyz[:, 0], B0 + 0 * xyz[:, 0]], 1))
    particles = Particles(initial_xyz=jnp.array(centres), initial_vparallel_over_v=jnp.array(xi), charge=ELEMENTARY_CHARGE,
                          mass=PROTON_MASS, energy=energy, field=field)
    omega = ELEMENTARY_CHARGE * B0 / PROTON_MASS
    maxtime = 3 * 2 * np.pi / omega
    tracing = Tracing(field=field, model="FullOrbitAdaptative", particles=particles, maxtime=maxtime, timestep=maxtime / 300,
                      times_to_trace=31, atol=1e-12, rtol=1e-11, progress=False)
    y, t = np.asarray(tracing.trajectories), np.asarray(tracing.times)
    v = np.sqrt(2 * energy / PROTON_MASS)
    larmor = PROTON_MASS * v * np.sqrt(1 - xi**2) / (ELEMENTARY_CHARGE * B0)
    start = np.asarray(particles.initial_xyz_fullorbit)
    c, s = np.cos(-omega * t), np.sin(-omega * t)
    for k in range(2):
        d = start[k, :2] - centres[k, :2]
        np.testing.assert_allclose(np.linalg.norm(d), larmor[k], rtol=1e-13)
        expected = np.stack([centres[k, 0] + c * d[0] - s * d[1], centres[k, 1] + s * d[0] + c * d[1],
                             centres[k, 2] + v * xi[k] * t], 1)
        np.testing.assert_allclose(y[k, :, :3], expected, rtol=0, atol=1e-7 * larmor[k])
    energies = np.asarray(tracing.energy())
    np.testing.assert_allclose(energies, np.broadcast_to(energies[:, :1], energies.shape), rtol=1e-7)


@pytest.mark.parametrize("T_keV, table", [(1, 6.857e-21), (2, 2.977e-19), (5, 1.37e-17), (10, 1.136e-16),
                                           (20, 4.330e-16), (50, 8.649e-16), (100, 8.45e-16)])
def test_dt_reactivity_matches_bosch_hale_table(T_keV, table):
    """Bosch & Hale (1992) values in cm^3/s; 5 and 100 keV to the three digits of Heltemes, Moses & Santarius,
    UWFDM-1268 (2005), Table 6."""
    from essos.dynamics import dt_reactivity
    assert float(dt_reactivity(T_keV)) == pytest.approx(1e-6 * table, rel=4e-3)


def test_volume_births_follow_the_fusion_source():
    """The radial marginal is n^2 <sigma v>(T) dV/ds with dV/ds from the wout (KS, 1% critical value)."""
    from essos.dynamics import dt_reactivity, sample_births
    from essos.fields import open_wout_dataset
    wout = Path(__file__).parents[1] / "examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
    vmec, n = Vmec(str(wout)), 400
    births = np.asarray(sample_births(vmec, n, jax.random.key(0)))
    with open_wout_dataset(wout) as d:
        vp, ns = d["vp"][1:].data, int(d["ns"][:])
    s = np.linspace(0, 1, 2001)
    p = (1 - s**5) ** 2 * np.asarray(dt_reactivity(11.5 * (1 - s))) * np.interp(s, (np.arange(1, ns) - 0.5) / (ns - 1), vp)
    cdf = np.concatenate([[0], np.cumsum(p[1:] + p[:-1])])
    model = np.interp(np.sort(births[:, 0]), s, cdf / cdf[-1])
    assert np.max(np.abs(model - np.arange(1, n + 1) / n)) < 1.63 / np.sqrt(n)
    assert abs(births[:, 3].mean()) < 3 / np.sqrt(3 * n)  # isotropic pitch
    np.testing.assert_array_equal(np.asarray(sample_births(vmec, 7, jax.random.key(0))), births[:7])
    surface = np.asarray(sample_births(vmec, 8, jax.random.key(1), s=0.3))
    assert np.all(surface[:, 0] == 0.3)


def test_births_in_boozer_angles_and_a_failed_rejection():
    """In a Boozer field the density is (G + iota I) / B^2, here constant; too few candidates is an error."""
    from essos.dynamics import sample_births

    class Uniform:
        nfp = 2
        profiles = staticmethod(lambda s: ((0.4, 2.0, 0.5),))
        modB = staticmethod(lambda s, theta, phi: 1.0 + 0 * s)

    births = np.asarray(sample_births(Uniform(), 64, jax.random.key(0), s=0.3))
    assert np.all(births[:, 0] == 0.3) and np.all((births[:, 1:3] >= 0) & (births[:, 1:3] <= 2 * np.pi))
    with pytest.raises(ValueError, match="rejection sampling failed"):
        sample_births(Uniform(), 64, jax.random.key(0), s=0.3, candidates=1)


MODULE_FIELD_TRACING = """
import jax, jax.numpy as jnp, numpy as np, equinox as eqx
jax.config.update("jax_enable_x64", True)
from essos.dynamics import Tracing
from essos.fields import MagneticField
assert len(jax.devices()) == 2

class Field(eqx.Module, MagneticField):  # array leaves, so the field is not hashable as a static argument
    a: jax.Array
    def B(self, x):
        return jnp.array([self.a * x[1], 0.1, 1.0])
    def AbsB(self, x):
        return jnp.linalg.norm(self.B(x))
    def to_xyz(self, x):
        return x

class Plane(eqx.Module):  # a boundary with array leaves: signed distance to x = c, positive inside
    c: jax.Array
    def evaluate_xyz(self, x):
        return self.c - x[0]

y0 = jnp.array([[0.1, 0.0, 0.0], [0.2, 0.1, 0.0]])
trace = lambda a, devices: Tracing(field=Field(a), model="FieldLineAdaptative", initial_conditions=y0, maxtime=1.0,
                                   times_to_trace=5, devices=devices, progress=False)
end = lambda a, devices: trace(a, devices).trajectories[:, -1, 0]
for devices in (jax.devices()[:1], jax.devices()):  # x = x0 + a (y0 t + 0.05 t^2) at t = 1
    np.testing.assert_allclose(end(0.3, devices), [0.1 + 0.05 * 0.3, 0.2 + 0.15 * 0.3], rtol=1e-8)
    # the second line crosses x = 0.22 between the saves at t = 0.5 and 0.75, where x - 0.22 is -1.25e-3 and 1.09375e-2
    fraction, lost, t = trace(0.3, devices).loss_fraction(Plane(jnp.asarray(0.22)))
    np.testing.assert_allclose(fraction, [0, 0, 0, 0.5, 0.5])
    np.testing.assert_allclose(t, [-1, 0.75 - 0.25 * 1.09375 / 1.21875], rtol=1e-7)
np.testing.assert_allclose(jax.grad(lambda a: end(a, jax.devices())[1])(0.3), 0.15, rtol=1e-8)
print("ok")
"""


def test_module_field_and_boundary_with_array_leaves_trace_on_one_and_two_devices():
    env = os.environ | {"ESSOS_CPU_DEVICES": "2", "JAX_PLATFORMS": "cpu"}
    env.pop("XLA_FLAGS", None)
    out = subprocess.run([sys.executable, "-c", MODULE_FIELD_TRACING], env=env, capture_output=True, text=True,
                         cwd=Path(__file__).parents[1])
    assert out.returncode == 0 and out.stdout.split()[-1] == "ok", out.stderr[-2000:]


def test_neutral_table_energy_warning_is_checked_only_for_concrete_energies():
    from types import SimpleNamespace
    from essos.constants import ELEMENTARY_CHARGE
    from essos.dynamics import (_warn_electron_table_range, _warn_unresolved_gc_collisions,
                                _warn_unresolved_full_orbit_collisions)

    gas = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.]), jnp.array([1e20]),
                            jnp.array([0.03]), cross_sections=["Ar"])
    field = _UniformField((0., 0., 1.), magnitude=0.1)

    def check(energy):
        speed = jnp.sqrt(2*energy/ELECTRON_MASS)
        electron = SimpleNamespace(energy=energy, mass=ELECTRON_MASS, charge=-ELEMENTARY_CHARGE,
                                   initial_xyz=jnp.zeros((1, 3)), total_speed=speed,
                                   initial_xyz_fullorbit=jnp.zeros((1, 3)),
                                   initial_vxvyvz=jnp.array([[0., 0., speed]]))
        _warn_electron_table_range(electron, gas, "GuidingCenterCollisions")
        _warn_unresolved_gc_collisions(electron, gas, 1e-13)
        _warn_unresolved_full_orbit_collisions(field, electron, gas, 1e-13)
        return speed

    with pytest.warns(UserWarning, match="Mean electron energy 20 eV"):
        speed = check(20.*ELEMENTARY_CHARGE)
    np.testing.assert_allclose(jax.jit(check)(20.*ELEMENTARY_CHARGE), speed)


def test_weighted_birth_profile_gradient():
    from essos.dynamics import sample_births

    class Uniform:
        sqrtg = staticmethod(lambda x: 1.0)

    key = jax.random.key(8)
    with pytest.raises(ValueError, match="at least one marker"):
        sample_births(Uniform(), 0, key, weighted=True)

    def mean_s(t):
        births, weights = sample_births(Uniform(), 512, key, temperature_keV=lambda s: t * (1 - s), weighted=True)
        return weights @ births[:, 0]

    g = jax.jit(jax.grad(mean_s))(11.5)
    assert abs(g) > 1e-5
    for h in (1e-2, 1e-3):
        np.testing.assert_allclose(g, (mean_s(11.5 + h) - mean_s(11.5 - h)) / (2*h), rtol=2e-6)
    assert jnp.isnan(mean_s(0.))
    surface, w = sample_births(Uniform(), 7, key, s=.3, weighted=True)
    np.testing.assert_allclose(surface[:, 0], .3)
    np.testing.assert_allclose(w, 1/7)
