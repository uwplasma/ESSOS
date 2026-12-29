"""Full-geometry GC corrections (nonorthogonal radial components) and the VMEC -> Boozer wave map."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos.boozer import BoozerField
from essos.constants import ALPHA_PARTICLE_MASS as MASS, ALPHA_PARTICLE_CHARGE as CHARGE, ONE_EV
from essos import pool
from essos.dynamics import (GuidingCenterMu, Particles, Tracing, _axis_regular, _compiled_solver,
                             _guiding_center_velocity, _to_axis_regular)
from essos.electric_field import Electric_field_zero
from essos.fields import Vmec
from essos.perturbations import (AnalyticalVmecAlfvenMode, GuidingCenterPerturbation,
                                    MappedBoozerPerturbation, VmecBoozerMap, AnalyticalAlfvenMode)
from tests.test_perturbations import equilibrium, spectrum


SPEED = np.sqrt(2*3.5e6*ONE_EV/MASS)
WOUT = Path(__file__).resolve().parents[1]/"examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc"


class ShearedField:
    """Divergence-free Cartesian helix in a nonorthogonal coordinate chart.

    Physical position is (x1,x2,x3+shear*x1*sin(x2)); det(dx/dq)=1.
    B=(-twist*Y,twist*X,5) has curvature and a nonzero radial covariant
    component. All geometry and field derivatives are analytic/JAX exact.
    """

    def __init__(self, shear=.35, twist=2.):
        self.shear, self.twist = shear, twist

    def to_xyz(self, x):
        return x.at[2].add(self.shear*x[0]*jnp.sin(x[1]))

    def B_covariant(self, x):
        return jnp.array([-self.twist*x[1]+5*self.shear*jnp.sin(x[1]),
                          self.twist*x[0]+5*self.shear*x[0]*jnp.cos(x[1]), 5.])

    def B_contravariant(self, x):
        return jnp.array([-self.twist*x[1], self.twist*x[0],
                          5.+self.shear*self.twist*x[1]*jnp.sin(x[1])
                          -self.shear*self.twist*x[0]**2*jnp.cos(x[1])])

    def AbsB(self, x):
        return jnp.sqrt(25.+self.twist**2*(x[0]**2+x[1]**2))

    def sqrtg(self, x):
        return jnp.ones(())

    def dAbsB_by_dX(self, x):
        return jax.grad(self.AbsB)(x)

    def curl_B(self, x):
        d = jax.jacfwd(self.B_covariant)(x)
        return jnp.array([d[2, 1]-d[1, 2], d[0, 2]-d[2, 0], d[1, 0]-d[0, 1]])

    def curl_b(self, x):
        return (self.curl_B(x)/self.AbsB(x)
                +jnp.cross(self.B_covariant(x), self.dAbsB_by_dX(x))/self.AbsB(x)**2)

    def kappa(self, x):
        return -jnp.cross(self.B_contravariant(x), self.curl_b(x))/self.AbsB(x)


class Wave(GuidingCenterPerturbation):
    def potentials(self, field, point, t):
        xyz = field.to_xyz(point)
        phase = .5*xyz[0]+.7*xyz[1]-xyz[2]+7e5*t
        return jnp.array([.003*jnp.cos(phase), 2e4*jnp.sin(phase+.4)])


class Zero(GuidingCenterPerturbation):
    def potentials(self, field, point, t):
        return jnp.zeros(2)


class Induction(GuidingCenterPerturbation):
    def potentials(self, field, point, t):
        return jnp.array([.003*jnp.sin(7.5e5*t+.4), 0.])


def velocity(field, wave, point, vpar=.7*SPEED, mu=1e-14, t=1.3e-6):
    return _guiding_center_velocity(field, Electric_field_zero(), CHARGE, MASS,
                                    point, vpar, mu=mu, t=t, perturbation=wave)


def test_full_geometry_corrections_match_effective_field_equations():
    """Compare to ASCOT's vector equations, without any matrix solve."""
    field, wave, x, v, mu, t = ShearedField(), Wave(), jnp.array([.4, .7, .2]), .7*SPEED, 1e-14, 1.3e-6
    (alpha, _), derivative = wave.derivatives(field, x, t)
    Bcov, B, gradB = field.B_covariant(x), field.AbsB(x), field.dAbsB_by_dX(x)
    Bstar = (field.B_contravariant(x)+MASS*v/CHARGE*field.curl_b(x)
             +jnp.cross(derivative[0, :3], Bcov)+alpha*field.curl_B(x))
    Estar = -derivative[1, :3]-derivative[0, 3]*Bcov-mu/CHARGE*gradB
    denominator = jnp.dot(Bcov, Bstar)/B
    expected_x = (v*Bstar+jnp.cross(Estar, Bcov/B))/denominator
    expected_v = CHARGE/MASS*jnp.dot(Bstar, Estar)/denominator
    actual_x, actual_v = velocity(field, wave, x, v, mu, t)
    assert abs(float(Bcov[0])) > .1
    assert abs(float(jnp.dot(Bstar, field.kappa(x)))) > 1e-7
    np.testing.assert_allclose(actual_x, expected_x, rtol=2e-13, atol=1e-9)
    assert float(actual_v) == pytest.approx(float(expected_v), rel=2e-13)


def test_perturbed_gc_is_covariant_under_a_nonorthogonal_coordinate_change():
    field, cartesian, wave = ShearedField(), ShearedField(shear=0.), Wave()
    x = jnp.array([.4, .7, .2])
    dx, dv = velocity(field, wave, x)
    physical_dx = dx.at[2].add(field.shear*jnp.sin(x[1])*dx[0]
                              +field.shear*x[0]*jnp.cos(x[1])*dx[1])
    expected_dx, expected_dv = velocity(cartesian, wave, field.to_xyz(x))
    np.testing.assert_allclose(physical_dx, expected_dx, rtol=2e-13, atol=1e-9)
    assert float(dv) == pytest.approx(float(expected_dv), rel=2e-13)


def test_zero_potential_preserves_existing_gc_rhs():
    field, x = ShearedField(), jnp.array([.4, .7, .2])
    actual, expected = velocity(field, Zero(), x), velocity(field, None, x)
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-14)
    assert float(actual[1]) == pytest.approx(float(expected[1]), rel=1e-14, abs=1e-8)


def test_full_geometry_gc_obeys_the_time_dependent_action_work_identity():
    field, wave, x, mu, v, t = ShearedField(), Wave(), jnp.array([.4, .7, .2]), 1e-14, .7*SPEED, 1.3e-6
    state = jnp.append(x, v)
    H = lambda y, t: .5*MASS*y[3]**2+mu*field.AbsB(y[:3])+CHARGE*wave.potentials(field, y[:3], t)[1]
    dx, dv = velocity(field, wave, x, v, mu, t)
    measured = jax.grad(H, 0)(state, t)@jnp.append(dx, dv)+jax.grad(H, 1)(state, t)
    d = wave.derivatives(field, x, t)[1]
    expected = CHARGE*(d[1, 3]-d[0, 3]*jnp.dot(field.B_covariant(x), dx))
    assert abs(float(measured)) > 1e-8
    assert abs(float(measured-expected))/abs(float(H(state, t)*7e5)) < 1e-13


def test_vmec_ideal_wave_and_radial_covariant_field_are_retained():
    field = Vmec(str(WOUT), ntheta=8, nphi=8, mode_tolerance=.01)
    wave, point = AnalyticalVmecAlfvenMode(3, 2, 9e5, 2e4), jnp.array([.35, .7, .3])
    derivative = wave.derivatives(field, point, 1.3e-6)[1]
    Bcov, Bcontra, B = field.B_covariant(point), field.B_contravariant(point), field.AbsB(point)
    residual = jnp.dot(Bcontra, -derivative[1, :3]-derivative[0, 3]*Bcov)
    scale = abs(jnp.dot(Bcontra, derivative[1, :3]))+abs(derivative[0, 3])*B**2
    # VMEC interpolates Bcov, Bcontra and |B| separately; their contraction
    # equals B^2 only to interpolation accuracy, unlike an analytic metric.
    assert abs(float(residual/scale)) < 1e-3
    assert abs(float(Bcov[0])) > 1e-6
    grad_cov = field.grad_B_covariant(point)
    contribution = jnp.array([0., grad_cov[0, 2], -grad_cov[0, 1]])/field.sqrtg(point)
    assert np.linalg.norm(contribution) > 1e-6
    dx, dv = velocity(field, wave, point)
    assert np.isfinite(dx).all() and np.isfinite(dv)
    # The existing regular VMEC chart must also accept the new full-geometry
    # force near the axis, where individual native-coordinate terms are large.
    particles = Particles(initial_xyz=point[None, :], initial_vparallel_over_v=jnp.array([.7]))
    rhs = _axis_regular(GuidingCenterMu)
    near_axis = jnp.array([1e-7, .7, .3, .7*SPEED, 1e-14])
    assert np.isfinite(rhs(1.3e-6, _to_axis_regular(near_axis),
                           (field, particles, Electric_field_zero(), wave))).all()


def assert_chain_rule(adapter, x, t, rtol, atol):
    """Autodiff Jacobian of (alpha, Phi) through a coordinate map against central differences."""
    _, derivative = jax.jit(lambda x, t: adapter.derivatives(None, x, t))(x, t)
    z, columns = np.append(x, t), []
    for i, step in enumerate([1e-6, 1e-6, 1e-6, 1e-11]):
        plus, minus = z+np.eye(4)[i]*step, z-np.eye(4)[i]*step
        columns.append((adapter.potentials(None, plus[:3], plus[3])
                        -adapter.potentials(None, minus[:3], minus[3]))/(2*step))
    np.testing.assert_allclose(derivative, np.stack(columns, axis=1), rtol=rtol, atol=atol)


def test_boozer_adapter_includes_coordinate_map_derivatives():
    mapping = lambda x: jnp.array([x[0], x[1]+.2*jnp.sin(x[2]), x[2]+.1*x[0]*jnp.sin(x[1])])
    adapter = MappedBoozerPerturbation(equilibrium(), spectrum(np.pi/2), mapping)
    assert_chain_rule(adapter, jnp.array([.35, .7, .3]), 1.3e-6, 1e-6, 1e-7)


def test_adaptive_trace_uses_constant_mu_while_inductive_field_changes_energy():
    field = ShearedField(twist=0.)
    particles = Particles(initial_xyz=jnp.array([[.3, .2, .1], [.4, .5, .2]]),
                          initial_vparallel_over_v=jnp.array([.65, -.4]))
    trace = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles,
                    perturbation=Induction(), maxtime=1.5e-5, timestep=2e-8,
                    times_to_trace=17, atol=1e-10, rtol=1e-10, max_steps=4096,
                    progress=False, devices=jax.devices()[:1])
    states, times = np.asarray(trace.trajectories), np.asarray(trace.times)
    k = CHARGE*5./MASS*.003
    expected_v = np.asarray(particles.initial_vparallel)[:, None]-k*(np.sin(7.5e5*times+.4)-np.sin(.4))
    expected_z = (np.asarray(particles.initial_xyz)[:, 2:3]
                  +(np.asarray(particles.initial_vparallel)[:, None]+k*np.sin(.4))*times
                  +k/7.5e5*(np.cos(7.5e5*times+.4)-np.cos(.4)))
    assert states.shape == (2, 17, 5)
    assert np.max(abs(states[:, :, 3]-expected_v))/SPEED < 1e-8
    np.testing.assert_allclose(states[:, :, 2], expected_z, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(states[:, :, 4], np.broadcast_to(states[:, :1, 4], states[:, :, 4].shape), rtol=1e-14)
    assert np.max(abs(np.asarray(trace.energy())/float(particles.energy)-1)) > .01


def test_native_mode_amplitude_gradient_passes_through_the_existing_rhs():
    field, point = ShearedField(twist=0.), jnp.array([.4, .7, .2])

    def objective(amplitude):
        wave = AnalyticalVmecAlfvenMode(3, 2, 9e5, amplitude)
        return velocity(field, wave, point)[0][0]

    ad = float(jax.grad(objective)(2e4))
    fd = float((objective(2e4+1.)-objective(2e4-1.))/2)
    assert abs(ad) > 1e-8
    assert ad == pytest.approx(fd, rel=1e-6)


def test_unsupported_models_and_fixed_energy_shortcut_are_rejected():
    with pytest.raises(ValueError, match="needs the conserved magnetic moment"):
        _guiding_center_velocity(ShearedField(), Electric_field_zero(), CHARGE, MASS,
                                  jnp.array([.4, .7, .2]), .7*SPEED, energy=3.5e6*ONE_EV,
                                  perturbation=Wave())
    with pytest.raises(ValueError, match="model GuidingCenter or GuidingCenterAdaptative"):
        Tracing(model="GuidingCenterCollisions", perturbation=Wave())
    with pytest.raises(ValueError, match="does not continue outside the LCFS"):
        Tracing(model="GuidingCenterAdaptative", perturbation=Wave(), exterior_field=ShearedField())
    with pytest.raises(TypeError, match="GuidingCenterPerturbation"):
        Tracing(model="GuidingCenterAdaptative", perturbation=object())


@pytest.fixture(scope="module")
def transformed():
    Booz_xform = pytest.importorskip("booz_xform_jax").Booz_xform
    from essos.fields import open_wout_dataset, wout_nc_path
    booz = Booz_xform(verbose=0, mboz=16, nboz=16)
    with wout_nc_path(WOUT) as nc_path:
        booz.read_wout(str(nc_path), flux=False)
    booz.run()
    with open_wout_dataset(WOUT) as nc:
        dpsi_ds = float(nc.variables["phi"][-1]) / (2*np.pi)
    return booz, VmecBoozerMap.from_booz_xform(booz), BoozerField.from_booz_xform(booz, dpsi_ds=dpsi_ds, angle_grid=None)


def test_vmec_boozer_map_agrees_with_booz_xform_and_chain_rule(transformed):
    booz, mapping, background = transformed
    j = len(booz.s_b)//2
    point = jnp.array([booz.s_b[j], .7, .3])
    mapped = mapping(point)
    nu = np.sin(float(mapped[1])*np.asarray(booz.xm_b)
                -float(mapped[2])*np.asarray(booz.xn_b))@np.asarray(booz.numns_b)[:, j]
    assert float(mapped[2]-point[2]) == pytest.approx(nu, abs=2e-6)
    np.testing.assert_allclose(mapping.inverse(mapped), point, atol=2e-13)
    wave = AnalyticalAlfvenMode(15, 7, 399000., 1e4, regularize_axis=False)
    adapter = MappedBoozerPerturbation(background, wave, mapping)
    assert adapter.axis_stop_threshold() == 1e-8
    assert_chain_rule(adapter, point, 1e-6, 2e-6, 1e-6)


def test_wave_inner_cutoff_is_separate_from_lcfs_loss_and_failure(transformed):
    _, mapping, background = transformed
    field = Vmec(str(WOUT), ntheta=8, nphi=8, mode_tolerance=.01)
    # An enlarged cutoff exercises both t=0 stopping and a root-found crossing cheaply.
    wave = AnalyticalAlfvenMode(3, 2, 9e5, 1e3, regularize_axis=False, axis_stop_s=.36)
    adapter = MappedBoozerPerturbation(background, wave, mapping)
    particles = Particles(initial_xyz=jnp.array([[.35, .7, .3]]), initial_vparallel_over_v=jnp.array([.65]))
    speed = particles.total_speed
    angles = jnp.linspace(0., 2*jnp.pi, 9)[:-1]

    def radial_speed(theta):
        point = jnp.array([.36, theta, .3])
        mu = particles.mass*speed**2*(1-.65**2)/(2*field.AbsB(point))
        state = jnp.concatenate([point, jnp.array([.65*speed, mu])])
        return GuidingCenterMu(0., state, (field, particles, Electric_field_zero(), adapter))[0]

    speeds = jax.jit(jax.vmap(radial_speed))(angles)
    inward = int(jnp.argmin(speeds))
    assert speeds[inward] < 0
    moving = jnp.array([.36-float(speeds[inward])*5e-9, angles[inward], .3])
    particles = Particles(initial_xyz=jnp.vstack([particles.initial_xyz, moving]),
                          initial_vparallel_over_v=jnp.array([.65, .65]))
    trace = Tracing(field=field, particles=particles, model="GuidingCenterAdaptative", perturbation=adapter,
                    maxtime=2e-8, timestep=1e-9, times_to_trace=3, max_steps=32, progress=False,
                    devices=jax.devices()[:1])
    assert trace.status[0] == 6 and trace.axis_stopped[0] and trace.axis_stop_times[0] == 0.
    assert trace.status[1] == 6 and 0 < trace.axis_stop_times[1] < 2e-8
    assert trace.axis_stop_states[1, 0] == pytest.approx(.36, abs=1e-9)
    assert not trace.failed.any() and not trace.boundary_hits.any()
    np.testing.assert_allclose(trace.axis_stop_states[0, :3], particles.initial_xyz[0])


def wave_trace(devices=None, **kwargs):
    field = Vmec(str(WOUT), ntheta=8, nphi=8, mode_tolerance=.01)
    particles = Particles(initial_xyz=jnp.array([[.3, .1, .2], [.6, 2., 1.], [.9, 4., .5]]),
                          initial_vparallel_over_v=jnp.array([.4, -.7, .1]))
    return Tracing(field=field, particles=particles, model="GuidingCenterAdaptative", maxtime=2e-6, times_to_trace=5,
                   progress=False, devices=devices or jax.devices("cpu")[:1], **kwargs)


def compare_wave_devices():
    assert len(jax.devices()) == 2
    wave = AnalyticalVmecAlfvenMode(3, 2, 9e5, 2e4, radial_center=.4, radial_width=.5)
    one, two = wave_trace(perturbation=wave), wave_trace(jax.devices(), perturbation=wave)
    np.testing.assert_array_equal(two.status, one.status)
    np.testing.assert_allclose(two.trajectories, one.trajectories, rtol=1e-6, atol=1e-9)


def test_the_wave_in_the_pool_on_two_cpu_devices_gives_the_orbits_of_one():
    env = os.environ | {"ESSOS_CPU_DEVICES": "2", "JAX_PLATFORMS": "cpu"}
    env.pop("XLA_FLAGS", None)
    out = subprocess.run([sys.executable, "-c", "from tests.test_native_gc_perturbations import compare_wave_devices; compare_wave_devices()"], env=env, capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr[-2000:]


def test_the_wave_runs_through_the_pool_one_slot_at_a_time_on_cpu_with_the_orbits_of_the_blocks(monkeypatch):
    wave = AnalyticalVmecAlfvenMode(3, 2, 9e5, 2e4, radial_center=.4, radial_width=.5)
    seen, original = [], pool.trace

    def run(serial):
        def record(*a, **k):
            seen.append(k.get("serial"))
            return original(*a, **(k | {"serial": serial}))
        monkeypatch.setattr(pool, "trace", record)
        _compiled_solver.cache_clear()
        return wave_trace(perturbation=wave)
    blocks, one = run(False), run(True)
    assert seen == [True, True]
    np.testing.assert_array_equal(one.status, blocks.status)
    np.testing.assert_allclose(one.trajectories, blocks.trajectories, rtol=1e-7, atol=1e-12)


def test_a_wave_of_zero_amplitude_and_no_wave_trace_the_same_orbits_on_the_pool_and_on_diffrax():
    from essos.dynamics import _guiding_center_velocity
    zero = AnalyticalVmecAlfvenMode(3, 2, 9e5, 0.)
    plain, null = wave_trace(), wave_trace(perturbation=zero)
    assert len(plain.args) == 3 and not plain._mu_state and not hasattr(plain, "axis_stopped")
    assert len(null.args) == 4 and null.trajectories.shape[-1] == 5 and not null.axis_stopped.any()
    np.testing.assert_array_equal(null.status, plain.status)
    # mu is carried instead of being recomputed from the energy: the same orbits to the tolerance of the solve
    np.testing.assert_allclose(null.trajectories[..., :4], plain.trajectories, rtol=1e-6, atol=1e-9)
    # The Diffrax path (a user solver forces it) agrees with the pool for the wave.
    wave = AnalyticalVmecAlfvenMode(3, 2, 9e5, 2e4, radial_center=.4, radial_width=.5)
    import diffrax
    pooled, stepped = wave_trace(perturbation=wave), wave_trace(perturbation=wave, solver=diffrax.Dopri8())
    np.testing.assert_allclose(stepped.trajectories, pooled.trajectories, rtol=1e-6, atol=1e-8)
    assert np.abs(pooled.trajectories[..., :4] - plain.trajectories).max() > 1e-6


def test_an_inner_cutoff_stops_orbits_in_the_pool_and_on_diffrax_alike(transformed):
    import diffrax
    _, mapping, background = transformed
    wave = MappedBoozerPerturbation(background, AnalyticalAlfvenMode(3, 2, 9e5, 1e3, regularize_axis=False,
                                                                     axis_stop_s=.36), mapping)
    starts = jnp.array([[.35, .7, .3], [.5, .7, .3], [.4, 1., .3]])
    field = Vmec(str(WOUT), ntheta=8, nphi=8, mode_tolerance=.01)
    particles = Particles(initial_xyz=starts, initial_vparallel_over_v=jnp.array([.65, -.3, -.9]))
    results = [Tracing(field=field, particles=particles, model="GuidingCenterAdaptative", perturbation=wave,
                       maxtime=4e-6, timestep=1e-9, times_to_trace=5, progress=False, devices=jax.devices("cpu")[:1],
                       **extra) for extra in ({}, {"solver": diffrax.Dopri8()})]
    for trace in results:
        assert trace.axis_stopped[0] and trace.axis_stop_times[0] == 0. and trace.status[0] == 6
        assert not trace.failed.any()
    np.testing.assert_array_equal(results[0].status, results[1].status)
    np.testing.assert_allclose(results[0].axis_stop_times, results[1].axis_stop_times, rtol=1e-6)


@pytest.mark.parametrize("name, model", [("condition", "GuidingCenterAdaptative"), ("stopping_criteria", "GuidingCenter")])
def test_an_inner_cutoff_also_stops_orbits_with_a_user_condition(transformed, name, model):
    _, mapping, background = transformed
    wave = MappedBoozerPerturbation(background, AnalyticalAlfvenMode(3, 2, 9e5, 1e3, regularize_axis=False,
                                                                     axis_stop_s=.36), mapping)
    field = Vmec(str(WOUT), ntheta=8, nphi=8, mode_tolerance=.01)
    # Two orbits start within the cutoff, one of them on the axis, one drifts into it, one reaches the user's surface.
    particles = Particles(initial_xyz=jnp.array([[.35, .7, .3], [0., .7, .3], [.37, -.7, -.3], [.5, .7, .3], [.4, 1., .3]]),
                          initial_vparallel_over_v=jnp.array([.65, .65, .65, -.3, -.9]))
    kwargs = dict(field=field, particles=particles, perturbation=wave, maxtime=4e-6, timestep=1e-8, times_to_trace=5,
                  progress=False, devices=jax.devices("cpu")[:1])
    default = Tracing(**kwargs, model="GuidingCenterAdaptative")
    trace = Tracing(**kwargs, model=model, **{name: lambda t, y, args, **kw: .52 - y[0]})
    np.testing.assert_array_equal(trace.axis_stopped, [True, True, True, False, False])
    np.testing.assert_array_equal(trace.stopped, [False, False, False, True, False])
    np.testing.assert_array_equal(trace.axis_stop_times[:2], 0.)
    np.testing.assert_array_equal(trace.axis_stop_states[:2, :3], particles.initial_xyz[:2])
    assert 0 < trace.axis_stop_times[2] < 4e-6
    np.testing.assert_allclose(trace.axis_stop_times, default.axis_stop_times, rtol=1e-6)
    np.testing.assert_allclose(trace.axis_stop_states[2, 0], .36, atol=1e-9)
    assert trace._end_states[3, 0] == pytest.approx(.52, abs=1e-9)
    assert not trace.failed.any() and trace.total_particles_lost == 0
    if name == "stopping_criteria":
        np.testing.assert_array_equal(trace.event_mask, trace.stopped)
        np.testing.assert_array_equal(trace.trace()[1], trace.stopped)


def test_mapped_wave_rejects_invalid_maps_and_unmapped_axis_cutoffs():
    background = equilibrium()
    with pytest.raises(TypeError, match="BoozerPerturbation"):
        MappedBoozerPerturbation(background, None, lambda x: x)
    with pytest.raises(TypeError, match="coordinate_map must be callable"):
        MappedBoozerPerturbation(background, spectrum(np.pi/2), None)
    singular = AnalyticalAlfvenMode(3, 2, 9e5, 1e3, regularize_axis=False)
    with pytest.raises(ValueError, match="inner boundary"):
        MappedBoozerPerturbation(background, singular, lambda x: x)
