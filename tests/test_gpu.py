"""Small jitted forward and gradient checks, run on the GPU runner with `pytest -m gpu`.

They are cheap enough to also pass on CPU, where they run with the rest of the suite.
"""
import jax
import jax.numpy as jnp
import pytest

from essos.coils import Coils, Curves
from essos.dynamics import Tracing
from essos.fields import BiotSavart

pytestmark = pytest.mark.gpu

RADIUS, CURRENT, Z = 1.3, 2.5e5, 0.4


def _loop(current=CURRENT):
    dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(RADIUS).at[0, 1, 1].set(RADIUS)
    return Coils(Curves(dofs, n_segments=64, nfp=1, stellsym=False), jnp.array([current]))


def _axis_bz(current=CURRENT):
    # mu_0 I R^2 / (2 (R^2 + z^2)^{3/2}) for an ideal loop
    return 2.0e-7 * jnp.pi * current * RADIUS**2 / (RADIUS**2 + Z**2) ** 1.5


def test_biot_savart_jit_matches_analytic_loop_on_axis():
    field = BiotSavart(_loop())
    B = jax.jit(field.B)(jnp.array([0.0, 0.0, Z]))
    assert jnp.allclose(B, jnp.array([0.0, 0.0, _axis_bz()]), rtol=1e-4, atol=1e-4 * _axis_bz())


def test_biot_savart_batched_points_are_finite():
    field = BiotSavart(_loop())
    points = jnp.stack([jnp.array([0.1 * i, 0.0, Z]) for i in range(8)])
    B = jax.jit(jax.vmap(field.B))(points)
    assert B.shape == (8, 3) and bool(jnp.all(jnp.isfinite(B)))


def test_biot_savart_jacobian_is_traceless():
    field = BiotSavart(_loop())
    J = jax.jit(jax.jacfwd(field.B))(jnp.array([0.2, 0.1, Z]))
    scale = jnp.max(jnp.abs(J))
    assert abs(float(jnp.trace(J))) < 1e-4 * float(scale)


def test_gradient_of_field_with_respect_to_dofs_matches_analytic_loop():
    coils = _loop()
    point = jnp.array([0.0, 0.0, Z])

    def bz(dofs):
        return BiotSavart(coils.with_dofs(dofs)).B(point)[2]

    g = jax.jit(jax.grad(bz))(coils.dofs)
    # The public current DOF is normalized: current = currents_scale * dof.
    current_index = coils.dof_names.index("coil[0].current")
    assert jnp.allclose(g[current_index] / coils.currents_scale, _axis_bz() / CURRENT, rtol=1e-4)
    # Scaling the radius moves the on-axis field by dBz/dR.
    q = RADIUS**2 + Z**2
    dbz_dr = 2.0e-7 * jnp.pi * CURRENT * RADIUS * (2.0 * Z**2 - RADIUS**2) * q**-2.5
    radius_dofs = [coils.dof_names.index(n) for n in ("coil[0].xc(1)", "coil[0].ys(1)")]
    assert jnp.allclose(g[radius_dofs[0]] + g[radius_dofs[1]], dbz_dr, rtol=1e-4)


def test_field_line_tracing_in_a_coil_field_is_differentiable():
    field = BiotSavart(_loop())

    def end_z(x0):
        tracing = Tracing(field=field, model="FieldLine", initial_conditions=x0,
                          maxtime=1e-2, timestep=1e-3, times_to_trace=3)
        return tracing.trajectories[0, -1, 2]

    x0 = jnp.array([[0.1, 0.0, Z]])
    assert bool(jnp.isfinite(end_z(x0)))
    assert bool(jnp.all(jnp.isfinite(jax.grad(end_z)(x0))))


def test_electric_and_time_dependent_fields_jit_and_grad():
    from essos.constants import ELEMENTARY_CHARGE, PROTON_MASS
    from essos.dynamics import Particles
    from essos.electric_field import ElectricField
    from essos.fields import TimeDependentField

    base = BiotSavart(_loop())
    td = TimeDependentField([base], lambda t, p: jnp.array([1.0 + p[0] * t]), params=jnp.array([2.0]), inductive=True)
    ef = ElectricField(potential=lambda x, p: 0.5 * p[0] * jnp.sum(x**2), params=jnp.array([50.0]))
    pt = jnp.array([0.2, 0.0, Z])
    assert bool(jnp.all(jnp.isfinite(jax.jit(td.E_inductive)(pt, 0.1))))
    assert jnp.allclose(jax.jit(ef.E)(pt), -50.0 * pt, rtol=1e-12)

    def end_energy(phi_scale):
        efield = ElectricField(potential=lambda x, p: 0.5 * p * x[2] ** 2, params=phi_scale)
        particles = Particles(
            initial_xyz=jnp.array([[0.2, 0.0, Z]]),
            initial_xyz_fullorbit=jnp.array([[0.2, 0.0, Z]]),
            initial_vxvyvz=jnp.array([[0.0, 1e4, 2e4]]),
            mass=PROTON_MASS,
            charge=ELEMENTARY_CHARGE,
        )
        tr = Tracing(field=base, electric_field=efield, particles=particles, model="FullOrbit_Boris",
                     maxtime=2e-6, timestep=1e-7, times_to_trace=3, progress=False)
        return tr.energy()[0, -1]

    assert bool(jnp.isfinite(jax.jit(jax.grad(end_energy))(100.0)))


def test_neutral_argon_collision_rates_jit_and_vmap():
    from essos.background_species import BackgroundSpecies, nu_D_ab, nu_par_ab, nu_s_ab
    from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS

    sp = BackgroundSpecies(
        2,
        jnp.array([ELECTRON_MASS / PROTON_MASS, 39.948]),
        jnp.array([-1.0, 0.0]),
        jnp.array([1e20, 5e23]),
        jnp.array([1.5, 0.4]),
        cross_sections=[None, "Ar"],
    )
    speeds = jnp.geomspace(1e5, 3e6, 8)
    rates = jax.jit(jax.vmap(lambda v: jnp.sum(jax.vmap(
        lambda b: nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, b, v, jnp.zeros(3), sp)
        + nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, b, v, jnp.zeros(3), sp)
        + nu_par_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, b, v, jnp.zeros(3), sp)
    )(sp.species_indeces))))(speeds)
    assert rates.shape == (8,) and bool(jnp.all(rates > 0))
