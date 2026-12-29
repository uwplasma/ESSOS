"""Independent checks of the (vpar, mu) guiding-centre collision SDEs.

In a uniform field the guiding-centre phase-space Jacobian is constant in
(vpar, mu), so the Fokker-Planck operator in Landau form
``d_t f = d_i(-K_i f + D_ij d_j f)`` with friction ``K = -nu_s (vpar, 2 mu)``
has Ito drift ``A_i = K_i + d_j D_ij``.  ``D`` is the velocity-space tensor
``(D_par vhat vhat + D_perp (1 - vhat vhat)) / m**2`` mapped to (vpar, mu).
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from essos.background_species import JOULE_PER_EV, BackgroundSpecies, nu_D_ab, nu_par_ab, nu_s_ab
from essos.constants import ELEMENTARY_CHARGE, PROTON_MASS, SPEED_OF_LIGHT
from essos.dynamics import (GuidingCenterCollisionsDiffusion, LorentzCollisionsDiffusion, LorentzCollisionsDrift, GuidingCenterCollisionsDiffusionMu, GuidingCenterCollisionsDriftMuIto,
                            GuidingCenterCollisionsDriftMuStratonovich)

B0 = 2.0
M = PROTON_MASS
Q = ELEMENTARY_CHARGE


class _UniformField:
    def AbsB(self, x):
        return B0

    def B_contravariant(self, x):
        return jnp.array([0.0, 0.0, B0])

    B_covariant = B_contravariant

    def dAbsB_by_dX(self, x):
        return jnp.zeros(3)

    kappa = curl_b = dAbsB_by_dX

    def sqrtg(self, x):
        return 1.0

    B = B_contravariant

    def to_xyz(self, x):
        return x


class _NoE:
    def E_covariant(self, x):
        return jnp.zeros(3)


class _Particle:
    mass = M
    charge = Q


FIELD, PARTICLE, EFIELD = _UniformField(), _Particle(), _NoE()
X0 = jnp.array([1.0, 0.0, 0.0])


def _species(T_eV):
    return BackgroundSpecies(1, jnp.array([1.0]), jnp.array([1.0]), jnp.array([1e20]), jnp.array([T_eV]))


def _rates(z, species):
    vpar, mu = z
    v = jnp.sqrt(vpar**2 + 2 * mu * B0 / M)
    return [f(M, Q, 0, v, X0, species) for f in (nu_s_ab, nu_D_ab, nu_par_ab)]


def _D_reference(z, species):
    """Diffusion tensor in physical (vpar, mu), built from the velocity-space tensor."""
    vpar, mu = z
    vperp = jnp.sqrt(2 * mu * B0 / M)
    vec = jnp.array([vperp, 0.0, vpar])
    v = jnp.linalg.norm(vec)
    _, nu_D, nu_par = _rates(z, species)
    vhat = vec / v
    P = jnp.outer(vhat, vhat)
    Dv = (v**2 * nu_par / 2 * P + v**2 * nu_D / 2 * (jnp.eye(3) - P))
    J = jnp.array([[0.0, 0.0, 1.0], [M * vperp / B0, 0.0, 0.0]])  # d(vpar, mu)/d(vx, vy, vz)
    return J @ Dv @ J.T


def _ito_reference(z, species):
    nu_s = _rates(z, species)[0]
    K = -nu_s * jnp.array([z[0], 2 * z[1]])
    divD = jnp.einsum('ijj->i', jax.jacfwd(_D_reference)(z, species))
    return K + divD


_SCALE = jnp.array([SPEED_OF_LIGHT, SPEED_OF_LIGHT**2 * M])


def _code(fn, z, species):
    state = jnp.concatenate([X0, z / _SCALE])
    out = fn(0.0, state, (FIELD, PARTICLE, EFIELD, species, 1.0))
    return out[3:] * _SCALE


def _code_sigma(z, species):
    state = jnp.concatenate([X0, z / _SCALE])
    out = GuidingCenterCollisionsDiffusionMu(0.0, state, (FIELD, PARTICLE, EFIELD, species, 1.0))
    return out[3:, 3:] * _SCALE[:, None]


POINTS = [(v, xi, T) for v in (3e5, 2e6) for xi in (-0.7, 0.3) for T in (100.0, 2000.0)]


def _z(v, xi):
    return jnp.array([xi * v, M * v**2 * (1 - xi**2) / (2 * B0)])


@pytest.mark.parametrize("v,xi,T", POINTS)
def test_diffusion_matrix_matches_velocity_space_tensor(v, xi, T):
    species, z = _species(T), _z(v, xi)
    sigma = _code_sigma(z, species)
    np.testing.assert_allclose(sigma @ sigma.T / 2, _D_reference(z, species), rtol=1e-9,
                               atol=1e-12 * np.abs(_D_reference(z, species)).max())


@pytest.mark.parametrize("v,xi,T", POINTS)
def test_ito_drift_matches_divergence_of_diffusion_tensor(v, xi, T):
    species, z = _species(T), _z(v, xi)
    expected = _ito_reference(z, species)
    np.testing.assert_allclose(_code(GuidingCenterCollisionsDriftMuIto, z, species), expected,
                               rtol=1e-8, atol=1e-10 * np.abs(expected).max())


@pytest.mark.parametrize("v,xi,T", POINTS)
def test_stratonovich_drift_is_ito_minus_noise_induced_drift(v, xi, T):
    species, z = _species(T), _z(v, xi)
    sigma = _code_sigma(z, species)
    dsigma = jax.jacfwd(_code_sigma)(z, species)  # [i, k, j] = d sigma_ik / d z_j
    expected = _ito_reference(z, species) - 0.5 * jnp.einsum('jk,ikj->i', sigma, dsigma)
    np.testing.assert_allclose(_code(GuidingCenterCollisionsDriftMuStratonovich, z, species), expected,
                               rtol=1e-7, atol=1e-9 * np.abs(expected).max())


@pytest.mark.parametrize("v,xi", [(3e5, -0.7), (6e5, 0.3), (2e6, 0.5)])
def test_maxwellian_at_background_temperature_has_zero_flux(v, xi):
    T = 1000.0
    species, z = _species(T), _z(v, xi)
    T_J = T * JOULE_PER_EV

    def f(z):
        return jnp.exp(-(M * z[0]**2 / 2 + z[1] * B0) / T_J)

    def Df(z):
        sigma = _code_sigma(z, species)
        return sigma @ sigma.T / 2 * f(z)

    advective = _code(GuidingCenterCollisionsDriftMuIto, z, species) * f(z)
    flux = advective - jnp.einsum('ijj->i', jax.jacfwd(Df)(z))
    np.testing.assert_allclose(flux, 0.0, atol=1e-8 * np.abs(advective).max())


def test_cold_background_speed_drift_is_slowing_down():
    # T_b -> 0: energy diffusion vanishes and pitch scattering conserves speed,
    # so the Ito drift of v = |v| reduces to -nu_s v.
    species, z = _species(1e-2), _z(2e6, 0.4)
    A = _code(GuidingCenterCollisionsDriftMuIto, z, species)
    sigma = _code_sigma(z, species)

    def speed(z):
        return jnp.sqrt(z[0]**2 + 2 * z[1] * B0 / M)

    ito_v = jax.grad(speed)(z) @ A + 0.5 * jnp.sum(jax.hessian(speed)(z) * (sigma @ sigma.T))
    nu_s = _rates(z, species)[0]
    np.testing.assert_allclose(ito_v, -nu_s * speed(z), rtol=1e-6)


@pytest.mark.parametrize("T", [100.0, 2000.0])
def test_full_orbit_drift_is_lorentz_force_plus_stratonovich_collision_drift(T):
    """Full-orbit SDE in velocity space: dv = (q/m) v x B dt - nu_s v dt + Stratonovich noise drift, with
    Ito drift -nu_s v + d_j D_ij and D = (v^2/2)(nu_par vhat vhat + nu_D (1 - vhat vhat))."""
    species = _species(T)
    v = jnp.array([4e5, -7e5, 1.2e6])
    args = (FIELD, PARTICLE, species)
    state = jnp.concatenate([X0, v])
    out = LorentzCollisionsDrift(0.0, state, args)
    np.testing.assert_allclose(out[:3], v)

    def rates(vv):
        s = jnp.linalg.norm(vv)
        return [f(M, Q, 0, s, X0, species) for f in (nu_s_ab, nu_D_ab, nu_par_ab)]

    def D(vv):
        nu_s, nu_D, nu_par = rates(vv)
        P = jnp.outer(vv, vv) / (vv @ vv)
        return (vv @ vv) / 2 * (nu_par * P + nu_D * (jnp.eye(3) - P))

    sigma = lambda vv: LorentzCollisionsDiffusion(0.0, jnp.concatenate([X0, vv]), args)[3:, 3:]
    np.testing.assert_allclose(sigma(v) @ sigma(v).T / 2, D(v), rtol=1e-9)
    ito = -rates(v)[0] * v + jnp.einsum("ijj->i", jax.jacfwd(D)(v))
    strat = ito - 0.5 * jnp.einsum("jk,ikj->i", sigma(v), jax.jacfwd(sigma)(v))
    lorentz = Q / M * jnp.cross(v, jnp.array([0.0, 0.0, B0]))
    np.testing.assert_allclose(out[3:] - lorentz, strat, rtol=1e-7, atol=1e-9 * np.abs(strat).max())


def _electron_bath(density=1e20):
    """Electrons at 1 keV; the test proton's Coulomb logarithm uses the bath electrons and stays finite at v = 0."""
    from essos.constants import ELECTRON_MASS
    return BackgroundSpecies(1, jnp.array([ELECTRON_MASS / PROTON_MASS]), jnp.array([-1.0]),
                             jnp.array([density]), jnp.array([1e3]))


def test_full_orbit_collisions_without_background_reduce_to_the_lorentz_force():
    """Zero density: no collisions, so dv/dt = (q/m) v x B and the noise vanishes, with finite derivatives."""
    args = (FIELD, PARTICLE, _electron_bath(0.0))
    state = jnp.concatenate([X0, jnp.array([4e5, -7e5, 1.2e6])])
    lorentz = Q / M * jnp.cross(state[3:], jnp.array([0.0, 0.0, B0]))
    np.testing.assert_array_equal(LorentzCollisionsDrift(0.0, state, args)[3:], lorentz)
    np.testing.assert_array_equal(LorentzCollisionsDiffusion(0.0, state, args), jnp.zeros((6, 6)))
    rotation = Q * B0 / M * jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    for jacobian in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jacobian(lambda y: LorentzCollisionsDrift(0.0, y, args))(state)[3:, 3:],
                                   rotation, rtol=0, atol=1e-12 * Q * B0 / M)


def test_full_orbit_collisions_at_rest_are_isotropic_velocity_diffusion():
    """As v -> 0, nu_D -> nu_par and D = v^2 nu_par / 2 -> D0 = gamma n G'(0) / v_tb with G'(0) = 2 / (3 sqrt(pi))
    (Helander and Sigmar 2002, ch. 3): the noise is sqrt(2 D0) I and the drift, radial and of order v, is zero.
    The drift Jacobian at rest is the limit of a central difference over speeds v << v_tb."""
    from essos.background_species import gamma_ab
    species = _electron_bath()
    args = (FIELD, PARTICLE, species)
    v_tb = float(species.get_v_thermal(0, X0))
    D0 = float(gamma_ab(M, Q, 0, 0.0, X0, species)) * 1e20 * 2 / (3 * np.sqrt(np.pi)) / v_tb
    rest = jnp.concatenate([X0, jnp.zeros(3)])
    np.testing.assert_array_equal(LorentzCollisionsDrift(0.0, rest, args), jnp.zeros(6))
    np.testing.assert_allclose(LorentzCollisionsDiffusion(0.0, rest, args)[3:, 3:], np.sqrt(2 * D0) * np.eye(3),
                               rtol=1e-12)
    slow = jnp.concatenate([X0, 1e-6 * v_tb * jnp.array([0.6, 0.0, 0.8])])
    np.testing.assert_allclose(LorentzCollisionsDiffusion(0.0, slow, args)[3:, 3:], np.sqrt(2 * D0) * np.eye(3),
                               rtol=1e-11, atol=1e-11 * np.sqrt(2 * D0))  # anisotropy is O((v / v_tb)^2)
    drift = lambda y: LorentzCollisionsDrift(0.0, y, args)[3:]
    h = 1e-4 * v_tb
    central = jnp.stack([(drift(rest.at[3 + k].set(h)) - drift(rest.at[3 + k].set(-h))) / (2 * h)
                         for k in range(3)], axis=1)
    for jacobian in (jax.jacfwd, jax.jacrev):
        J = jacobian(drift)(rest)[:, 3:]
        assert jnp.isfinite(J).all()
        np.testing.assert_allclose(J, central, rtol=1e-6, atol=1e-6 * float(jnp.abs(J).max()))


@pytest.mark.parametrize("v,T", [(3e5, 1000.0), (6e5, 2000.0)])
def test_noise_amplitude_is_the_speed_and_pitch_noise_and_continuous_at_zero_pitch(v, T):
    """sigma = d(vpar, mu)/d(v, xi) diag(v sqrt(nu_par), sqrt((1 - xi^2) nu_D)), the speed and pitch noise of the
    Boozer and Kuo-Petravic operator mapped to (vpar, mu). It is smooth across xi = 0, where a factor built from
    the eigenvectors of D changes sign whenever nu_D < 4 nu_par (both cases here). Tolerance 1e-12 relative
    for the closed form; sigma(+eps) - sigma(-eps) = O(eps), checked to 1e-6 of |sigma| at eps = 1e-8, rows
    in units of v and m v^2/B."""
    species = _species(T)
    for xi in (-0.7, 0.3):
        z = _z(v, xi)
        _, nu_D, nu_par = _rates(z, species)
        jac = jnp.array([[xi, v], [M * v * (1 - xi**2) / B0, -M * v**2 * xi / B0]])
        expected = jac * jnp.array([v * jnp.sqrt(nu_par), jnp.sqrt((1 - xi**2) * nu_D)])[None, :]
        np.testing.assert_allclose(_code_sigma(z, species), expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())
    units = jnp.array([[v], [M * v**2 / B0]])
    above, below = (_code_sigma(_z(v, s * 1e-8), species) / units for s in (1.0, -1.0))
    np.testing.assert_allclose(above, below, rtol=0, atol=1e-6 * float(np.abs(above).max()))


@pytest.mark.parametrize("T", [100.0, 2000.0])
def test_stratonovich_drift_is_continuous_at_full_pitch(T):
    """The noise-induced drift is finite at |xi| = 1 (h dh/dxi = -xi nu_D), so the Stratonovich drift at xi = 1
    is the limit of its values at xi < 1: relative difference below 1e-6 at xi = 1 - 1e-9."""
    species = _species(T)
    for sign in (1.0, -1.0):
        at = _code(GuidingCenterCollisionsDriftMuStratonovich, _z(6e5, sign), species)
        near = _code(GuidingCenterCollisionsDriftMuStratonovich, _z(6e5, sign * (1 - 1e-9)), species)
        assert np.all(np.isfinite(at))
        np.testing.assert_allclose(at, near, rtol=1e-6, atol=1e-6 * np.abs(near).max())


@pytest.mark.parametrize("xi", [0.3, 1e-8, 1.0])
def test_noise_and_stratonovich_drift_have_matching_forward_and_reverse_derivatives(xi):
    """jvp and vjp of the noise and of the Stratonovich drift agree (<u, J t> = <J^T u, t>) to 1e-10 relative,
    and the jvp of the drift matches a centred difference to 1e-5 away from |xi| = 1."""
    species, z = _species(1000.0), _z(6e5, xi)
    tangent, cotangent = jnp.array([0.3 * 6e5, 0.2 * M * 6e5**2 / B0]), jnp.array([1.0, 2.0])

    def drift(z):
        return _code(GuidingCenterCollisionsDriftMuStratonovich, z, species)

    for fn in (lambda z: _code_sigma(z, species)[:, 0], lambda z: _code_sigma(z, species)[:, 1], drift):
        out, forward = jax.jvp(fn, (z,), (tangent,))
        reverse = jax.vjp(fn, z)[1](cotangent)[0]
        assert np.all(np.isfinite(forward))
        np.testing.assert_allclose(cotangent @ forward, reverse @ tangent, rtol=1e-10,
                                   atol=1e-10 * float(np.abs(cotangent).max() * np.abs(forward).max()))
    if xi < 1.0:
        eps = 1e-6
        centred = (drift(z + eps * tangent) - drift(z - eps * tangent)) / (2 * eps)
        np.testing.assert_allclose(jax.jvp(drift, (z,), (tangent,))[1], centred, rtol=1e-5,
                                   atol=1e-5 * np.abs(centred).max())


@pytest.mark.slow
def test_fixed_step_mu_paths_converge_on_one_brownian_path():
    """Stratonovich Milstein on the (vpar, mu) collision SDE, 200 markers, protons at v = 3e5 m/s, xi = 0.3 in a
    1 keV proton bath at 1e20 m^-3, over 0.1/nu_D: on one Brownian path the end state at dt = T/32 approaches the
    one at T/512 as dt^(1/2) (strong order 1/2 for noncommuting noise). With a noise factor that flips sign at
    xi = 0 the paths do not converge (relative error 0.4). Tolerance: relative error below 0.05."""
    import diffrax
    species = _species(1000.0)
    v0, xi0 = 3e5, 0.3
    T = 0.1 / float(_rates(_z(v0, xi0), species)[1])
    y0 = jnp.concatenate([X0, _z(v0, xi0) / _SCALE])
    args = (FIELD, PARTICLE, EFIELD, species, 0.0)

    def end(key, n):
        bm = diffrax.VirtualBrownianTree(0.0, T, tol=T / 2**10, shape=(5,), key=key)
        terms = diffrax.MultiTerm(diffrax.ODETerm(GuidingCenterCollisionsDriftMuStratonovich),
                                  diffrax.ControlTerm(GuidingCenterCollisionsDiffusionMu, bm))
        y = diffrax.diffeqsolve(terms, diffrax.StratonovichMilstein(), 0.0, T, T / n, y0, args=args,
                                max_steps=n + 2).ys[-1, 3:]
        return y * _SCALE / jnp.array([v0, M * v0**2 / (2 * B0)])

    keys = jax.random.split(jax.random.PRNGKey(0), 200)
    coarse, fine = (jax.jit(jax.vmap(lambda k: end(k, n)))(keys) for n in (32, 512))
    assert np.all(np.isfinite(fine))
    assert float(jnp.sqrt(jnp.mean(jnp.sum((coarse - fine)**2, axis=1)))) < 0.05


def _electron_in_electron_bath(density=1e20, T=1000.0):
    """Electrons on a 1 keV electron bath: the electron-electron Coulomb logarithm does not depend on the speed."""
    from essos.constants import ELECTRON_MASS
    particle = type("Electron", (), {"mass": ELECTRON_MASS, "charge": -Q})()
    species = BackgroundSpecies(1, jnp.array([ELECTRON_MASS / PROTON_MASS]), jnp.array([-1.0]),
                                jnp.array([density]), jnp.array([T]))
    return particle, species


def _fixed_step_run(model, y0, species, particle, dt, n, keys, saveat=None):
    """The fixed-step collision model of Tracing, without guiding-centre motion, on a uniform field.
    y0 is one launch state or one per key."""
    import diffrax
    from essos import dynamics
    drift, kick, solver, dim = dynamics._SDE_MODELS[model]
    args = (FIELD, particle, EFIELD, species, 0.0)

    def run(key, y0):
        bm = diffrax.VirtualBrownianTree(0.0, n * dt, tol=dt / 4, shape=(dim,), key=key)
        split = solver is getattr(dynamics, "_CollisionSplitStep", None)
        noise = dynamics._CollisionKick(kick, bm) if split else diffrax.ControlTerm(kick, bm)
        terms = diffrax.MultiTerm(diffrax.ODETerm(drift), noise)
        return diffrax.diffeqsolve(terms, solver(), 0.0, n * dt, dt, y0, args=args, max_steps=n + 2,
                                   saveat=saveat or diffrax.SaveAt(t1=True)).ys
    return jax.vmap(run, in_axes=(0, 0 if jnp.ndim(y0) == 2 else None))(keys, y0)


def _speed_pitch(model, y, mass):
    if "Mu" in model:
        vpar, mu = y[..., 3] * SPEED_OF_LIGHT, y[..., 4] * SPEED_OF_LIGHT**2 * mass
        v = jnp.sqrt(vpar**2 + 2 * mu * B0 / mass)
        return v, vpar / v, mu
    return y[..., 3], y[..., 4], mass * y[..., 3]**2 * (1 - y[..., 4]**2) / (2 * B0)


def _launch(model, v, xi, mass):
    if "Mu" in model:
        return jnp.concatenate([X0, jnp.array([xi * v / SPEED_OF_LIGHT,
                                               mass * v**2 * (1 - xi**2) / (2 * B0) / (SPEED_OF_LIGHT**2 * mass)])])
    return jnp.concatenate([X0, jnp.array([v, xi])])


@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
def test_collision_steps_stay_in_velocity_space_near_rest_and_at_full_pitch(model):
    """mu >= 0, |xi| <= 1 and v >= 0 are coordinate boundaries of the gyro-averaged velocity, not physical ones,
    and the collision rates grow as 1/v^2 at rest. 200 electrons launched at 1e-3 v_t with xi = 1 take 50 steps
    of nu_s(v_t) dt = 0.05 (nu dt of order 1e5 at the launch speed). Every state stays finite and inside
    v >= 0, mu >= 0, |xi| <= 1, and the mean energy is of the order of the bath temperature."""
    particle, species = _electron_in_electron_bath()
    m = particle.mass
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    dt = 0.05 / float(nu_s_ab(m, particle.charge, 0, vt, X0, species))
    import diffrax
    ys = _fixed_step_run(model, _launch(model, 1e-3 * vt, 1.0, m), species, particle, dt, 50,
                         jax.random.split(jax.random.PRNGKey(7), 200), saveat=diffrax.SaveAt(ts=jnp.arange(51) * dt))
    v, xi, mu = _speed_pitch(model, ys, m)
    assert np.all(np.isfinite(ys))
    assert np.all(v >= 0) and np.all(mu >= 0) and np.all(np.abs(xi) <= 1)
    energy = float(jnp.mean(0.5 * m * v[:, -1]**2)) / (1000.0 * JOULE_PER_EV)
    assert 0.5 < energy < 3.0


@pytest.mark.parametrize("v_over_vt", [1e-6, 0.0])
@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
def test_collision_kick_from_rest_is_isotropic_velocity_diffusion(model, v_over_vt):
    """At rest nu_D = nu_par and D_par = D_perp = D0 = gamma n G'(0) / v_t with G'(0) = 2 / (3 sqrt(pi))
    (Helander and Sigmar 2002, ch. 3), so collisions are isotropic diffusion in velocity and one kick of length dt
    raises the mean of v^2 by 6 D0 dt. v^2 after the kick is quadratic in the three speed normals, so the
    two-point Gauss-Hermite rule (normals +-1) gives its mean exactly. Electrons from 1e-6 v_t and from rest
    (v_par = mu = 0); tolerance 1e-6 relative."""
    import itertools
    from essos.background_species import gamma_ab
    from essos.dynamics import _SDE_MODELS
    particle, species = _electron_in_electron_bath()
    m = particle.mass
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    dt = 1e-3 / float(nu_s_ab(m, particle.charge, 0, vt, X0, species))
    D0 = float(gamma_ab(m, particle.charge, 0, vt, X0, species)) * 1e20 * 2 / (3 * np.sqrt(np.pi)) / vt
    kick = _SDE_MODELS[model][1]
    y0 = _launch(model, v_over_vt * vt, 0.3, m)
    v2 = []
    for signs in itertools.product((-1.0, 1.0), repeat=3):
        dW = jnp.array(signs + (0.4, -0.9)) * np.sqrt(dt)
        new = kick(0.0, y0, (FIELD, particle, EFIELD, species, 0.0), dt, dW)
        v, _, _ = _speed_pitch(model, jnp.concatenate([y0[:3], new]), m)
        v2.append(float(v**2))
    np.testing.assert_allclose(np.mean(v2) - (v_over_vt * vt)**2, 6 * D0 * dt, rtol=1e-6)


@pytest.mark.parametrize("xi", [0.3, -0.8, 1.0])
def test_collision_kick_direction_has_the_pitch_scattering_moments(xi):
    """With the speed noise off, the direction step gives E[dxi] = -nu_D xi dt and Var[dxi] = (1 - xi^2) nu_D dt to
    first order (Helander and Sigmar 2002, ch. 3; Boozer and Kuo-Petravic 1981). 64-point Gauss-Hermite rule in
    the two direction normals, at nu_D dt = 1e-4 for 1.5 v_t electrons: relative error below 2e-3, the O(nu_D dt)
    remainder and the quadrature. At xi = 1 the mean is -nu_D dt and the variance vanishes to first order."""
    from essos.dynamics import _kick_speed_pitch
    particle, species = _electron_in_electron_bath()
    m = particle.mass
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    v = 1.5 * vt
    nu_D = float(nu_D_ab(m, particle.charge, 0, v, X0, species))
    dt = 1e-4 / nu_D
    nodes, weights = np.polynomial.hermite_e.hermegauss(64)
    normals = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)
    weights = np.outer(weights, weights).ravel() / np.sum(weights) ** 2
    y0 = jnp.concatenate([X0, jnp.array([v, xi])])
    args = (FIELD, particle, EFIELD, species, 0.0)
    increments = jnp.pad(jnp.asarray(normals), ((0, 0), (3, 0))) * np.sqrt(dt)
    dxi = np.asarray(jax.vmap(lambda dw: _kick_speed_pitch(0.0, y0, args, dt, dw)[1])(increments)) - xi
    mean, second = weights @ dxi, weights @ dxi**2
    np.testing.assert_allclose(mean / dt, -nu_D * xi, rtol=2e-3)
    if xi < 1.0:
        np.testing.assert_allclose((second - mean**2) / dt, (1 - xi**2) * nu_D, rtol=2e-3)
    else:
        assert (second - mean**2) / dt < 1e-3 * nu_D


@pytest.mark.parametrize("c", [0.01, 0.1, 0.5, 0.73, 1.0, 5.0])
def test_collision_kick_legendre_factors(c):
    """One kick from full pitch at c = nu_D dt. Lorentz scattering multiplies <P_l(xi)> by exp(-l(l+1) c/2)
    (Helander and Sigmar 2002, ch. 3). The von Mises-Fisher turn has <cos theta> = L(kappa) = exp(-c), so l = 1 is
    exact at any c, and <P_2> = 1 - 3 L(kappa)/kappa, within 0.041 of exp(-3c) (the largest gap is 0.040, near c = 0.73).
    24 x 24 Gauss-Hermite nodes in the two direction normals."""
    from essos.boozer import _langevin, _pitch_concentration
    from essos.dynamics import _kick_speed_pitch

    particle, species = _electron_in_electron_bath()
    vt = np.sqrt(2 * 1000.0 * JOULE_PER_EV / particle.mass)
    v = 1.5 * vt
    nu_d = float(nu_D_ab(particle.mass, particle.charge, 0, v, X0, species))
    dt = c / nu_d
    nodes, weights = np.polynomial.hermite_e.hermegauss(24)
    normals = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)
    increments = jnp.pad(jnp.asarray(normals), ((0, 0), (3, 0))) * np.sqrt(dt)
    weights = np.outer(weights, weights)
    weights = weights.ravel() / weights.sum()
    y0 = _launch("GuidingCenterCollisions", v, 1.0, particle.mass)
    args = (FIELD, particle, EFIELD, species, 0.0)
    xi = np.asarray(jax.vmap(lambda dw: _kick_speed_pitch(0.0, y0, args, dt, dw)[1])(increments))
    kappa = float(_pitch_concentration(c))
    np.testing.assert_allclose(weights @ xi, np.exp(-c), rtol=1e-6)
    np.testing.assert_allclose(weights @ ((3 * xi**2 - 1) / 2), 1 - 3 * float(_langevin(kappa)[0]) / kappa,
                               rtol=1e-5, atol=1e-6)
    assert abs(weights @ ((3 * xi**2 - 1) / 2) - np.exp(-3 * c)) < 0.041


@pytest.mark.slow
@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
def test_collision_steps_keep_the_isotropic_maxwellian(model):
    """4000 electrons drawn from the 1 keV bath Maxwellian, with isotropic pitch, kicked for 8 / nu_s(v_t) at
    nu_s(v_t) dt = 0.02, so that nu dt exceeds 1 below about 0.2 v_t. Averaged over the last 4 / nu_s,
    <xi^2> = 1/3 within 0.01 and <m v^2/2> / T = 3/2 within 0.03, and the fraction of markers below 0.25 v_t is
    that of the Maxwellian within 15%: four standard errors of the time average plus the first-order bias of the
    step, about nu_s dt. No marker leaves velocity space."""
    import diffrax
    from scipy import stats
    particle, species = _electron_in_electron_bath()
    m = particle.mass
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    nu = float(nu_s_ab(m, particle.charge, 0, vt, X0, species))
    dt, n = 0.02 / nu, 400
    w = jax.random.normal(jax.random.PRNGKey(5), (4000, 3)) * vt / np.sqrt(2)
    v0 = jnp.linalg.norm(w, axis=1)
    y0 = jax.vmap(lambda v, xi: _launch(model, v, xi, m))(v0, w[:, 2] / v0)
    ts = jnp.linspace(4 / nu, 8 / nu, 9)
    keys = jax.random.split(jax.random.PRNGKey(3), 4000)
    ys = jax.jit(lambda k, y: _fixed_step_run(model, y, species, particle, dt, n, k, saveat=diffrax.SaveAt(ts=ts)))(keys, y0)
    v, xi, mu = _speed_pitch(model, ys, m)
    assert np.all(np.isfinite(ys)) and np.all(mu >= 0) and np.all(np.abs(xi) <= 1)
    np.testing.assert_allclose(float(jnp.mean(xi**2)), 1 / 3, atol=0.01)
    np.testing.assert_allclose(float(jnp.mean(0.5 * m * v**2)) / (1000.0 * JOULE_PER_EV), 1.5, atol=0.03)
    slow = float(jnp.mean(v < 0.25 * vt))
    np.testing.assert_allclose(slow, stats.maxwell(scale=vt / np.sqrt(2)).cdf(0.25 * vt), rtol=0.15)


@pytest.mark.slow
def test_collision_steps_have_finite_difference_derivatives():
    """jax.grad of the mean final v_par^2 after 10 steps, with respect to the bath temperature, agrees with a
    centred difference on the same Brownian paths to 1e-6, and forward and reverse mode agree to 1e-9."""
    particle, species0 = _electron_in_electron_bath()
    m = particle.mass
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    dt = 0.02 / float(nu_s_ab(m, particle.charge, 0, vt, X0, species0))
    keys = jax.random.split(jax.random.PRNGKey(11), 8)
    model = "GuidingCenterCollisionsMuFixed"
    y0 = _launch(model, 1.5 * vt, 0.4, m)

    def mean_vpar2(T):
        _, species = _electron_in_electron_bath(T=T)
        ys = _fixed_step_run(model, y0, species, particle, dt, 10, keys)[:, -1]
        return jnp.mean((ys[:, 3] * SPEED_OF_LIGHT / vt)**2)

    grad = float(jax.grad(mean_vpar2)(1000.0))
    h = 1e-3
    centred = float((mean_vpar2(1000.0 + h) - mean_vpar2(1000.0 - h)) / (2 * h))
    np.testing.assert_allclose(grad, centred, rtol=1e-6)


@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
@pytest.mark.parametrize("v_over_vt,xi", [(1.5, 0.4), (1e-3, 1.0)])
def test_collision_kick_has_matching_forward_reverse_and_finite_difference_derivatives(model, v_over_vt, xi):
    """For one kick, <u, J t> = <J^T u, t> to 1e-9 and J t matches a centred difference to 1e-5, at a thermal
    state and near rest at full pitch. Near rest the rates are sums of terms of order 1/v^2 that cancel, with a
    rounding of about 1e-10 relative at 1e-3 v_t, which sets the difference step and the tolerance."""
    from essos.dynamics import _SDE_MODELS
    particle, species = _electron_in_electron_bath()
    m = particle.mass
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    dt = 0.02 / float(nu_s_ab(m, particle.charge, 0, vt, X0, species))
    y0 = _launch(model, v_over_vt * vt, xi, m)
    kick = _SDE_MODELS[model][1]
    dW = jnp.array([0.3, -1.1, 0.7, 0.5, -0.2]) * np.sqrt(dt)
    f = lambda y: kick(0.0, y, (FIELD, particle, EFIELD, species, 0.0), dt, dW)
    tangent = jnp.zeros(5).at[3].set(1e-2 * y0[3])
    tangent = tangent.at[4].set(-1e-2 * y0[4] if "Mu" in model else 0.0)
    cotangent = jnp.array([1.0, -3.0])
    forward = jax.jvp(f, (y0,), (tangent,))[1]
    reverse = jax.vjp(f, y0)[1](cotangent)[0]
    assert np.all(np.isfinite(forward)) and np.all(np.isfinite(reverse))
    np.testing.assert_allclose(cotangent @ forward, reverse @ tangent, rtol=1e-9,
                               atol=1e-12 * float(np.abs(cotangent @ forward) + 1e-300))
    h = 1e-4
    centred = (f(y0 + h * tangent) - f(y0 - h * tangent)) / (2 * h)
    np.testing.assert_allclose(forward, centred, rtol=1e-5, atol=1e-9 * float(np.abs(centred).max()))


def _diffusion_metric_curvature(v, xi, species):
    """Gaussian curvature of the metric diag(1/g^2, 1/h^2) on (v, xi) in which the speed and pitch noise columns
    g d/dv and h d/dxi are orthonormal: K = g h d/dv(g h_v/h^2) for this diagonal metric."""
    def gh(v, xi):
        sigma = GuidingCenterCollisionsDiffusion(0.0, jnp.concatenate([X0, jnp.array([v, xi])]),
                                                 (FIELD, PARTICLE, EFIELD, species, 1.0))
        return sigma[3, 3], sigma[4, 4]

    g, h = (lambda v, xi: gh(v, xi)[0]), (lambda v, xi: gh(v, xi)[1])
    inner = lambda v, xi: g(v, xi) * jax.grad(h)(v, xi) / h(v, xi)**2
    return g(v, xi) * h(v, xi) * jax.grad(inner)(v, xi)


@pytest.mark.parametrize("v,T", [(3e5, 1000.0), (2e6, 10.0), (6e6, 1.0)])
def test_collision_noise_does_not_commute_in_any_two_column_factorization(v, T):
    """Two commuting noise columns are coordinate vector fields, so the metric (sigma sigma^T)^-1 in which they
    are orthonormal is flat; this holds for any two-column factor sigma of D (Kloeden and Platen 1992, sec. 10.3,
    need commuting columns for strong order 1 of Milstein without the Levy area). The metric of the speed and
    pitch noise has Gaussian curvature K that does not depend on xi and tends to 3 nu_par/2 for v >> v_t at fixed
    Coulomb logarithm (nu_D ~ v^-3, nu_par ~ v^-5); it changes sign well below thermal speed. K is nonzero here,
    so the noise of the guiding-centre collision equations does not commute in any coordinates or two-column
    factorization. Tolerances: 1e-10 relative for the xi independence, 10% for the fast limit, where the speed
    dependence of ln Lambda changes K by about 1/ln Lambda."""
    species = _species(T)
    K = [float(_diffusion_metric_curvature(v, xi, species)) for xi in (0.3, -0.6)]
    np.testing.assert_allclose(K[0], K[1], rtol=1e-10)
    nu_par = _rates(_z(v, 0.3), species)[2]
    assert abs(K[0]) > 1e-2 * float(nu_par)
    if v > 10 * float(jnp.sqrt(2 * T * JOULE_PER_EV / M)):
        np.testing.assert_allclose(K[0], 1.5 * float(nu_par), rtol=0.1)


def test_speed_pitch_model_starts_at_rest_with_finite_values_and_gradients():
    """A launch at v = 0 in (v, xi): the collisionless rates are 0/0 there, with limit dv/dt = q E_par xi/m and no
    finite pitch rate, so the code takes that limit and a zero pitch rate. Ten steps from rest stay finite, and
    jax.grad of the mean final v^2 with respect to the launch speed at v0 = 0 is finite and equals the forward
    difference from 0 to 1e-4 v_t within 1e-2, the curvature of a one-sided difference."""
    particle, species = _electron_in_electron_bath()
    m = particle.mass
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    dt = 0.02 / float(nu_s_ab(m, particle.charge, 0, vt, X0, species))
    keys = jax.random.split(jax.random.PRNGKey(13), 64)
    model = "GuidingCenterCollisions"

    def mean_v2(v0):
        ys = _fixed_step_run(model, jnp.concatenate([X0, jnp.array([v0, 0.3])]), species, particle, dt, 10, keys)
        return jnp.mean(ys[:, -1, 3]**2) / vt**2

    assert np.isfinite(float(mean_v2(0.0)))
    grad = float(jax.grad(mean_v2)(0.0))
    assert np.isfinite(grad)
    h = 1e-4 * vt
    np.testing.assert_allclose(grad * h, float(mean_v2(h) - mean_v2(0.0)), atol=1e-2 * abs(float(mean_v2(h) - mean_v2(0.0))) + 1e-12)


def _tracing_pitch(model, xi0, n, nu_D_t, **kwargs):
    """Protons in a 1 keV proton and electron bath at 1e20 on the uniform field, traced by Tracing to nu_D t = nu_D_t:
    final xi and the states at five saved times."""
    from essos.constants import ELECTRON_MASS
    from essos.dynamics import Particles, Tracing, _collision_rates
    species = BackgroundSpecies(2, jnp.array([1.0, ELECTRON_MASS / PROTON_MASS]), jnp.array([1., -1.]),
                                jnp.array([1e20, 1e20]), jnp.array([1e3, 1e3]))
    particles = Particles(jnp.tile(X0, (n, 1)), jnp.full(n, xi0), charge=Q, mass=M, energy=1e3 * JOULE_PER_EV)
    nu_D = float(_collision_rates(float(particles.total_speed), X0, PARTICLE, species)[1])
    if "Fixed" in model:
        kwargs["timestep"] = 0.003 / nu_D
    y = np.asarray(Tracing(field=FIELD, model=model, particles=particles, species=species, maxtime=nu_D_t / nu_D,
                           times_to_trace=5, progress=False, **kwargs).trajectories)
    v = np.sqrt((y[:, -1, 3] * SPEED_OF_LIGHT)**2 + 2 * y[:, -1, 4] * SPEED_OF_LIGHT**2 * B0)
    return y[:, -1, 3] * SPEED_OF_LIGHT / v, y


def test_adaptive_mu_model_stays_finite_with_mu_nonnegative_at_a_loose_tolerance():
    """A SPaRK step or stage across mu = 0 is a step through v_perp = 0: mu is reflected and the fields are taken at
    |mu|, in the manner of the symmetrized Euler scheme of Berkaoui, Bossy and Diop (2008). From xi = 0.9999 over two deflection times at
    rtol = 1e-3, 7 of 64 markers turned NaN and mu reached -65 mu0. SPaRK is the solver selected by solver=SPaRK()."""
    import diffrax
    _, y = _tracing_pitch("GuidingCenterCollisionsMuAdaptative", 0.9999, 64, 2.0, rtol=1e-3, solver=diffrax.SPaRK())
    assert np.isfinite(y).all() and (y[:, :, 4] >= 0).all()


@pytest.mark.slow
def test_adaptive_mu_model_relaxes_pitch_like_the_fixed_step_model_near_the_pole():
    """Markers launched at xi = 0.999 reach mu = 0, where the adaptive steps differ from the unreflected scheme. At
    the default rtol their pitch after 0.3 / nu_D has the Legendre moments <P_1> and <P_2> of the fixed-step model at
    nu_D dt = 0.003, within four standard errors of the difference, 128 markers each."""
    xi_a, _ = _tracing_pitch("GuidingCenterCollisionsMuAdaptative", 0.999, 128, 0.3)
    xi_f, _ = _tracing_pitch("GuidingCenterCollisionsMuFixed", 0.999, 128, 0.3)
    for P in (lambda x: x, lambda x: 1.5 * x**2 - 0.5):
        a, f = P(xi_a), P(xi_f)
        assert abs(a.mean() - f.mean()) < 4 * np.sqrt(a.var() / a.size + f.var() / f.size)


@pytest.mark.parametrize("backend", ["diffrax", "native"])
def test_adaptive_mu_model_relaxes_electron_pitch_as_lorentz_scattering(backend):
    """Electrons on cold heavy ions (a Lorentz gas): the speed is constant and <P_l(xi)> = P_l(xi0) exp(-l(l+1) nu_D t/2)
    (Helander and Sigmar 2002, ch. 3). Traced by Tracing at the default rtol for nu_D t = 0.5 from xi0 = 0.6, the
    moments <P_1> and <P_2> are within four standard errors of it, 4000 markers. The speed changes only by energy
    scattering on the 1 eV ions, about sqrt(nu_par t) = 5e-6, so every marker keeps it within 1e-4. The steps are
    held to nu_D h <= 0.02, about 27 per marker."""
    from essos.constants import ELECTRON_MASS
    from essos.dynamics import Particles, Tracing, _collision_rates

    class Electron:
        mass, charge = ELECTRON_MASS, -Q

    species = BackgroundSpecies(1, jnp.array([1e4]), jnp.array([1.0]), jnp.array([1e20]), jnp.array([1.0]))
    n, xi0 = 4000, 0.6
    particles = Particles(jnp.tile(X0, (n, 1)), jnp.full(n, xi0), charge=-Q, mass=ELECTRON_MASS,
                          energy=1e3 * JOULE_PER_EV)
    nu_D = float(_collision_rates(float(particles.total_speed), X0, Electron, species)[1])
    y = np.asarray(Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative", particles=particles,
                           species=species, maxtime=0.5 / nu_D, times_to_trace=5, collision_solver=backend, progress=False).trajectories)[:, -1]
    vpar, mu = y[:, 3] * SPEED_OF_LIGHT, y[:, 4] * SPEED_OF_LIGHT**2 * ELECTRON_MASS
    v = np.sqrt(vpar**2 + 2 * mu * B0 / ELECTRON_MASS)
    xi = vpar / v
    np.testing.assert_allclose(v, float(particles.total_speed), rtol=1e-4)
    for P, l in ((lambda x: x, 1), (lambda x: 1.5 * x**2 - 0.5, 2)):
        assert abs(P(xi).mean() - P(xi0) * np.exp(-l * (l + 1) * 0.25)) < 4 * P(xi).std() / np.sqrt(n)


def test_adaptive_mu_model_holds_its_steps_to_the_collision_rate():
    """One electron on cold heavy ions over nu_D t = 0.5. The steps are held to nu_D h <= 0.02, the limit of
    trace_boozer, so at least 25 are taken, and the orbit adds few (27 when measured): the default timestep, 1.8e-3 / nu_D,
    is only the floor. solver=SPaRK() selects the tolerance-only solve, whose steps sit at that floor at the default
    rtol (about 280)."""
    import diffrax
    from essos.boozer import MAX_COLLISIONAL_STEP
    from essos.constants import ELECTRON_MASS
    from essos.dynamics import Particles, Tracing, _collision_rates

    class Electron:
        mass, charge = ELECTRON_MASS, -Q

    species = BackgroundSpecies(1, jnp.array([1e4]), jnp.array([1.0]), jnp.array([1e20]), jnp.array([1.0]))
    particles = Particles(X0[None], jnp.full(1, 0.6), charge=-Q, mass=ELECTRON_MASS, energy=1e3 * JOULE_PER_EV)
    nu_D = float(_collision_rates(float(particles.total_speed), X0, Electron, species)[1])

    def accepted(**kwargs):
        tr = Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative", particles=particles, species=species,
                     maxtime=0.5 / nu_D, times_to_trace=2, progress=False, **kwargs)
        terms, solver, controller = tr._terms(jax.random.key(0))
        sol = diffrax.diffeqsolve(terms, solver, 0.0, tr.maxtime, tr.timestep, tr.initial_conditions[0], tr.args,
                                  stepsize_controller=controller, max_steps=10**4, saveat=diffrax.SaveAt(t1=True))
        return int(sol.stats["num_accepted_steps"])

    assert MAX_COLLISIONAL_STEP == 0.02
    assert 25 <= accepted() <= 40
    assert accepted(solver=diffrax.SPaRK()) >= 0.9 * 0.5 / nu_D / 1e-8


def _adaptive_mu_trace(species, particles, maxtime, **kwargs):
    """Final (v_par, mu) states of GuidingCenterCollisionsMuAdaptative in the uniform field, and the Tracing."""
    from essos.dynamics import Tracing
    tr = Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative", particles=particles, species=species,
                 maxtime=maxtime, **{"times_to_trace": 2, "progress": False, **kwargs})
    return np.asarray(tr.trajectories)[:, -1], tr


def _electron_on_heavy_ions(n, density=1e20, xi0=0.6):
    from essos.constants import ELECTRON_MASS
    from essos.dynamics import Particles
    species = BackgroundSpecies(1, jnp.array([1e4]), jnp.array([1.0]), jnp.array([density]), jnp.array([1.0]))
    particles = Particles(jnp.tile(X0, (n, 1)), jnp.full(n, xi0), charge=-Q, mass=ELECTRON_MASS,
                          energy=1e3 * JOULE_PER_EV)
    return species, particles


def test_uniform_field_without_coordinate_tag_stops_at_cartesian_surface():
    """In a uniform field with zero bath density the crossing time is distance / v_parallel."""
    from essos.surfaces import SurfaceClassifier

    class Plane(SurfaceClassifier):
        def __init__(self):
            pass

        def evaluate_xyz(self, xyz):
            return 0.12 - xyz[2]

    species, particles = _electron_on_heavy_ions(1, density=0.0)
    _, trace = _adaptive_mu_trace(species, particles, 1e-7, boundary=Plane())
    assert trace.stopped.all() and not trace.failed.any()
    assert int(trace.total_particles_lost) == 1
    speed = trace.initial_conditions[0, 3] * SPEED_OF_LIGHT
    np.testing.assert_allclose(trace.lost_times[0], 0.12 / speed, rtol=1e-6)


def test_adaptive_mu_model_without_collisions_keeps_speed_and_pitch():
    """At zero bath density every rate is zero: the step limit is infinite and the kick changes nothing, so in the
    uniform field v_par and mu keep their start values and the guiding centre moves by v_par t along B, with no
    warning about unresolved collisions."""
    import warnings
    species, particles = _electron_on_heavy_ions(4, density=0.0)
    T = 1e-6
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y, tr = _adaptive_mu_trace(species, particles, T)
    assert not [w for w in caught if "not resolved" in str(w.message)]
    y0 = np.asarray(tr.initial_conditions)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[:, 3:], y0[:, 3:], rtol=1e-12)
    np.testing.assert_allclose(y[:, 2] - y0[:, 2], y0[:, 3] * SPEED_OF_LIGHT * T, rtol=1e-9)


def test_adaptive_mu_model_steps_at_timestep_when_collisions_are_unresolved():
    """At 1e26 m^-3 a step of timestep = 1e-8 s is about 1.8 deflection times, far above the 0.02 limit: every step
    sits at timestep, the floor, and the markers stay finite with mu >= 0. Over 2e-7 s the drag, nu_s t = 2e-3, and
    the energy scattering on the ions keep every speed within 2% of the start. The run warns once, naming every
    marker and the largest nu*timestep: at least nu * 1e-8 at the start speed, and within 10% of it."""
    import diffrax
    from essos.dynamics import _collision_rates
    species, particles = _electron_on_heavy_ions(64, density=1e26)
    with pytest.warns(UserWarning, match="not resolved") as caught:
        y, tr = _adaptive_mu_trace(species, particles, 2e-7)
    message = [str(w.message) for w in caught if "not resolved" in str(w.message)]
    assert len(message) == 1 and "64 of 64 markers" in message[0]

    class Electron:
        mass, charge = particles.mass, -Q
    nu = max(abs(float(r)) for r in _collision_rates(float(particles.total_speed), X0, Electron, species)[:3])
    largest = float(message[0].split("nu*timestep = ")[1].split(" ")[0])
    assert nu * 1e-8 * (1 - 1e-3) <= largest <= nu * 1e-8 * 1.1  # the start state is saved; v falls by under 2%
    from essos.constants import ELECTRON_MASS
    v = np.sqrt((y[:, 3] * SPEED_OF_LIGHT)**2 + 2 * y[:, 4] * SPEED_OF_LIGHT**2 * B0)
    assert np.isfinite(y).all() and (y[:, 4] >= 0).all()
    np.testing.assert_allclose(v, float(particles.total_speed), rtol=0.02)
    terms, solver, controller = tr._terms(jax.random.key(0))
    sol = diffrax.diffeqsolve(terms, solver, 0.0, tr.maxtime, tr.timestep, tr.initial_conditions[0], tr.args,
                              stepsize_controller=controller, max_steps=100, saveat=diffrax.SaveAt(steps=True))
    h = np.diff(np.asarray(sol.ts)[np.isfinite(np.asarray(sol.ts))])
    np.testing.assert_allclose(h, 1e-8, rtol=1e-6)


def test_adaptive_mu_steps_stay_between_timestep_and_the_rate_limit_and_repeat_exactly(capsys):
    """Electrons on cold heavy ions over nu_D t = 0.5, where the speed, and so nu, changes by less than 1e-4: every
    step but the last, which ends on the save time, lies between timestep and 0.02 / nu_D (to that 1e-4). Tracing twice gives the same states bit for
    bit, and one marker traced alone gives the state it has in a batch of eight (one noise key per marker)."""
    import diffrax
    from essos.constants import ELECTRON_MASS
    from essos.dynamics import Particles, _collision_rates

    class Electron:
        mass, charge = ELECTRON_MASS, -Q

    species, particles = _electron_on_heavy_ions(8)
    nu = max(abs(float(r)) for r in _collision_rates(float(particles.total_speed), X0, Electron, species)[:3])
    y, tr = _adaptive_mu_trace(species, particles, 0.5 / nu)
    terms, solver, controller = tr._terms(jax.random.key(0))
    sol = diffrax.diffeqsolve(terms, solver, 0.0, tr.maxtime, tr.timestep, tr.initial_conditions[0], tr.args,
                              stepsize_controller=controller, max_steps=1000, saveat=diffrax.SaveAt(steps=True))
    h = np.diff(np.concatenate([[0.0], np.asarray(sol.ts)[np.isfinite(np.asarray(sol.ts))]]))
    assert (h[:-1] >= tr.timestep * (1 - 1e-9)).all() and (h <= 0.02 / nu * (1 + 1e-4)).all()
    # A collisionless kernel request must keep the stochastic step and the same marker keys.
    again, _ = _adaptive_mu_trace(species, particles, 0.5 / nu, gpu_kernel=True)
    assert capsys.readouterr().err.count("gpu_kernel=True is not used") == 1
    np.testing.assert_array_equal(again, y)
    one = Particles(X0[None], jnp.full(1, 0.6), charge=-Q, mass=ELECTRON_MASS, energy=1e3 * JOULE_PER_EV)
    one.random_keys = particles.random_keys[3:4]
    alone, _ = _adaptive_mu_trace(species, one, 0.5 / nu)
    np.testing.assert_allclose(alone[0], y[3], rtol=1e-12, atol=1e-12 * np.abs(y[3]).max())


@pytest.mark.slow
def test_adaptive_mu_model_slows_fast_ions_down_as_a_finely_stepped_reference():
    """Not an equilibrium: 100 keV protons, xi0 = 0.5, in a 1 keV electron and deuterium bath at 1e20, traced for
    0.5 / nu_s(v0). The mean speed and pitch of GuidingCenterCollisionsMuAdaptative (steps held to nu h <= 0.02)
    agree with GuidingCenterCollisionsMuFixed at nu dt = 0.002 within four standard errors of the difference,
    2000 markers each, and the mean speed is within 1% of the drag-only solution dv/dt = -nu_s(v) v."""
    from scipy.integrate import solve_ivp
    from essos.constants import ELECTRON_MASS
    from essos.dynamics import Particles, Tracing, _collision_rates
    species = BackgroundSpecies(2, jnp.array([ELECTRON_MASS / PROTON_MASS, 2.01410178]), jnp.array([-1.0, 1.0]),
                                jnp.array([1e20, 1e20]), jnp.array([1e3, 1e3]))
    n = 2000
    particles = Particles(jnp.tile(X0, (n, 1)), jnp.full(n, 0.5), charge=Q, mass=M, energy=1e5 * JOULE_PER_EV)
    v0 = float(particles.total_speed)
    rates = lambda v: [float(r) for r in _collision_rates(v, X0, PARTICLE, species)[:3]]
    nu_s0, nu_max = rates(v0)[0], max(abs(r) for r in rates(v0))
    T = 0.5 / nu_s0

    def speed_pitch(model, **kwargs):
        y = np.asarray(Tracing(field=FIELD, model=model, particles=particles, species=species, maxtime=T,
                               times_to_trace=2, progress=False, **kwargs).trajectories)[:, -1]
        vpar = y[:, 3] * SPEED_OF_LIGHT
        v = np.sqrt(vpar**2 + 2 * y[:, 4] * SPEED_OF_LIGHT**2 * B0)
        return v / v0, vpar / v

    va, xa = speed_pitch("GuidingCenterCollisionsMuAdaptative")
    vf, xf = speed_pitch("GuidingCenterCollisionsMuFixed", timestep=0.002 / nu_max)
    for a, f in ((va, vf), (xa, xf)):
        assert abs(a.mean() - f.mean()) < 4 * np.sqrt(a.var() / n + f.var() / n)
    drag = solve_ivp(lambda t, v: [-rates(float(v[0]))[0] * v[0]], (0, T), [v0], rtol=1e-8).y[0, -1] / v0
    assert abs(va.mean() - drag) < 0.01


@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
def test_a_save_that_the_timestep_does_not_reach_keeps_the_slow_electrons(model):
    """8000 electrons of the bath's Maxwellian, saved halfway through their second step of nu_s(v_t) dt = 0.2: the fraction
    below v_t / 2 is the Maxwellian's within 25 % (statistical error 4 %). Speeds between those of two kicks give less
    than half of it."""
    from scipy import stats
    from essos.dynamics import Particles, Tracing
    particle, species = _electron_in_electron_bath()
    m, n = particle.mass, 8000
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    nu = float(nu_s_ab(m, particle.charge, 0, vt, X0, species))
    w = np.random.default_rng(1).normal(scale=np.sqrt(0.5), size=(n, 3))
    v = np.linalg.norm(w, axis=1)
    electrons = Particles(initial_xyz=jnp.tile(X0, (n, 1)), initial_vparallel_over_v=jnp.asarray(w[:, 2] / v), mass=m,
                          charge=particle.charge, energy=jnp.asarray(m * (v * vt)**2 / 2))
    trace = Tracing(field=FIELD, model=model, particles=electrons, species=species, maxtime=0.6 / nu, timestep=0.2 / nu,
                    times_to_trace=3, tag_gc=0.0, progress=False)
    speed = _speed_pitch(model, trace.trajectories[:, 1], m)[0]
    np.testing.assert_allclose(np.mean(speed < vt / 2), stats.maxwell.cdf(0.5, scale=np.sqrt(0.5)), rtol=0.25)


@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
def test_a_save_on_the_end_of_a_step_has_its_kick_once(model):
    """Saves at k dt are the states that the solver steps through, also when the added steps round differently."""
    import diffrax
    particle, species = _electron_in_electron_bath()
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / particle.mass))
    dt, n = 0.01 / float(nu_s_ab(particle.mass, particle.charge, 0, vt, X0, species)), 1000
    keys = jax.random.split(jax.random.PRNGKey(3), 4)
    steps, saves = (_fixed_step_run(model, _launch(model, vt, 0.3, particle.mass), species, particle, dt, n, keys, saveat)
                    for saveat in (diffrax.SaveAt(steps=True), diffrax.SaveAt(ts=jnp.arange(1, n + 1) * dt)))
    size = np.abs(steps[:, :n, 3:]).max((0, 1))
    np.testing.assert_allclose(saves[:, :, 3:] / size, steps[:, :n, 3:] / size, rtol=0, atol=1e-9)


@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed",
                                   "GuidingCenterCollisionsMuAdaptative"])
def test_an_electron_reaches_a_boundary_with_the_speed_of_its_last_kick(model):
    """The drift in a uniform field keeps the speed, so the speed at the crossing is one of the saved speeds (ten saves
    per step of nu_s dt of order 1e-3), not one between two of them."""
    from essos.dynamics import Particles, Tracing
    from essos.surfaces import SurfaceClassifier

    class Plane(SurfaceClassifier):
        def __init__(self):
            pass

        def evaluate_xyz(self, xyz):
            return 0.12 - xyz[2]

    particle, species = _electron_in_electron_bath()
    electrons = Particles(initial_xyz=X0[None], initial_vparallel_over_v=jnp.array([0.9]), mass=particle.mass,
                          charge=particle.charge, energy=jnp.array([1000.0 * JOULE_PER_EV]))
    trace = Tracing(field=FIELD, model=model, particles=electrons, species=species, maxtime=2e-8, timestep=1e-9,
                    times_to_trace=201, boundary=Plane(), tag_gc=1.0, progress=False)
    assert trace.stopped.all() and not trace.failed.any()
    speeds = np.asarray(_speed_pitch(model, trace.trajectories[0], particle.mass)[0])
    speeds = speeds[np.isfinite(speeds)]
    end = float(_speed_pitch(model, trace._end_states[0], particle.mass)[0])
    assert np.ptp(speeds) > 1e-3 * end  # the kicks do change the speed
    assert np.min(np.abs(speeds - end)) < 1e-9 * end


def _speed_stop_trace(model, pitches, maxtime, **options):
    """1 keV electrons in a uniform field that stop at 0.95 of their launch speed; dt = 1e-8 s, one save per step."""
    from essos.dynamics import Particles, Tracing
    particle, species = _electron_in_electron_bath()
    m, n = particle.mass, len(pitches)
    limit = 0.95 * float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    electrons = Particles(initial_xyz=jnp.tile(X0, (n, 1)), initial_vparallel_over_v=pitches, mass=m,
                          charge=particle.charge, energy=jnp.full(n, 1000.0 * JOULE_PER_EV))
    speed = lambda y: _speed_pitch(model, y, m)[0] / limit
    return speed, Tracing(field=FIELD, model=model, particles=electrons, species=species, maxtime=maxtime, timestep=1e-8,
                          times_to_trace=round(maxtime / 1e-8) + 1, tag_gc=1.0, progress=False,
                          condition=lambda t, y, args, **kwargs: speed(y) - 1, **options)


@pytest.mark.parametrize("model", ["GuidingCenterCollisions", "GuidingCenterCollisionsMuFixed"])
def test_a_stop_on_the_speed_comes_with_the_kick_that_passes_it(model):
    """In a uniform field only the kicks change the speed: an electron stops at the end of the first step whose kick
    takes it below the limit, and this is not a failure."""
    speed, trace = _speed_stop_trace(model, jnp.array([0.4]), 1e-5)
    assert trace.stopped.all() and not trace.failed.any()
    speeds = np.asarray(speed(trace.trajectories[0]))
    speeds = speeds[np.isfinite(speeds)]
    assert (speeds > 1).all()
    np.testing.assert_allclose(speed(trace._end_states[0]), 1, rtol=1e-9)
    np.testing.assert_allclose(trace._end_times[0] / 1e-8, speeds.size, rtol=0, atol=1.001e-3)


@pytest.mark.parametrize("model, mode", [("GuidingCenterCollisions", "reverse"), ("GuidingCenterCollisions", "forward"),
                                         ("GuidingCenterCollisionsMuFixed", "reverse"),
                                         ("GuidingCenterCollisionsMuAdaptative", "reverse")])
def test_a_batch_with_a_stop_on_the_speed_is_differentiable(model, mode):
    """The end positions of electrons that stop at a kick and of those that do not, against central differences."""
    import diffrax
    options = dict(adjoint=diffrax.ForwardMode()) if mode == "forward" else {}
    pitches, h = jnp.array([0.4, 0.6, -0.3, 0.1]), 1e-6
    end = lambda xi, **k: _speed_stop_trace(model, xi, 2e-6, **k)[1]._end_states[:, 2]
    trace = _speed_stop_trace(model, pitches, 2e-6)[1]
    assert 0 < np.sum(trace.stopped) < 4 and not trace.failed.any()
    jacobian = (jax.jacfwd if mode == "forward" else jax.jacrev)(lambda xi: end(xi, **options))(pitches)
    central = (end(pitches + h) - end(pitches - h)) / (2 * h)
    np.testing.assert_allclose(jacobian, np.diag(central), rtol=1e-6, atol=1e-9)


@pytest.mark.slow
def test_adaptive_collision_steps_keep_the_isotropic_maxwellian():
    """The Maxwellian of test_collision_steps_keep_the_isotropic_maxwellian, traced by Tracing with
    GuidingCenterCollisionsMuAdaptative, whose steps are held to nu h <= 0.02 for the largest rate nu. Same tolerances:
    <xi^2> = 1/3 within 0.01, <m v^2/2> / T = 3/2 within 0.03 and the slow fraction within 15%. The relative heating
    grows as about 0.2 nu h (16000 markers: +0.3% at 0.02, +1.6% at 0.1, +3.9% at 0.2)."""
    from scipy import stats
    from essos.dynamics import Particles, Tracing
    particle, species = _electron_in_electron_bath()
    m = particle.mass
    vt = float(jnp.sqrt(2 * 1000.0 * JOULE_PER_EV / m))
    nu = float(nu_s_ab(m, particle.charge, 0, vt, X0, species))
    w = np.asarray(jax.random.normal(jax.random.PRNGKey(5), (4000, 3))) * vt / np.sqrt(2)
    v0 = np.linalg.norm(w, axis=1)
    particles = Particles(jnp.tile(X0, (4000, 1)), jnp.asarray(w[:, 2] / v0), charge=particle.charge, mass=m,
                          energy=jnp.asarray(0.5 * m * v0**2))
    y = np.asarray(Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative", particles=particles,
                           species=species, maxtime=8 / nu, times_to_trace=9, progress=False).trajectories)[:, 4:]
    vpar, mu = y[..., 3] * SPEED_OF_LIGHT, y[..., 4] * SPEED_OF_LIGHT**2 * m
    v = np.sqrt(vpar**2 + 2 * mu * B0 / m)
    assert np.all(np.isfinite(y)) and np.all(mu >= 0)
    np.testing.assert_allclose(np.mean((vpar / v)**2), 1 / 3, atol=0.01)
    np.testing.assert_allclose(np.mean(0.5 * m * v**2) / (1000.0 * JOULE_PER_EV), 1.5, atol=0.03)
    np.testing.assert_allclose(np.mean(v < 0.25 * vt), stats.maxwell(scale=vt / np.sqrt(2)).cdf(0.25 * vt), rtol=0.15)


@pytest.mark.parametrize("pitch", [-0.8, 0., 1.])
def test_spatial_kick_covariance(pitch):
    """Gyro-average the velocity diffusion tensor after the shift b cross dv / Omega."""
    from essos.dynamics import _CollisionKick, _kick_mu, _kick_speed_pitch
    species = _species(1000.)
    args = FIELD, PARTICLE, EFIELD, species, 1.
    v, h = 2.e6, 1.e-10
    mu = M*v**2*(1-pitch**2)/(2*B0)
    _, nu_D, nu_par = _rates((v*pitch, mu), species)
    a = np.sqrt(1-pitch**2)
    unit = jnp.array([[a, 0., pitch], [-a, 0., pitch], [0., a, pitch], [0., -a, pitch]])
    cov = h*v**2*(nu_D*jnp.eye(3) + (nu_par-nu_D)*unit.T@unit/4)
    shift = M/(Q*B0)*jnp.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 0.]])
    for kick, state in ((_kick_mu, [v*pitch/SPEED_OF_LIGHT, mu/(M*SPEED_OF_LIGHT**2)]),
                        (_kick_speed_pitch, [v, pitch])):
        y = jnp.concatenate([X0, jnp.asarray(state)])
        term = _CollisionKick(kick, None, spatial=True)
        increments = jax.vmap(lambda dw: term.vf_prod(0., y, args, (h, dw)))(jnp.sqrt(h)*jnp.eye(8))
        np.testing.assert_allclose(increments[:, :3].T@increments[:, :3], shift@cov@shift.T, rtol=1e-11, atol=1e-30)
        np.testing.assert_array_equal(increments[:5, :3], 0.)


def test_spatial_diffusion_runs_in_the_split_model():
    from essos.dynamics import Particles, Tracing
    particles = Particles(X0[None], jnp.array([0.4]), charge=Q, mass=M, energy=1e4*JOULE_PER_EV)
    options = dict(field=FIELD, particles=particles, species=_species(1000.), maxtime=2e-10,
                   timestep=1e-10, times_to_trace=2, progress=False, spatial_diffusion=True)
    with pytest.raises(ValueError, match="spatial_diffusion"):
        Tracing(model="GuidingCenter", **options)
    gas = BackgroundSpecies(1, jnp.array([40.]), jnp.array([0.]), jnp.array([1e18]), jnp.array([1.]),
                            cross_sections=[1e-19])
    with pytest.raises(ValueError, match="fully ionized"):
        Tracing(model="GuidingCenterCollisionsMuAdaptative", **dict(options, species=gas))
    trace = Tracing(model="GuidingCenterCollisionsMuAdaptative", **options)
    delta = np.asarray(trace.trajectories[0, -1, :2] - X0[:2])
    assert np.all(np.isfinite(delta)) and np.linalg.norm(delta) > 0


def test_spatial_displacement_preserves_kick_energy_in_a_field_gradient():
    from essos.dynamics import _CollisionKick, _kick_mu

    class Varying(_UniformField):
        def AbsB(self, x):
            return B0*x[0]

        def B_contravariant(self, x):
            return jnp.array([0., 0., self.AbsB(x)])

    field = Varying()
    args = field, PARTICLE, EFIELD, _species(1000.), 1.
    y = jnp.array([1., 0., 0., 0.002, 1e-5])
    h = 1e-9
    dw = jnp.sqrt(h)*jnp.ones(8)
    original = y + _CollisionKick(_kick_mu, None).vf_prod(0., y, args, (h, dw[:5]))
    displaced = y + _CollisionKick(_kick_mu, None, spatial=True).vf_prod(0., y, args, (h, dw))
    assert displaced[0] > original[0] and displaced[3] == original[3]
    np.testing.assert_allclose(displaced[4]*field.AbsB(displaced[:3]), original[4]*B0, rtol=1e-13, atol=0.)


@pytest.mark.parametrize("rotate", [False, True])
def test_spatial_kick_divergence_at_fixed_speed_and_pitch(rotate):
    """Check div(D) for a strength gradient and a rotating unit vector, both divergence-free B."""
    from essos.dynamics import _CollisionKick, _kick_mu, _kick_speed_pitch

    class Varying(_UniformField):
        def AbsB(self, x):
            return B0 if rotate else B0*x[0]

        def B_contravariant(self, x):
            if rotate:
                return B0*jnp.array([jnp.cos(x[2]), jnp.sin(x[2]), 1.])/jnp.sqrt(2.)
            return jnp.array([0., 0., self.AbsB(x)])

    v, pitch, h = 2.e6, 0.4, 1e-10
    mu = M*v**2*(1-pitch**2)/(2*B0)
    species = _species(1000.)
    args = Varying(), PARTICLE, EFIELD, species, 1.
    _, nu_D, nu_par = _rates((v*pitch, mu), species)
    D = (M*v/(2*Q*B0))**2*((1-pitch**2)*nu_par + (1+pitch**2)*nu_D)
    expected = D*np.array([0., -0.5, 0.] if rotate else [-2., 0., 0.])
    for kick, state in ((_kick_mu, [v*pitch/SPEED_OF_LIGHT, mu/(M*SPEED_OF_LIGHT**2)]),
                        (_kick_speed_pitch, [v, pitch])):
        term = _CollisionKick(kick, None, spatial=True)
        y = jnp.array([1., 0., 0., *state])
        step = term.vf_prod(0., y, args, (h, jnp.zeros(8)))
        np.testing.assert_allclose(step[:3]/h, expected, rtol=1e-11, atol=1e-20)


def test_spatial_kick_preserves_uniform_density_to_first_order():
    """The spatial generator applied to cos(x) must average to zero over a period."""
    from essos.dynamics import _CollisionKick, _kick_speed_pitch

    class Periodic(_UniformField):
        def AbsB(self, x):
            return B0*(1. + 0.2*jnp.cos(x[0]))

        def B_contravariant(self, x):
            return jnp.array([0., 0., self.AbsB(x)])

    args = Periodic(), PARTICLE, EFIELD, _species(1000.), 1.
    term = _CollisionKick(_kick_speed_pitch, None, spatial=True)
    h = 1.e-10

    def generator(x):
        y = jnp.array([x, 0., 0., 2.e6, 0.4])
        dw = jnp.zeros(8).at[5].set(jnp.sqrt(h))
        plus, minus = (term.vf_prod(0., y, args, (h, sign*dw))[0] for sign in (1., -1.))
        drift = (plus + minus)/(2*h)
        diffusion = (plus - minus)**2/(8*h)
        return -drift*jnp.sin(x) - diffusion*jnp.cos(x)

    values = jax.jit(jax.vmap(generator))(2*jnp.pi*jnp.arange(32)/32)
    assert jnp.max(jnp.abs(values)) > 1.e-4
    assert jnp.abs(jnp.mean(values)) < 1.e-12


@pytest.mark.parametrize("speed", [0., 2.e6])
def test_zero_spatial_diffusion_has_zero_displacement_and_gradient(speed, monkeypatch):
    import essos.dynamics as dyn

    class Gradient(_UniformField):
        def AbsB(self, x):
            return B0*x[0]

        def B_contravariant(self, x):
            return jnp.array([0., 0., self.AbsB(x)])

    if speed:
        # Moving particle with vanishing spatial collision rates.
        monkeypatch.setattr(dyn, "_collision_rates", lambda *args: (0., 0., 0., 0.))
    args = Gradient(), PARTICLE, EFIELD, _species(1000.), 1.
    term = dyn._CollisionKick(dyn._kick_speed_pitch, None, spatial=True)

    def displacement(x):
        y = jnp.array([x, 0., 0., speed, 0.4])
        step = term.vf_prod(0., y, args, (1.e-10, 1.e-5*jnp.ones(8)))
        return jnp.sum(step[:3]), step[:3]

    slope, shift = jax.jit(jax.grad(displacement, has_aux=True))(1.)
    np.testing.assert_array_equal(shift, 0.)
    assert slope == 0.


def test_native_kicks_follow_marker_keys_and_report_exhaustion():
    species, markers = _electron_on_heavy_ions(4)
    options = dict(collision_solver="native", spatial_diffusion=True)
    y, trace = _adaptive_mu_trace(species, markers, 1e-7, **options)
    assert not trace.failed.any() and np.all(np.isfinite(y))
    assert np.linalg.norm(y[:, :2] - X0[:2]) > 0
    _, one = _electron_on_heavy_ions(1)
    one.random_keys = markers.random_keys[2:3]
    alone, _ = _adaptive_mu_trace(species, one, 1e-7, **options)
    np.testing.assert_allclose(alone[0], y[2], rtol=1e-11, atol=1e-13)
    _, failed = _adaptive_mu_trace(species, one, 1e-7, max_steps=1, **options)
    assert failed.failed.all() and not failed.stopped.any()
    with pytest.raises(ValueError, match="collision_solver"):
        _adaptive_mu_trace(species, one, 1e-7, collision_solver="typo")


def test_native_collisions_reach_maxtime_when_only_the_start_is_saved():
    species, markers = _electron_on_heavy_ions(2)
    end, _ = _adaptive_mu_trace(species, markers, 1e-7, collision_solver="native")
    start, trace = _adaptive_mu_trace(species, markers, 1e-7, collision_solver="native", times_to_trace=1)
    assert not trace.failed.any()
    np.testing.assert_array_equal(start, trace.initial_conditions)
    np.testing.assert_array_equal(trace._end_times, 1e-7)
    np.testing.assert_allclose(trace._end_states, end, rtol=1e-12, atol=1e-14)


def test_native_collision_request_respects_diffrax_events():
    species, markers = _electron_on_heavy_ions(1)

    def stop(t, y, args, **kwargs):
        return t > 1e-9

    options = dict(condition=stop)
    expected, _ = _adaptive_mu_trace(species, markers, 1e-7, **options)
    actual, trace = _adaptive_mu_trace(species, markers, 1e-7, collision_solver="native", **options)
    assert trace.stopped.all() and not trace.failed.any()
    np.testing.assert_array_equal(actual, expected)


def test_kick_rejects_invalid_draws_but_allows_rest():
    from essos import boozer

    species = _species(1000.)

    def kick(v, z):
        return jnp.stack(boozer.collision_kick(species, M, Q, v, 0.4, X0, 1.e-8, z))

    noise = jnp.zeros((16, 5)).at[jnp.arange(15), jnp.arange(15) % 5].set(
        jnp.repeat(jnp.array([jnp.nan, jnp.inf, -jnp.inf]), 5))
    speed_pitch = jax.jit(jax.vmap(kick))(jnp.zeros(16), noise)
    assert jnp.isnan(speed_pitch[:15]).all()
    assert jnp.isfinite(speed_pitch[-1]).all() and speed_pitch[-1, 0] == 0.
    for diff in (jax.jacfwd, jax.jacrev):
        assert jnp.isfinite(diff(kick)(0., noise[-1])).all()


def test_kick_rejects_nonfinite_coefficients(monkeypatch):
    from essos import boozer

    species = _species(1000.)
    rates = jnp.array(boozer._kick_coefficients(species, M, Q, 1.e6, X0))

    def injected(*args):
        return tuple(jnp.where(jnp.arange(4) == args[-1][0], jnp.nan, rates))

    monkeypatch.setattr(boozer, "_kick_coefficients", injected)

    def kick(i):
        return jnp.stack(boozer.collision_kick(species, M, Q, 1.e6, .4, X0.at[0].set(i), 1.e-8, jnp.ones(5)))

    result = jax.jit(jax.vmap(kick))(jnp.arange(5))
    assert jnp.isnan(result[:4]).all() and jnp.isfinite(result[4]).all()


@pytest.mark.parametrize("case", ["float32", "near-axis"])
def test_native_collision_fallback_matches_diffrax(case, monkeypatch):
    from essos.dynamics import Particles

    species, markers = _electron_on_heavy_ions(1)
    if case == "float32":
        markers = Particles(X0[None].astype(jnp.float32), jnp.full(1, 0.6, dtype=jnp.float32),
                            mass=markers.mass, charge=markers.charge, energy=markers.energy)
    else:
        monkeypatch.setattr(FIELD, "coordinates", "near-axis", raising=False)
    expected, _ = _adaptive_mu_trace(species, markers, 1e-7)
    actual, trace = _adaptive_mu_trace(species, markers, 1e-7, collision_solver="native")
    assert trace._trace_backend(False)[0] == "Diffrax"
    assert not trace.failed.any()
    np.testing.assert_array_equal(actual, expected)


def test_split_step_increment_includes_the_kick_only_at_the_end():
    from essos.dynamics import _DriftBeforeKick, _split_step_interpolation

    drift = jnp.array([2., 0., 0., 4., 6.])
    end = drift.at[3:5].add(jnp.array([3., -1.]))
    data = _split_step_interpolation(jnp.zeros_like(drift), drift, end)
    step = _DriftBeforeKick(t0=0., t1=1., **data)
    np.testing.assert_allclose(step.evaluate(0.25, 0.75), 0.5 * drift)
    np.testing.assert_allclose(step.evaluate(0.75, 1.), end - 0.75 * drift)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("t_end,dt", [(1e-4, 1e-4), (1e3, 1e3)])
def test_drift_before_kick_end_is_exact_within_ulps_and_clamped(dtype, t_end, dt):
    """Evaluating within +/-100 ULPs of t1 (inside the dtype-aware endpoint-rounding tolerance) returns the exact full
    kick with no overshoot or ramp under-counting."""
    from essos.dynamics import _DriftBeforeKick, _split_step_interpolation

    np_dtype = np.dtype(dtype)
    t_start = np_dtype.type(t_end - dt)
    t_end_v = np_dtype.type(t_end)
    y0 = jnp.array([0., 0., 0., 1., 0.5], dtype=dtype)
    kick = jnp.array([0., 0., 0., 0.25, -0.15], dtype=dtype)
    y1 = y0 + kick
    step = _DriftBeforeKick(t0=dtype(t_start), t1=dtype(t_end_v), **_split_step_interpolation(y0, y0, y1))

    for n_ulps in (0, -1, 1, -10, 10, -100, 100):
        tq = t_end_v
        target = np_dtype.type(np.inf if n_ulps > 0 else -np.inf)
        for _ in range(abs(n_ulps)):
            tq = np.nextafter(tq, target)
        np.testing.assert_array_equal(np.asarray(step.evaluate(dtype(tq))), np.asarray(y1))

    ramp = np_dtype.type(1e-3 * (t_end_v - t_start))
    vals = [float(step.evaluate(dtype(t_end_v - np_dtype.type(f) * ramp))[3] - y0[3]) / float(kick[3])
            for f in (0.9, 0.5, 0.1)]
    assert 0.0 < vals[0] < vals[1] < vals[2] < 1.0
    for tq in (t_start, np_dtype.type(t_end_v - ramp), np_dtype.type(t_end_v - np_dtype.type(2.0) * ramp)):
        np.testing.assert_array_equal(np.asarray(step.evaluate(dtype(tq))), np.asarray(y0))


def test_drift_before_kick_cumulative_step_saves_and_short_steps_with_jit_grad():
    """FP64 cumulative t1 = prev + dt vs t0 = k * dt over 1000 steps stays within the endpoint-rounding tolerance and
    gets the exact full kick (unbounded FP32 cumulative drift can still exceed the ramp-capped tolerance); short/zero
    steps stay finite under jax.jit and jax.grad, and the Newton slope surrogate applies strictly at t0 == self.t1."""
    from essos.dynamics import _DriftBeforeKick, _split_step_interpolation

    y0 = jnp.array([0., 0., 0., 1., 0.5])
    kick = jnp.array([0., 0., 0., 0.25, -0.15])
    y1 = y0 + kick
    data = _split_step_interpolation(y0, y0, y1)

    dt = np.float64(1.2345678901234567e-7)
    t_prev = np.float64(0.0)
    for k in range(1, 1001):
        t_curr = np.float64(t_prev + dt)
        t_save = np.float64(k * dt)
        step = _DriftBeforeKick(t0=jnp.float64(t_prev), t1=jnp.float64(t_curr), **data)
        np.testing.assert_array_equal(np.asarray(step.evaluate(jnp.float64(t_save))), np.asarray(y1))
        t_prev = t_curr

    def eval_v(t_query, ts, te, k_vec):
        st = _DriftBeforeKick(t0=ts, t1=te, y0=y0, y1=y0, kick=k_vec)
        return st.evaluate(t_query)[3]

    jval = jax.jit(eval_v)
    jgrad = jax.jit(jax.grad(eval_v, argnums=(0, 1, 2, 3)))
    for t_end, step_dt in ((1.0, 1e-12), (1.0, 1e-15), (1e3, 1e-12), (1.0, 0.0), (0.0, 0.0)):
        ts, te = jnp.float64(t_end - step_dt), jnp.float64(t_end)
        for tq in (ts, jnp.float64(0.5 * (t_end - step_dt + t_end)), te):
            assert np.isfinite(float(jval(tq, ts, te, kick)))
            assert all(np.all(np.isfinite(np.asarray(g))) for g in jgrad(tq, ts, te, kick))
        np.testing.assert_array_equal(float(jval(te, ts, te, kick)), float(y1[3]))

    # Smooth derivative inside the ramp matches central differences.
    ts, te = jnp.float64(1e-4 - 1e-7), jnp.float64(1e-4)
    ramp = 1e-3 * 1e-7
    tq = jnp.float64(1e-4 - 0.5 * ramp)
    g0 = float(jgrad(tq, ts, te, kick)[0])
    h = 1e-4 * ramp
    fd0 = (float(jval(tq + h, ts, te, kick)) - float(jval(tq - h, ts, te, kick))) / (2 * h)
    np.testing.assert_allclose(g0, fd0, rtol=1e-6)

    # Unit kick, no drift on [0, 1]: check plateau interior, t_end, and exact t1 derivatives.
    unit_kick = jnp.array([0., 0., 0., 1., 0.])
    zero = jnp.zeros(5)
    unit_step = _DriftBeforeKick(t0=jnp.float64(0.0), t1=jnp.float64(1.0), y0=zero, y1=zero, kick=unit_kick)
    f_unit = lambda t: unit_step.evaluate(t)[3]
    eps = np.finfo(np.float64).eps
    tol = min(256.0 * eps * 1.0, 5e-2 * 1e-3)
    t_end_unit = np.float64(1.0 - tol)
    width_unit = float(t_end_unit - np.float64(1.0 - 1e-3))

    # (a) Interior of [t_end, t1]: AD time derivative is exact 0.0, matching FD with h = 8*eps.
    t_interior = jnp.float64(1.0 - 100.0 * eps)
    h_plat = jnp.float64(8.0 * eps)
    fd_interior = (float(f_unit(t_interior + h_plat)) - float(f_unit(t_interior - h_plat))) / float(2.0 * h_plat)
    assert fd_interior == 0.0
    assert float(jax.grad(f_unit)(t_interior)) == 0.0
    assert float(jax.jvp(f_unit, (t_interior,), (jnp.float64(1.0),))[1]) == 0.0

    # (b) At t0 == t_end: clip subgradient is not double-counted with the t1 surrogate.
    g_tend = float(jax.grad(f_unit)(jnp.float64(t_end_unit)))
    assert 0.0 <= g_tend <= 1.0 / width_unit

    # (c) Strictly at t0 == t1: AD time derivative is exact 1/width (nonsingular for Newton, not doubled).
    np.testing.assert_allclose(float(jax.grad(f_unit)(jnp.float64(1.0))), 1.0 / width_unit, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(float(jax.jvp(f_unit, (jnp.float64(1.0),), (jnp.float64(1.0),))[1]),
                               1.0 / width_unit, rtol=1e-12, atol=0.0)


def test_tracing_positional_gpu_kernel_order(monkeypatch):
    """Passing the previous final positional True still sets gpu_kernel, and new options are keyword-only."""
    import inspect
    from essos.dynamics import Tracing

    params = list(inspect.signature(Tracing.__init__).parameters.values())[1:]
    positional = [p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert positional[-1] == "gpu_kernel"
    for name in ("spatial_diffusion", "collision_solver"):
        assert inspect.signature(Tracing.__init__).parameters[name].kind is inspect.Parameter.KEYWORD_ONLY

    captured = {}

    class _Stop(RuntimeError):
        pass

    def _fake_trace(self):
        captured["tracing"] = self
        raise _Stop()

    monkeypatch.setattr(Tracing, "_trace", _fake_trace)
    defaults = [p.default for p in params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD][:-1]
    args = [jnp.zeros((1, 2, 5)), *defaults[1:], True]
    with pytest.raises(_Stop):
        Tracing(*args)
    assert captured["tracing"].gpu_kernel is True
    assert captured["tracing"].spatial_diffusion is False
    assert captured["tracing"].collision_solver == "diffrax"
    with pytest.raises(TypeError):
        Tracing(*args, True)


def test_native_collisions_nonfinite_kick_preserves_last_finite_state(monkeypatch):
    """An injected NaN kick on step 2 keeps _end_times at the good save, sets failure_times to the failed trial,
    and keeps the good save resolved in loss_fraction (including across particle batching)."""
    import essos.dynamics as dyn
    from essos.dynamics import Particles, Tracing

    electron, species = _electron_in_electron_bath()
    particles = Particles(initial_xyz=jnp.repeat(X0[None, :], 2, axis=0),
                          initial_vparallel_over_v=jnp.array([0.4, 0.4]),
                          energy=1000.0 * JOULE_PER_EV, mass=electron.mass, charge=electron.charge)
    dt = 1e-8
    orig_kick = dyn._kick_mu

    def nan_kick_after_first(t, y, args, h, dW):
        out = orig_kick(t, y, args, h, dW)
        return jnp.where(t > 1.5 * dt, jnp.full_like(out, jnp.nan), out)

    monkeypatch.setattr(dyn, "_kick_mu", nan_kick_after_first)
    tr = Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative",
                 particles=particles, species=species, maxtime=4 * dt, timestep=dt, times_to_trace=5,
                 particle_batch_size=1, progress=False, collision_solver="native")
    assert np.all(np.asarray(tr.failed))
    assert np.all(np.asarray(tr.nonfinite))
    assert np.all(np.isfinite(np.asarray(tr._end_states)))
    np.testing.assert_allclose(np.asarray(tr._end_times), dt, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(np.asarray(tr.failure_times), 2 * dt, rtol=1e-12, atol=0.0)
    assert np.all(np.isfinite(np.asarray(tr.trajectories[:, 1, :])))
    assert np.all(np.isnan(np.asarray(tr.trajectories[:, 2:, :])))

    # failure_times == 2*dt > dt, so the good save at t=dt stays resolved in loss_fraction.
    loss_frac, n_lost, *_ = tr.loss_fraction(r_max=100.0)
    assert int(n_lost) == 0
    np.testing.assert_allclose(np.asarray(loss_frac[:2]), 0.0, rtol=0.0, atol=0.0)
    assert np.all(np.isnan(np.asarray(loss_frac[2:])))


def test_native_collisions_nonfinite_error_distinct_from_max_steps(monkeypatch):
    """Rejected nonfinite error with finite proposed endpoint, initial failure, and max_steps budget exhaustion."""
    from solvax import ode
    from essos.dynamics import Particles, Tracing

    electron, species = _electron_in_electron_bath()
    particles = Particles(initial_xyz=X0[None, :], initial_vparallel_over_v=jnp.array([0.4]),
                          energy=1000.0 * JOULE_PER_EV, mass=electron.mass, charge=electron.charge)
    dt = 1e-8

    # 1. Exhausted budget (max_steps): failed=True, nonfinite=False, failure_times == _end_times.
    tr_budget = Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative",
                        particles=particles, species=species, maxtime=10 * dt, timestep=dt, times_to_trace=3,
                        max_steps=1, progress=False, collision_solver="native")
    assert bool(tr_budget.failed[0]) is True
    assert bool(tr_budget.nonfinite[0]) is False
    assert np.all(np.isfinite(np.asarray(tr_budget._end_states[0])))
    assert float(tr_budget.failure_times[0]) == float(tr_budget._end_times[0])

    # 2. Initial failure (nonfinite initial state before first save): failure_times == _end_times == 0.0.
    bad_particles = Particles(initial_xyz=jnp.array([[jnp.nan, 0.0, 0.0]]),
                              initial_vparallel_over_v=jnp.array([0.4]),
                              energy=1000.0 * JOULE_PER_EV, mass=electron.mass, charge=electron.charge)
    tr_init = Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative",
                      particles=bad_particles, species=species, maxtime=4 * dt, timestep=dt, times_to_trace=3,
                      progress=False, collision_solver="native")
    assert bool(tr_init.failed[0]) is True
    assert bool(tr_init.nonfinite[0]) is True
    assert float(tr_init._end_times[0]) == 0.0
    assert float(tr_init.failure_times[0]) == 0.0
    loss_init, *_ = tr_init.loss_fraction(r_max=100.0)
    assert np.all(np.isnan(np.asarray(loss_init)))

    # 3. Rejected nonfinite error with finite proposed endpoint (take=False, h > dtmin, end > t):
    #    interval 1 reaches the good save at t=10*dt with proposed > dtmin; on the first trial of interval 2
    #    (h > dtmin), error_norm returns NaN -> take=False, _end_times==10*dt, failure_times > 10*dt.
    orig_err = ode.error_norm
    save1 = 10 * dt

    def nan_error_on_second_interval(err, y, orbit, rtol, atol):
        # Trigger once y has moved past the first save (at least 10*dt of guiding-center motion).
        step_size = jnp.linalg.norm(orbit[:3] - y[:3])
        # On the first step h=dt, step_size is ~v*dt; after reaching save1 with grown h > dtmin, step_size > 1.5*v*dt.
        return jnp.where(step_size > 1.5e-1, jnp.asarray(jnp.nan, dtype=y.dtype), orig_err(err, y, orbit, rtol, atol))

    monkeypatch.setattr(ode, "error_norm", nan_error_on_second_interval)
    tr_nan = Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative",
                     particles=particles, species=species, maxtime=2 * save1, timestep=dt, times_to_trace=3,
                     progress=False, collision_solver="native")
    assert bool(tr_nan.failed[0]) is True
    assert bool(tr_nan.nonfinite[0]) is True
    assert np.all(np.isfinite(np.asarray(tr_nan._end_states[0])))
    assert float(tr_nan.failure_times[0]) > float(tr_nan._end_times[0])
    assert float(tr_nan.failure_times[0]) <= 2 * save1
    assert np.isfinite(float(tr_nan.failure_times[0]))


def test_tracing_six_field_backend_compatibility(monkeypatch):
    """A 6-field _trace backend (without separate fail_time) still sets failure_times=end_time and nonfinite."""
    from essos.dynamics import Particles, Tracing

    electron, species = _electron_in_electron_bath()
    particles = Particles(initial_xyz=X0[None, :], initial_vparallel_over_v=jnp.array([0.4]),
                          energy=1000.0 * JOULE_PER_EV, mass=electron.mass, charge=electron.charge)
    dt = 1e-8

    def fake_trace(self):
        n_t = len(self.times)
        traj = jnp.zeros((1, n_t, 5))
        events = jnp.array([False])
        end_time = jnp.array([dt])
        end_state = jnp.zeros((1, 5))
        failed = jnp.array([True])
        nonfinite = jnp.array([True])
        return traj, events, end_time, end_state, failed, nonfinite

    monkeypatch.setattr(Tracing, "_trace", fake_trace)
    tr = Tracing(field=FIELD, model="GuidingCenterCollisionsMuAdaptative",
                 particles=particles, species=species, maxtime=4 * dt, timestep=dt, times_to_trace=5,
                 progress=False, collision_solver="native")
    assert bool(tr.failed[0]) is True
    assert bool(tr.nonfinite[0]) is True
    np.testing.assert_allclose(float(tr._end_times[0]), dt, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(float(tr.failure_times[0]), dt, rtol=1e-12, atol=0.0)
