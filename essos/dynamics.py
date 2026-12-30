import contextlib
import os
import re
import sys
import warnings
from typing import ClassVar
import types
import warnings
import jax
jax.config.update("jax_enable_x64", True)
# Tracings that differ only in array values (particles, coil currents, field coefficients) share one compiled solve
# within a process; maxtime and the save times are constants of it, so a new one compiles: about 4 s on a CPU and
# 20 s on a GPU. XLA's persistent cache, keyed by the compiled program, serves it from disk in a rerun.
# ESSOS_XLA_CACHE names the directory; an empty value disables it. Without it the cache is on from jaxlib 0.10
# (older jaxlib can overflow a thread stack reloading a large cached executable, so a warm rerun crashes), in the
# user cache directory of the platform, if that can be created and written; otherwise traces compile every run.
# A directory JAX was already given (JAX_COMPILATION_CACHE_DIR) is kept.
def _jaxlib_reloads_cache():
    import jaxlib.version
    match = re.match(r"(\d+)\.(\d+)", jaxlib.version.__version__)
    return bool(match) and (int(match[1]), int(match[2])) >= (0, 10)
def _user_cache_dir():
    """``essos/xla/cpus-<n>`` in the platform's per-user cache directory, or None if it cannot be created and written:
    ``~/Library/Caches`` on macOS, ``%LOCALAPPDATA%`` on Windows, else ``$XDG_CACHE_HOME`` (if absolute) or ``~/.cache``.
    ``n`` is the number of CPUs this process may use: a CPU executable keeps the thread count it was compiled for, so
    one compiled under another allocation and read back from the cache would run with the wrong number of threads."""
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    base = (os.path.join(os.path.expanduser("~"), "Library", "Caches") if sys.platform == "darwin"
            else os.environ.get("LOCALAPPDATA", "") if os.name == "nt"
            else xdg if os.path.isabs(xdg) else os.path.join(os.path.expanduser("~"), ".cache"))
    if not os.path.isabs(base):
        return None
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    path = os.path.join(base, "essos", "xla", f"cpus-{cpus}") if base else ""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        return None
    return path if path and os.access(path, os.W_OK | os.X_OK) else None
def _default_xla_cache():
    """ESSOS_XLA_CACHE if set, else the user cache directory when jaxlib can reload a cache and JAX has none."""
    path = os.environ.get("ESSOS_XLA_CACHE")
    if path is None and _jaxlib_reloads_cache() and not jax.config.jax_compilation_cache_dir:
        path = _user_cache_dir()
        if path is None:
            print("ESSOS found no writable user cache directory: compiled traces are not kept between runs "
                  "(ESSOS_XLA_CACHE=<directory> names one).", file=sys.stderr)
    return path
_XLA_CACHE = _default_xla_cache()
if _XLA_CACHE and not jax.config.jax_compilation_cache_dir:
    jax.config.update("jax_compilation_cache_dir", _XLA_CACHE)
    # No minimum compile time: a run is mostly programs under JAX's 1 s. This holds for the whole process. A limit of the
    # user stays, except 1.0 set in Python, which looks like JAX's default: that one needs the environment variable
    if (jax.config.jax_persistent_cache_min_compile_time_secs == 1.0
            and "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ):
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax.sharding import Mesh, PartitionSpec, NamedSharding
from jax import jit, vmap, tree_util, random, lax, device_put
from functools import lru_cache, partial
from time import perf_counter
from diffrax import diffeqsolve, ODETerm, SaveAt, PIDController, Event, TqdmProgressMeter, NoProgressMeter
from diffrax import ControlTerm,MultiTerm,ClipStepSizeController #For collisions we need this to solve stochastic differential equation
import diffrax
import equinox as eqx
import optimistix as optx
import equinox.internal as eqxi
from essos import coil_kernel, pool, tasks
from essos.coils import Coils
from essos.fields import BiotSavart, ExternalField, MagneticField, MRXField, TimeDependentField, Vmec, _coordinates
from essos.surfaces import SurfaceClassifier, SurfaceRZFourier
from essos.electric_field import Electric_field_flux, Electric_field_zero, eval_electric_field
from essos.constants import ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE, FUSION_ALPHA_PARTICLE_ENERGY,ELEMENTARY_CHARGE,SPEED_OF_LIGHT,PROTON_MASS
from essos.plot import fix_matplotlib_3d
from essos.poincare import _plot_sections
from essos.background_species import nu_s_ab,nu_D_ab,nu_par_ab, d_nu_par_ab,d_nu_D_ab, gamma_ab, dlog_coulomb_dv
from essos.collisions import _shapes as _maxwellian_shapes
from essos.boozer import MAX_COLLISIONAL_STEP, _collisional_step_limit, _velocity_kick


def _B_contravariant(field, points, t=0.0):
    return field.B_contravariant(points, t) if isinstance(field, TimeDependentField) else field.B_contravariant(points)


def _AbsB(field, points, t=0.0):
    return field.AbsB(points, t) if isinstance(field, TimeDependentField) else field.AbsB(points)


def _eval_E(electric_field, field, points, t=0.0):
    E = eval_electric_field(electric_field, points, t)
    if isinstance(field, TimeDependentField) and field.inductive:
        E = E + field.E_inductive(points, t)
    return E


def _db_dt_force(field, points, t, m, vpar):
    """m v_par db/dt, the force added to F_gc by a time-dependent field direction b: the guiding-centre
    E* = E - (mu grad|B| + m v_par db/dt) / q (Cary & Brizard 2009, Rev. Mod. Phys. 81, 693)."""
    if not isinstance(field, TimeDependentField):
        return 0.0
    return m*vpar*jax.jacfwd(lambda tau: field.B_covariant(points, tau)/field.AbsB(points, tau))(t)



def gc_to_fullorbit(field, initial_xyz, initial_vparallel, total_speed, mass, charge, phase_angle_full_orbit=0):
    """
    Computes full orbit positions for given guiding center positions,
    parallel speeds, and total velocities using JAX for efficiency.

    The full-orbit start satisfies ``x - b x v / Omega = X`` with the signed
    gyrofrequency ``Omega = charge |B| / mass``, so the guiding center of the
    returned state is the requested point for either sign of the charge.
    The velocity has no E x B drift: with an electric field (including the
    induced field of a TimeDependentField) add it, or the full orbit starts
    with a magnetic moment different from the guiding centre's.
    """
    def compute_orbit_params(xyz, vpar):
        Bs = _B_contravariant(field, xyz, 0.0)
        AbsBs = jnp.linalg.norm(Bs)
        eB = Bs / AbsBs
        p1 = eB
        # Reference axis for the perpendicular basis: z, unless B is nearly
        # parallel to it (cross(b, z) would vanish and give NaN).
        p2 = jnp.where(jnp.abs(eB[2]) < 0.9, jnp.array([0.0, 0.0, 1.0]), jnp.array([1.0, 0.0, 0.0]))
        p3 = -jnp.cross(p1, p2)
        p3 /= jnp.linalg.norm(p3)
        q1 = p1
        q2 = p2 - jnp.dot(q1, p2) * q1
        q2 /= jnp.linalg.norm(q2)
        q3 = p3 - jnp.dot(q1, p3) * q1 - jnp.dot(q2, p3) * q2
        q3 /= jnp.linalg.norm(q3)
        speed_perp = jnp.sqrt(total_speed**2 - vpar**2)
        vperp = -speed_perp * jnp.cos(phase_angle_full_orbit) * q2 + speed_perp * jnp.sin(phase_angle_full_orbit) * q3
        gyrofrequency = charge * AbsBs / mass
        xyz_full = xyz + jnp.cross(eB, vperp) / gyrofrequency
        v_init = vpar * q1 + vperp
        return xyz_full, v_init
    xyz_inits_full, v_inits = vmap(compute_orbit_params)(initial_xyz, initial_vparallel)
    return xyz_inits_full, v_inits

class Particles():
    """Charged particles for :class:`Tracing`: start points ``initial_xyz``, ``v_parallel / v`` at the start (random in ``[min_vparallel_over_v, max_vparallel_over_v]`` when not given), ``charge``, ``mass`` and kinetic ``energy`` in SI units (alphas of 3.52 MeV by default)."""
    def __init__(self, initial_xyz=None, initial_vparallel_over_v=None, charge=ALPHA_PARTICLE_CHARGE,
                 mass=ALPHA_PARTICLE_MASS, energy=FUSION_ALPHA_PARTICLE_ENERGY, min_vparallel_over_v=-1,
                 max_vparallel_over_v=1, field=None, initial_vxvyvz=None, initial_xyz_fullorbit=None, phase_angle_full_orbit = 0):
        self.charge = charge
        self.mass = mass
        self.energy = energy
        self.initial_xyz = jnp.array(initial_xyz)
        self.nparticles = len(initial_xyz)
        self.initial_xyz_fullorbit = initial_xyz_fullorbit
        self.initial_vxvyvz = initial_vxvyvz
        self.phase_angle_full_orbit = phase_angle_full_orbit
        self.particle_index=jnp.arange(self.nparticles)
        
        key=jax.random.key(42)
        self.random_keys=jax.random.split(key,self.nparticles)        
        
        if initial_vparallel_over_v is not None:
            self.initial_vparallel_over_v = jnp.array(initial_vparallel_over_v)
        else:
            self.initial_vparallel_over_v = random.uniform(random.PRNGKey(42), (self.nparticles,), minval=min_vparallel_over_v, maxval=max_vparallel_over_v)
        
        self.total_speed = jnp.sqrt(2*self.energy/self.mass)
        
        self.initial_vparallel = self.total_speed*self.initial_vparallel_over_v
        self.initial_vperpendicular = jnp.sqrt(self.total_speed**2 - self.initial_vparallel**2)
        
        if field is not None and initial_xyz_fullorbit is None:
            self.to_full_orbit(field)
        
    def to_full_orbit(self, field):
        self.initial_xyz_fullorbit, self.initial_vxvyvz = gc_to_fullorbit(field=field, initial_xyz=self.initial_xyz, initial_vparallel=self.initial_vparallel,
                                                                            total_speed=self.total_speed, mass=self.mass, charge=self.charge,
                                                                            phase_angle_full_orbit=self.phase_angle_full_orbit)

    def join(self, other, field=None):
        assert isinstance(other, Particles), "Cannot join with non-Particles object"
        assert self.charge == other.charge, "Cannot join particles with different charges"
        assert self.mass == other.mass, "Cannot join particles with different masses"
        assert self.energy == other.energy, "Cannot join particles with different energies"

        charge = self.charge
        mass = self.mass
        energy = self.energy
        initial_xyz = jnp.concatenate((self.initial_xyz, other.initial_xyz), axis=0)
        initial_vparallel_over_v = jnp.concatenate((self.initial_vparallel_over_v, other.initial_vparallel_over_v), axis=0)

        return Particles(initial_xyz=initial_xyz, initial_vparallel_over_v=initial_vparallel_over_v, charge=charge, mass=mass, energy=energy, field=field)


# Bosch & Hale, Nucl. Fusion 32, 611 (1992), Table VII, T(d,n)4He: B_G [keV^1/2], m_r c^2 [keV], C1..C7.
_BOSCH_HALE_DT = (34.3827, 1124656.0, (1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35e-2, -1.0675e-4, 1.366e-5))


def dt_reactivity(T_keV):
    """D-T reactivity ``<sigma v>`` [m^3/s] of Maxwellian ions at ``T_keV``: Bosch & Hale (1992) Eq. (12),
    within 0.25% of their tabulated values over 0.2-100 keV; 0 for ``T <= 0``."""
    bg, mrc2, c = _BOSCH_HALE_DT
    T = jnp.asarray(T_keV, dtype=float)
    t = jnp.where(T > 0, T, 1.0)
    theta = t / (1 - t * (c[1] + t * (c[3] + t * c[5])) / (1 + t * (c[2] + t * (c[4] + t * c[6]))))
    xi = (bg**2 / (4 * theta)) ** (1 / 3)
    return jnp.where(T > 0, 1e-6 * c[0] * theta * jnp.sqrt(xi / (mrc2 * t**3)) * jnp.exp(-3 * xi), 0.0)


def sample_births(field, n, key, s=None, density=lambda s: 1 - s**5, temperature_keV=lambda s: 11.5 * (1 - s),
                  candidates=256, chunk=64, *, weighted=False):
    """``(n, 4)`` births ``(s, theta, phi, v_par/v)`` in the flux coordinates of ``field``, with isotropic pitch.

    With ``s=None`` they fill the volume with the D-T alpha source ``n_D n_T <sigma v>(T_i) sqrt(g)``,
    ``n_D = n_T = density(s)`` and ``T_i = temperature_keV(s)`` (defaults of Bader et al., Nucl. Fusion 61,
    116060 (2021)); with a number ``s`` they lie on that surface with density ``sqrt(g)``. ``field`` is a
    :class:`~essos.fields.Vmec` (angles ``theta, phi``) or a :class:`~essos.boozer.BoozerField` (Boozer angles,
    ``sqrt(g) ~ (G + iota I) / B^2``). Births are drawn by rejection: particle ``i`` uses only
    ``fold_in(key, i)``, so a birth does not depend on ``n`` or on batching.

    For profile gradients use ``weighted=True``. This returns uniform proposals
    and normalized source weights. Differentiate ``weights @ observable(births)``
    at fixed key. This self-normalized estimate has finite-sample bias. The
    weights depend on the whole batch and are NaN for an empty source.
    ``candidates`` applies only to rejection sampling.
    """
    if hasattr(field, "sqrtg"):
        jacobian = lambda x: jnp.abs(field.sqrtg(x))
    else:
        def jacobian(x):
            iota, G, I = field.profiles(x[0])[0]
            return jnp.abs(G + iota * I) / field.modB(x[0], x[1], x[2]) ** 2

    def weight(x):
        if s is not None:
            return jacobian(x)
        return density(x[0]) ** 2 * dt_reactivity(temperature_keV(x[0])) * jacobian(x)

    if weighted:
        if n < 1:
            raise ValueError("weighted sampling needs at least one marker")

        def proposal(i):
            u = random.uniform(random.fold_in(key, i), (4,))
            x = jnp.array([u[0] if s is None else s, 2 * jnp.pi * u[1], 2 * jnp.pi * u[2]])
            return jnp.append(x, 2 * u[3] - 1), weight(x)

        births, weights = lax.map(proposal, jnp.arange(n), batch_size=chunk)
        total = jnp.sum(weights)
        valid = jnp.isfinite(total) & (total > 0) & jnp.all((births[:, 0] >= 0) & (births[:, 0] < 1))
        return births, weights / jnp.where(valid, total, jnp.nan)

    # Envelope from a grid over one period, with margin; a candidate above it raises below.
    g = jnp.linspace(0, 1, 33)
    S, T, P = jnp.meshgrid(g if s is None else jnp.asarray([float(s)]), 2 * jnp.pi * g[:-1],
                           2 * jnp.pi / field.nfp * g[:-1], indexing="ij")
    bound = 1.5 * jnp.max(jax.lax.map(weight, jnp.stack([S.ravel(), T.ravel(), P.ravel()], 1), batch_size=1024))

    def one(i):
        u = random.uniform(random.fold_in(key, i), (5, candidates))
        x = jnp.stack([u[0] if s is None else jnp.full(candidates, float(s)), 2 * jnp.pi * u[1], 2 * jnp.pi * u[2]], 1)
        ratio = vmap(weight)(x) / bound
        j = jnp.argmax(u[3] < ratio)
        return jnp.append(x[j], 2 * u[4, j] - 1), jnp.any(u[3] < ratio), jnp.max(ratio)

    births, accepted, ratio = lax.map(jit(one), jnp.arange(n), batch_size=chunk)
    if not bool(jnp.all(accepted)) or float(jnp.max(ratio)) > 1:
        raise ValueError("birth rejection sampling failed: raise candidates, or the source exceeds its envelope")
    return births




def _mu_collision_noise(vpar, mu, points, field, particles, species, t=0.0):
    """Noise amplitude sigma of (vpar, mu) in SI units, with sigma sigma^T = 2 D.

    The columns are the speed noise v sqrt(nu_par) and the pitch noise
    sqrt((1 - xi^2) nu_D) of the (v, xi) model, mapped by the Jacobian of
    (vpar, mu) = (v xi, m v^2 (1 - xi^2) / 2B). This factor is continuous in
    the state, which the Stratonovich form of the adaptive model needs."""
    m, B = particles.mass, _AbsB(field, points, t)
    v = jnp.sqrt(vpar**2 + 2.*mu*B/m)
    xi = vpar/v
    nu_D, nu_par = _collision_rates(v, points, particles, species)[1:3]
    sin2 = 1. - xi**2
    # sqrt has an infinite slope at 0 (|xi| = 1, or no bath); keep the jvp finite there
    root = lambda x: jnp.where(x > 0, jnp.sqrt(jnp.where(x > 0, x, 1.)), 0.)
    speed, pitch = v*root(nu_par), root(sin2*nu_D)
    return jnp.array([[xi*speed, v*pitch],
                      [m*v*sin2*speed/B, -m*v**2*xi*pitch/B]])


def _collision_rates(v, points, particles, species):
    """nu_s, nu_D, nu_par and d nu_par/dv of a test particle of speed v, summed over the species."""
    m, q = particles.mass, particles.charge
    rates = (nu_s_ab, nu_D_ab, nu_par_ab, d_nu_par_ab)
    return [jnp.sum(jax.vmap(f, in_axes=(None, None, 0, None, None, None))(m, q, species.species_indeces, v, points, species), axis=0)
            for f in rates]


def _spatial_noise_matrix(v, xi, points, field, particles, species, t):
    """Matrix S, in the coordinates of ``points``, of the cross-field guiding-centre step ``dX = S dW`` from collisions.

    ``D_X = (D_par (1 - xi^2) + D_perp (1 + xi^2)) / (2 Omega^2)`` with ``D = v^2 nu / 2`` and ``Omega = q |B| / m``
    is the diffusion of the gyrocentre across the field; the step is ``sqrt(2 D_X)`` times the projection of
    a Wiener vector on the plane normal to B."""
    moving = v > 0
    v_safe = jnp.where(moving, v, 1.)
    nu_D, nu_par = _collision_rates(v_safe, points, particles, species)[1:3]
    omega = particles.charge*_AbsB(field, points, t)/particles.mass
    D_X = jnp.where(moving, v_safe**2*((1. - xi**2)*nu_par + (1. + xi**2)*nu_D)/(4.*omega**2), 0.)
    b = _B_contravariant(field, points, t)/_AbsB(field, points, t)
    return _safe_sqrt(2.*D_X)*(jnp.identity(3) - jnp.outer(b, b))


def _mu_noise_induced_drift(vpar, mu, points, field, particles, species, t=0.0):
    """Noise-induced drift (1/2) sum_k sigma_jk d_j sigma_ik of _mu_collision_noise, in closed form.

    With the speed and pitch columns g d/dv and h d/dxi and the map phi = (v xi, m v^2 (1 - xi^2)/2B),
    each column contributes X^a X^b d_a d_b phi + d_b phi X^a d_a X^b. With g g' = (v^2 nu_par)'/2 and
    h dh/dxi = -xi nu_D this is finite at |xi| = 1. The rates depend on v only and B is fixed at the point."""
    m, B = particles.mass, _AbsB(field, points, t)
    v = jnp.sqrt(vpar**2 + 2.*mu*B/m)
    xi = vpar/v
    _, nu_D, nu_par, dnu_par = _collision_rates(v, points, particles, species)
    g2, ggp = v**2*nu_par, v*nu_par + 0.5*v**2*dnu_par
    sin2 = 1. - xi**2
    speed_term = jnp.array([xi*ggp, m*sin2*(g2 + v*ggp)/B])
    pitch_term = jnp.array([-v*xi*nu_D, m*v**2*nu_D*(xi**2 - sin2)/B])
    return 0.5*(speed_term + pitch_term)

@eqx.filter_jit  # array leaves of the field, e.g. of an eqx.Module, are traced; other objects key the cache
def GuidingCenterCollisionsDiffusionMu(t,
                  initial_condition,
                  args) -> jnp.ndarray:
    """Noise matrix of the guiding-centre stochastic equations for the state ``(x, y, z, v_par, mu)``, with ``v_par`` and ``mu`` scaled by the speed of light, from the collisions with ``species``."""
    x, y, z, vpar,mu = initial_condition
    field, particles,_,species,_ = args
    vpar=SPEED_OF_LIGHT*vpar
    mu=SPEED_OF_LIGHT**2*particles.mass*jnp.abs(mu)  # a stage of the adaptive solver can step past mu = 0
    points = jnp.array([x, y, z])
    B_contra = _B_contravariant(field, points, t)
    AbsB = _AbsB(field, points, t)
    I_bb_tensor=jnp.identity(3)-jnp.diag(jnp.multiply(B_contra,jnp.reshape(B_contra,(3,1))))/AbsB**2
    sigma=_mu_collision_noise(vpar, mu, points, field, particles, species, t)
    Diffusion_x=0.0#((Diffusion_par-Diffusion_perp)*(1.-xi**2)/2.+Diffusion_perp)/(m*omega_mod)**2
    dxdt = jnp.sqrt(2.*Diffusion_x)*I_bb_tensor
    sigma=sigma.at[0,:].set(sigma.at[0,:].get()/SPEED_OF_LIGHT)
    sigma=sigma.at[1,:].set(sigma.at[1,:].get()/(SPEED_OF_LIGHT**2*particles.mass) )   
    #Off diagonals between position an dvelocity are zero at zeroth order
    Dxv=jnp.zeros((2,3))
    Dvx=jnp.zeros((3,2))
    return jnp.append(jnp.append(dxdt,Dxv,axis=0),jnp.append(Dvx,sigma,axis=0),axis=1)


@eqx.filter_jit
def GuidingCenterCollisionsDriftMuStratonovich(t,
                  initial_condition,
                  args) -> jnp.ndarray:
    """Stratonovich drift of the guiding-centre stochastic equations for the state ``(x, y, z, v_par, mu)``, with ``v_par`` and ``mu`` scaled by the speed of light."""
    x, y, z,vpar,mu = initial_condition
    field, particles,electric_field,species,tag_gc = args
    vpar=SPEED_OF_LIGHT*vpar
    mu=SPEED_OF_LIGHT**2*particles.mass*jnp.abs(mu)
    m = particles.mass
    q=particles.charge
    points = jnp.array([x, y, z])
    B_cov, B_contra, AbsB, dAbsB, curl_b, kappa, sqrtg = _gc_quantities(field, points, t)
    v=jnp.sqrt(2./m*(0.5*m*vpar**2+mu*AbsB))
    p=m*v
    xi=vpar/v
    Bstar=B_contra+vpar*m/q*curl_b#+m/q*flow.curl_U0(points)
    Ustar=vpar*B_contra/AbsB#+flow.U0(points) 
    F_gc=mu*dAbsB+m*vpar**2*kappa-q*_eval_E(electric_field, field, points, t)+_db_dt_force(field, points, t, m, vpar)#+vpar*flow.coriolis(points)+flow.centrifugal(points)        
    indeces_species=species.species_indeces
    nu_s=jnp.sum(jax.vmap(nu_s_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)
    nu_D=jnp.sum(jax.vmap(nu_D_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)
    nu_par=jnp.sum(jax.vmap(nu_par_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)
    dnu_par_dv=jnp.sum(jax.vmap(d_nu_par_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)
    dnu_D_dv=jnp.sum(jax.vmap(d_nu_D_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)      
    Diffusion_par=p**2*nu_par/2.
    Diffusion_perp=p**2*nu_D/2.
    d_Diffusion_par_dp=p*nu_par+p**2*dnu_par_dv/(2.*m)
    d_Diffusion_perp_dp=p*nu_D+p**2*dnu_D_dv/(2.*m)    
    #Dmuv=2.*mu*vpar/p**2*(Diffusion_par-Diffusion_perp)
    #Dmumu=2.*mu/(m*field.AbsB(points))*((1-xi**2)(Diffusion_par-Diffusion_perp)+Diffusion_perp)
    #Dvv=Diffusion_perp/m**2*(1.-xi**2)+Diffusion_par/m**2*xi**2

    d_Dmuv_dvpar=2.*mu/p**2*((Diffusion_par-Diffusion_perp)+xi**2*p*(d_Diffusion_par_dp-d_Diffusion_perp_dp)-2.*xi**2*(Diffusion_par-Diffusion_perp))
    d_Dmuv_dmu=2.*vpar/p**2*((Diffusion_par-Diffusion_perp)+(1.-xi**2)*p/2.*(d_Diffusion_par_dp-d_Diffusion_perp_dp)-(1.-xi**2)*(Diffusion_par-Diffusion_perp))
    d_Dmumu_dmu=2.*Diffusion_perp/(m*AbsB)+2.*mu/p**2*(4.*(Diffusion_par-Diffusion_perp)
                                                                        +(1.-xi**2)*p*(d_Diffusion_par_dp-d_Diffusion_perp_dp)
                                                                        -2.*(1.-xi**2)*(Diffusion_par-Diffusion_perp)
                                                                        +p*d_Diffusion_perp_dp)
    d_Dvv_dvpar=2.*vpar/p**2*(p/2.*d_Diffusion_par_dp-(1.-xi**2)*p/2.*(d_Diffusion_par_dp-d_Diffusion_perp_dp)+(1.-xi**2)*(Diffusion_par-Diffusion_perp))
    # Stratonovich drift: the Ito drift minus the noise-induced drift.
    Avpar_corr, Amu_corr = -_mu_noise_induced_drift(vpar, mu, points, field, particles, species, t)

    Avpar=-nu_s*vpar+d_Dvv_dvpar+d_Dmuv_dmu+Avpar_corr
    Amu=-nu_s*2.*mu+d_Dmumu_dmu+d_Dmuv_dvpar+Amu_corr
    dxdt =  tag_gc*(Ustar + jnp.cross(B_cov, F_gc)/jnp.dot(B_cov,Bstar)/q/sqrtg)
    dvpardt = (-jnp.dot(Bstar,F_gc)/jnp.dot(B_cov,Bstar)*AbsB/m*tag_gc+Avpar)/SPEED_OF_LIGHT

    dmudt = Amu/(SPEED_OF_LIGHT**2*particles.mass)  
    return jnp.append(dxdt,jnp.append(dvpardt,dmudt))



@eqx.filter_jit
def GuidingCenterCollisionsDriftMuIto(t,
                  initial_condition,
                  args) -> jnp.ndarray:
    """Ito drift of the guiding-centre stochastic equations for the state ``(x, y, z, v_par, mu)``, with ``v_par`` and ``mu`` scaled by the speed of light."""
    x, y, z,vpar,mu = initial_condition
    field, particles,electric_field,species,tag_gc = args 
    vpar=SPEED_OF_LIGHT*vpar
    mu=SPEED_OF_LIGHT**2*particles.mass*mu
    m = particles.mass
    q=particles.charge
    points = jnp.array([x, y, z])
    B_cov, B_contra, AbsB, dAbsB, curl_b, kappa, sqrtg = _gc_quantities(field, points, t)
    v=jnp.sqrt(2./m*(0.5*m*vpar**2+mu*AbsB))
    p=m*v
    xi=vpar/v

    Bstar=B_contra+vpar*m/q*curl_b#+m/q*flow.curl_U0(points)
    Ustar=vpar*B_contra/AbsB#+flow.U0(points) 
    F_gc=mu*dAbsB+m*vpar**2*kappa-q*_eval_E(electric_field, field, points, t)+_db_dt_force(field, points, t, m, vpar)#+vpar*flow.coriolis(points)+flow.centrifugal(points)        
    indeces_species=species.species_indeces
    nu_s=jnp.sum(jax.vmap(nu_s_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)
    nu_D=jnp.sum(jax.vmap(nu_D_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)
    nu_par=jnp.sum(jax.vmap(nu_par_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)
    dnu_par_dv=jnp.sum(jax.vmap(d_nu_par_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)
    dnu_D_dv=jnp.sum(jax.vmap(d_nu_D_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,v, points,species),axis=0)      
    Diffusion_par=p**2*nu_par/2.
    Diffusion_perp=p**2*nu_D/2.
    d_Diffusion_par_dp=p*nu_par+p**2*dnu_par_dv/(2.*m)
    d_Diffusion_perp_dp=p*nu_D+p**2*dnu_D_dv/(2.*m)    

    d_Dmuv_dvpar=2.*mu/p**2*((Diffusion_par-Diffusion_perp)+xi**2*p*(d_Diffusion_par_dp-d_Diffusion_perp_dp)-2.*xi**2*(Diffusion_par-Diffusion_perp))
    d_Dmuv_dmu=2.*vpar/p**2*((Diffusion_par-Diffusion_perp)+(1.-xi**2)*p/2.*(d_Diffusion_par_dp-d_Diffusion_perp_dp)-(1.-xi**2)*(Diffusion_par-Diffusion_perp))
    d_Dmumu_dmu=2.*Diffusion_perp/(m*AbsB)+2.*mu/p**2*(4.*(Diffusion_par-Diffusion_perp)
                                                                        +(1.-xi**2)*p*(d_Diffusion_par_dp-d_Diffusion_perp_dp)
                                                                        -2.*(1.-xi**2)*(Diffusion_par-Diffusion_perp)
                                                                        +p*d_Diffusion_perp_dp)
    d_Dvv_dvpar=2.*vpar/p**2*(p/2.*d_Diffusion_par_dp-(1.-xi**2)*p/2.*(d_Diffusion_par_dp-d_Diffusion_perp_dp)+(1.-xi**2)*(Diffusion_par-Diffusion_perp))

    Avpar=-nu_s*vpar+d_Dvv_dvpar+d_Dmuv_dmu
    Amu=-nu_s*2.*mu+d_Dmumu_dmu+d_Dmuv_dvpar
    dxdt =  tag_gc*(Ustar + jnp.cross(B_cov, F_gc)/jnp.dot(B_cov,Bstar)/q/sqrtg)
    dvpardt = (-jnp.dot(Bstar,F_gc)/jnp.dot(B_cov,Bstar)*AbsB/m*tag_gc+Avpar)/SPEED_OF_LIGHT

    dmudt = Amu/(SPEED_OF_LIGHT**2*particles.mass) 
    return jnp.append(dxdt,jnp.append(dvpardt,dmudt))

def _speed_pitch(v, xi):
    """Physical speed |v|, sign of v and pitch of the extended (v, xi) state of GuidingCenterCollisions.

    The stochastic (v, xi) equations are continued past the edges of their domain: v < 0 is the velocity
    reversed through the origin (rates at |v|, drifts odd in v), and xi is reflected at +-1 (a triangle wave of
    period 4, whose slope flips the sign of the xi drift). A step that leaves the domain then lands on its mirror
    image, and the reported state is (|v|, sign(v) tri(xi))."""
    w = jnp.mod(xi + 1.0, 4.0)
    return jnp.abs(v), jnp.where(v < 0, -1.0, 1.0), 1.0 - jnp.abs(w - 2.0), jnp.where(w < 2.0, 1.0, -1.0)


def _fold_speed_pitch(states):
    """Report extended GuidingCenterCollisions states as (x, y, z, |v|, xi) with |xi| <= 1."""
    u, sign, xi, _ = _speed_pitch(states[..., 3], states[..., 4])
    return states.at[..., 3].set(u).at[..., 4].set(sign * xi)


@eqx.filter_jit
def GuidingCenterCollisionsDiffusion(t,
                  initial_condition,
                  args) -> jnp.ndarray:
    """Noise matrix of the guiding-centre stochastic equations for the state ``(x, y, z, v, xi)``, with speed ``v`` and pitch ``xi = v_par / v``; only ``v`` and ``xi`` are diffused."""
    x, y, z, v,xi = initial_condition
    field, particles,electric_field,species,tag_gc = args
    q = particles.charge
    m = particles.mass

    points = jnp.array([x, y, z])
    B_contra = _B_contravariant(field, points, t)
    AbsB = _AbsB(field, points, t)
    I_bb_tensor=jnp.identity(3)-jnp.diag(jnp.multiply(B_contra,jnp.reshape(B_contra,(3,1))))/AbsB**2
    u, _, xi, _ = _speed_pitch(v, xi)
    v_pos = u > 0
    u_safe = jnp.where(v_pos, u, 1.0)
    indeces_species=species.species_indeces
    nu_D = jnp.where(
        v_pos,
        jnp.sum(jax.vmap(nu_D_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,u_safe, points,species),axis=0),
        0.0,
    )
    nu_par = jnp.where(
        v_pos,
        jnp.sum(jax.vmap(nu_par_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,u_safe, points,species),axis=0),
        0.0,
    )
    d_v = jnp.where(v_pos, u_safe**2 * nu_par, 0.0)
    d_xi = jnp.where(v_pos, jnp.maximum(1.0 - xi**2, 0.0) * nu_D, 0.0)
    dxdt = jnp.zeros((3, 3), dtype=initial_condition.dtype)
    dvdt = jnp.where(d_v > 0, jnp.sqrt(jnp.where(d_v > 0, d_v, 1.0)), 0.0)
    dxidt = jnp.where(d_xi > 0, jnp.sqrt(jnp.where(d_xi > 0, d_xi, 1.0)), 0.0)
    #Off diagonals between position an dvelocity are zero at zeroth order
    Dxv=jnp.zeros((2,3))
    Dvx=jnp.zeros((3,2))
    return jnp.append(jnp.append(dxdt,Dxv,axis=0),jnp.append(Dvx,jnp.diag(jnp.append(dvdt,dxidt)),axis=0),axis=1)

@eqx.filter_jit
def GuidingCenterCollisionsDrift(t,
                  initial_condition,
                  args) -> jnp.ndarray:
    """Drift of the guiding-centre stochastic equations for the state ``(x, y, z, v, xi)``, with speed ``v`` and pitch ``xi = v_par / v``: the guiding-centre motion plus slowing down and pitch-angle drift from ``species``."""
    x, y, z, v,xi = initial_condition
    field, particles,electric_field,species,tag_gc = args
    q = particles.charge
    m = particles.mass
    u, sign, xi, slope = _speed_pitch(v, xi)  # rates at u = |v|; v keeps its sign in the odd drift terms
    v_pos = u > 0
    u_safe = jnp.where(v_pos, u, 1.0)
    v_safe = sign * u_safe

    vpar=xi*v

    points = jnp.array([x, y, z])
    B_cov, B_contra, AbsB, dAbsB, curl_b, kappa, sqrtg = _gc_quantities(field, points, t)
    mu = (m*v**2/2 - m*vpar**2/2)/AbsB
    p_safe = m * v_safe
    Bstar=B_contra+vpar*m/q*curl_b#+m/q*flow.curl_U0(points)
    Ustar=vpar*B_contra/AbsB#+flow.U0(points) 
    E_vec = _eval_E(electric_field, field, points, t)
    F_gc=mu*dAbsB+m*vpar**2*kappa-q*E_vec+_db_dt_force(field, points, t, m, vpar)#+vpar*flow.coriolis(points)+flow.centrifugal(points)    
    indeces_species=species.species_indeces
    nu_s=jnp.sum(jax.vmap(nu_s_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,u_safe, points,species),axis=0)
    nu_D=jnp.sum(jax.vmap(nu_D_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,u_safe, points,species),axis=0)
    nu_par=jnp.sum(jax.vmap(nu_par_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,u_safe, points,species),axis=0)
    dnu_par=sign*jnp.sum(jax.vmap(d_nu_par_ab,in_axes=(None,None,0,None,None,None))(m, q,indeces_species,u_safe, points,species),axis=0)
    Diffusion_par=p_safe**2/2.*nu_par
    d_Diffusion_par_dp=p_safe*nu_par+p_safe**2/2.*dnu_par/m
    dxdt =  tag_gc*(Ustar + jnp.cross(B_cov, F_gc)/jnp.dot(B_cov,Bstar)/q/sqrtg)

    # Work done by E and by d|B|/dt at fixed mu, d(m v^2/2)/dt = q E.dx/dt + mu d|B|/dt, which changes v and xi = v_par/v.
    dAbsB_dt = jax.jacfwd(lambda tau: field.AbsB(points, tau))(t) if isinstance(field, TimeDependentField) else 0.0
    power = jnp.where(
        v_pos,
        (q*jnp.dot(E_vec, dxdt) + tag_gc*mu*dAbsB_dt)/(m*v_safe),
        tag_gc*q*xi*jnp.dot(E_vec, B_contra/AbsB)/m,
    )
    coll_dvdt = jnp.where(v_pos, (-nu_s*p_safe+2.*Diffusion_par/p_safe+d_Diffusion_par_dp*0.5)/m, 0.0)
    dvdt = coll_dvdt + power
    dxidt = jnp.where(
        v_pos,
        slope*(-jnp.dot(Bstar,F_gc)/jnp.dot(B_cov,Bstar)*AbsB/(m*v_safe)*tag_gc-0.5*xi*nu_D-xi*power/v_safe),
        0.0,
    )

    return jnp.append(dxdt,jnp.append(dvdt,dxidt))




def _gc_quantities(field, points, t=0.0):
    """Guiding-center field quantities, fused when the field provides them.

    Fields that do not override ``MagneticField.gc_quantities`` use their
    individual methods; the choice is made at trace time.
    """
    if isinstance(field, TimeDependentField):
        return field.gc_quantities(points, t)
    fused = getattr(type(field), "gc_quantities", None)
    if fused is not None and fused is not MagneticField.gc_quantities:
        return field.gc_quantities(points)
    return (field.B_covariant(points), field.B_contravariant(points), field.AbsB(points),
            field.dAbsB_by_dX(points), field.curl_b(points), field.kappa(points),
            field.sqrtg(points))


def _guiding_center_velocity(field, electric_field, q, m, points, vpar, mu=None, energy=None, *, t=0.,
                             perturbation=None):
    """Guiding-center dx/dt and dv_par/dt, at magnetic moment ``mu`` or, if None, at ``energy``.

    A prescribed ``perturbation`` (alpha [m], Phi [V]) at time ``t`` adds q alpha B to the one-form and q Phi to the
    Hamiltonian, in the native coordinates of ``field``; it needs ``mu``.
    """
    # One evaluation of every field quantity (fused for Biot-Savart fields).
    B_cov, B_contra, AbsB, dAbsB, curl_b, kappa, sqrtg = _gc_quantities(field, points, t)
    if perturbation is not None and mu is None:
        raise ValueError("a perturbation needs the conserved magnetic moment")
    mu = (energy - m*vpar**2/2)/AbsB if mu is None else mu
    Bstar=B_contra+vpar*m/q*curl_b#+m/q*flow.curl_U0(points)
    Ustar=vpar*B_contra/AbsB#+flow.U0(points)
    F_gc=mu*dAbsB+m*vpar**2*kappa-q*_eval_E(electric_field, field, points, t)+_db_dt_force(field, points, t, m, vpar)#+vpar*flow.coriolis(points)+flow.centrifugal(points)
    if perturbation is not None:
        (alpha, _), derivative = perturbation.derivatives(field, points, t)
        # Curls and cross products are contravariant, gradients and E covariant; B_cov keeps the radial component of VMEC.
        curl_B = AbsB*curl_b-jnp.cross(B_cov, dAbsB)/(AbsB*sqrtg)
        delta_B = jnp.cross(derivative[0, :3], B_cov)/sqrtg+alpha*curl_B
        delta_E = -derivative[1, :3]-derivative[0, 3]*B_cov
        Bstar += delta_B
        # The perpendicular flutter streaming, with the updated denominator of the guiding-centre drift.
        Ustar += vpar*(AbsB*delta_B-B_contra*jnp.dot(B_cov, delta_B)/AbsB)/jnp.dot(B_cov, Bstar)
        F_gc -= q*delta_E
    dxdt =  Ustar + jnp.cross(B_cov, F_gc)/jnp.dot(B_cov,Bstar)/q/sqrtg
    dvdt = -jnp.dot(Bstar,F_gc)/jnp.dot(B_cov,Bstar)*AbsB/m
    if perturbation is not None:
        # The curvature drift is already in Bstar: its contraction with delta_B is not a further parallel force.
        dvdt += AbsB*vpar**2*jnp.dot(delta_B, kappa)/jnp.dot(B_cov, Bstar)
    return dxdt, dvdt


@eqx.filter_jit
def GuidingCenter(t,
                  initial_condition,
                  args) -> jnp.ndarray:
    """Collisionless guiding center with state (x, y, z, v_par) at the fixed kinetic energy ``particles.energy``.

    Only valid without an electric field; ``Tracing`` uses ``GuidingCenterMu`` whenever one is given.
    """
    x, y, z, vpar = initial_condition
    field, particles,electric_field = args
    dxdt, dvdt = _guiding_center_velocity(field, electric_field, particles.charge, particles.mass,
                                          jnp.array([x, y, z]), vpar, energy=particles.energy, t=t)
    return jnp.append(dxdt,dvdt)


@eqx.filter_jit
def GuidingCenterMu(t, initial_condition, args) -> jnp.ndarray:
    """Collisionless guiding center with state (x, y, z, v_par, mu), mu in J/T and constant.

    Conserves m v_par^2 / 2 + mu ``|B|`` + q Phi, so the kinetic energy changes in an electric potential Phi.
    ``args`` is ``(field, particles, electric_field)``, with a prescribed perturbation as a fourth entry.
    """
    field, particles, electric_field, *perturbation = args
    dxdt, dvdt = _guiding_center_velocity(field, electric_field, particles.charge, particles.mass,
                                          initial_condition[:3], initial_condition[3], mu=initial_condition[4],
                                          t=t, perturbation=perturbation[0] if perturbation else None)
    return jnp.concatenate([dxdt, jnp.array([dvdt, 0.0])])


def _full_orbit_collision_coefficients(m, q, v_vector, points, species):
    """Speed-regular coefficients of the full-orbit collision operator at velocity ``v_vector``.

    With ``s = v^2``, ``q_par = v^2 nu_par``, ``q_perp = v^2 nu_D`` and the shapes ``c = G(x)/x``,
    ``e = erf(x)/x``, ``j = (3c - e)/x^2`` of each bath (``x = v/v_tb``), returns ``nu_s``,
    ``r_par = sqrt(q_par)``, ``r_perp = sqrt(q_perp)``, ``(r_par - r_perp)/s`` and the Stratonovich
    noise-induced drift divided by ``v``. All are finite at ``v = 0`` and zero without collisions.
    """
    s = v_vector @ v_vector
    moving = s > 0
    v_safe = jnp.sqrt(jnp.where(moving, s, 1.0))
    v = jnp.where(moving, v_safe, 0.0)

    def per_species(b):
        n = species.get_density(b, points)
        vtb = species.get_v_thermal(b, points)
        mb = species.mass[b]
        t = s / vtb**2
        (c, e, j), (dc, _, _) = jax.jvp(_maxwellian_shapes, (t,), (jnp.ones_like(t),))
        gamma_n = gamma_ab(m, q, b, v, points, species) * n
        dlog_ds = jnp.where(moving, dlog_coulomb_dv(m, q, b, v, points, species) / (2 * v_safe), 0.0)
        nu_s = gamma_n * m * c / (mb * vtb**3 / 2)
        q_par = 2 * gamma_n * c / vtb
        q_perp = gamma_n * (e - c) / vtb
        dq_par_ds = 2 * gamma_n / vtb * (dlog_ds * c + dc / vtb**2)
        coulomb = nu_s, q_par, q_perp, gamma_n * j / vtb**3, dq_par_ds
        if not getattr(species, "has_neutrals", False):
            return coulomb
        # A neutral gas: its rates at the speed v, with q = v^2 nu and dq_par/ds = nu_par + v dnu_par/dv / 2.
        rate = lambda f: f(m, q, b, v_safe, points, species)
        n_s, n_D, n_par, dn_par = rate(nu_s_ab), rate(nu_D_ab), rate(nu_par_ab), rate(d_nu_par_ab)
        gas = n_s, s * n_par, s * n_D, n_par - n_D, n_par + 0.5 * v_safe * dn_par
        return tuple(jnp.where(species.charge[b] == 0, g, c_) for g, c_ in zip(gas, coulomb))

    nu_s, q_par, q_perp, difference, dq_par_ds = (
        jnp.sum(x) for x in jax.vmap(per_species)(species.species_indeces))

    def root(x):
        return jnp.where(x > 0, jnp.sqrt(jnp.where(x > 0, x, 1.0)), 0.0)

    r_par, r_perp = root(q_par), root(q_perp)
    total = jnp.where(r_par + r_perp > 0, r_par + r_perp, 1.0)
    split = difference / total  # (r_par - r_perp) / s, as (q_par - q_perp) / s = sum gamma n j / v_tb^3
    noise_drift = 0.5 * dq_par_ds + r_par * split
    return nu_s, r_par, r_perp, split, noise_drift


@eqx.filter_jit
def LorentzCollisionsDiffusion(t,
            initial_condition,
            args) -> jnp.ndarray:
    """Noise matrix of the full-orbit stochastic equations for the state ``(x, y, z, vx, vy, vz)`` from the collisions with ``species``.

    The velocity block is ``v sqrt(nu_par) P + v sqrt(nu_D) (I - P)`` with ``P = v v^T / v^2``, written as
    ``r_perp I + (r_par - r_perp) v v^T / v^2`` with ``(r_par - r_perp) / v^2`` finite at ``v = 0``.
    """
    field, particles, species, *_ = args
    points, v_vector = initial_condition[:3], initial_condition[3:]
    _, _, r_perp, split, _ = _full_orbit_collision_coefficients(
        particles.mass, particles.charge, v_vector, points, species)
    sigma = r_perp * jnp.identity(3) + split * jnp.outer(v_vector, v_vector)
    return jnp.zeros((6, 6), dtype=sigma.dtype).at[3:, 3:].set(sigma)


@eqx.filter_jit
def LorentzCollisionsDrift(t,
            initial_condition,
            args) -> jnp.ndarray:
    """Drift of the full-orbit stochastic equations for the state ``(x, y, z, vx, vy, vz)``: the Lorentz force plus slowing down from ``species``.

    The Fokker-Planck operator ``d_i(nu_s v_i f + D_ij d_j f)`` with ``D = sigma sigma^T / 2`` has Ito drift
    ``-nu_s v + d_j D_ij``; the Stratonovich solver (SPaRK) needs that minus ``sigma_jk d_j sigma_ik / 2``, i.e.
    ``-nu_s v + sigma_ik d_j sigma_jk / 2``. For ``sigma = r_par P + r_perp (I - P)`` this last term is
    ``[(r_par^2)'/4 + r_par (r_par - r_perp)/v] v / v``, evaluated in closed form.
    """
    field, particles, species, *rest = args
    electric_field = rest[0] if rest else None
    points, v_vector = initial_condition[:3], initial_condition[3:]
    q, m = particles.charge, particles.mass
    nu_s, _, _, _, noise_drift = _full_orbit_collision_coefficients(m, q, v_vector, points, species)
    force = _eval_E(electric_field, field, points, t) + jnp.cross(v_vector, _B_contravariant(field, points, t))
    dvdt = q / m * force + (noise_drift - nu_s) * v_vector
    return jnp.append(v_vector, dvdt)





@eqx.filter_jit
def Lorentz(t,
            initial_condition,
            args) -> jnp.ndarray:
    """Full-orbit equations of motion for the state ``(x, y, z, vx, vy, vz)``: ``dx/dt = v`` and ``dv/dt = (q / m) v x B``."""
    x, y, z, vx, vy, vz = initial_condition
    field, particles, *rest = args
    electric_field = rest[0] if rest else None
    q = particles.charge
    m = particles.mass
    points = jnp.array([x, y, z])
    B_contravariant = _B_contravariant(field, points, t)
    E = _eval_E(electric_field, field, points, t)
    dxdt = jnp.array([vx, vy, vz])
    dvdt = q / m * (E + jnp.cross(dxdt, B_contravariant))
    return jnp.append(dxdt, dvdt)

@eqx.filter_jit
def FieldLine(t,
              initial_condition,
              field) -> jnp.ndarray:
    """Field-line equation for the state ``(x, y, z)``: ``dx/dt = B``, in the contravariant components of the field."""
    x, y, z = initial_condition
    position = jnp.array([x, y, z])
    B_contravariant = field.B_contravariant(position)
    dxdt = B_contravariant
    return dxdt


@eqx.filter_jit
def FieldLineArclength(t, initial_condition, field) -> jnp.ndarray:
    """Trace the same field line with physical arclength as the parameter: ``dx^i/dl = B^i / |B|``, with ``|B|`` the field's own norm (the metric norm in flux coordinates)."""
    del t
    B = field.B_contravariant(initial_condition)
    return B / jnp.maximum(field.AbsB(initial_condition), jnp.finfo(B.dtype).tiny)


@eqx.filter_jit
def FieldLineToroidal(t, initial_condition, field) -> jnp.ndarray:
    """Trace a flux-coordinate field with toroidal angle as the parameter."""
    del t
    B = field.B_contravariant(initial_condition)
    return B / B[2]


def _criterion_inside(criterion, time, state, args):
    value = jnp.asarray(criterion(time, state, args))
    if value.dtype == jnp.bool_:
        return ~value
    return jnp.isfinite(value) & (value > 0.0)


def _fill_stopped_trajectories(trajectories, times, criteria, args):
    """Hold each trajectory at its last valid point inside the stopping surfaces."""
    def fill_trajectory(trajectory):
        def remains_inside(time, state):
            return jnp.isfinite(state).all() & jnp.all(jnp.stack([
                _criterion_inside(criterion, time, state, args) for criterion in criteria
            ]))

        def fill_state(carry, sample):
            previous, active = carry
            time, current = sample
            active = active & remains_inside(time, current)
            state = jnp.where(active, current, previous)
            return (state, active), state

        initial_active = remains_inside(times[0], trajectory[0])
        _, tail = lax.scan(fill_state, (trajectory[0], initial_active), (times[1:], trajectory[1:]))
        return jnp.vstack((trajectory[0], tail))

    return vmap(fill_trajectory)(trajectories)


_VMEC_GUIDING_CENTER_MODELS = frozenset(
    {
        "GuidingCenter",
        "GuidingCenterAdaptative",
        "GuidingCenterCollisions",
        "GuidingCenterCollisionsMuFixed",
        "GuidingCenterCollisionsMuAdaptative",
    }
)

_GUIDING_CENTER_COLLISION_MODELS = frozenset(
    {
        "GuidingCenterCollisions",
        "GuidingCenterCollisionsMuFixed",
        "GuidingCenterCollisionsMuAdaptative",
    }
)


# Extent in s of the region around the magnetic axis where _axis_regular
# advances the poloidal angle as a rotation of (u, w).
_AXIS_REGION = 1e-2


_AXIS_SEED = 1e-12  # smallest s of a seed: the VMEC Jacobian vanishes on the axis itself


def _to_axis_regular(y):
    """Map (s, theta, ...) to (sqrt(s) cos theta, sqrt(s) sin theta, ..., 0).

    A seed exactly on the axis (s = 0) is moved to s = _AXIS_SEED, where the
    guiding-center velocity is finite; orbits that later pass the axis never
    land on s = 0 exactly.
    """
    r = jnp.sqrt(jnp.maximum(y[0], _AXIS_SEED))
    return jnp.concatenate([jnp.array([r * jnp.cos(y[1]), r * jnp.sin(y[1])]), y[2:], jnp.zeros(1)])


def _from_axis_regular(y):
    """Map (u, w, ..., Theta) back to (s, theta, ...), with theta in [0, 2 pi)."""
    s = y[0]**2 + y[1]**2
    theta = jnp.mod(jnp.arctan2(y[1], y[0]) + y[-1], 2 * jnp.pi)
    return jnp.concatenate([jnp.array([s, jnp.where(jnp.isfinite(s), theta, s)]), y[2:-1]])


def _axis_regular(vector_field):
    """Express a VMEC guiding-center vector field in a chart that is regular on the axis.

    The state is (u, w, ..., Theta) with (u, w) = sqrt(s) (cos a, sin a) and
    theta = a + Theta. (s, theta) is singular on the magnetic axis and (u, w)
    is not, so orbits cross it instead of stopping there. Of the poloidal
    rotation dtheta/dt, the fraction c = s / (s + _AXIS_REGION) goes to Theta
    and the rest rotates (u, w):
    du/dt = u/(2s) ds/dt - (1 - c) w dtheta/dt, dw/dt = w/(2s) ds/dt + (1 - c) u dtheta/dt,
    dTheta/dt = c dtheta/dt, all regular on the axis. Away from it, a
    fixed-step solver then advances theta as an angle, not by rotating (u, w)
    with a truncation error that spirals orbits outward. Drift vectors and
    diffusion matrices transform alike; the map involves position only and
    the position has no noise, so Ito and Stratonovich forms need no extra
    drift.
    """
    return _AxisRegular(vector_field)


class _AxisRegular:
    """The vector field of ``_axis_regular``; two of the same vector field are equal, so Tracing's compilation is shared."""

    def __init__(self, vector_field):
        self.vector_field = vector_field

    def __eq__(self, other):
        return isinstance(other, _AxisRegular) and self.vector_field == other.vector_field

    def __hash__(self):
        return hash(self.vector_field)

    def __call__(self, t, y, args):
        vector_field = self.vector_field
        u, w = y[0], y[1]
        s = u**2 + w**2
        half = jnp.where(s > 0, 0.5 / jnp.where(s > 0, s, 1.0), 0.0)
        c = s / (s + _AXIS_REGION)
        jacobian = jnp.array([[u * half, -(1 - c) * w], [w * half, (1 - c) * u]])
        f = vector_field(t, _from_axis_regular(y), args)
        return jnp.concatenate([jnp.tensordot(jacobian, f[:2], axes=1), f[2:], c * f[1:2]])


# Outcome of each VMEC guiding center, ``Tracing.status``.
VMEC_STATUS = {
    0: "inside the LCFS at maxtime",
    1: "stopped at the LCFS (no exterior field)",
    2: "outside the LCFS at maxtime",
    3: "struck the wall",
    4: "failed: non-finite state or solver failure",
    5: "stopped after max_returns re-entries",
    6: "stopped at the inner boundary of the prescribed perturbation",
}

# Event times are refined to |dt| < 1e-8 t + 1e-11 s. Every event function
# starts on one side of zero, so its first sign change is the crossing sought.
_EVENT_ROOT_FINDER = optx.Newton(rtol=1e-8, atol=1e-11)
_VMEC_HOST_RESULTS = ("status", "returns", "region", "failed", "nonfinite", "wall_hits", "failure_times", "lcfs_times", "lcfs_states",
                      "lcfs_energies", "lcfs_positions", "wall_times", "wall_positions", "wall_energies",
                      "axis_stop_times", "axis_stop_states", "axis_stopped")


@eqx.filter_custom_vjp
def _reverse_finite(vjp_arg, fn):
    return fn(*vjp_arg)


@_reverse_finite.def_fwd
def _reverse_finite_fwd(perturbed, vjp_arg, fn):
    return eqx.filter_vjp(lambda a: fn(*a), vjp_arg)


@_reverse_finite.def_bwd
def _reverse_finite_bwd(vjp, grad, perturbed, vjp_arg, fn):
    # Where the result is non-finite its cotangent is masked to zero, but zero times a NaN partial is NaN: drop
    # non-finite cotangents so that a failed orbit contributes exactly zero.
    return tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), vjp(grad)[0])


def _with_failure_flag(vector_field, drift=True):
    """Append a failure flag to the state of a vector field.

    An adaptive controller rejects every non-finite step until max_steps.
    Instead the drift returns zero with the flag's rate set to one, so the
    step is accepted and _failed_event stops the solve. The flag has no noise.
    """
    def wrapped(t, y, args):
        f = vector_field(t, y[:-1], args)
        bad = ~jnp.isfinite(f).all()
        f = jnp.where(bad, 0.0, f)
        if drift:
            return jnp.append(f, bad.astype(f.dtype))
        return jnp.concatenate([f, jnp.zeros((1,) + f.shape[1:], f.dtype)])
    return wrapped


class _EventSteps(PIDController):
    """PID control that also rejects a step over which an event function ``g(y)`` keeps its sign at both ends but
    changes by more than half the smaller end value: diffrax detects a crossing only as a sign change between steps,
    and a shallow excursion through zero inside one step would pass unseen (a graze, found or missed with the step).
    Below ``floor`` (in the units of ``g``, far under any physical margin) the test is off, which bounds the number of
    halvings of an approach to the surface to about log(g / floor)."""
    events: tuple = eqx.field(default=(), static=True)
    floor: float = eqx.field(default=1e-10, static=True)

    def adapt_step_size(self, t0, t1, y0, y1, *rest):
        keep, next_t0, next_t1, jump, state, result = super().adapt_step_size(t0, t1, y0, y1, *rest)
        if self.dtmin is not None and len(rest[-1]) == 2:  # the controller state of diffrax 0.7.0; 0.7.1 adds at_dtmin
            # diffrax 0.7.0 keeps a step at dtmin only if t1 - t0 <= dtmin, but t0 + dtmin - t0 can exceed dtmin by the
            # rounding of t0: such a step is rejected and retried with the same dt until max_steps. Keep it, as 0.7.1 does.
            stuck = ~keep & (t1 - t0 <= self.dtmin + 8 * jnp.finfo(jnp.result_type(t1)).eps * jnp.abs(t1))
            keep, next_t0, next_t1 = keep | stuck, jnp.where(stuck, t1, next_t0), jnp.where(stuck, t1 + (next_t1 - next_t0), next_t1)
        # An orbit that closes on a singularity of the field (a coil filament) shrinks its step until time cannot resolve
        # it: stop it there, as a failure, instead of at max_steps. A zero or NaN step is also a stall.
        stalled = ~(next_t1 - next_t0 > 8 * jnp.finfo(jnp.result_type(t1)).eps * jnp.abs(next_t0))
        result = diffrax.RESULTS.where(stalled, diffrax.RESULTS.dt_min_reached, result)
        for g in self.events:
            a, b = lax.stop_gradient(g(y0)), lax.stop_gradient(g(y1))
            coarse = (a * b > 0) & (jnp.minimum(jnp.abs(a), jnp.abs(b)) > self.floor) & (jnp.abs(b - a) > 0.5 * jnp.minimum(jnp.abs(a), jnp.abs(b)))
            keep, next_t0, next_t1 = keep & ~coarse, jnp.where(coarse, t0, next_t0), jnp.where(coarse, t0 + (t1 - t0) / 2, next_t1)
        return keep, next_t0, next_t1, jump, state, result


def _failed_event(t, y, args, **kwargs):
    return (y[-1] > 0) | ~jnp.isfinite(y).all()


def _keep_energy(vpar, mu, E, B, m):
    """v_par and mu at energy E in a field of strength B, keeping the sign of v_par and, if possible, mu.

    The fields on the two sides of the LCFS differ slightly; where mu B > E the
    orbit mirrors there, with v_par = 0 and mu = E / B.
    """
    mu = jnp.minimum(mu, E / B)
    kinetic = 2 * (E - mu * B) / m
    positive = kinetic > 0.0  # a mirror point has zero slope, not the infinite one of sqrt(0): finite gradients
    return jnp.sign(vpar) * jnp.where(positive, jnp.sqrt(jnp.where(positive, kinetic, 1.0)), 0.0), mu


def _deflection_cosine(mean_cos, key):
    """cos of a random deflection with mean ``mean_cos``, from the von Mises-Fisher distribution on the sphere
    (Nanbu 1997, Phys. Rev. E 55, 4642): concentration A with coth A - 1/A = mean_cos, by Newton steps in log A
    from the Pade inverse A = mu (3 - mu^2) / (1 - mu^2), and cos = 1 + log(1 - (1 - U)(1 - e^{-2A})) / A."""
    q = jnp.clip(1.0 - mean_cos, 1e-6, 1.0 - 1e-4)  # 1 - <cos>; A = 1/q to 1e-12 below, isotropic above
    A = (1.0 - q) * (3.0 - (1.0 - q)**2) / (q * (2.0 - q))
    for _ in range(4):
        em = jnp.exp(-2.0 * A)
        h = 1.0 / A - 2.0 * em / (1.0 - em) - q
        A = A * jnp.exp(jnp.clip(-h / (A * (-1.0 / A**2 + 4.0 * em / (1.0 - em)**2)), -2.0, 2.0))
    A = jnp.where(1.0 - mean_cos < 1e-6, 1.0 / jnp.maximum(1.0 - mean_cos, 1e-300), A)
    u = jax.random.uniform(key, minval=1e-300)
    return jnp.clip(1.0 + jnp.log1p((1.0 - u) * jnp.expm1(-2.0 * A)) / A, -1.0, 1.0)


def _null_candidate(v, key, m, species, gas):
    """Velocity after a null-collision candidate (Vahedi & Surendra 1995, Comput. Phys. Commun. 87, 179) with the neutral
    species ``gas``, and its channel (the number of channels for a null collision): channel k has probability
    nu_k / nu_max. The gas atom comes from its Maxwellian and the scattering is isotropic in the centre of mass.
    Ionisation shares the energy above the threshold equally between two electrons, of which this is one."""
    table, mb = species.monte_carlo[gas], species.mass[gas]
    k_gas, k_channel, k_direction = jax.random.split(key, 3)
    v_gas = jnp.sqrt(species.temperature[gas] * ELEMENTARY_CHARGE / mb) * jax.random.normal(k_gas, (3,))
    reduced, g = m * mb / (m + mb), v - v_gas
    energy = 0.5 * reduced * jnp.dot(g, g) / ELEMENTARY_CHARGE
    grid, sigma, loss = jnp.asarray(table.energy), jnp.asarray(table.sigma), jnp.asarray(table.loss)
    e = jnp.clip(energy, grid[0], grid[-1])
    i = jnp.clip(jnp.searchsorted(grid, e, side="right") - 1, 0, len(grid) - 2)
    w = (e - grid[i]) / (grid[i + 1] - grid[i])
    speed = jnp.sqrt(2.0 * ELEMENTARY_CHARGE / reduced * jnp.where(e > 0, e, 1.0)) * (e > 0)
    rates = jnp.where(energy >= loss, (1.0 - w) * sigma[:, i] + w * sigma[:, i + 1], 0.0) * speed
    channel = jnp.sum(jax.random.uniform(k_channel) * table.max_rate() / jnp.sqrt(reduced) >= jnp.cumsum(rates))
    hit = channel < len(loss)
    k = jnp.minimum(channel, len(loss) - 1)
    left = jnp.maximum(energy - loss[k], 0.0) * jnp.where(jnp.asarray(table.ionises)[k], 0.5, 1.0)
    z, phi = jax.random.uniform(k_direction, (2,)) * jnp.array([2.0, 2.0 * jnp.pi]) - jnp.array([1.0, 0.0])
    s = jnp.sqrt(jnp.maximum(1.0 - z**2, 1e-300))
    direction = jnp.array([s * jnp.cos(phi), s * jnp.sin(phi), z])
    g_out = jnp.sqrt(2.0 * ELEMENTARY_CHARGE / reduced * jnp.where(left > 0, left, 1.0)) * (left > 0) * direction
    return jnp.where(hit, (m * v + mb * v_gas + mb * g_out) / (m + mb), v), channel


def _null_collide(v, key, dt, m, species, gas):
    """Velocity after the Monte Carlo collisions with the neutral species ``gas`` over ``dt``, and the number of
    ionisations. Candidates follow each other after exponential times of mean 1 / nu_max, so without forces and other
    species the result does not depend on ``dt``; ``Tracing`` keeps nu_max dt <= 1, where more than 16 have probability
    below 1e-14."""
    table, reduced = species.monte_carlo[gas], m * species.mass[gas] / (m + species.mass[gas])
    rate = species.density[gas] * table.max_rate() / jnp.sqrt(reduced)
    ionises = jnp.append(jnp.asarray(table.ionises), False)

    def candidate(state):
        v, t, i, ionisations = state
        k_time, k_candidate = jax.random.split(jax.random.fold_in(key, i))
        v, channel = _null_candidate(v, k_candidate, m, species, gas)
        return v, t + jax.random.exponential(k_time) / rate, i + 1, ionisations + ionises[channel]
    start = v, jax.random.exponential(jax.random.fold_in(key, 0)) / rate, 1, 0
    v, _, _, ionisations = eqxi.while_loop(lambda state: state[1] < dt, candidate, start, max_steps=16, kind="checkpointed")
    return v, ionisations


def _collide(v, x, key, dt, particles, species):
    """Velocity after collisions with the background over ``dt``, with |v| unchanged by deflection.

    The Fokker-Planck operator nu_D L(f) + v^-2 d_v[v^3 (nu_s f + nu_par v d_v f / 2)] is split into pitch-angle
    scattering at the rate nu_D - nu_par, applied as an exact rotation whose mean cosine is exp(-(nu_D - nu_par) dt),
    and the isotropic Langevin process dv = (-nu_s v + grad D) dt + sqrt(2 D) dW, D = nu_par v^2 / 2, whose own
    deflection rate is nu_par, applied as an Ornstein-Uhlenbeck step with the rates frozen over dt. For constant
    rates that step is exact, and a Maxwellian at the background temperature is its stationary state."""
    m, q, b = particles.mass, particles.charge, species.species_indeces
    gases = getattr(species, "monte_carlo", {})
    if gases:
        key, gas_key = jax.random.split(key)  # the gases and the other species draw independent numbers
        for gas in gases:
            v, _ = _null_collide(v, jax.random.fold_in(gas_key, gas), dt, m, species, gas)
        b = jnp.array([i for i in range(species.number_species) if i not in gases], dtype=int)
        if not b.size:
            return v
    v2 = jnp.dot(v, v)
    moving = v2 > 0
    u = jnp.sqrt(jnp.where(moving, v2, 1.0))
    rate = lambda f: jnp.sum(jax.vmap(f, in_axes=(None, None, 0, None, None, None))(m, q, b, u, x, species))
    nu_s, nu_D, nu_par, d_nu_par = rate(nu_s_ab), rate(nu_D_ab), rate(nu_par_ab), rate(d_nu_par_ab)
    k_cos, k_phi, k_kick = jax.random.split(key, 3)
    cos = _deflection_cosine(jnp.exp(-jnp.maximum(nu_D - nu_par, 0.0) * dt), k_cos)
    sin, phi = jnp.sqrt(jnp.maximum(1.0 - cos**2, 1e-300)), 2.0 * jnp.pi * jax.random.uniform(k_phi)
    vhat = v / u
    e1 = jnp.where(jnp.abs(vhat[0]) < 0.9, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]))
    e1 = e1 - jnp.dot(e1, vhat) * vhat
    e1 = e1 / jnp.linalg.norm(e1)
    v = jnp.where(moving, u * (cos * vhat + sin * (jnp.cos(phi) * e1 + jnp.sin(phi) * jnp.cross(vhat, e1))), v)
    D, dD = 0.5 * nu_par * u**2, nu_par * u + 0.5 * u**2 * d_nu_par
    slow = nu_s * dt > 1e-12
    rate_s = jnp.where(slow, nu_s, 1.0)
    drift = jnp.where(slow, -jnp.expm1(-nu_s * dt) / rate_s, dt)
    spread = jnp.where(slow, -jnp.expm1(-2.0 * nu_s * dt) / (2.0 * rate_s), dt)
    kick = jnp.sqrt(jnp.where(D > 0, 2.0 * D * spread, 1.0)) * (D > 0) * jax.random.normal(k_kick, (3,))
    return v * jnp.exp(-nu_s * dt) + jnp.where(moving, dD * drift / u, 0.0) * v + kick


def _takes_fixed_steps(model):
    return model is not None and model not in _ADAPTIVE_MODELS and model != 'GuidingCenterCollisionsMuAdaptative'


def _warn_unused_tolerance(model, rtol, atol):
    """Warn when a tolerance other than the default is given to a model that takes fixed steps."""
    if _takes_fixed_steps(model) and (atol is not None or not (isinstance(rtol, float) and rtol == 1.e-8)):
        warnings.warn(f"{model} takes fixed steps of size timestep and ignores rtol and atol", stacklevel=3)


def _warn_relativistic(particles, model):
    """Warn above a kinetic energy of 2% of the rest energy (10 keV for electrons; 3.5 MeV alphas are at 9.4e-4):
    every model is non-relativistic, with errors of order gamma - 1."""
    try:
        if model.startswith('FullOrbit') and particles.initial_vxvyvz is not None:
            kinetic = 0.5 * particles.mass * float(jnp.max(jnp.sum(jnp.square(particles.initial_vxvyvz), axis=-1)))
        else:
            kinetic = float(jnp.max(jnp.asarray(particles.energy)))
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return
    if kinetic > 0.02 * particles.mass * SPEED_OF_LIGHT**2:
        warnings.warn(f"Kinetic energy {kinetic / ELEMENTARY_CHARGE:.3g} eV is {kinetic / (particles.mass * SPEED_OF_LIGHT**2):.2g} "
                      "of the rest energy; ESSOS is non-relativistic and errs by about that fraction.", stacklevel=3)


def _warn_electron_table_range(particles, species, model):
    """Warn when the mean electron energy is outside 0.01-12 eV in a built-in gas: inside it the Ar momentum-transfer table is
    within 6% of Biagi's (Magboltz 11.17), 20% at the 0.2-0.3 eV Ramsauer minimum; above 100 eV it is 1.35-4.5
    times larger, as integral elastic data would be."""
    if particles.mass > 0.01 * PROTON_MASS or not getattr(species, "named_gases", ()):
        return
    try:
        if model.startswith('FullOrbit') and particles.initial_vxvyvz is not None:
            kinetic = 0.5 * particles.mass * jnp.sum(jnp.square(particles.initial_vxvyvz), axis=-1)
        else:
            kinetic = jnp.asarray(particles.energy)
        mean = float(jnp.mean(kinetic)) / ELEMENTARY_CHARGE
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return
    if not 0.01 <= mean <= 12.0:
        warnings.warn(f"Mean electron energy {mean:.3g} eV is outside 0.01-12 eV, where the built-in electron "
                      "cross sections are checked; elastic collisions alone are also not physical above a few eV.",
                      stacklevel=3)


def _warn_unresolved_gc_collisions(particles, species, timestep):
    """Warn when the stochastic (v, xi) guiding centre takes nu_m dt > 0.03: at nu_m dt = 0.05 (timestep 0.1/nu_mt
    for Ar+ in Ar) a Maxwellian at the gas temperature heats by about 5%. nu_m is the ensemble-mean
    momentum-transfer rate at the initial speed."""
    m, q, b = particles.mass, particles.charge, species.species_indeces
    def rate(x, u):
        f = lambda g: jnp.sum(jax.vmap(g, in_axes=(None, None, 0, None, None, None))(m, q, b, u, x, species))
        return f(nu_s_ab) + f(nu_D_ab) - f(nu_par_ab)
    try:
        speeds = jnp.broadcast_to(particles.total_speed, (particles.initial_xyz.shape[0],))
        r = float(jnp.mean(jax.vmap(rate)(particles.initial_xyz, speeds))) * timestep
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return
    if r > 0.03:
        warnings.warn(f"GuidingCenterCollisions: nu_m*timestep = {r:.3g}; above 0.03 the (v, xi) step heats a "
                      "Maxwellian by percents (5% at 0.05); reduce the timestep.", stacklevel=3)


def _warn_unresolved_full_orbit_collisions(field, particles, species, timestep):
    """Warn when the split step of FullOrbitCollisions errs by more than about 1%: the Boris gyration
    frequency by (omega_c dt)^2 / 12 at omega_c dt > 0.35, and the Strang splitting of acceleration and drag,
    which biases a drift velocity by (nu_m dt)^2 / 24 for the momentum-transfer rate nu_m = nu_s + nu_D - nu_par,
    at nu_m dt > 0.5. Both are ensemble means at the initial state."""
    m, q, b = particles.mass, particles.charge, species.species_indeces
    def ratios(x, v):
        u = jnp.where(jnp.dot(v, v) > 0, jnp.linalg.norm(v), 1.0)
        rate = lambda f: jnp.sum(jax.vmap(f, in_axes=(None, None, 0, None, None, None))(m, q, b, u, x, species))
        nu_m = rate(nu_s_ab) + rate(nu_D_ab) - rate(nu_par_ab)
        return nu_m * timestep, jnp.abs(q) / m * jnp.linalg.norm(_B_contravariant(field, x)) * timestep
    try:
        r, w = (float(jnp.mean(a)) for a in jax.vmap(ratios)(particles.initial_xyz_fullorbit, particles.initial_vxvyvz))
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return  # traced inside jit or grad: no concrete rates to check
    if r > 0.5 or w > 0.35:
        warnings.warn(f"FullOrbitCollisions: nu_m*timestep = {r:.3g} and omega_c*timestep = {w:.3g}; above 0.5 and 0.35 "
                      "the drift velocities and the gyration frequency err by more than 1%; reduce the timestep.",
                      stacklevel=3)


def _safe_sqrt(x):
    """sqrt(x) for x > 0 and 0 otherwise, with zero slope at 0 instead of the infinite one of sqrt."""
    return jnp.where(x > 0, jnp.sqrt(jnp.where(x > 0, x, 1.)), 0.)


def _collision_velocity_kick(v, xi, points, particles, species, dt, dW):
    """One collision kick of the speed v and the pitch xi from five Brownian increments dW: the kick of
    :func:`essos.boozer.collision_kick`, a speed step in v^2 and a von Mises-Fisher turn of the direction. Returns v,
    xi and 1 - xi^2 without cancellation."""
    noise = dW[jnp.array([0, 3, 1, 2, 4])] / jnp.sqrt(jnp.where(dt > 0, dt, 1.))  # dW 0, 1, 2 drive the speed, dW 3, 4 the direction
    return _velocity_kick(species, particles.mass, particles.charge, v, xi, points, dt, noise)


def _gc_rates_mu(t, initial_condition, args):
    """Collisionless guiding-centre rates of the state (x, y, z, v_par, mu) scaled by the speed of light."""
    x, y, z, vpar, mu = initial_condition
    field, particles, electric_field, species, tag_gc = args
    dxdt, dvpardt = _guiding_center_velocity(field, electric_field, particles.charge, particles.mass,
                                             jnp.array([x, y, z]), SPEED_OF_LIGHT*vpar,
                                             mu=SPEED_OF_LIGHT**2*particles.mass*mu, t=t)
    return jnp.append(tag_gc*dxdt, jnp.array([tag_gc*dvpardt/SPEED_OF_LIGHT, 0.]))


def _gc_rates_speed_pitch(t, initial_condition, args):
    """Collisionless guiding-centre rates of the state (x, y, z, v, xi): d(m v^2/2)/dt = q E . dX/dt + mu d|B|/dt at
    fixed mu, and dxi/dt = (dv_par/dt - xi dv/dt)/v."""
    x, y, z, v, xi = initial_condition
    field, particles, electric_field, species, tag_gc = args
    q, m = particles.charge, particles.mass
    points = jnp.array([x, y, z])
    dxdt, dvpardt = _guiding_center_velocity(field, electric_field, q, m, points, xi*v, energy=0.5*m*v**2, t=t)
    # At v = 0 both rates are 0/0. dv/dt tends to q E_par xi / m, which equals dv_par/dt there, and the pitch
    # rate q E_par (1 - xi^2)/(m v) has no finite limit; take dv/dt = dv_par/dt xi and zero pitch rate at rest.
    moving = v > 0
    v_safe = jnp.where(moving, v, 1.)
    if isinstance(field, TimeDependentField):  # the work of d|B|/dt at fixed mu = m v^2 (1 - xi^2) / 2|B|
        AbsB, dAbsB_dt = jax.jvp(lambda tau: field.AbsB(points, tau), (t,), (jnp.ones_like(t),))
        work = 0.5*m*v**2*(1. - xi**2)/AbsB*dAbsB_dt
    else:
        work = 0.
    power = q*jnp.dot(_eval_E(electric_field, field, points, t), dxdt) + work
    dvdt = jnp.where(moving, power/(m*v_safe), xi*dvpardt)
    dxidt = jnp.where(moving, (dvpardt - xi*dvdt)/v_safe, 0.)
    return tag_gc*jnp.append(dxdt, jnp.array([dvdt, dxidt]))


def _kick_mu(t, initial_condition, args, dt, dW):
    """Collision kick of (v_par, mu), scaled by the speed of light; mu = m v^2 (1 - xi^2) / 2B."""
    x, y, z, vpar, mu = initial_condition
    field, particles, _, species, _ = args
    points = jnp.array([x, y, z])
    m, B = particles.mass, _AbsB(field, points, t)
    vpar = SPEED_OF_LIGHT*vpar
    v = _safe_sqrt(vpar**2 + 2.*SPEED_OF_LIGHT**2*m*mu*B/m)
    xi = vpar/jnp.where(v > 0, v, 1.)
    v, xi, sin2 = _collision_velocity_kick(v, xi, points, particles, species, dt, dW)
    return jnp.array([v*xi/SPEED_OF_LIGHT, v**2*sin2/(2.*B*SPEED_OF_LIGHT**2)])


def _kick_speed_pitch(t, initial_condition, args, dt, dW):
    """Collision kick of (v, xi)."""
    x, y, z, v, xi = initial_condition
    _, particles, _, species, _ = args
    v, xi, _ = _collision_velocity_kick(v, xi, jnp.array([x, y, z]), particles, species, dt, dW)
    return jnp.array([v, xi])


class _CollisionKick(diffrax.AbstractTerm):
    """Term of a collision kick: the control is (dt, dW) and the increment changes the velocity entries 3 and 4.

    ``kick(t, y, args, dt, dW)`` takes the state in the model's own coordinates and all five Brownian
    increments. Optional spatial diffusion uses three further independent increments. With ``axis_regular`` the state is in the chart of
    ``_axis_regular`` and with ``flag`` it ends with a failure flag."""
    kick: object = eqx.field(static=True)
    path: diffrax.AbstractBrownianPath
    axis_regular: bool = eqx.field(static=True, default=False)
    flag: bool = eqx.field(static=True, default=False)
    spatial: bool = eqx.field(static=True, default=False)

    def vf(self, t, y, args):
        return y

    def contr(self, t0, t1, **kwargs):
        return t1 - t0, self.path.evaluate(t0, t1)

    def prod(self, vf, control):
        raise NotImplementedError("a collision kick is applied by vf_prod")

    def vf_prod(self, t, y, args, control):
        dt, dW = control
        state = y[:-1] if self.flag else y
        native = _from_axis_regular(state) if self.axis_regular else state
        velocity = self.kick(t, native, args, dt, dW)
        step = jnp.zeros_like(y).at[3:5].set(velocity - y[3:5])
        if self.spatial:  # dW 5, 6, 7 drive the position
            field, particles, _, species, _ = args
            v, xi = _speed_pitch_mu(native, args, t) if self.kick is _kick_mu else native[3:5]

            # Differentiate at fixed speed and pitch, including for the mu state.
            def diffusion(x):
                noise = _spatial_noise_matrix(v, xi, x, field, particles, species, t)
                return 0.5*(noise @ noise.T), noise

            derivative, noise = jax.jacfwd(diffusion, has_aux=True)(native[:3])
            dx = dt*jnp.einsum("ijj->i", derivative) + noise @ dW[5:8]
            if self.kick is _kick_mu:
                # The displacement alone must preserve perpendicular energy, mu |B|.
                ratio = _AbsB(field, native[:3], t)/_AbsB(field, native[:3] + dx, t)
                step = step.at[4].set(velocity[1]*ratio - y[4])
            return step.at[:3].set(dx)
        return step


def _speed_pitch_mu(state, args, t):
    """Speed and pitch of the state (x, y, z, v_par, mu) scaled by the speed of light."""
    field = args[0]
    vpar = SPEED_OF_LIGHT*state[3]
    v = _safe_sqrt(vpar**2 + 2.*SPEED_OF_LIGHT**2*state[4]*_AbsB(field, state[:3], t))
    return v, vpar/jnp.where(v > 0, v, 1.)


class _DriftBeforeKick(diffrax.LocalLinearInterpolation):
    """The state inside a split step: linear in time, but for the change of velocity by the kick, which comes over the last
    1e-3 of the step. A speed between those before and after a kick is not one of the distribution: slow particles would be
    too few. The short ramp gives a stop on the speed a time that can be found and differentiated, and finishes a
    dtype-aware endpoint-rounding tolerance before ``self.t1`` so saves within that tolerance of the step end (including
    1000-step FP64 cumulative ``k * dt`` saves) get the full kick once. Strictly at ``t0 == self.t1`` when saturated above
    the ramp, a zero-primal surrogate preserves the ramp slope so Newton event root-finding starting at ``self.t1`` stays
    nonsingular without affecting interior plateau derivatives."""
    kick: jax.Array

    def evaluate(self, t0, t1=None, left=True):
        if t1 is not None:
            return self.evaluate(t1) - self.evaluate(t0)
        ramp = jnp.maximum(1e-3*(self.t1 - self.t0), 0.)
        eps = jnp.finfo(jnp.result_type(ramp, t0 - self.t1)).eps
        scale = jnp.maximum(jnp.abs(self.t0), jnp.maximum(jnp.abs(t0), jnp.abs(self.t1)))
        tol = jnp.minimum(jax.lax.stop_gradient(256.*eps*scale), 5e-2*ramp)
        t_start = self.t1 - ramp
        t_end = self.t1 - tol
        width = t_end - t_start
        safe_width = jnp.where(width > 0, width, 1.)
        raw = jnp.where(width > 0, (t0 - t_start)/safe_width, jnp.where(t0 >= t_end, 1., 0.))
        done = jnp.clip(raw, 0., 1.)
        # Strictly at t0 == self.t1 (when raw > 1 so clip is saturated with zero derivative), preserve the ramp slope
        # so Newton event root-finding starting at self.t1 is nonsingular without perturbing interior plateau or t_end AD.
        at_step_end = (width > 0) & (raw > 1.) & (t0 == self.t1)
        delta = t0 - self.t1
        done = done + jnp.where(at_step_end, (delta - jax.lax.stop_gradient(delta))/jax.lax.stop_gradient(safe_width), 0.)
        return super().evaluate(t0) + done*self.kick


def _split_step_interpolation(y0, y_gc, y1):
    """Arguments of _DriftBeforeKick, from the states before the step, after its drift and after its kick."""
    kick = jnp.zeros_like(y1).at[3:5].set(y1[3:5] - y_gc[3:5])
    return dict(y0=y0, y1=y1.at[3:5].set(y_gc[3:5]), kick=kick)


class _CollisionSplitStep(diffrax.AbstractItoSolver):
    """Collisionless guiding-centre step (Heun) followed by a collision kick at the new position.

    Lie splitting of a second-order deterministic step and a weak-order-1 kick: weak order 1,
    strong order 1/2 (the collision noise does not commute)."""
    term_structure: ClassVar = MultiTerm[tuple[diffrax.AbstractTerm, _CollisionKick]]
    interpolation_cls: ClassVar = _DriftBeforeKick

    def order(self, terms):
        return 1

    def strong_order(self, terms):
        return 0.5

    def init(self, terms, t0, t1, y0, args):
        return None

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        del solver_state, made_jump
        drift, kick = terms.terms
        dt = drift.contr(t0, t1)
        f0 = drift.vf_prod(t0, y0, args, dt)
        y_euler = jax.tree_util.tree_map(jnp.add, y0, f0)
        f1 = drift.vf_prod(t1, y_euler, args, dt)
        y_gc = jax.tree_util.tree_map(lambda y, a, b: y + 0.5*(a + b), y0, f0, f1)
        y1 = y_gc + kick.vf_prod(t1, y_gc, args, kick.contr(t0, t1))
        return y1, None, _split_step_interpolation(y0, y_gc, y1), None, diffrax.RESULTS.successful

    def func(self, terms, t0, y0, args):
        return terms.terms[0].vf(t0, y0, args)


class _AdaptiveCollisionSplitStep(_CollisionSplitStep):
    """Collisionless guiding-centre step (Dopri5) followed by a collision kick at the new position. The embedded
    error of the deterministic step controls the step size; ``_CollisionalSteps`` bounds it by the collision rate."""

    def error_order(self, terms):
        return 5

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        del solver_state
        drift, kick = terms.terms
        ode = diffrax.Dopri5()
        y_gc, error, _, _, result = ode.step(drift, t0, t1, y0, args, ode.init(drift, t0, t1, y0, args), made_jump)
        y1 = y_gc + kick.vf_prod(t1, y_gc, args, kick.contr(t0, t1))
        return y1, error, _split_step_interpolation(y0, y_gc, y1), None, result


class _CollisionalSteps(_EventSteps):
    """Error-controlled steps of the deterministic part, held to nu h <= MAX_COLLISIONAL_STEP as in ``trace_boozer``
    (the weak error of the collision kick is of order nu h), with nu the largest collision rate at the state the
    next step starts from, and never below ``dtmin``, the resolution of the Brownian path."""
    axis_regular: bool = eqx.field(static=True, default=False)
    flag: bool = eqx.field(static=True, default=False)

    def _limit(self, y, args):
        # A step size only: no derivative flows through it (1/nu has none at zero density, nor v at rest).
        y = jax.lax.stop_gradient(y)
        state = y[:-1] if self.flag else y
        native = _from_axis_regular(state) if self.axis_regular else state
        field, particles, _, species, _ = args
        points, m = native[:3], particles.mass
        vpar, mu = SPEED_OF_LIGHT*native[3], SPEED_OF_LIGHT**2*m*jnp.abs(native[4])
        v = jnp.sqrt(vpar**2 + 2.*mu*field.AbsB(points)/m)
        limit = _collisional_step_limit(species, m, particles.charge, v, points)
        return jnp.where(limit > self.dtmin, limit, self.dtmin)  # also at rest, where nu_D is infinite

    def init(self, terms, t0, t1, y0, dt0, args, func, error_order):
        t1, state = super().init(terms, t0, t1, y0, dt0, args, func, error_order)
        return t0 + jnp.minimum(t1 - t0, self._limit(y0, args)), state

    def adapt_step_size(self, t0, t1, y0, y1, args, *rest):
        keep, next_t0, next_t1, jump, state, result = super().adapt_step_size(t0, t1, y0, y1, args, *rest)
        next_t1 = next_t0 + jnp.minimum(next_t1 - next_t0, self._limit(jnp.where(keep, y1, y0), args))
        return keep, next_t0, next_t1, jump, state, result


class _SPaRKReflectingMu(diffrax.SPaRK):
    """SPaRK with mu reflected at zero after each step. mu = m v_perp^2/2B is the square of a radius in velocity space,
    so a step across mu = 0 is a step through v_perp = 0 and lands at |mu|: the symmetrized scheme for a square-root
    diffusion in the manner of the symmetrized Euler scheme (Berkaoui, Bossy and Diop 2008). Steps that keep mu >= 0
    are unchanged."""

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        y1, error, dense, state, result = super().step(terms, t0, t1, y0, args, solver_state, made_jump)
        y1 = y1.at[4].set(jnp.abs(y1[4]))
        return y1, error, dict(dense, y1=y1), state, result


# Drift, diffusion (or collision kick), solver and noise dimension of the stochastic models.
_SDE_MODELS = {
    'GuidingCenterCollisions': (_gc_rates_speed_pitch, _kick_speed_pitch, _CollisionSplitStep, 5),
    'GuidingCenterCollisionsMuFixed': (_gc_rates_mu, _kick_mu, _CollisionSplitStep, 5),
    'GuidingCenterCollisionsMuAdaptative': (_gc_rates_mu, _kick_mu, _AdaptiveCollisionSplitStep, 5),
}
# Deterministic adaptive models, traced by the slot pool (essos.pool) unless differentiated or given a ``solver``.
_POOL_MODELS = ('GuidingCenterAdaptative', 'FullOrbitAdaptative', 'FieldLineAdaptative', 'FieldLineArclength',
                'FieldLineToroidal')
_KERNEL_MODELS = ('GuidingCenterAdaptative', 'FullOrbitAdaptative')
_ADAPTIVE_MODELS = ('GuidingCenterAdaptative', 'FullOrbitAdaptative',
                    'FieldLineAdaptative', 'FieldLineArclength', 'FieldLineToroidal')


class LevelsetStoppingCriterion:
    """Stop tracing when a signed-distance level set is crossed.

    ``classifier`` must be positive inside its reference surface. A positive
    ``maximum_distance`` permits tracing that far outside the surface before
    stopping.
    """

    def __init__(self, classifier, maximum_distance=0.0):
        if maximum_distance < 0.0:
            raise ValueError("maximum_distance must be non-negative")
        if not hasattr(classifier, "evaluate_xyz"):
            raise TypeError("classifier must provide evaluate_xyz(xyz)")
        self.classifier = classifier
        self.maximum_distance = float(maximum_distance)

    def __call__(self, t, y, args, **kwargs):
        del t, args, kwargs
        return self.classifier.evaluate_xyz(y[:3]) + self.maximum_distance


def _place_on_devices(x, target):
    """Place concrete arrays on ``target``; constrain tracers without a host copy."""
    if isinstance(x, jax.core.Tracer):
        if isinstance(target, NamedSharding):
            return lax.with_sharding_constraint(x, target)
        return x
    x = jax.device_get(x)
    if not jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        x = np.asarray(x)
    return device_put(x, target)



def _never(t, y, args, **kwargs):
    return False


def _margin(criterion, t, y, args):
    """A stopping criterion as a real number whose sign change, or zero, is the event: a bool is 0 where True."""
    v = jnp.asarray(criterion(t, y, args))
    return jnp.where(v, 0.0, 1.0) if v.dtype == jnp.bool_ else jnp.where(jnp.isfinite(v), v, -1.0)


def _vmec_edge(t, y, args, **kwargs):
    return y[0] - 1


def _wall_function(field, wall):
    """``Tracing``'s wall as ``xyz -> signed distance`` (positive inside), or None.

    ``wall`` is a gap [m] (the LCFS of ``field`` grown that far), a surface
    (classified on a grid of 2% of its major radius, at least 2 cm), an object
    with ``evaluate_xyz`` or a callable.
    """
    with jax.ensure_compile_time_eval():  # a wall built from constants stays concrete inside jit and grad
        if isinstance(wall, (int, float)):
            wall = SurfaceRZFourier.from_vmec(field, ntheta=64, nphi=128, offset=wall)
        if hasattr(wall, "gamma"):
            scale = max(1.0, float(jnp.mean(jnp.linalg.norm(jnp.asarray(wall.gamma)[..., :2], axis=-1))))
            wall = SurfaceClassifier(wall, h=0.02 * scale, padding=0.05 * scale)
    return getattr(wall, "evaluate_xyz", wall)


class _ParticlesNode:
    """A ``Particles`` as a pytree whose arrays are children, for the shared solver (``Particles`` itself is opaque)."""

    names = ("mass", "charge", "energy", "initial_xyz", "initial_xyz_fullorbit", "initial_vxvyvz",
             "particle_index", "random_keys", "initial_vparallel_over_v",
             "total_speed", "initial_vparallel", "initial_vperpendicular")

    def __init__(self, particles):
        self.particles = particles


def _node_flatten(node):
    d = vars(node.particles)
    names = tuple(k for k in _ParticlesNode.names if k in d)
    return tuple(d[k] for k in names), (names, tuple((k, v) for k, v in d.items() if k not in names))


def _node_unflatten(aux, children):
    particles = object.__new__(Particles)
    particles.__dict__.update(aux[1], **dict(zip(aux[0], children)))
    return _ParticlesNode(particles)


tree_util.register_pytree_node(_ParticlesNode, _node_flatten, _node_unflatten)


class _Static:
    """The non-array attributes of a Tracing, equal when every one of them is: the key of a shared compilation."""

    def __init__(self, tree):
        self.tree = tree
        self.leaves, self.treedef = tree_util.tree_flatten(tree, is_leaf=lambda x: x is None)

    def __hash__(self):
        return hash((len(self.leaves), tuple(type(leaf).__name__ for leaf in self.leaves)))

    def __eq__(self, other):
        def same(a, b):
            try:
                return a is b or bool(a == b)
            except Exception:
                return False
        return (len(self.leaves) == len(other.leaves) and same(self.treedef, other.treedef)
                and all(map(same, self.leaves, other.leaves)))


def _on_cpu(place):
    """Whether ``place`` (a device, or a sharding over a mesh of devices) puts the slot pool on CPU devices only."""
    devices = place.mesh.devices.flat if hasattr(place, "mesh") else [place]
    return all(d.platform == "cpu" for d in devices)


@lru_cache(maxsize=16)
def _compiled_solver(static, place, pooled):
    """``jit(vmap(trajectory))`` (``pooled``: the slot pool) of every Tracing with the static part ``static`` and these devices."""
    def build(arrays):
        tracing = object.__new__(Tracing)
        tracing.__dict__.update(_unwrap(eqx.combine(arrays, static.tree)))
        return tracing

    def solve(y0, keys, arrays):
        if pooled:
            mesh = place.mesh if isinstance(place, NamedSharding) else None
            return build(arrays)._pool_solve(y0, mesh, build, arrays, serial=_on_cpu(place))
        return vmap(build(arrays)._trajectory_function())(y0, keys)
    if isinstance(place, NamedSharding):
        every = NamedSharding(place.mesh, PartitionSpec())
        inputs = every if pooled else place
        return jit(solve, in_shardings=(inputs, inputs, every), out_shardings=place)
    return jit(solve)


def _wrap(tree):
    return tree_util.tree_map(lambda x: _ParticlesNode(x) if isinstance(x, Particles) else x, tree,
                              is_leaf=lambda x: isinstance(x, Particles))


def _unwrap(tree):
    return tree_util.tree_map(lambda x: x.particles if isinstance(x, _ParticlesNode) else x, tree,
                              is_leaf=lambda x: isinstance(x, _ParticlesNode))


def _batch_solver(tracing, place, backend):
    """``solve(y0, keys)`` of ``tracing``, compiled once for all Tracings that differ only in array values.

    Arrays (fields' coefficients, particles, tolerances held as arrays) are arguments of the compiled function;
    everything else, from the model to the stopping criteria, selects it. Criteria, walls and fields that are not
    pytrees (``Vmec``) count as the same only if they are the same objects, so a new lambda each time compiles anew,
    and a ``Vmec`` mutated in place keeps the compilation made with its earlier values: build a new one instead.
    """
    pooled = backend == "slot pool"
    settings = dict(vars(tracing), collision_solver="native" if backend == "native collisions" else "diffrax")
    arrays, static = eqx.partition(_wrap(settings), lambda x: isinstance(x, (jax.Array, np.ndarray)))
    solver = _compiled_solver(_Static(static), place, pooled)
    if isinstance(place, NamedSharding):  # replicated over the devices that share the particles
        arrays = tree_util.tree_map(lambda x: _place_on_devices(x, NamedSharding(place.mesh, PartitionSpec())), arrays)
    return lambda y0, keys: solver(y0, keys, arrays)


class Tracing():
    """Trace particles or field lines in ``field`` with ``model``; the states at ``times`` are ``trajectories``.

    State layout of the collisionless guiding-center models ``GuidingCenter`` and ``GuidingCenterAdaptative``:
    without an electric field (``electric_field=None`` or ``Electric_field_zero()``) each state is
    (x, y, z, v_par) at the fixed kinetic energy ``particles.energy``. With any other electric-field object, also
    one whose field is zero, each state is (x, y, z, v_par, mu), with mu in J/T, constant, so that
    m v_par^2 / 2 + mu ``|B|`` + q Phi is conserved. Positions are (s, theta, phi) for ``Vmec`` and ``MRXField``,
    and Cartesian in m for Cartesian fields. The parallel velocity is in m/s.

    Adaptive models control the error of each state component with ``rtol`` (default 1e-8) and ``atol`` (default
    ``rtol``, in the units of that component); each is a scalar or has one entry per state component (not for VMEC
    guiding centers, whose chart mixes s and theta); ``timestep`` (default 1e-8, in the units of ``maxtime``) is their first
    trial step and the step of the fixed-step models. With single collisions in a gas the default is at most
    0.15 / nu_max, with nu_max an estimate of the largest collision rate, taken with the electron mass. An adaptive solve that reaches ``max_steps`` (default 1e6) is
    reported in ``failed``; fixed-step GuidingCenter, FullOrbit and FieldLine raise instead.
    Set ``spatial_diffusion=True`` for classical cross-field diffusion with the Cartesian guiding-centre
    collision split. Three independent Wiener increments drive perpendicular noise. The Itô drift
    is the divergence of the spatial diffusion tensor at fixed speed and pitch. Position diffusion
    is off by default.

    ``GuidingCenterCollisionsMuAdaptative`` sets its step from the error of the collisionless part, holds it to
    nu h <= 0.02 for the largest collision rate nu (as ``trace_boozer`` does), and never steps below ``timestep``;
    ``solver=diffrax.SPaRK()`` selects instead a tolerance-only SPaRK solve of the Stratonovich equations.

    Particles are sharded over ``devices`` (default: the devices of this process, ``jax.local_devices()``, so that
    under ``jax.distributed`` each process traces its own particles).

    The adaptive deterministic models (``GuidingCenterAdaptative``, ``FullOrbitAdaptative`` and the adaptive field
    lines) are traced by a pool of slots (``essos.pool``): every orbit takes its own steps, so a slow orbit does not hold
    the batch, with one pool per device. Under a JAX transformation, with a ``solver`` or for the other models the
    orbits use Diffrax. Callers supplying a custom stopping criterion also use Diffrax to preserve its event semantics.
    Fixed-step and collision models and VMEC exterior or wall continuation use their existing solvers. Nondefault state
    or time dtypes also use Diffrax. Pooling requires a SOLVAX build with dense output and rolled stages. On GPUs the
    pool sizes batches from available device memory.
    An explicit ``particle_batch_size`` overrides that estimate and bounds the eager solve size for either backend.

    ``gpu_kernel=True`` asks for one CUDA program per orbit (``essos.coil_kernel``) in place of the pool, for
    ``GuidingCenterAdaptative`` and ``FullOrbitAdaptative`` in a coil field with no electric field, events, ``solver``
    or more than 256 saves, on one CUDA device where Pallas lowers the kernel. Its step control bounds the position error in
    metres and the velocity error relative to the speed by ``rtol + atol``. When the kernel cannot be used, one line says
    why and the pool traces. A non-finite state, a non-finite event function or an exhausted step budget is ``failed``
    on both paths, never lost; ``nonfinite`` marks the failed orbits whose last step was not finite.
    """
    def __init__(self, trajectories_input=None, initial_conditions=None, times_to_trace=None,
                 field=None, electric_field=None,model=None, maxtime: float = 1e-7, timestep=None,
                 rtol=1.e-8, atol=None, particles=None, condition=None,species=None,tag_gc=1.,boundary=None,rejected_steps=None,
                 solver=None, stopping_criteria=None, progress=True, devices=None,
                 max_steps=1_000_000, exterior_field=None, wall=None, max_returns=16, reentry_depth=None,
                 particle_batch_size=None, adjoint=None, gpu_kernel=False, *, spatial_diffusion=False, collision_solver="diffrax", perturbation=None):

        if perturbation is not None:
            from essos.perturbations import GuidingCenterPerturbation
            if not isinstance(perturbation, GuidingCenterPerturbation):
                raise TypeError("perturbation must be a GuidingCenterPerturbation, with potentials in the native coordinates of the field")
            if model not in ('GuidingCenter', 'GuidingCenterAdaptative'):
                raise ValueError("a perturbation needs the model GuidingCenter or GuidingCenterAdaptative")
            if exterior_field is not None or wall is not None:
                raise ValueError("a perturbation does not continue outside the LCFS: leave out exterior_field and wall")
        self.perturbation = perturbation
        # The Ito and fixed-step (v_par, mu) models take the same collision split step.
        model = 'GuidingCenterCollisionsMuFixed' if model == 'GuidingCenterCollisionsMuIto' else model
        if condition is not None and stopping_criteria is not None:
            raise ValueError("Pass condition or stopping_criteria, not both")
        if stopping_criteria is not None:
            if callable(stopping_criteria):
                stopping_criteria = (stopping_criteria,)
            else:
                stopping_criteria = tuple(stopping_criteria)
            if not stopping_criteria or not all(callable(item) for item in stopping_criteria):
                raise ValueError("stopping_criteria must contain callable criteria")
            condition = stopping_criteria[0] if len(stopping_criteria) == 1 else stopping_criteria
        self.stopping_criteria = stopping_criteria
        self.gpu_kernel = gpu_kernel
        self._has_custom_condition = condition is not None
        self.devices = tuple(jax.local_devices() if devices is None else devices)
        if not self.devices:
            raise ValueError("devices must contain at least one JAX device")
        
        if electric_field==None:
            self.electric_field = Electric_field_zero()
        else:
            self.electric_field=electric_field

        if isinstance(field, MRXField) and model and model.startswith("FullOrbit"):
            raise ValueError("Full orbits require a field defined at Cartesian points")
        if isinstance(field, Coils):
            self.field = BiotSavart(field)
        else:
            self.field = field

        # Both branches used to set 100, so a caller-supplied value was
        # silently discarded.
        self.rejected_steps = 100 if rejected_steps is None else rejected_steps

        if model and model.startswith("FullOrbit") and getattr(self.field, "coordinates", None) == "near-axis":
            raise ValueError("Full orbits require a field defined at Cartesian points")
        self.model = model
        self.initial_conditions = initial_conditions
        self.times_to_trace = times_to_trace
        self.maxtime = maxtime
        self.timestep = 1e-8 if timestep is None else timestep
        if exterior_field is None:  # the orbit outside the plasma adapts its steps with any model
            _warn_unused_tolerance(model, rtol, atol)
        self.rtol = rtol
        self.atol = rtol if atol is None else atol  # an atol above rtol would floor the error of O(1) states
        self._trajectories = trajectories_input
        self.particles = particles
        if getattr(species, "radial_grid", None) is not None and (
                str(model).startswith("FullOrbit") or getattr(self.field, "coordinates", None) not in ("vmec", "mrx")):
            raise ValueError("species with a radial_grid need a guiding-centre model in a VMEC or MRX field, "
                             "whose first coordinate is s")
        if getattr(species, "monte_carlo", None) and (
                model != "FullOrbitCollisions" or particles.mass > 0.01 * PROTON_MASS):
            raise ValueError("Monte Carlo cross sections need electrons and model='FullOrbitCollisions'")
        self.species=species
        self.tag_gc=tag_gc
        # VMEC guiding centers are traced in a chart that is regular on the
        # magnetic axis; see _axis_regular.
        self._axis_regular = isinstance(field, Vmec) and model in _VMEC_GUIDING_CENTER_MODELS
        if spatial_diffusion and getattr(species, "has_neutrals", False):
            raise ValueError("spatial_diffusion requires a fully ionized background")
        if spatial_diffusion and (getattr(field, "coordinates", "cartesian") != "cartesian" or
                                  solver is not None or model not in (
                'GuidingCenterCollisions', 'GuidingCenterCollisionsMuFixed', 'GuidingCenterCollisionsMuAdaptative')):
            raise ValueError("spatial_diffusion needs a Cartesian guiding-centre collision model with the built-in split solver")
        if collision_solver not in ("native", "diffrax"):
            raise ValueError("collision_solver must be 'native' or 'diffrax'")
        self.collision_solver = collision_solver
        self.spatial_diffusion = spatial_diffusion
        # Without a user condition, VMEC guiding centers stop at the exact LCFS
        # crossing, report non-finite steps, and continue outside in
        # exterior_field up to the wall when one is given; see _vmec_orbit.
        self._vmec_default = self._axis_regular and condition is None
        if (exterior_field is not None or wall is not None) and not self._vmec_default:
            raise ValueError("exterior_field and wall need a VMEC field, a guiding-center model and no condition")
        if wall is not None and exterior_field is None:
            raise ValueError("a wall needs an exterior_field to trace the orbits outside the LCFS")
        if isinstance(exterior_field, Coils):
            exterior_field = BiotSavart(exterior_field)
        elif exterior_field is not None and not hasattr(exterior_field, "curl_b"):
            exterior_field = ExternalField(exterior_field)
        self.exterior_field, self.max_returns = exterior_field, int(max_returns)
        self.wall = _wall_function(field, wall)
        # An orbit outside is back inside once it is reentry_depth [m] inside
        # the LCFS (default 1e-3 minor radii), so an orbit skimming the surface,
        # where the two fields differ slightly, does not bounce between them.
        if reentry_depth is None and self._vmec_default:
            reentry_depth = 1e-3 * jnp.abs(jnp.asarray(field.Aminor_p))
        self.reentry_depth = reentry_depth
        # Diffrax's ceiling was effectively unbounded, so a trace that could not
        # finish ran until the process was killed rather than returning.
        self.max_steps = max_steps
        # Reverse mode (jax.grad) by default; diffrax.ForwardMode() for jax.jvp and jax.jacfwd, which
        # diffrax's checkpointed adjoint cannot do.
        self.adjoint = diffrax.RecursiveCheckpointAdjoint() if adjoint is None else adjoint
        # ESSOS_PROGRESS=0 turns every default progress bar off (the test suite does); of several tasks, the first shows it.
        self.progress = bool(progress) and os.environ.get("ESSOS_PROGRESS", "1") != "0" and tasks.rank() == 0
        # With particle_batch_size, particles are traced in batches of that
        # size and progress counts completed particles instead of Diffrax
        # steps. Under a JAX transformation the batches are bypassed.
        if particle_batch_size is not None and (
                isinstance(particle_batch_size, bool) or not isinstance(particle_batch_size, (int, np.integer))
                or particle_batch_size <= 0):
            raise ValueError("particle_batch_size must be a positive integer or None")
        self.particle_batch_size = None if particle_batch_size is None else int(particle_batch_size)
        # Diffrax's meter is an unordered callback, which the vmapped while loop of
        # the VMEC segment path rejects. The VMEC segment and Boris paths report batch progress.
        self.progress_meter = (TqdmProgressMeter() if self.progress and self.particle_batch_size is None
                               and not self._vmec_default else NoProgressMeter())
        # Diffrax solver to use for the adaptive integrators. If left as None,
        # each integrator falls back to its previous default (Dopri8), so
        # existing call sites are unaffected. Selecting the solver here (rather
        # than hard-coding it) lets the integrator-comparison examples sweep
        # several solvers. The fallback is a plain Python branch on this
        # attribute, so it is resolved at trace time and does not affect
        # differentiability of the traced trajectories.
        self.solver = solver
        use_boundary = isinstance(boundary, SurfaceClassifier) and _coordinates(self.field) == "cartesian"
        if condition is None:
            self.condition = _never
            if isinstance(field, MRXField):
                self.condition = _vmec_edge
            elif isinstance(field, Vmec):
                if model in ('FieldLine', 'FieldLineAdaptative', 'FieldLineArclength', 'FieldLineToroidal'):
                    self.condition = _vmec_edge
            elif use_boundary:
                self._stop_boundary = boundary

                def surface_event(t, y, args, **kwargs):
                    return boundary.evaluate_xyz(y[:3])

                self.condition = surface_event
        elif self._axis_regular:
            self.condition = tree_util.tree_map(
                lambda c: lambda t, y, args, **kwargs: c(t, _from_axis_regular(y), args, **kwargs),
                condition)
        else:
            self.condition = condition
        # An electric field or time-dependent magnetic field changes the kinetic energy, so mu (J/T) is carried
        # in the state, conserving m v_par^2 / 2 + mu |B| + q Phi when d|B|/dt = dPhi/dt = 0; without either,
        # the state stays (x, v_par) at fixed energy.
        self._mu_state = model in ('GuidingCenter', 'GuidingCenterAdaptative') and (
            perturbation is not None or not isinstance(self.electric_field, Electric_field_zero) or isinstance(self.field, TimeDependentField)
        )
        if model == 'GuidingCenter' or model=='GuidingCenterAdaptative':
            self.ODE_term = ODETerm(self._vector_field(GuidingCenterMu if self._mu_state else GuidingCenter))
            self.args = (self.field, self.particles,self.electric_field) + ((perturbation,) if perturbation is not None else ())
            self.initial_conditions = jnp.concatenate([self.particles.initial_xyz, self.particles.initial_vparallel[:, None]], axis=1)
            if self._mu_state:
                B = vmap(lambda x: _AbsB(self.field, x, 0.0))(self.particles.initial_xyz)
                mu = (self.particles.energy - 0.5 * self.particles.mass * self.particles.initial_vparallel**2) / B
                self.initial_conditions = jnp.concatenate([self.initial_conditions, mu[:, None]], axis=1)
        elif model == 'GuidingCenterCollisions':
            self.args = (self.field, self.particles,self.electric_field,self.species,self.tag_gc)
            _warn_unresolved_gc_collisions(self.particles, self.species, self.timestep)
            total_speed_temp=self.particles.total_speed*jnp.ones(self.particles.nparticles)
            self.initial_conditions = jnp.concatenate([self.particles.initial_xyz,total_speed_temp[:, None], self.particles.initial_vparallel_over_v[:, None]], axis=1)
        elif model == 'GuidingCenterCollisionsMuFixed' or model == 'GuidingCenterCollisionsMuAdaptative':
            if getattr(self.species, "has_neutrals", False):
                # Their (v_par, mu) noise is singular at small v_par and mu, where neutral rates stay finite.
                raise ValueError(f"{model} does not support neutral species; use GuidingCenterCollisions or "
                                 "FullOrbitCollisions")
            self.args = (self.field, self.particles,self.electric_field,self.species,self.tag_gc)
            B_particle=jax.vmap(lambda x: _AbsB(self.field, x, 0.0),in_axes=0)(self.particles.initial_xyz)
            mu=self.particles.initial_vperpendicular**2*self.particles.mass*0.5/B_particle/(SPEED_OF_LIGHT**2*self.particles.mass)          
            self.initial_conditions = jnp.concatenate([self.particles.initial_xyz,self.particles.initial_vparallel[:, None]/SPEED_OF_LIGHT,mu[:, None]],axis=1)        
        elif model == 'FullOrbit' or model == 'FullOrbit_Boris' or model == 'FullOrbitAdaptative':
            self.ODE_term = ODETerm(Lorentz)
            self.args = (self.field, self.particles, self.electric_field)
            if self.particles.initial_xyz_fullorbit is None:
                raise ValueError("Initial full orbit positions require field input to Particles")
            self.initial_conditions = jnp.concatenate([self.particles.initial_xyz_fullorbit, self.particles.initial_vxvyvz], axis=1)
            if field is None:
                raise ValueError("Field parameter is required for FullOrbit model")
        elif model == 'FullOrbitCollisions':
            self.args = (self.field, self.particles, self.species, self.electric_field)
            if self.particles.initial_xyz_fullorbit is None:
                raise ValueError("Initial full orbit positions require field input to Particles")
            self.initial_conditions = jnp.concatenate([self.particles.initial_xyz_fullorbit, self.particles.initial_vxvyvz], axis=1)
            if field is None:
                raise ValueError("Field parameter is required for FullOrbit model")
            for gas, table in getattr(species, "monte_carlo", {}).items():
                limit = 1.0 / (species.density[gas] * table.max_rate() / jnp.sqrt(self.particles.mass))
                if timestep is None:  # NumPy, so that the step is also a number inside jit
                    if isinstance(species.density, jax.core.Tracer):
                        raise ValueError("give timestep: the gas density is traced")
                    rate = float(np.asarray(species.density)[gas] * table.max_rate() / np.sqrt(self.particles.mass))
                    if not 0 <= rate < np.inf:
                        raise ValueError(f"the collision rate of gas {gas} must be finite and >= 0, got {rate}")
                    self.timestep = min(self.timestep, 0.15 / rate) if rate else self.timestep
                too_large = 0.5 * self.timestep > limit
                if isinstance(too_large, jax.core.Tracer):
                    self.initial_conditions = eqx.error_if(
                        self.initial_conditions, too_large, "timestep exceeds 2 / nu_max of the Monte Carlo collisions")
                elif too_large:
                    raise ValueError(f"timestep {self.timestep:.3g} s exceeds 2 / nu_max = {2 * limit:.3g} s of the Monte Carlo collisions")
            _warn_unresolved_full_orbit_collisions(self.field, self.particles, self.species, self.timestep)
        elif model in ('FieldLine', 'FieldLineAdaptative', 'FieldLineArclength', 'FieldLineToroidal'):
            field_line_rhs = {
                'FieldLineArclength': FieldLineArclength,
                'FieldLineToroidal': FieldLineToroidal,
            }.get(model, FieldLine)
            self.ODE_term = ODETerm(field_line_rhs)
            self.args = self.field
        
        if self.particles is not None and model is not None and not model.startswith('FieldLine'):
            _warn_relativistic(self.particles, model)
            if self.species is not None:
                _warn_electron_table_range(self.particles, self.species, model)
        if model in _ADAPTIVE_MODELS or model == 'GuidingCenterCollisionsMuAdaptative':
            for name, tol in (("rtol", self.rtol), ("atol", self.atol)):
                shape, state = np.shape(tol), self.initial_conditions.shape[-1]
                if shape not in ((), (state,)):
                    raise ValueError(f"{name} must be a scalar or have one entry per state component ({state} for "
                                     f"{model}), got shape {shape}")
                if shape and self._axis_regular:
                    raise ValueError(f"{name}: VMEC guiding centers integrate in a chart that mixes s and theta, "
                                     "so their tolerances must be scalars")
        if self.times_to_trace is None:
            self.times = jnp.linspace(0, self.maxtime, 100,endpoint=True)
        else:
            self.times = jnp.linspace(0, self.maxtime, self.times_to_trace,endpoint=True)

            
        if self._vmec_default:
            self._set_vmec_outputs(self.trace())
            return self._warn_unresolved_collisions(self.trajectories)  # flux coordinates, inf outside the LCFS
        trajectories, events, end_time, end_state, self.failed, *extra = self._trace()
        if self._inner_cutoff() is not None:
            events, inner = events
            self.axis_stopped = inner & ~self.failed
            self.axis_stop_times = jnp.where(self.axis_stopped, end_time, jnp.inf)
            self.axis_stop_states = jnp.where(self.axis_stopped[:, None], end_state, jnp.nan)
        self._warn_unresolved_collisions(trajectories)
        any_event = jnp.any(jnp.stack(tree_util.tree_leaves(events)), axis=0)
        self._end_times, self._end_states = end_time, end_state  # the last finite state of a failed orbit
        self.stopped = any_event & ~self.failed
        fail_time = extra[1] if len(extra) > 1 else end_time
        self.failure_times = jnp.where(self.failed, fail_time, jnp.inf)
        self.nonfinite = extra[0] if extra else self.failed & ~jnp.isfinite(end_state).all(-1)
        self.total_particles_unresolved = jnp.sum(self.failed)
        self.axis_hits = jnp.zeros_like(self.failed)
        self.event_mask = events if self.stopping_criteria is not None else None
        # For explicit stopping criteria this legacy flag summarizes the event mask.
        self.boundary_hits = self.stopped if self.stopping_criteria is not None else jnp.zeros_like(self.failed)
        self._trajectories = trajectories
        if self.stopping_criteria is not None:
            self._trajectories = _fill_stopped_trajectories(
                trajectories, self.times, self.stopping_criteria, self.args
            )

        trajectory_points = self.trajectories[:, :, :3]
        if hasattr(self.field, "toroidal_angle_batch"):
            self.toroidal_angles = self.field.toroidal_angle_batch(
                trajectory_points.reshape((-1, 3))).reshape(trajectory_points.shape[:2])
        else:
            self.toroidal_angles = None
        if hasattr(self.field, "to_xyz_batch"):
            flat_points = trajectory_points.reshape((-1, 3))
            self.trajectories_xyz = self.field.to_xyz_batch(flat_points).reshape(
                trajectory_points.shape)
        else:
            self.trajectories_xyz = vmap(
                lambda xyz: vmap(lambda point: self.field.to_xyz(point))(xyz)
            )(trajectory_points)
        
        if isinstance(field, Vmec) or use_boundary:
            result = self.loss_fraction(boundary if use_boundary else None)
            self.loss_fractions, self.total_particles_lost, self.lost_times = result[:3]
            if len(result) > 3:
                self.lost_energies, self.lost_positions = result[3:]
            # An orbit that reached the boundary before its solve failed (a stopping criterion beyond the boundary, see
            # LevelsetStoppingCriterion) is lost at the crossing time, as in SIMPLE and simsopt, and not also unresolved.
            self.failed = self.failed & ~(self.lost_times >= 0)
            self.failure_times = jnp.where(self.failed, self.failure_times, jnp.inf)
            self.nonfinite = self.nonfinite & self.failed
            self.total_particles_unresolved = jnp.sum(self.failed)

    def _native_collisions(self, initial, key):
        """Adapt to the orbit before drawing a kick. Rejected trials consume no random increment."""
        from solvax import ode
        kick = _CollisionKick(_kick_mu, None, spatial=self.spatial_diffusion)
        dtmin = self.timestep
        controller = _CollisionalSteps(rtol=self.rtol, atol=self.atol, dtmin=dtmin)

        def rhs(t, y):
            return _gc_rates_mu(t, y, self.args)

        def interval(start, stop):
            def running(state):
                t, _, _, attempts, _, _, failed, _ = state
                return (t < stop) & (attempts < self.max_steps) & ~failed

            def trial(state):
                t, y, proposed, attempts, accepted, nonfinite, _, fail_time = state
                h = jnp.minimum(jnp.minimum(proposed, controller._limit(y, self.args)), stop - t)
                end = jnp.where(h == stop - t, stop, t + h)
                orbit, err, _ = ode.erk_step(rhs, t, y, h, ode.DOPRI5_4, unroll=False)
                error = ode.error_norm(err, y, orbit, self.rtol, self.atol)
                take = (error <= 1) | (h <= dtmin)
                next_h = jnp.maximum(dtmin, h * ode.step_factor(ode.PIController(k_i=1., k_p=0.), error, 1., 4))

                def collide():
                    noise = jax.random.normal(jax.random.fold_in(key, accepted),
                                              (8 if self.spatial_diffusion else 5,), dtype=y.dtype)
                    return orbit + kick.vf_prod(end, orbit, self.args, (h, jnp.sqrt(h)*noise))

                new = lax.cond(take, collide, lambda: y)
                bad_nonfinite = ~jnp.isfinite(error) | ~jnp.isfinite(next_h) | ~jnp.isfinite(new).all()
                bad = bad_nonfinite | ~(end > t)
                advance = take & ~bad
                next_t = jnp.where(advance, end, t)
                next_y = jnp.where(advance, new, y)
                trial_fail_time = jnp.where(jnp.isfinite(end) & (end > t), end, t)
                next_fail_time = jnp.where(bad, trial_fail_time, fail_time)
                return (next_t, next_y, next_h, attempts + 1, accepted + advance,
                        nonfinite | bad_nonfinite, bad, next_fail_time)

            state = lax.while_loop(running, trial, start)
            return state, jnp.where((state[0] == stop) & ~state[6], state[1], jnp.nan)

        init_nonfinite = ~jnp.isfinite(initial).all()
        init_fail_time = jnp.where(init_nonfinite, self.times[0], jnp.asarray(jnp.inf, dtype=self.times.dtype))
        start = (self.times[0], initial, jnp.asarray(dtmin, dtype=self.times.dtype), 0, 0,
                 init_nonfinite, init_nonfinite, init_fail_time)
        state, saves = lax.scan(interval, start, self.times[1:])
        if len(self.times) == 1:  # only the start is saved
            state, _ = interval(state, self.maxtime)
        t, y, _, _, _, nonfinite, failed, fail_time = state
        out_fail_time = jnp.where(
            failed, fail_time, jnp.where(t < self.maxtime, t, jnp.asarray(jnp.inf, dtype=self.times.dtype)))
        return jnp.vstack([initial, saves]), jnp.array(False), t, y, failed | (t < self.maxtime), nonfinite, out_fail_time

    def _trajectory_function(self):
        if self.collision_solver == "native":
            return self._native_collisions
        def compute_trajectory(initial_condition, particle_key) -> jnp.ndarray:
            if self._vmec_default:
                return self._vmec_orbit(initial_condition, particle_key)
            start = initial_condition
            if self._axis_regular:
                initial_condition = _to_axis_regular(initial_condition)
            if self.model in ('FullOrbit_Boris', 'FullOrbitCollisions'):
                # Integrate the whole [0, maxtime] span: an inner scan of
                # Boris pushes between consecutive save times, with dt
                # adjusted (<= timestep) so the saves land on self.times.
                # FullOrbitCollisions wraps each push in two half steps of
                # collisions (Strang splitting), with a key per step.
                n_saves = len(self.times) - 1
                per_save = max(1, int(np.ceil(float(self.maxtime) / (n_saves * float(self.timestep)) - 1e-9)))
                dt = self.maxtime / (n_saves * per_save)
                charge_over_mass = self.particles.charge / self.particles.mass
                criteria = self.stopping_criteria
                has_e = not isinstance(self.electric_field, Electric_field_zero) or (
                    isinstance(self.field, TimeDependentField) and self.field.inductive)

                collisions = self.model == 'FullOrbitCollisions'

                def push(carry_step, _):
                    state, t_cur = carry_step
                    if collisions:
                        keys = jax.random.split(jax.random.fold_in(particle_key, jnp.round(t_cur / dt).astype(jnp.int32)))
                        state = state.at[3:].set(_collide(state[3:], state[:3], keys[0], 0.5 * dt, self.particles, self.species))
                        (state, t_next), _ = boris(state, t_cur)
                        return (state.at[3:].set(_collide(state[3:], state[:3], keys[1], 0.5 * dt, self.particles,
                                                          self.species)), t_next), None
                    return boris(state, t_cur)

                def boris(state, t_cur):
                    # Drift-kick-drift Boris: E and B at the midpoint (x + v dt/2, t + dt/2), x and v at whole
                    # steps, so a zero electric field gives exactly the magnetic push.
                    x_mid = state[:3] + 0.5 * dt * state[3:]
                    t_mid = t_cur + 0.5 * dt
                    half_e = (0.5 * dt * charge_over_mass * _eval_E(self.electric_field, self.field, x_mid, t_mid)
                              if has_e else 0.0)
                    t_b = 0.5 * dt * charge_over_mass * _B_contravariant(self.field, x_mid, t_mid)
                    s_b = 2.0 * t_b / (1.0 + jnp.dot(t_b, t_b))
                    v = state[3:] + half_e
                    v = v + jnp.cross(v + jnp.cross(v, t_b), s_b) + half_e
                    return (jnp.concatenate((x_mid + 0.5 * dt * v, v)), t_cur + dt), None

                def save_interval(carry, time):
                    state, alive, hits, end_time, end_state, failed = carry
                    (advanced, _), _ = lax.scan(push, (state, time - per_save * dt), None, length=per_save)
                    bad = ~jnp.isfinite(advanced).all()
                    outside = (jnp.stack([~_criterion_inside(c, time, advanced, self.args) for c in criteria])
                               if criteria is not None else hits)
                    stopped = alive & (bad | jnp.any(outside))
                    hits = hits | (alive & ~bad & outside)
                    end_time = jnp.where(alive, time, end_time)
                    end_state = jnp.where(alive, advanced, end_state)
                    state = jnp.where(alive & ~stopped, advanced, state)
                    saved = state if criteria is not None else jnp.where(alive, advanced, end_state)
                    return (state, alive & ~stopped, hits, end_time, end_state, failed | (alive & bad)), saved

                n_criteria = 1 if criteria is None else len(criteria)
                carry = (initial_condition, jnp.isfinite(initial_condition).all(),
                         jnp.zeros((n_criteria,), bool), self.times[0], initial_condition,
                         ~jnp.isfinite(initial_condition).all())
                (_, _, hits, end_time, end_state, failed), trajectory = lax.scan(save_interval, carry, self.times[1:])
                trajectory = jnp.vstack([initial_condition, trajectory])
                event_mask = hits[0] if n_criteria == 1 else tuple(hits[i] for i in range(n_criteria))
                return trajectory, event_mask, end_time, end_state, failed
            # The state carries the failure flag of _with_failure_flag, and the events are root-found to their
            # crossing times, as on the VMEC path.
            conditions = tree_util.tree_map(lambda c: lambda t, y, args, **kw: c(t, y[:-1], args, **kw), self.condition)
            cutoff, inner, t0 = self._inner_cutoff(), (), 0.0
            if cutoff is not None:  # the inner boundary of a singular perturbation stops the orbit as in _vmec_orbit
                inner = (lambda y: jnp.where(cutoff > 0, y[0]**2 + y[1]**2 - cutoff, 1.0),)
                within = (cutoff > 0) & (start[0] <= cutoff)
                # One that starts within it stops at once: its solve is a tiny one from a point off the singularity.
                t0 = jnp.where(within, self.maxtime * (1 - 1e-9), 0.0)
                initial_condition = _to_axis_regular(start.at[0].set(jnp.where(within, 0.5 * (1 + cutoff), start[0])))
            solution = self._solve(*self._terms(particle_key, flag=True, events=inner), t0, jnp.append(initial_condition, 0.0),
                                   self.args, Event((conditions, _failed_event, *(lambda t, y, args, g=g, **kw: g(y) for g in inner)),
                                                    root_finder=_EVENT_ROOT_FINDER),
                                   throw=self.model in ('GuidingCenter', 'FullOrbit', 'FieldLine'))
            trajectory, end_state = solution.ys[0][:, :-1], solution.ys[1][0, :-1]
            if self.model == 'GuidingCenterCollisions':
                trajectory, end_state = _fold_speed_pitch(trajectory), _fold_speed_pitch(end_state)
            if self._axis_regular:
                trajectory = vmap(_from_axis_regular)(trajectory)
                end_state = _from_axis_regular(end_state)
            events, bad, *hit = solution.event_mask
            # An event whose root find did not converge (Newton cycles on the kinks of an interpolated signed distance, or of
            # a collision kick) still ended the solve inside its last step.
            reached = jnp.any(jnp.stack(tree_util.tree_leaves((events, hit))))
            failed = bad | ~jnp.isfinite(end_state).all() | ~(
                (solution.result == diffrax.RESULTS.successful)
                | (solution.result == diffrax.RESULTS.event_occurred)
                | reached
            )
            end_time = solution.ts[1][0]
            if inner:
                trajectory = jnp.where(within, jnp.full_like(trajectory, jnp.inf).at[0].set(start), trajectory)
                end_time, end_state = jnp.where(within, 0.0, end_time), jnp.where(within, start, end_state)
                events, failed = (tree_util.tree_map(lambda e: e & ~within, events), hit[0] | within), failed & ~within
            return trajectory, events, end_time, end_state, failed

        return compute_trajectory

    def _inner_cutoff(self):
        """The s at which a singular perturbation stops VMEC guiding centers (0: nowhere), or None."""
        wave = getattr(self, "perturbation", None)
        return wave.axis_stop_threshold() if wave is not None and self._axis_regular else None

    def trace(self):
        """Return trajectories, together with the event mask for explicit stopping criteria."""
        result = self._trace()
        if self._vmec_default:
            return result
        trajectories, events, *_ = result
        if self._inner_cutoff() is not None:
            events, _ = events
        return (trajectories, events) if self.stopping_criteria is not None else trajectories

    def _warn_unresolved_collisions(self, trajectories):
        """Warn when the adaptive mu model held steps at ``timestep`` with nu h above MAX_COLLISIONAL_STEP, judged at
        the saved states: there the collision kick is not resolved."""
        if (self.model != 'GuidingCenterCollisionsMuAdaptative' or self.solver is not None
                or isinstance(trajectories, jax.core.Tracer)):
            return
        field, particles, _, species, _ = self.args
        m = particles.mass

        def nu_h(y):
            vpar, mu = SPEED_OF_LIGHT*y[3], SPEED_OF_LIGHT**2*m*jnp.abs(y[4])
            v = jnp.sqrt(vpar**2 + 2.*mu*field.AbsB(y[:3])/m)
            return MAX_COLLISIONAL_STEP*self.timestep/_collisional_step_limit(species, m, particles.charge, v, y[:3])
        states = jnp.asarray(trajectories)[..., :5]
        ok = jnp.isfinite(states).all(-1)
        values = lax.map(nu_h, jnp.where(ok[..., None], states, states[:, :1]).reshape(-1, 5), batch_size=4096)
        values = np.where(np.asarray(ok), np.asarray(values).reshape(ok.shape), 0.0)
        over = (values > MAX_COLLISIONAL_STEP*(1 + 1e-9)).any(-1)
        if over.any():
            warnings.warn(f"{self.model}: {int(over.sum())} of {len(over)} markers reached nu*timestep = "
                          f"{values.max():.3g} at their saved states, above the {MAX_COLLISIONAL_STEP} limit; their steps "
                          "were held at timestep there, so the collisions are not resolved. A shorter timestep "
                          "resolves them.", stacklevel=3)

    def _trace(self):
        y0, keys = self.initial_conditions, self.particles.random_keys if self.particles else None
        n = len(y0)
        boundary = getattr(self, "_stop_boundary", None)
        # The classifier is captured by the event closure and isn't itself a pytree.
        boundary_data = vars(boundary) if boundary is not None else None
        traced = any(isinstance(x, jax.core.Tracer) for x in tree_util.tree_leaves(
            (y0, keys, self.args, self.exterior_field, self.times, self.maxtime, self.timestep, self.rtol, self.atol,
             boundary_data)))
        if not traced and tasks.meet(self._digest):
            # The tasks of a launch made this call alike: each traces its slice, and every task gets all results.
            per = -(-n // tasks.layout()[1])
            index = np.minimum(np.arange(per) + tasks.rank() * per, n - 1)
            result = self._trace_on(y0[index], None if keys is None else keys[index], False)
            result = tasks.gather(result, n)
            if result is not None:
                return tree_util.tree_map(lambda x: device_put(x, self.devices[0]), result)
        return self._trace_on(y0, keys, traced)

    def _digest(self):
        """What the result of this trace depends on, as a hash that tasks can compare."""
        return tasks.digest({k: v for k, v in vars(self).items() if k not in ("devices", "progress")})

    def _default_trace_precision(self):
        dtype = jnp.asarray(0.0).dtype
        return (self.initial_conditions.dtype == dtype and self.times.dtype == dtype
                and jnp.asarray(self.timestep).dtype == dtype)

    def _kernel_reason(self, traced):
        """Why ``gpu_kernel=True`` cannot trace this, or None."""
        if self.model not in _KERNEL_MODELS:
            return "it traces GuidingCenterAdaptative and FullOrbitAdaptative"
        if self._mu_state:
            return "the coil kernel assumes fixed energy and cannot advance magnetic moment"
        if not isinstance(self.field, BiotSavart):
            return "it needs a coil field"
        if (traced or self.solver is not None or self.condition is not _never or self.exterior_field is not None
                or self.wall is not None or not isinstance(self.electric_field, Electric_field_zero)):
            return "it does not take events, a solver, an electric field or traced inputs"
        if len(self.times) > coil_kernel.MAX_SAVES:
            return f"it saves at most {coil_kernel.MAX_SAVES} times"
        if (np.ndim(self.rtol) or np.ndim(self.atol) or np.ndim(self.particles.energy)
                or self.initial_conditions.dtype != jnp.float64):
            return "it needs float64 states and scalar tolerances and energy"
        return coil_kernel.unusable(self.devices)

    def _trace_backend(self, traced):
        if self.collision_solver == "native":
            if self.model != "GuidingCenterCollisionsMuAdaptative":
                raise ValueError("collision_solver='native' requires GuidingCenterCollisionsMuAdaptative")
            if (traced or self.condition is not _never or self.solver is not None
                    or getattr(self.field, "coordinates", "cartesian") != "cartesian"
                    or getattr(self.species, "has_neutrals", False) or isinstance(self.field, TimeDependentField)):
                return "Diffrax", "native collisions need untraced Cartesian Coulomb orbits without events or a solver"
            if not self._default_trace_precision():
                return "Diffrax", "nondefault state or time dtype"
            return "native collisions", None
        if self.gpu_kernel:
            reason = self._kernel_reason(traced)
            if reason is None:
                return "coil kernel", None
            coil_kernel.notice(reason)
        if self.model == "FullOrbit_Boris":
            return "Boris", None
        if self.model not in _POOL_MODELS:
            return "Diffrax", "fixed-step or collision model"
        if self.solver is not None:
            return "Diffrax", "explicit solver"
        if traced:
            return "Diffrax", "traced inputs"
        if self._has_custom_condition:
            return "Diffrax", "custom criterion"
        if self.exterior_field is not None or self.wall is not None:
            return "Diffrax", "VMEC exterior field or wall"
        if not self._default_trace_precision():
            return "Diffrax", "nondefault state or time dtype"
        return "slot pool", None

    def _trace_on(self, y0, keys, traced):
        n = len(y0)
        backend, fallback = self._trace_backend(traced)
        pooled = backend == "slot pool"
        kernel = backend == "coil kernel"
        limit = None if traced else self.particle_batch_size
        if pooled and limit is None and self.devices[0].platform == "gpu":
            coil_nodes = (int(np.prod(self.field.coils.gamma.shape[:-1])) if isinstance(self.field, BiotSavart) else 0)
            limit = pool.suggested_batch_size(y0, len(self.times), self.devices, coil_nodes)
        batch = n if limit is None else min(limit, n)
        # A differentiated trace stays on one device: XLA 0.6 aborts compiling a gradient through a sharded CPU loop.
        count = 1 if traced else min(len(self.devices), batch)
        count = -(-batch // -(-batch // count))  # only devices needed for the padded batch
        padded = -(-batch // count) * count
        if limit is not None and padded > limit:
            padded = batch // count * count
        batch = padded
        if count > 1:
            place = NamedSharding(Mesh(np.asarray(self.devices[:count], dtype=object), ("dev",)), PartitionSpec("dev"))
        else:
            place = self.devices[0]
        report = self.progress and not traced
        if report:
            device = self.devices[0]
            backend_label = f"{backend}, {fallback}" if fallback else backend
            print(f"Tracing {n} particles with {self.model} ({backend_label}) on {count} {device.device_kind} device(s), "
                  f"up to {batch} particles per batch. Starting the first batch, with compilation on a cache miss.",
                  file=sys.stderr, flush=True)
        solve = self._kernel_solve() if kernel else _batch_solver(self, place, backend)
        inputs = (NamedSharding(place.mesh, PartitionSpec())
                  if pooled and isinstance(place, NamedSharding) else place)

        def run(y0, keys):
            with jax.default_device(self.devices[0]):
                return solve(_place_on_devices(y0, inputs), None if keys is None else _place_on_devices(keys, inputs))

        beat = tasks.Heartbeat(self.model) if report else contextlib.nullcontext()
        if batch >= n:
            if batch > n:
                index = np.minimum(np.arange(batch), n - 1)
                y0, keys = y0[index], None if keys is None else keys[index]
            with beat:
                result = run(y0, keys)
                if report:
                    jax.block_until_ready(result)
            if report:
                beat.say(f"traced {n}/{n} particles in {tasks.clock(beat.elapsed)}, {tasks.clock(beat.compile_s)} of it compiling.")
            # Gather the sharded outputs once, so postprocessing can combine them with field arrays on the first device.
            if count > 1:
                result = tree_util.tree_map(lambda x: device_put(x, self.devices[0]), result)
            return result if batch == n else tree_util.tree_map(lambda x: x[:n], result)
        # Every batch has `batch` particles, the last one padded by repeating
        # its final particle, so the solve compiles once. Batches are gathered
        # on the host, so the result combines with arrays on any device.
        from tqdm.auto import tqdm
        results = []
        with beat, tqdm(total=n, desc="Tracing particles", unit="particle", disable=not report, file=sys.stderr) as bar:
            for start in range(0, n, batch):
                index = np.minimum(np.arange(start, start + batch), n - 1)
                done = min(batch, n - start)
                result = run(y0[index], None if keys is None else keys[index])
                results.append(tree_util.tree_map(lambda x: np.asarray(x)[:done], result))
                if report and start == 0:
                    beat.say(f"first batch finished ({done}/{n} particles) after {tasks.clock(beat.elapsed)}.")
                bar.update(done)
        return tree_util.tree_map(lambda *x: jnp.asarray(np.concatenate(x)), *results)

    def _kernel_solve(self):
        """``solve(y0, keys)`` with the results of ``_pool_solve``, from the coil kernels."""
        model = "gc" if self.model == "GuidingCenterAdaptative" else "lorentz"

        batch = coil_kernel.batch_solver(
            self.field, self.particles.mass, self.particles.charge, self.particles.energy, model, self.times,
            self.timestep, self.rtol, self.atol, self.max_steps)

        def solve(y0, keys):
            ys, t_end, y_end, hit, failed, nonfinite = batch(y0)
            return ys, hit, t_end, y_end, failed, nonfinite
        return solve

    def _pool_solve(self, y0, mesh, build, arrays, serial=False):
        """The results of ``_trajectory_function`` (``_vmec_orbit`` for a default VMEC trace) for all of ``y0``, from the pool.

        The field and criteria come from ``build(arrays)`` on each device, as ``arrays`` are passed to the pool.
        ``serial`` (CPU devices) steps the slots of a pool one at a time."""
        def rhs(t, y, arrays):
            tracing = build(arrays)
            return tracing.ODE_term.vector_field(t, y, tracing.args)
        rtol, atol = self._adaptive_tolerances()
        if self._vmec_default:
            return self._pool_vmec(rhs, y0, rtol, atol, mesh, arrays, serial, build)

        def values(t, y, arrays):
            tracing = build(arrays)
            return _margin(tracing.condition, t, y, tracing.args)[None]
        ys, t_end, y_end, hit, failed, nonfinite = pool.trace(
            rhs, y0, self.times, self.timestep, rtol, atol, values, self.max_steps, mesh, tmax=self.maxtime, args=(arrays,),
            serial=serial)
        bad = ~jnp.isfinite(y_end).all(-1)
        return ys, hit[:, 0], t_end, y_end, failed | bad, nonfinite | bad

    def _pool_vmec(self, rhs, y0, rtol, atol, mesh, arrays, serial=False, build=None):
        """``_vmec_orbit`` without an exterior field for all of ``y0``: the axis-regular chart until the LCFS or,
        with a singular perturbation, its inner boundary (a second criterion, status 6)."""
        wave = getattr(self, "perturbation", None) is not None
        axis = wave and self.perturbation.axis_stop_threshold() is not None
        cutoff = build(arrays).perturbation.axis_stop_threshold() if axis else None
        outside = y0[:, 0] >= 1.0  # an orbit that starts outside the LCFS crosses it at once
        within = ((cutoff > 0) & (y0[:, 0] <= cutoff)) if axis else jnp.zeros_like(outside)  # one that starts inside the cutoff stops at once
        chart = vmap(_to_axis_regular)(y0.at[:, 0].set(jnp.where(outside | within, 0.25, y0[:, 0])))

        def values(t, y, arrays):
            s = y[0] ** 2 + y[1] ** 2
            if not axis:
                return (1.0 - s)[None]
            stop = build(arrays).perturbation.axis_stop_threshold()
            # A zero cutoff (zero amplitude) is a criterion that never changes sign.
            return jnp.stack([1.0 - s, jnp.where(stop > 0, s - stop, 1.0)])
        ys, t_end, end, hit, failed, nonfinite = pool.trace(
            rhs, chart, self.times, self.timestep, rtol, atol, values,
            self.max_steps, mesh, tmax=self.maxtime, args=(arrays,), serial=serial)
        saves, end = vmap(vmap(_from_axis_regular))(ys), vmap(_from_axis_regular)(end)
        begun = outside | within
        nonfinite = (nonfinite | ~jnp.isfinite(end).all(-1)) & ~begun
        failed = (failed & ~begun) | nonfinite
        crossed = (hit[:, 0] & ~failed) | outside
        inner = (hit[:, 1] & ~failed | within) if axis else jnp.zeros_like(outside)
        t_end, end = jnp.where(begun, 0.0, t_end), jnp.where(begun[:, None], y0, end)
        window = (self.times <= t_end[:, None]) & jnp.isfinite(saves).all(-1)
        points = jnp.where(window[..., None], saves[..., :3], 0.5).reshape(-1, 3)
        xyz = lax.map(self.field.to_xyz, points, batch_size=4096).reshape(window.shape + (3,))
        x, energy = vmap(self._vmec_to_exterior)(end)
        result = dict(t=t_end, y=y0, x=x, nonfinite=nonfinite,
                      status=jnp.select([failed, inner, crossed], [4, 6, 1], 0).astype(jnp.int8),
                      returns=jnp.zeros(len(y0), int), lcfs_time=jnp.where(crossed, t_end, jnp.inf),
                      lcfs_state=jnp.where(crossed[:, None], end, jnp.nan), lcfs_energy=jnp.where(crossed, energy, jnp.nan),
                      traj=jnp.where(window[..., None], saves, jnp.inf), xyz=jnp.where(window[..., None], xyz, jnp.nan),
                      region=jnp.where(window, 0, -1).astype(jnp.int8))
        if wave:
            result.update(axis_stop_time=jnp.where(inner, t_end, jnp.inf), axis_stop_state=jnp.where(inner[:, None], end, jnp.nan))
        return result

    def _adaptive_tolerances(self, flag=False):
        """Use a fixed one-radian scale for periodic angles, independent of winding.

        A tolerance with one entry per state component gets one more, the largest, for the failure flag.
        """
        n = self.initial_conditions.shape[-1]
        if self._axis_regular:
            size = n + 1 + int(flag)
            angles = (2, size - 1 - int(flag))  # phi and Theta, before any failure flag
        elif self.model == 'FieldLineToroidal' or (isinstance(self.field, Vmec)
                and self.model in ('FieldLineAdaptative', 'FieldLineArclength')):
            size, angles = n + int(flag), (1, 2)
        elif jnp.ndim(self.rtol) == jnp.ndim(self.atol) == 0:
            return self.rtol, self.atol
        else:
            size, angles = n + int(flag), ()

        def per_state(tol):
            tol = jnp.asarray(tol, dtype=float)
            return jnp.broadcast_to(tol, (size,)) if tol.ndim == 0 else jnp.append(tol, jnp.full(int(flag), tol.max()))
        rtol, atol = per_state(self.rtol), per_state(self.atol)
        indices = jnp.asarray(angles, dtype=int)
        # atol + rtol * (1 rad) also supports purely relative user tolerances.
        atol = atol.at[indices].add(rtol[indices])
        if flag:
            # The failure flag is identically zero on valid steps: avoid 0/0 for atol=0.
            atol = atol.at[-1].set(jnp.where(atol[-1] == 0, rtol[-1], atol[-1]))
        return rtol.at[indices].set(0), atol

    def _terms(self, key, flag=False, events=()):
        """Diffrax terms, solver and step-size controller of self.model (with _with_failure_flag if ``flag``)."""
        flagged = (lambda f, drift=True: _with_failure_flag(f, drift)) if flag else (lambda f, drift=True: f)
        dt0, model = self.timestep, self.model
        if model in _SDE_MODELS:
            drift, diffusion, solver, dim = _SDE_MODELS[model]
            # An explicit SDE solver selects the tolerance-controlled solve of the Stratonovich equations instead.
            tolerance_sde = model == 'GuidingCenterCollisionsMuAdaptative' and self.solver is not None
            if tolerance_sde:
                drift, diffusion = GuidingCenterCollisionsDriftMuStratonovich, GuidingCenterCollisionsDiffusionMu
                solver = _SPaRKReflectingMu if type(self.solver) is diffrax.SPaRK else (lambda: self.solver)
            # A vmapped VMEC segment (the only caller with events) of an orbit that starts at maxtime
            # evaluates the path one step past it.
            spatial = self.spatial_diffusion
            split = not tolerance_sde and issubclass(solver, _CollisionSplitStep)
            bm = diffrax.VirtualBrownianTree(0.0, self.maxtime + bool(events) * dt0, tol=dt0 * 0.5,
                                             shape=(dim + 3*(spatial and split),), key=key,
                                             levy_area=diffrax.SpaceTimeTimeLevyArea)
            if split:
                noise = _CollisionKick(diffusion, bm, axis_regular=self._axis_regular, flag=flag,
                                       spatial=spatial)
            else:
                noise = ControlTerm(flagged(self._vector_field(diffusion), drift=False), bm)
            terms = MultiTerm(ODETerm(flagged(self._vector_field(drift))), noise)
            solver = solver()
        else:
            terms = ODETerm(flagged(self.ODE_term.vector_field))
            solver = self.solver if self.solver is not None else diffrax.Dopri8()
        controller = diffrax.ConstantStepSize()
        if model == 'GuidingCenterCollisionsMuAdaptative':
            rtol, atol = self._adaptive_tolerances(flag)
            steps = (_EventSteps(pcoeff=0.1, icoeff=0.3, dcoeff=0.0, rtol=rtol, atol=atol, dtmin=dt0, dtmax=1.e-4,
                                 force_dtmin=True) if tolerance_sde else
                     _CollisionalSteps(pcoeff=0.4, icoeff=0.3, dcoeff=0.0, rtol=rtol, atol=atol, dtmin=dt0,
                                       force_dtmin=True, axis_regular=self._axis_regular, flag=flag))
            controller = ClipStepSizeController(controller=steps, step_ts=self.times,
                                                store_rejected_steps=self.rejected_steps)
        elif model in _ADAPTIVE_MODELS:
            rtol, atol = self._adaptive_tolerances(flag)
            controller = _EventSteps(pcoeff=0.4, icoeff=0.3, dcoeff=0, rtol=rtol, atol=atol,
                                     events=events)
        return terms, solver, controller

    def _solve(self, terms, solver, controller, t0, y0, args, event, throw=False):
        """diffeqsolve from t0 to maxtime, saving at self.times (clipped to t0) and at the end."""
        import warnings
        warnings.simplefilter("ignore", category=FutureWarning)  # see https://github.com/patrick-kidger/diffrax/issues/445
        return diffeqsolve(terms, solver, t0=t0, t1=self.maxtime, dt0=self.timestep, y0=y0, args=args,
                           saveat=SaveAt(subs=[diffrax.SubSaveAt(ts=jnp.clip(self.times, t0, self.maxtime)),
                                               diffrax.SubSaveAt(t1=True)]),
                           stepsize_controller=controller, event=event, throw=throw, max_steps=self.max_steps,
                           progress_meter=self.progress_meter, adjoint=self.adjoint)

    # -- VMEC guiding centers: exact LCFS crossing, failures, exterior continuation --

    def _vmec_orbit(self, y0, key):
        """Trace one VMEC guiding center segment by segment: inside, outside, and back inside.

        Inside the LCFS the model runs in the axis-regular chart until maxtime,
        the root-found LCFS crossing, or a non-finite state. Without
        exterior_field a crossing ends the orbit. With it, the orbit continues
        as a collisionless guiding center (x, y, z, v_par, mu) with its energy
        and magnetic moment, until it strikes the wall, reaches maxtime or
        re-enters the LCFS; it then continues inside, up to max_returns times.
        Solves of inactive orbits start at maxtime and take no steps.

        Differentiable with respect to the launch states and the parameters of the fields: jax.grad by default, jax.jvp
        and jax.jacfwd with ``adjoint=diffrax.ForwardMode()``. Event times differentiate by the implicit function
        theorem; the state restarts at each re-entry from flux_coordinates, whose derivative is the inverse of the
        map's Jacobian. Hysteresis: an orbit outside re-enters only once reentry_depth inside the LCFS, so a graze
        does not toggle the segment. The derivative is that of the orbit's own sequence of segments: where a small
        change adds or removes a crossing or a re-entry, the result jumps (it is finite, not smoothed).
        """
        T, times, ext = self.maxtime, self.times, self.exterior_field
        wave = getattr(self, "perturbation", None) is not None
        cutoff = self.perturbation.axis_stop_threshold() if wave else None
        lcfs = lambda y: 1.0 - y[0]**2 - y[1]**2
        boundaries, events = (lcfs,), (lcfs,)
        if cutoff is not None:  # the inner boundary of a singular perturbation; a zero cutoff never changes sign
            boundaries += (lambda y: jnp.where(cutoff > 0, y[0]**2 + y[1]**2 - cutoff, 1.0),)
        inside = (*self._terms(key, flag=True, events=boundaries), self.args,
                  Event((*(lambda t, y, args, g=g, **kwargs: g(y) for g in boundaries), _failed_event),
                        root_finder=_EVENT_ROOT_FINDER))
        if ext is not None:
            wall = self.wall if self.wall is not None else (lambda x: jnp.ones(()))
            depth = lambda y: self.field.boundary_distance(y[:3]) - self.reentry_depth
            outside = (ODETerm(_with_failure_flag(lambda t, y, args: self._masked(GuidingCenterMu, t, y, args))), self.solver if self.solver is not None else
                       diffrax.Dopri8(), _EventSteps(pcoeff=0.4, icoeff=0.3, dcoeff=0, rtol=self.rtol, atol=self.atol,
                                                     events=(lambda y: wall(y[:3]), depth)),
                       (ext, self.particles, Electric_field_zero()),
                       Event((lambda t, y, args, **kwargs: wall(y[:3]), lambda t, y, args, **kwargs: depth(y), _failed_event),
                             root_finder=_EVENT_ROOT_FINDER))

        def segment(o, run, spec, y, code, to_flux=lambda y: y):
            """Solve one segment of the orbits in ``run`` and record its saves."""
            # A lane that does not run starts just before maxtime, not at it: diffrax 0.7.0 differentiates an event root
            # find over a zero-length step with a non-finite Jacobian, which its linear solver rejects in reverse mode.
            # A non-finite start fails at once; it is replaced by a finite one so that no NaN enters the derivative.
            ok = jnp.isfinite(y).all()
            run, bad, y = run & ok, run & ~ok, jnp.where(ok, y, 0.5)
            solution = self._solve(*spec[:3], jnp.where(run, o["t"], T * (1 - 1e-9)), jnp.append(y, 0.0), *spec[3:])
            saves, end = vmap(to_flux)(solution.ys[0][:, :-1]), to_flux(solution.ys[1][-1, :-1])
            if self.model == 'GuidingCenterCollisions':
                saves, end = _fold_speed_pitch(saves), _fold_speed_pitch(end)
            failed = bad | run & (solution.event_mask[-1] | ~((solution.result == diffrax.RESULTS.successful)
                            | (solution.result == diffrax.RESULTS.event_occurred)
                            | (solution.result == diffrax.RESULTS.nonlinear_max_steps_reached)))
            t_end = jnp.where(run, solution.ts[1][-1], o["t"])
            window = run & (times >= o["t"]) & (times <= t_end) & jnp.isfinite(saves).all(1)
            # to_xyz of the unused (inf) saves would put NaN partials into the coefficient gradients; not vmap: one save at a time
            xyz = lax.map(self.field.to_xyz, jnp.where(window[:, None], saves[:, :3], 0.5)) if code == 0 else saves[:, :3]
            o = dict(o, xyz=jnp.where(window[:, None], xyz, o["xyz"]), region=jnp.where(window, code, o["region"]))
            if code == 0:
                o["traj"] = jnp.where(window[:, None], saves, o["traj"])
            return o, t_end, end, [run & ~failed & hit for hit in solution.event_mask[:-1]], failed

        def step(o):
            # Inside; an orbit that starts outside the LCFS crosses at once.
            run = o["active"] & o["inside"]
            out = o["y"][0] >= 1.0
            within = jnp.zeros_like(out) if cutoff is None else (cutoff > 0) & (o["y"][0] <= cutoff)
            o, t_end, end, hits, failed = segment(o, run & ~out & ~within, inside, _to_axis_regular(o["y"]), 0,
                                                  _from_axis_regular)
            crossed, end = hits[0] | (run & out), jnp.where(out | within, o["y"], end)
            inner = (hits[1] | (run & within)) if cutoff is not None else jnp.zeros_like(out)
            x, E = self._vmec_to_exterior(end)
            first = crossed & jnp.isinf(o["lcfs_time"])
            o.update(t=t_end, lcfs_time=jnp.where(first, t_end, o["lcfs_time"]),
                     lcfs_state=jnp.where(first, end, o["lcfs_state"]), lcfs_energy=jnp.where(first, E, o["lcfs_energy"]),
                     status=jnp.select([failed, inner, run & ~crossed, crossed & (ext is None)], [4, 6, 0, 1], o["status"]),
                     active=o["active"] & ~(failed | inner | (run & ~crossed) | (crossed & (ext is None))),
                     inside=o["inside"] & ~crossed, x=jnp.where(crossed, x, o["x"]))
            if wave:
                o.update(axis_stop_time=jnp.where(inner, t_end, o["axis_stop_time"]),
                         axis_stop_state=jnp.where(inner, end, o["axis_stop_state"]))
            if ext is None:
                return o
            # Outside, to the wall, maxtime, or back inside.
            run = o["active"] & ~o["inside"]
            behind = run & (wall(o["x"][:3]) <= 0)  # the wall is already crossed at the exit point: a hit at the exit time
            o, t_end, end, (struck, returned), failed = segment(o, run & ~behind, outside, o["x"], 1)
            struck = struck | behind
            returned &= ~struck
            back = returned & (o["returns"] < self.max_returns)
            o.update(t=t_end, returns=o["returns"] + back, inside=o["inside"] | back, active=o["active"] & ~(run & ~back),
                     status=jnp.select([failed, struck, returned & ~back, run & ~back], [4, 3, 5, 2], o["status"]),
                     x=jnp.where(run & ~behind, end, o["x"]), y=jnp.where(back, self._vmec_from_exterior(jnp.where(back, end, 0.5)), o["y"]))
            return o

        nt, d = len(times), y0.shape[0]
        o = dict(t=jnp.zeros(()), y=y0, x=self._vmec_to_exterior(y0)[0], inside=jnp.array(True), active=jnp.array(True),
                 status=jnp.zeros((), jnp.int8), returns=jnp.zeros((), int), lcfs_time=jnp.full((), jnp.inf),
                 lcfs_state=jnp.full(d, jnp.nan), lcfs_energy=jnp.full((), jnp.nan), traj=jnp.full((nt, d), jnp.inf),
                 xyz=jnp.full((nt, 3), jnp.nan), region=jnp.full(nt, -1, dtype=jnp.int8))
        if wave:
            o.update(axis_stop_time=jnp.full((), jnp.inf), axis_stop_state=jnp.full(d, jnp.nan))
        # Every pass ends an inside and an outside segment, so max_returns + 1 passes finish every orbit. A bounded scan
        # (not a while loop) differentiates in reverse mode; the cond, taken once no orbit of the batch is active, skips
        # the remaining passes, so the forward cost is that of the loop.
        o = lax.scan(lambda o, _: (lax.cond(eqxi.unvmap_any(o["active"]), step, lambda o: o, o), None), o, None,
                     length=self.max_returns * (ext is not None) + 1)[0]
        if ext is not None:  # energy at the end outside, the strike for a wall hit
            o["x_energy"] = 0.5 * self.particles.mass * o["x"][3]**2 + o["x"][4] * ext.AbsB(o["x"][:3])
        return o

    def _masked(self, fn, *args):
        """fn(*args); in reverse mode the cotangent of a non-finite result is zero, not NaN (see _reverse_finite)."""
        return fn(*args) if isinstance(self.adjoint, diffrax.ForwardMode) else _reverse_finite(args, fn)

    def _vmec_to_exterior(self, y):
        """Model state on the LCFS -> (x, y, z, v_par, mu) and energy, keeping E and mu."""
        point, m, c = y[:3], self.particles.mass, SPEED_OF_LIGHT
        B = self.field.AbsB(point)
        if self.model in ('GuidingCenter', 'GuidingCenterAdaptative'):
            vpar, E = y[3], self.particles.energy
            mu = y[4] if self._mu_state else (E - 0.5 * m * vpar**2) / B
            E = 0.5 * m * vpar**2 + mu * B if self._mu_state else E
        elif self.model == 'GuidingCenterCollisions':
            vpar, E = y[3] * y[4], 0.5 * m * y[3]**2
            mu = 0.5 * m * y[3]**2 * (1 - y[4]**2) / B
        else:
            vpar, mu = y[3] * c, y[4] * c**2 * m
            E = 0.5 * m * vpar**2 + mu * B
        x = self.field.to_xyz(point)
        if self.exterior_field is not None:
            B = self._masked(lambda e, x: e.AbsB(x), self.exterior_field, x)
            vpar, mu = self._masked(_keep_energy, vpar, mu, E, B, m)
        return jnp.concatenate([x, jnp.array([vpar, mu])]), E

    def _vmec_from_exterior(self, y):
        """(x, y, z, v_par, mu) just inside the LCFS -> model state in flux coordinates."""
        m, c = self.particles.mass, SPEED_OF_LIGHT
        E = 0.5 * m * y[3]**2 + y[4] * self._masked(lambda e, x: e.AbsB(x), self.exterior_field, y[:3])
        point = self.field.flux_coordinates(y[:3])[0]
        vpar, mu = _keep_energy(y[3], y[4], E, self.field.AbsB(point), m)
        if self.model in ('GuidingCenter', 'GuidingCenterAdaptative'):
            return jnp.concatenate([point, jnp.array([vpar, mu][:1 + self._mu_state])])
        if self.model == 'GuidingCenterCollisions':
            v = jnp.sqrt(2 * E / m)
            return jnp.concatenate([point, jnp.array([v, vpar / v])])
        return jnp.concatenate([point, jnp.array([vpar / c, mu / (c**2 * m)])])

    def _vmec_results(self, o):
        """Per-orbit results of _vmec_orbit, and losses at the exact wall (with an exterior field) or LCFS times.

        Pure JAX arrays, so jax.grad and jax.jvp differentiate them with respect to the launch states and the
        parameters of the fields. Times and states of orbits that do not strike (or cross) are inf (nan), and
        reset to the surface that stopped them at each re-entry.
        """
        r = dict(status=o["status"], returns=o["returns"], region=o["region"])
        if "nonfinite" in o:
            r["nonfinite"] = o["nonfinite"]
        boundary = jnp.isfinite(o["lcfs_time"])
        r.update(failed=r["status"] == 4, wall_hits=r["status"] == 3, lcfs_times=o["lcfs_time"],
                 lcfs_states=o["lcfs_state"], lcfs_energies=o["lcfs_energy"], _trajectories=o["traj"],
                 trajectories_xyz=o["xyz"], axis_hits=jnp.zeros(len(o["t"]), dtype=bool))
        if "axis_stop_time" in o:
            r.update(axis_stop_times=o["axis_stop_time"], axis_stop_states=o["axis_stop_state"],
                     axis_stopped=r["status"] == 6)
        r.update(failure_times=jnp.where(r["failed"], o["t"], jnp.inf), wall_times=jnp.where(r["wall_hits"], o["t"], jnp.inf),
                 lcfs_positions=jnp.where(boundary[:, None], vmap(self.field.to_xyz)(jnp.where(boundary[:, None], o["lcfs_state"][:, :3], 0.5)), jnp.nan),
                 wall_positions=jnp.where(r["wall_hits"][:, None], o["x"][:, :3], jnp.nan),
                 wall_energies=jnp.where(r["wall_hits"], o.get("x_energy", jnp.nan), jnp.nan),
                 boundary_hits=jnp.isfinite(o["lcfs_time"]))
        r["event_mask"] = r["boundary_hits"]
        wall = self.exterior_field is not None
        lost = r["wall_times"] if wall else r["lcfs_times"]
        # A failed orbit is neither lost nor confined: fractions are over the orbits resolved at each time.
        unresolved = jnp.sum(r["failed"])
        resolved = len(lost) - jnp.sum(r["failure_times"][:, None] <= self.times, axis=0)
        r.update(loss_fractions=jnp.sum(lost[:, None] <= self.times, axis=0) / resolved,
                 total_particles_lost=jnp.sum(jnp.isfinite(lost)),
                 lost_times=jnp.where(r["failed"], jnp.nan, jnp.where(jnp.isfinite(lost), lost, -1)),
                 total_particles_unresolved=unresolved)
        if self.model in _GUIDING_CENTER_COLLISION_MODELS:
            hit = jnp.isfinite(lost)
            r.update(lost_energies=jnp.where(hit, r["wall_energies"] if wall else r["lcfs_energies"], 0.0),
                     lost_positions=jnp.where(hit[:, None], r["wall_positions"] if wall else r["lcfs_states"][:, :3], 0.0))
        return r

    def _set_vmec_outputs(self, o):
        """Set the attributes of _vmec_results (and toroidal_angles = None); NumPy arrays outside a transformation."""
        host = lambda k, v: np.asarray(v) if k in _VMEC_HOST_RESULTS and not isinstance(v, jax.core.Tracer) else v
        self.__dict__.update({k: host(k, v) for k, v in self._vmec_results(o).items()}, toroidal_angles=None)

    def _vector_field(self, vector_field):
        return _axis_regular(vector_field) if self._axis_regular else vector_field

    @property
    def trajectories(self):
        return self._trajectories
    
    @trajectories.setter
    def trajectories(self, value):
        self._trajectories = value
    
    def energy(self, trajectories=None):
        """Kinetic energy in J at each saved time, per particle; it does not include the potential energy q Phi.

        ``trajectories`` (particles, times, state) replaces the saved states; mu stays that of the saved launch."""
        states = self.trajectories if trajectories is None else trajectories
        assert 'GuidingCenter' in self.model or 'FullOrbit' in self.model or 'FullOrbit_Boris' in self.model, "Energy calculation is only available for GuidingCenter and FullOrbit models"
        mass = self.particles.mass
        absb_traj = lambda xyz: (
            vmap(lambda x, t: self.field.AbsB(x, t))(xyz, self.times)
            if isinstance(self.field, TimeDependentField)
            else vmap(self.field.AbsB)(xyz)
        )

        if self.model == 'GuidingCenter' or self.model == 'GuidingCenterAdaptative':
            initial_xyz = self.trajectories[:, 0, :3]  # t = 0, on the trajectories' devices
            initial_vparallel = self.trajectories[:, 0, 3]
            initial_B = vmap(lambda x: _AbsB(self.field, x, 0.0))(initial_xyz)
            mu_array = (self.particles.energy - 0.5 * mass * jnp.square(initial_vparallel)) / initial_B
            mu_array = self.trajectories[:, 0, 4] if self._mu_state else mu_array
            def compute_energy(trajectory, mu):
                xyz = trajectory[:, :3]
                vpar = trajectory[:, 3]
                AbsB = absb_traj(xyz)
                return 0.5 * mass * jnp.square(vpar) + mu * AbsB
            energy = vmap(compute_energy)(states, mu_array)
        elif self.model == 'GuidingCenterCollisionsMuFixed' or self.model == 'GuidingCenterCollisionsMuAdaptative':
            def compute_energy(trajectory):
                xyz = trajectory[:, :3]                
                vpar = trajectory[:, 3]*SPEED_OF_LIGHT
                mu = trajectory[:, 4]*self.particles.mass*SPEED_OF_LIGHT**2
                AbsB = absb_traj(xyz)
                return self.particles.mass * vpar**2 / 2 + mu*AbsB
            energy = vmap(compute_energy)(states)            
        elif self.model == 'GuidingCenterCollisions':
            def compute_energy(trajectory):
                return 0.5 * mass * trajectory[:, 3]**2
            energy = vmap(compute_energy)(states)

        else:  # the full-orbit models: FullOrbit, FullOrbit_Boris, FullOrbitAdaptative, FullOrbitCollisions
            def compute_energy(trajectory):
                vxvyvz = trajectory[:, 3:]
                v_squared = jnp.sum(jnp.square(vxvyvz), axis=1)
                return 0.5 * mass * v_squared
            energy = vmap(compute_energy)(states)

        return energy
    
    
    def v_perp(self):
        assert 'GuidingCenter' in self.model or 'FullOrbit' in self.model or 'FullOrbit_Boris' in self.model, "Energy calculation is only available for GuidingCenter and FullOrbit models"
        mass = self.particles.mass
        absb_traj = lambda xyz: (
            vmap(lambda x, t: self.field.AbsB(x, t))(xyz, self.times)
            if isinstance(self.field, TimeDependentField)
            else vmap(self.field.AbsB)(xyz)
        )
        b_traj = lambda xyz: (
            vmap(lambda x, t: self.field.B(x, t))(xyz, self.times)
            if isinstance(self.field, TimeDependentField)
            else vmap(self.field.B)(xyz)
        )

        if self.model == 'GuidingCenter' or self.model == 'GuidingCenterAdaptative':
            initial_xyz = self.trajectories[:, 0, :3]  # t = 0, on the trajectories' devices
            initial_vparallel = self.trajectories[:, 0, 3]
            initial_B = vmap(lambda x: _AbsB(self.field, x, 0.0))(initial_xyz)
            mu_array = (self.particles.energy - 0.5 * mass * jnp.square(initial_vparallel)) / initial_B
            mu_array = self.trajectories[:, 0, 4] if self._mu_state else mu_array
            def compute_vperp(trajectory, mu):
                xyz = trajectory[:, :3]
                AbsB = absb_traj(xyz)
                return jnp.sqrt(mu * AbsB/mass*2.)
            v_perp = vmap(compute_vperp)(self.trajectories, mu_array)

        elif  self.model == 'GuidingCenterCollisionsMuFixed' or self.model == 'GuidingCenterCollisionsMuAdaptative':
            def compute_vperp(trajectory):
                xyz = trajectory[:, :3]
                mu = trajectory[:, 4]*self.particles.mass*SPEED_OF_LIGHT**2
                AbsB = absb_traj(xyz)
                return jnp.sqrt(mu*AbsB/self.particles.mass*2.)
            v_perp = vmap(compute_vperp)(self.trajectories)           
        elif self.model == 'GuidingCenterCollisions':
            def compute_vperp(trajectory):
                return trajectory[:, 3]*jnp.sqrt(jnp.maximum(1-trajectory[:, 4]**2, 0.))
            v_perp = vmap(compute_vperp)(self.trajectories)

        else:  # the full-orbit models: FullOrbit, FullOrbit_Boris, FullOrbitAdaptative, FullOrbitCollisions
            def compute_vperp(trajectory):
                xyz = trajectory[:, :3]
                vxvyvz = trajectory[:, 3:]
                B = b_traj(xyz)
                vperp_squared = jnp.sum(jnp.square(vxvyvz), axis=1) - jnp.square(jnp.sum(vxvyvz * B, axis=1) / jnp.linalg.norm(B, axis=1))
                return jnp.sqrt(jnp.maximum(vperp_squared, 0.0))
            v_perp = vmap(compute_vperp)(self.trajectories)

        return v_perp

    def to_vtk(self, filename):
        try: import numpy as np
        except ImportError: raise ImportError("The 'numpy' library is required. Please install it using 'pip install numpy'.")
        try: from pyevtk.hl import polyLinesToVTK
        except ImportError: raise ImportError("The 'pyevtk' library is required. Please install it using 'pip install pyevtk'.")
        x = np.concatenate([xyz[:, 0] for xyz in self.trajectories_xyz])
        y = np.concatenate([xyz[:, 1] for xyz in self.trajectories_xyz])
        z = np.concatenate([xyz[:, 2] for xyz in self.trajectories_xyz])
        ppl = np.asarray([xyz.shape[0] for xyz in self.trajectories_xyz])
        data = np.array(jnp.concatenate([i*jnp.ones((self.trajectories[i].shape[0], )) for i in range(len(self.trajectories))]))
        polyLinesToVTK(filename, x, y, z, pointsPerLine=ppl, pointData={'idx': data})
    
    def plot(self, ax=None, show=True, axis_equal=True, n_trajectories_plot=5, **kwargs):
        if ax is None or ax.name != "3d":
            fig = plt.figure()
            ax = fig.add_subplot(projection='3d')
        trajectories_xyz = jnp.array(self.trajectories_xyz)
        n_trajectories_plot = jnp.min(jnp.array([n_trajectories_plot, trajectories_xyz.shape[0]]))
        for i in random.choice(random.PRNGKey(0), trajectories_xyz.shape[0], (n_trajectories_plot,), replace=False):
            ax.plot(trajectories_xyz[i, :, 0], trajectories_xyz[i, :, 1], trajectories_xyz[i, :, 2], **kwargs)
        ax.grid(False)
        if axis_equal:
            fix_matplotlib_3d(ax)
        if show:
            plt.show()
            
            
    def loss_fraction(self, boundary=None, r_max=1.0):
        """Cumulative loss fraction, number lost and loss time of each particle.

        A particle is lost when it reaches ``boundary`` (signed distance <= 0), or
        s >= r_max when ``boundary`` is None. The loss time is the crossing time:
        the root-found event time when the orbit stopped on this boundary, otherwise
        the linear interpolation of the distance between the states on either side:
        two saves, or the last save and the end of the solve (FullOrbit_Boris tests
        its stopping criteria at the saved times only).
        It is -1 for particles that were not lost, including those stopped by another
        criterion (see ``stopped`` and ``event_mask``), and NaN for failed orbits
        (``failed``, ``failure_times``) not lost before failing. Such an orbit is
        neither lost nor confined: the fraction at each saved time is over the orbits
        resolved at that time. An orbit lost and then failed is lost, at its crossing
        time: ``Tracing`` clears its ``failed`` flag, so that ``total_particles_lost``
        and ``total_particles_unresolved`` count disjoint orbits. Fixed-step GuidingCenter, FullOrbit and FieldLine
        raise when max_steps is reached. Collision models also return the energy and
        position at the loss.
        """
        # Array leaves of the boundary, e.g. of an eqx.Module, are traced; the rest keys the cache.
        arrays, static = eqx.partition(boundary, eqx.is_array)
        return self._loss_fraction(arrays, static, r_max, boundary is not None and boundary is getattr(self, "_stop_boundary", None))

    @partial(jit, static_argnums=(0, 2, 3, 4))
    def _loss_fraction(self, arrays, static, r_max, stop_boundary):
        boundary = eqx.combine(arrays, static)
        def distance(states):  # positive inside; non-finite states are marked by ``ok``
            ok = jnp.isfinite(states).all(-1)
            xyz = jnp.where(ok[..., None], states[..., :3], 0.)
            d = r_max - xyz[..., 0] if boundary is None else vmap(boundary.evaluate_xyz)(
                xyz.reshape(-1, 3)).reshape(ok.shape)
            return jnp.where(ok, d, 1.), ok & jnp.isfinite(d)

        def crossing(t0, d0, t1, d1):  # zero of the distance, linear between (t0, d0 > 0) and (t1, d1 <= 0)
            inside = d0 > 0
            return t1 - (t1 - t0) * jnp.where(inside, jnp.maximum(-d1, 0.) / jnp.where(inside, d0 - d1, 1.), 0.)

        times, n = self.times, len(self.trajectories)
        rows = jnp.arange(n)
        d, ok = distance(self.trajectories)
        outside = ok & (d <= 0)
        i = jnp.argmax(outside, axis=1)
        before = jnp.where((i > 0) & ok[rows, i - 1], d[rows, i - 1], 0.)
        t_loss = jnp.where(outside.any(1), crossing(times[i - 1], before, times[i], d[rows, i]), jnp.inf)
        states = self.trajectories[rows, i]
        if hasattr(self, "_end_times"):
            # A root-found stop on this boundary lies on it to the root tolerance.
            d_end, ok_end = distance(self._end_states)
            j = jnp.searchsorted(times, self._end_times) - 1  # the last save before the end of the solve
            before = jnp.where((j >= 0) & ok[rows, j], d[rows, j], 0.)
            hit = ok_end & (d_end <= 1e-8 * jnp.abs(d[:, 0]))
            if stop_boundary:
                hit |= ok_end & self.stopped  # the stop event is this crossing, whose root find may end short of the surface
            t_end = jnp.where(hit, crossing(times[j], before, self._end_times, d_end), jnp.inf)
            states = jnp.where((t_end < t_loss)[:, None], self._end_states, states)
            t_loss = jnp.minimum(t_loss, t_end)
        lost = jnp.isfinite(t_loss)
        unresolved = self.failed & ~lost
        resolved = n - jnp.sum(unresolved[:, None] & (self.failure_times[:, None] <= times), axis=0)
        out = (jnp.sum(t_loss[:, None] <= times, axis=0) / resolved, jnp.sum(lost),
               jnp.where(lost, t_loss, jnp.where(unresolved, jnp.nan, -1.)))
        if self.model not in _GUIDING_CENTER_COLLISION_MODELS:
            return out
        return out + (jnp.where(lost, self.energy(states[:, None])[:, 0], 0.), jnp.where(lost[:, None], states[:, :3], 0.))


    def poincare_plot(self, shifts = [jnp.pi/2], orientation = 'toroidal', length = 1, ax=None, show=True, color=None, **kwargs):
        """
        Plot Poincare sections from Cartesian trajectories.
        Args:
            shifts (list, optional): Apply a linear shift to dependent data. Default is [pi/2].
            orientation (str, optional): 'toroidal' (default, toroidal angle = shift) or 'z' (z = shift).
            length (float, optional): A way to shorten data. 1 - plot full length, 0.1 - plot 1/10 of data length. Default is 1.
            ax (matplotlib.axes._subplots.AxesSubplot, optional): Matplotlib axis to plot on. Default is None.
            show (bool, optional): Whether to display the plot. Default is True.
            color: ``"time"``, one Matplotlib color, or one color per trajectory.
            **kwargs: Additional keyword arguments for plotting.
        Toroidal crossings are found from the unwrapped Cartesian azimuth, so
        the branch cut at ``phi=0`` does not create or discard intersections.
        """
        return _plot_sections(self.trajectories_xyz, self.times, getattr(self, "toroidal_angles", None),
                              shifts, orientation, length, ax, show, color, **kwargs)

    def _tree_flatten(self):
        # Rebuilding through __init__ would trace again and mapped times onto
        # times_to_trace; every attribute holding arrays is a child instead.
        def has_arrays(value):
            return any(isinstance(leaf, (jax.Array, np.ndarray)) for leaf in tree_util.tree_leaves(value))
        names = tuple(name for name, value in vars(self).items() if has_arrays(value))
        static = tuple((name, value) for name, value in vars(self).items() if name not in names)
        return tuple(getattr(self, name) for name in names), (names, static)

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        names, static = aux_data
        tracing = object.__new__(cls)
        tracing.__dict__.update(static)
        tracing.__dict__.update(zip(names, children))
        return tracing


tree_util.register_pytree_node(Tracing,
                               Tracing._tree_flatten,
                               Tracing._tree_unflatten)


def trace_field_lines(
    field,
    initial_conditions,
    *,
    toroidal_turns=None,
    length=None,
    samples=1000,
    tolerance=1.0e-7,
    stopping_criteria=None,
    progress=True,
    label="field lines",
    devices=None,
    particle_batch_size=None,
):
    """Trace field lines by toroidal angle or physical arclength.

    Specify exactly one of ``toroidal_turns`` or ``length``. Toroidal tracing
    is intended for fields represented in flux coordinates; Cartesian coil
    fields use arclength, so multiplying the magnetic field does not change
    the traced distance. ``samples`` includes both endpoints. The returned
    :class:`Tracing` object provides trajectories, event flags, plotting, and
    Poincare sections.

    Args:
        field: ESSOS-compatible magnetic field.
        initial_conditions: One seed per row, in the field's coordinates.
        toroidal_turns: Number of full toroidal turns to follow.
        length: Physical arclength to follow.
        samples: Number of saved points along each line.
        tolerance: Relative and absolute adaptive-integration tolerance. Flux-coordinate
            angles use a fixed one-radian reference scale, independent of winding.
        stopping_criteria: Optional event callable or sequence of callables.
        progress: Show Diffrax's terminal progress bar.
        label: Text printed before compilation and after completion; set to
            ``None`` to suppress these two messages.
        devices: Optional explicit sequence of JAX devices.
        particle_batch_size: Lines traced at once (split over the devices), or
            ``None`` for all; bounds memory for many lines, see :class:`Tracing`.
    """
    if (toroidal_turns is None) == (length is None):
        raise ValueError("specify exactly one of toroidal_turns or length")
    if int(samples) < 2:
        raise ValueError("samples must be at least 2")
    if toroidal_turns is not None and float(toroidal_turns) <= 0.0:
        raise ValueError("toroidal_turns must be positive")
    if length is not None and float(length) <= 0.0:
        raise ValueError("length must be positive")

    extent = (2.0 * jnp.pi * float(toroidal_turns)
              if toroidal_turns is not None else float(length))
    model = "FieldLineToroidal" if toroidal_turns is not None else "FieldLineArclength"
    if label is not None:
        print(f"Tracing {label} (the first call compiles ESSOS)...", flush=True)
    started = perf_counter()
    result = Tracing(
        field=field,
        model=model,
        initial_conditions=initial_conditions,
        maxtime=extent,
        timestep=extent / (int(samples) - 1),
        times_to_trace=int(samples),
        atol=float(tolerance),
        rtol=float(tolerance),
        stopping_criteria=stopping_criteria,
        progress=bool(progress),
        devices=devices,
        particle_batch_size=particle_batch_size,
    )
    jax.block_until_ready(result.trajectories_xyz)
    if label is not None:
        message = f"{label} ready in {perf_counter() - started:.1f} s"
        if stopping_criteria is not None:
            hits = int(jnp.sum(result.boundary_hits))
            message += f"; {hits}/{len(initial_conditions)} lines reached a stopping event"
        print(message, flush=True)
    return result


def _connection_length(field, seeds, distance, max_length, tolerance, max_steps, chunk_size, mesh):
    """Forward and backward length, end point and hit flag of every seed; see :func:`connection_length`."""
    controller = PIDController(rtol=tolerance, atol=tolerance)
    event = Event(lambda t, y, args, **kwargs: distance(y),
                  root_finder=optx.Newton(rtol=tolerance, atol=tolerance))

    def vector_field(t, y, sign):
        B = field.B_contravariant(y)
        return sign * B / jnp.maximum(jnp.linalg.norm(B), jnp.finfo(B.dtype).tiny)

    def trace_one(seed, sign):
        solution = diffeqsolve(
            ODETerm(vector_field), diffrax.Dopri8(), t0=0.0, t1=max_length,
            dt0=max_length / 1000, y0=seed, args=sign,
            saveat=SaveAt(t1=True), stepsize_controller=controller,
            event=event, max_steps=max_steps, throw=False)
        hit = solution.event_mask
        failed = (solution.result != diffrax.RESULTS.successful) & ~hit
        outside = distance(seed) <= 0.0
        length = jnp.where(outside, 0.0, jnp.where(failed, jnp.nan, solution.ts[-1]))
        return length, jnp.where(outside, seed, solution.ys[-1]), hit | outside

    trace = vmap(vmap(trace_one, in_axes=(None, 0)), in_axes=(0, None))
    signs = jnp.array([1.0, -1.0])
    if chunk_size is None:
        return trace(seeds, signs)
    # chunk_size seeds at a time, each chunk recomputed in reverse mode, so memory follows the chunk, not the seeds
    chunks = seeds.reshape(-1, chunk_size, 3)
    if mesh is not None:  # every chunk split over the devices
        chunks = lax.with_sharding_constraint(chunks, NamedSharding(mesh, PartitionSpec(None, "dev")))
    out = lax.map(jax.checkpoint(lambda c: trace(c, signs), prevent_cse=False), chunks)
    return tree_util.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), out)


_connection_length_cached = eqx.filter_jit(_connection_length)  # array leaves traced, everything else keys the cache


def _keys_by_value(leaf):
    """Whether a static leaf selects a cached compilation correctly: by value, or by identity for a function
    without closure cells, as in ``jax.jit``. Other objects can change in place, so they get a fresh compilation."""
    return (leaf is None or isinstance(leaf, (bool, int, float, complex, str, np.generic))
            or (isinstance(leaf, types.FunctionType) and leaf.__closure__ is None))


def connection_length(field, initial_conditions, wall, *, max_length,
                      tolerance=1.0e-8, max_steps=100000, chunk_size=None, devices=None):
    """Connection length and wall strike points of field lines.

    Each seed is followed along ``+B`` and ``-B`` by physical arclength until
    it crosses the wall or reaches ``max_length``. The crossing is located by
    Diffrax event root finding, so the strike point is exact up to
    ``tolerance`` rather than limited by a sampling interval. The result is
    differentiable with respect to the seeds and field parameters.

    The seeds are split over ``devices`` as in :class:`Tracing`; a call under
    ``jit`` or ``grad`` stays on the first device. The default is every local
    GPU, or one device on CPU, where sharding over many devices can use far
    more memory. With ``chunk_size`` the seeds are traced in equal chunks of
    up to that many, rounded up to a multiple of the device count, each chunk
    recomputed in reverse mode, so memory is bounded by the chunk instead of
    the number of seeds.

    The compiled program is reused when the field is a pytree of arrays and
    plain values and the wall is such a pytree or a function without closure
    cells (whose globals are read when it compiles, as in ``jax.jit``). Any
    other object, such as a field or wall class that is not a pytree, is
    compiled again on every call, so changes made to it in place are seen.

    Args:
        field: ESSOS-compatible Cartesian magnetic field.
        initial_conditions: Seeds of shape ``(n, 3)``. Seeds on or outside the
            wall return zero length and ``hit`` true.
        wall: Object with ``evaluate_xyz(xyz)`` (e.g. :class:`SurfaceClassifier`)
            or a callable ``wall(xyz)``, positive inside the wall and zero on it.
        max_length: Cap on the length followed in each direction.
        tolerance: Relative and absolute integration and root-finding tolerance.
        max_steps: Maximum adaptive steps per direction; a line that exhausts
            them returns ``nan`` length and ``hit`` false.
        chunk_size: Seeds traced at once over all devices, or ``None`` for all.
        devices: Optional explicit sequence of JAX devices.

    Returns:
        Dict with ``lengths`` ``(n, 2)`` (forward, backward), ``connection_length``
        ``(n,)`` (their sum), ``strike_points`` ``(n, 2, 3)`` (end points; the
        wall hit when ``hit`` is true) and ``hit`` ``(n, 2)`` booleans.
    """
    if float(max_length) <= 0.0:
        raise ValueError("max_length must be positive")
    if chunk_size is not None and (isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer))
                                   or chunk_size <= 0):
        raise ValueError(f"chunk_size must be None or a positive integer; got {chunk_size!r}")
    if devices is None:
        devices = jax.local_devices()
        devices = devices[:1] if devices[0].platform == "cpu" else devices
    devices = tuple(devices)
    if not devices:
        raise ValueError("devices must contain at least one JAX device")
    seeds = jnp.asarray(initial_conditions, dtype=float)
    n = len(seeds)
    traced = any(isinstance(x, jax.core.Tracer) for x in tree_util.tree_leaves((field, seeds)))
    # As in Tracing, a call under jit or grad stays on one device.
    count = 1 if traced else max(1, min(len(devices), n, chunk_size or n))
    chunk = None
    if chunk_size is not None and n > 0:  # equal chunks of up to chunk_size seeds, rounded up to a multiple of count
        per_chunk = -(-n // -(-n // int(chunk_size)))
        chunk = -(-per_chunk // count) * count
    padded = -(-n // (chunk or count)) * (chunk or count)  # every device and chunk gets equally many seeds
    seeds = seeds[np.minimum(np.arange(padded), n - 1)]
    mesh = None
    if count > 1:  # leaves committed to one device (a VMEX solve's) are copied to every device
        mesh = Mesh(np.asarray(devices[:count], dtype=object), ("dev",))
        every = NamedSharding(mesh, PartitionSpec())
        field = tree_util.tree_map(lambda x: _place_on_devices(x, every) if isinstance(x, jax.Array) else x, field)
        seeds = _place_on_devices(seeds, NamedSharding(mesh, PartitionSpec("dev")))
    distance = wall.evaluate_xyz if hasattr(wall, "evaluate_xyz") else wall
    static = [x for x in tree_util.tree_leaves((field, distance)) if not eqx.is_array(x)]
    solve = (_connection_length_cached if all(map(_keys_by_value, static))
             else eqx.filter_jit(lambda *args: _connection_length(*args)))
    with jax.default_device(devices[0]):
        out = solve(field, seeds, distance, float(max_length), float(tolerance), int(max_steps), chunk, mesh)
    # gathered on the first device, so that the result combines with arrays committed there
    lengths, points, hit = tree_util.tree_map(lambda x: x[:n] if traced else device_put(x[:n], devices[0]), out)
    return {"lengths": lengths, "connection_length": jnp.sum(lengths, axis=1),
            "strike_points": points, "hit": hit}
