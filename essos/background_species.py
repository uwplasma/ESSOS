from functools import partial
import numpy as np
import jax.numpy as jnp
import jax
from jax import config
# to use higher precision
config.update("jax_enable_x64", True)
from jax import jit
from solvax import cubic_spline_evaluate
from essos._cross_sections import (  # noqa: F401  electron_collisions and read_lxcat are public here
    _ENERGY_KNOTS_EV, ElectronCollisions, _neutral_tables, electron_collisions, read_lxcat)
from essos.constants import ELEMENTARY_CHARGE, EPSILON_0, PROTON_MASS, SPEED_OF_LIGHT



###This module uses some functions adapted from NEOPAX/JAX-MONKES
JOULE_PER_EV = ELEMENTARY_CHARGE

class BackgroundSpecies():
    """Maxwellian charged or neutral background species for the collision operators.

    ``n_array`` [m^-3] and ``T_array`` [eV] hold one value per species, or,
    with ``radial_grid``, one profile per species sampled on that grid of the
    first coordinate of the traced points, which is ``s`` for a guiding centre in a
    VMEC or MRX field (``Tracing`` rejects a grid elsewhere), shape
    ``(number_species, len(radial_grid))``. Profiles are interpolated
    linearly and held constant beyond the ends of the grid.

    Species with ``charge_array == 0`` are neutral gases. Each needs an entry in
    ``cross_sections`` (``None`` for charged species): ``"Ar"`` for the
    tabulated elastic momentum-transfer cross sections, a
    constant [m^2], or an ``(energy_eV, sigma_m2)`` table, which then applies to
    every charged test particle. The :class:`ElectronCollisions` of
    ``read_lxcat`` or ``electron_collisions`` selects Monte Carlo elastic,
    excitation and ionisation collisions, for electrons in ``FullOrbitCollisions``.
    """
    def __init__(self, number_species, mass_array, charge_array, n_array, T_array, radial_grid=None, cross_sections=None):
        self.number_species = number_species
        self.species_indeces = jnp.arange(number_species)
        self.temperature = T_array
        self.density = n_array
        self.radial_grid = None if radial_grid is None else jnp.asarray(radial_grid)
        self.mass=mass_array*PROTON_MASS
        self.charge=charge_array*ELEMENTARY_CHARGE
        charge_np = np.asarray(charge_array, dtype=np.float64)[:number_species]
        self.has_neutrals = bool(np.any(charge_np == 0.0))
        self.named_gases = tuple(c for c in (cross_sections or ()) if isinstance(c, str))
        self.monte_carlo = {b: c for b, c in enumerate(cross_sections or ()) if isinstance(c, ElectronCollisions)
                            and charge_np[b] == 0.0}
        if self.has_neutrals:
            self._sigma_e_spline, self._sigma_i_spline, self._polarizability, self._has_parent_ion = _neutral_tables(
                number_species, charge_np, cross_sections)

    def _profile(self, values, species_index, points):
        if self.radial_grid is None:
            return values[species_index]
        return jnp.interp(points[0], self.radial_grid, values[species_index])

    @partial(jit, static_argnames=['self'])
    def get_temperature(self,species_index, points):
        return self._profile(self.temperature, species_index, points)

    @partial(jit, static_argnames=['self'])
    def get_density(self,species_index, points):
        return self._profile(self.density, species_index, points)

    @partial(jit, static_argnames=['self'])
    def get_v_thermal(self,species_index, points):
        m=self.mass[species_index]
        T=self.get_temperature(species_index, points)
        return jnp.sqrt(2*T * JOULE_PER_EV/m)


def _neutral_nu_mt(ma, species_b, v, points, species: BackgroundSpecies, ea=ELEMENTARY_CHARGE):
    """Elastic momentum-transfer rate nu_mt(v) = n_n * sigma_mt(E_rel) * v_rel [s^-1]."""
    nb = species.get_density(species_b, points)
    vtb = species.get_v_thermal(species_b, points)
    mb = species.mass[species_b]
    mu_ab = ma * mb / (ma + mb)
    v_rel = jnp.sqrt(v**2 + 1.5 * vtb**2)
    eps_ev = jnp.clip(0.5 * mu_ab * v_rel**2 / JOULE_PER_EV, _ENERGY_KNOTS_EV[0], _ENERGY_KNOTS_EV[-1])
    log_eps = jnp.log(eps_ev)
    log_se = cubic_spline_evaluate(species._sigma_e_spline, log_eps)[species_b]
    log_si = cubic_spline_evaluate(species._sigma_i_spline, log_eps)[species_b]
    # Langevin momentum transfer 1.105 pi |Z_a| sqrt(2 alpha e^2 / (4 pi eps0 E_cm)) unless a monatomic parent-ion table applies.
    alpha = species._polarizability[species_b]
    has_parent = species._has_parent_ion[species_b]
    z_a = jnp.abs(ea) / ELEMENTARY_CHARGE
    safe_alpha = jnp.where(alpha > 0, alpha, 1.0)
    langevin = 1.105 * jnp.pi * z_a * jnp.sqrt(2 * safe_alpha * ELEMENTARY_CHARGE / (4 * jnp.pi * EPSILON_0 * eps_ev))
    parent = (has_parent & (jnp.abs(ma - mb) < 0.05 * mb) & (jnp.abs(z_a - 1.0) < 0.05)) | (alpha == 0)
    sigma = jnp.where(ma < 0.01 * PROTON_MASS, jnp.exp(log_se), jnp.where(parent, jnp.exp(log_si), langevin))
    return nb * sigma * v_rel


def _neutral_nu_D(ma, species_b, v, points, species: BackgroundSpecies, ea=ELEMENTARY_CHARGE):
    """Rates of the Fokker-Planck operator C = nu_D L(f) + v^-2 d_v[v^3 (nu_s f + nu_par v d_v f / 2)], the form of
    Helander & Sigmar (2002) Collisional Transport in Magnetized Plasmas, for elastic collisions with a gas of
    mass m_b. They match moments of the linear Boltzmann operator with momentum-transfer rate nu_mt: the cold-gas
    energy loss d<v^2>/dt = -2 m_a m_b / (m_a + m_b)^2 nu_mt v^2 fixes nu_s; a Maxwellian at the gas temperature
    being stationary fixes nu_par = 2 nu_s T_b / (m_a v^2); and the momentum loss d<v>/dt = -m_b / (m_a + m_b)
    nu_mt v, exact for constant nu_mt at any T_b, fixes nu_D = (m_b / (m_a + m_b))^2 nu_mt + nu_par. The names
    are those of the operator's terms (deflection, slowing down, parallel diffusion), not of collision types.
    The momentum-loss match is exact only for a velocity-independent nu_mt (Maxwell molecules; the Langevin ion
    rate). For the tabulated electron rate nu_par / nu_D is of order m_e / M, so the residual is negligible; for
    Ar+ it is part of the documented +2-3.5% mobility offset."""
    mb = species.mass[species_b]
    return (mb / (ma + mb)) ** 2 * _neutral_nu_mt(ma, species_b, v, points, species, ea=ea) + _neutral_nu_par(
        ma, species_b, v, points, species, ea=ea
    )


def _neutral_nu_s(ma, species_b, v, points, species: BackgroundSpecies, ea=ELEMENTARY_CHARGE):
    mb = species.mass[species_b]
    return (ma * mb / (ma + mb) ** 2) * _neutral_nu_mt(ma, species_b, v, points, species, ea=ea)


def _neutral_nu_par(ma, species_b, v, points, species: BackgroundSpecies, ea=ELEMENTARY_CHARGE):
    mb = species.mass[species_b]
    vtb = species.get_v_thermal(species_b, points)
    safe_v2 = jnp.maximum(v**2, 1e-30)
    return (mb**2 * vtb**2 / ((ma + mb) ** 2 * safe_v2)) * _neutral_nu_mt(ma, species_b, v, points, species, ea=ea)


@partial(jit, static_argnames=['species'])
def gamma_ab(ma: float, ea: float, species_b: int,v: float, points, species: BackgroundSpecies) -> float:
    """Prefactor for pairwise collisionality."""
    lnlambda = coulomb_logarithm(ma, ea, species_b, v, points, species)
    eb = species.charge[species_b]
    return ea**2 * eb**2 * lnlambda / (4 * jnp.pi * EPSILON_0**2 * ma**2)

def dlog_coulomb_dv(ma, ea, species_b, v, points, species):
    """d(ln lnLambda)/dv: the Coulomb logarithm depends on the test-particle speed."""
    ln, slope = jax.jvp(lambda u: coulomb_logarithm(ma, ea, species_b, u, points, species), (v,), (jnp.ones_like(v),))
    return slope/ln


def _coulomb_nu_D(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    nb = species.get_density(species_b, points)
    vtb = species.get_v_thermal(species_b, points)
    safe_v2 = jnp.maximum(v**2, 1e-30)
    prefactor = gamma_ab(ma, ea, species_b, v, points, species) * nb
    return prefactor * _erf_minus_chandrasekhar_over_x(v / vtb) / (vtb * safe_v2)


def _coulomb_nu_par(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    nb = species.get_density(species_b, points)
    vtb = species.get_v_thermal(species_b, points)
    safe_v2 = jnp.maximum(v**2, 1e-30)
    return 2.0 * gamma_ab(ma, ea, species_b, v, points, species) * nb * _chandrasekhar_over_x(v / vtb) / (vtb * safe_v2)


@partial(jit, static_argnames=['species'])
def nu_D_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies) -> float:
    """Decay rate of the l=1 pitch moment; the angular operator is nu_D L/2."""
    coulomb = _coulomb_nu_D(ma, ea, species_b, v, points, species)
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_D(ma, species_b, v, points, species, ea=ea), coulomb)


@partial(jit, static_argnames=['species'])
def d_nu_D_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies) -> float:
    """Speed derivative of the l=1 deflection rate."""
    _, coulomb = jax.jvp(lambda u: _coulomb_nu_D(ma, ea, species_b, u, points, species), (v,), (jnp.ones_like(v),))
    if not species.has_neutrals:
        return coulomb
    _, d_neut = jax.jvp(lambda u: _neutral_nu_D(ma, species_b, u, points, species, ea=ea), (v,), (jnp.ones_like(v),))
    return jnp.where(species.charge[species_b] == 0.0, d_neut, coulomb)

@partial(jit, static_argnames=['species'])
def nu_par_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies) -> float:
    """Parallel collision frequency."""
    coulomb = _coulomb_nu_par(ma, ea, species_b, v, points, species)
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_par(ma, species_b, v, points, species, ea=ea), coulomb)

@partial(jit, static_argnames=['species'])
def d_nu_par_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies):
    """Speed derivative of the parallel collision frequency."""
    _, coulomb = jax.jvp(lambda u: _coulomb_nu_par(ma, ea, species_b, u, points, species), (v,), (jnp.ones_like(v),))
    if not species.has_neutrals:
        return coulomb
    _, d_neut = jax.jvp(lambda u: _neutral_nu_par(ma, species_b, u, points, species, ea=ea), (v,), (jnp.ones_like(v),))
    return jnp.where(species.charge[species_b] == 0.0, d_neut, coulomb)

@partial(jit, static_argnames=['species'])
def nu_s_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies) -> float:
    """Slowing-down collision frequency."""
    nb = species.get_density(species_b,points)
    vtb = species.get_v_thermal(species_b,points)
    mb = species.mass[species_b]   
    Tb = (mb*vtb**2) / 2.  
    coulomb = (
        gamma_ab(ma,ea, species_b, v, points,species)* nb * (ma+mb)/Tb * (_chandrasekhar_over_x(v / vtb) / vtb)
    )*(ma/(ma+mb))
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_s(ma, species_b, v, points, species, ea=ea), coulomb)

@partial(jit, static_argnames=['species'])
def coulomb_logarithm(ma:float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    """NRL Plasma Formulary (2019, p. 34) Coulomb logarithm of a test particle
    (mass ``ma``, charge ``ea``, speed ``v``) on background species ``species_b``.

    Electron-electron uses eq. (a) and electron-ion eq. (b), with the density and
    temperature of the background electrons. Ion-ion uses the mixed thermal
    eq. (c), with the test-particle temperature m_a v^2/3 in the relative energy
    and the bath populations of both species, at their bath temperatures, in the
    screening (a like pair counts its population once). Above the rms speed of b
    it uses the fast-ion (beam) eq. (d), less the mismatch of the two forms at
    that speed times (v_rms/v)^2, so the logarithm is continuous in v and tends
    to eq. (d).
    Without background electrons a quasineutral electron density at the
    test-particle temperature is assumed; for an electron test particle that
    temperature is m_a (v^2 + 3 T_b/m_b)/3, from its mean-square speed relative
    to the bath ions. Densities in cm^-3, temperatures in eV.
    Neutral species do not enter the Coulomb logarithm.
    """
    e, mp = ELEMENTARY_CHARGE, PROTON_MASS
    safe = lambda n: jnp.where(n == 0, 1.0, n)  # absent species: rate 0, finite log
    n = jnp.stack([species.get_density(s, points) for s in range(species.number_species)])*1e-6
    T = jnp.stack([species.get_temperature(s, points) for s in range(species.number_species)])
    Z_raw, is_e = jnp.abs(species.charge)/e, species.mass < 0.01*mp
    # A neutral species b takes Z = 1 and, if cold, T_b = 1: its logarithm is finite and discarded by the callers.
    Z = jnp.where(Z_raw == 0, 1.0, Z_raw)
    Za_raw = jnp.abs(ea)/e
    Za = jnp.where(Za_raw > 0, Za_raw, 1.0)
    Tb = jnp.where((T[species_b] > 0) | (Z_raw[species_b] > 0), T[species_b], 1.)
    mb, nb, Zb = species.mass[species_b], n[species_b], Z[species_b]
    a_e, b_e, Ta = ma < 0.01*mp, is_e[species_b], ma*v**2/(3*e)
    ne = jnp.where(jnp.any(is_e), jnp.sum(jnp.where(is_e, n, 0.)), jnp.sum(jnp.where(is_e | (Z_raw == 0), 0., Z*n)))
    # Without an electron bath an electron test particle takes the temperature of its mean-square speed relative to
    # the bath ions, m_a (v^2 + 3 T_b/m_b)/3: at rest m_a T_b/m_b, the lower limit of eq. (b), so the log stays finite.
    Ta_relative = jnp.where(a_e, Ta + ma/mb*Tb, Ta)
    Te_or_test = jnp.where(jnp.any(is_e), jnp.sum(jnp.where(is_e, T, 0.))/jnp.maximum(jnp.sum(is_e), 1), Ta_relative)
    # Without an electron bath Te = 0 only at rest for an ion test particle, whose pairs do not use Te there, or for
    # an electron on a bath at T_b = 0, whose electron-ion logarithm is -inf. Te = 1 keeps the unused branches and
    # their derivatives finite.
    Te = jnp.where(Te_or_test > 0, Te_or_test, 1.)
    ee = 23.5 - jnp.log(safe(ne)**0.5*Te**-1.25) - jnp.sqrt(1e-5 + (jnp.log(Te) - 2)**2/16)
    Zi = jnp.where(a_e, Zb, Za)
    ei = jnp.where(Te < 10*Zi**2, 23 - jnp.log(safe(ne)**0.5*Zi*Te**-1.5), 24 - jnp.log(safe(ne)**0.5/Te))
    mua, mub = ma/mp, mb/mp
    # The bath population of the test species screens at its bath temperature. Ta = m_a v^2/3 enters only the
    # relative energy: as a screening temperature it would vanish at rest.
    # A like pair screens once: the population of b is already in the first term.
    own = (jnp.isclose(species.mass, ma, atol=0) & jnp.isclose(species.charge, ea, atol=0)
           & (jnp.arange(species.number_species) != species_b))
    screening = safe(nb*Zb**2/Tb + jnp.sum(jnp.where(own & (n > 0), n*Za**2/jnp.where(own, T, 1.), 0.)))
    thermal = lambda T_test: 23 - jnp.log(Za*Zb*(mua + mub)/(mua*Tb + mub*T_test)*screening**0.5)
    beam = lambda u2, T_e: 43 - jnp.log(Za*Zb*(mua + mub)/(mua*mub*u2/SPEED_OF_LIGHT**2)*(safe(ne)/T_e)**0.5)
    # Eq. (c) below the rms speed of b and eq. (d) above it, less the mismatch of the two forms at that speed, which
    # decays as (v_rms/v)^2: continuous in v, and eq. (d) itself well above the rms speed.
    v2_rms, Ta_rms = 3*Tb*e/mb, ma*Tb/mb
    Te_rms = jnp.where(jnp.any(is_e), Te, jnp.where(Ta_rms > 0, Ta_rms, 1.))
    fast = v**2 > v2_rms
    v2 = jnp.where(fast, v**2, v2_rms)
    mismatch = beam(v2_rms, Te_rms) - thermal(Ta_rms)
    ii = jnp.where(fast, beam(v2, Te) - mismatch*v2_rms/v2, thermal(Ta))
    return jnp.where(a_e & b_e, ee, jnp.where(a_e | b_e, jnp.where(Te_or_test > 0, ei, -jnp.inf), ii))


def _chandrasekhar_over_x(x: jax.Array) -> jax.Array:
    """G(x) / x, regular and even at x = 0 with value 2 / (3 sqrt(pi))."""
    small = jnp.abs(x) < 0.25
    denominator = jnp.where(small, 1.0, x)
    xs = jnp.where(small, x, 0.0)
    x2 = xs * xs
    series = 2 / jnp.sqrt(jnp.pi) * (
        1/3 + x2 * (-1/5 + x2 * (1/14 + x2 * (-1/54 + x2 * (1/264 + x2 * (-1/1560 + x2 / 10800)))))
    )
    direct = (
        jax.scipy.special.erf(denominator) - 2 * denominator / jnp.sqrt(jnp.pi) * jnp.exp(-(denominator**2))
    ) / (2 * denominator**3)
    return jnp.where(small, series, direct)


def _erf_minus_chandrasekhar_over_x(x: jax.Array) -> jax.Array:
    """(erf(x) - G(x)) / x, regular and even at x = 0 with value 4 / (3 sqrt(pi))."""
    small = jnp.abs(x) < 0.25
    denominator = jnp.where(small, 1.0, x)
    xs = jnp.where(small, x, 0.0)
    x2 = xs * xs
    series = 2 / jnp.sqrt(jnp.pi) * (
        2/3 + x2 * (-2/15 + x2 * (1/35 + x2 * (-1/189 + x2 * (1/1188 + x2 * (-1/8580 + x2 * (1/70200 - x2 / 642600))))))
    )
    direct = (jax.scipy.special.erf(denominator) - chandrasekhar(denominator)) / denominator
    return jnp.where(small, series, direct)


def chandrasekhar(x: jax.Array) -> jax.Array:
    """Chandrasekhar function."""
    small = jnp.abs(x) < 0.25
    denominator = jnp.where(small, 1.0, x)
    xs = jnp.where(small, x, 0.0)
    series = 2*xs/jnp.sqrt(jnp.pi)*(1/3 + xs*xs*(-1/5 + xs*xs*(1/14 + xs*xs*(-1/54 + xs*xs*(1/264 + xs*xs*(-1/1560 + xs*xs/10800))))))
    direct = (
        jax.scipy.special.erf(x) - 2 * x / jnp.sqrt(jnp.pi) * jnp.exp(-(x**2))
    ) / (2 * denominator**2)
    return jnp.where(small, series, direct)

def d_chandrasekhar(x: jax.Array) -> jax.Array:
    denominator = jnp.where(x == 0, 1.0, x)
    return jnp.where(x == 0, 2/(3*jnp.sqrt(jnp.pi)),
                     2/jnp.sqrt(jnp.pi)*jnp.exp(-(x**2)) - 2/denominator*chandrasekhar(x))
    
    
def d_erf(x: jax.Array) -> jax.Array:
    return 2 / jnp.sqrt(jnp.pi) * jnp.exp(-(x**2))    
