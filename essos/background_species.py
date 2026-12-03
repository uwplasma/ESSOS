from functools import partial
import numpy as np
import jax.numpy as jnp
import jax
from jax import config
# to use higher precision
config.update("jax_enable_x64", True)
from jax import jit
from solvax import cubic_spline, cubic_spline_evaluate
from essos.constants import ELEMENTARY_CHARGE, EPSILON_0, PROTON_MASS, SPEED_OF_LIGHT



###This module uses some functions adapted from NEOPAX/JAX-MONKES
JOULE_PER_EV = ELEMENTARY_CHARGE

# Elastic momentum-transfer cross sections of neutral gases [1e-20 m^2] on a log-energy grid [eV],
# interpolated by a cubic spline in (log E, log sigma); energies outside the grid are clipped to it.
_ENERGY_KNOTS_EV = np.array([0.001, 0.01, 0.03, 0.08, 0.15, 0.23, 0.40, 0.70, 1.0, 2.0, 4.0, 8.0, 12.0, 25.0,
                             60.0, 120.0, 250.0, 500.0, 1000.0, 3000.0, 10000.0])
_LOG_E_KNOTS = jnp.asarray(np.log(_ENERGY_KNOTS_EV))

# Electrons, sampled from the LXCat databases (www.lxcat.net):
# - Ar: Hayashi database, from M. Hayashi (2003) NIFS-DATA-72 (Ramsauer minimum 7.9e-22 m^2 near 0.23 eV).
# - He: IST-Lisbon database, Crompton et al. (1970) Aust. J. Phys. 23, 667, Milloy & Crompton (1977)
#   Phys. Rev. A 15, 1847, Register et al. (1980) Phys. Rev. A 21, 1134; extended as E^-1.67 above 1 keV.
# - H2: IST-Lisbon database, after Phelps and Tawara et al. (1990) J. Phys. Chem. Ref. Data 19, 617.
# - H: Itikawa (1974) At. Data Nucl. Data Tables 14, 1; not checked against a tabulation.
_ELECTRON_SIGMA_1E20 = {
    "Ar": np.array([6.09, 4.2, 2.48, 0.913, 0.255, 0.0791, 0.31, 0.888, 1.42, 2.84, 5.78, 13.7, 16.4, 6.68, 2.54,
                    1.71, 0.873, 0.397, 0.161, 0.0627, 0.0217]),
    "H": np.array([38, 38, 33, 27.5, 23.5, 21, 18, 15.5, 14, 11.2, 8.2, 5.2, 3.8, 1.95, 0.85,
                   0.447, 0.228, 0.121, 0.065, 0.0247, 0.009]),
    "H2": np.array([6.48, 7.2, 8.48, 10.1, 11.2, 12.2, 13.8, 16, 16.9, 16.7, 12.3, 6.73, 3.9, 1.41, 0.351,
                    0.118, 0.0327, 0.0103, 0.00331, 0.000554, 7.79e-05]),
    "He": np.array([5.07, 5.12, 5.23, 5.5, 5.88, 6.21, 6.49, 6.72, 6.85, 6.99, 6.62, 5.35, 4.15, 1.95, 0.5,
                    0.168, 0.0548, 0.014, 0.0045, 0.000712, 9.58e-05]),
}
# Parent ions, at centre-of-mass energy. Any other ion scatters on the polarization (Langevin) cross section,
# a low-energy model: for H+-Ar it is 11% and 15% above Phelps (1992) J. Phys. Chem. Ref. Data 21, 883,
# Table 1 at 0.1 and 1 eV, and 5.6 times above it at 100 eV.
# - Ar+-Ar: Phelps (1991) J. Phys. Chem. Ref. Data 20, 557, Table 7 Q_m at lab energy 2 E_cm, extended as
#   E^-1/2 below and E^-0.28 above the table.
# - H+-H, H2+-H2, He+-He: estimates built on resonant charge-exchange cross sections (Krstic & Schultz 1999,
#   J. Phys. B 32, 3485; Cramer & Simons 1957, J. Chem. Phys. 26, 1272), not checked against tabulated Q_m.
_ION_SIGMA_1E20 = {
    "Ar": np.array([1110, 351, 203, 144, 129, 123, 115, 110, 107, 103, 97.5, 91.2, 87.9, 81.5, 73.1,
                    66.4, 58.7, 52, 45.3, 34.1, 24]),
    "H": 42.0 * _ENERGY_KNOTS_EV ** (-0.09) + 8.0 * _ENERGY_KNOTS_EV ** (-0.45),
    "H2": 36.0 * _ENERGY_KNOTS_EV ** (-0.09) + 10.0 * _ENERGY_KNOTS_EV ** (-0.48),
    "He": 31.0 * _ENERGY_KNOTS_EV ** (-0.09) + 6.5 * _ENERGY_KNOTS_EV ** (-0.45),
}
# Static dipole polarizabilities [a_0^3], CRC Handbook of Chemistry and Physics, "Atomic and molecular
# polarizabilities".
_POLARIZABILITY_A0 = {"Ar": 11.08, "H": 4.5, "H2": 5.31, "He": 1.383}
_A0 = 5.29177210903e-11


def _neutral_tables(number_species, charge_z, cross_sections):
    """Batched log-sigma cubic splines of shape ``(n_knots, number_species)`` for electrons and ions, and
    the polarizability [m^3] of each named gas (0 otherwise)."""
    specs = [None] * number_species if cross_sections is None else list(cross_sections)
    if len(specs) != number_species:
        raise ValueError(f"cross_sections must have length {number_species}, got {len(specs)}")
    log_sigma_e = np.zeros((_ENERGY_KNOTS_EV.size, number_species))
    log_sigma_i = np.zeros((_ENERGY_KNOTS_EV.size, number_species))
    alpha = np.zeros(number_species)
    for b in range(number_species):
        if charge_z[b] != 0.0:
            continue
        spec = specs[b]
        if spec is None:
            raise ValueError(f"Neutral species {b} needs cross_sections[{b}]: a gas name, a constant or a table")
        if isinstance(spec, str):
            if spec not in _ELECTRON_SIGMA_1E20:
                raise ValueError(f"Unknown neutral gas {spec!r}; choose from {sorted(_ELECTRON_SIGMA_1E20)} or pass (E_eV, sigma_m2)")
            se = _ELECTRON_SIGMA_1E20[spec] * 1e-20
            si = _ION_SIGMA_1E20[spec] * 1e-20
            alpha[b] = _POLARIZABILITY_A0[spec] * _A0**3
        elif np.ndim(spec) == 0:
            val = float(spec)
            if not (np.isfinite(val) and val >= 0.0):
                raise ValueError("Constant cross section must be finite and non-negative")
            se = si = np.full_like(_ENERGY_KNOTS_EV, max(val, 1e-60))
        else:
            e_tab, s_tab = (np.asarray(arr, dtype=np.float64) for arr in spec)
            if e_tab.ndim != 1 or e_tab.shape != s_tab.shape or e_tab.size < 2 or np.any(e_tab <= 0) or np.any(s_tab <= 0):
                raise ValueError("Tabulated cross section must be (energy_eV, sigma_m2) with >= 2 positive 1-D points")
            sp = cubic_spline(jnp.log(e_tab), jnp.log(s_tab), bc="not-a-knot")
            se = si = np.exp(np.asarray(cubic_spline_evaluate(sp, _LOG_E_KNOTS)))
        log_sigma_e[:, b] = np.log(se)
        log_sigma_i[:, b] = np.log(si)
    return (
        cubic_spline(_LOG_E_KNOTS, jnp.asarray(log_sigma_e), bc="not-a-knot"),
        cubic_spline(_LOG_E_KNOTS, jnp.asarray(log_sigma_i), bc="not-a-knot"),
        jnp.asarray(alpha),
    )


class BackgroundSpecies():
    """Maxwellian charged or neutral background species for the collision operators.

    ``n_array`` [m^-3] and ``T_array`` [eV] hold one value per species, or,
    with ``radial_grid``, one profile per species sampled on that grid of the
    first coordinate of the traced points (``s`` for a VMEC field), shape
    ``(number_species, len(radial_grid))``. Profiles are interpolated
    linearly and held constant beyond the ends of the grid.

    Species with ``charge_array == 0`` are neutral gases. Each needs an entry in
    ``cross_sections`` (``None`` for charged species): ``"Ar"``, ``"H"``, ``"H2"``
    or ``"He"`` for the tabulated elastic momentum-transfer cross sections, a
    constant [m^2], or an ``(energy_eV, sigma_m2)`` table, which then applies to
    every charged test particle.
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
        if self.has_neutrals:
            self._sigma_e_spline, self._sigma_i_spline, self._polarizability = _neutral_tables(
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


def _neutral_nu_mt(ma, species_b, v, points, species: BackgroundSpecies):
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
    # Langevin momentum transfer 1.105 pi sqrt(2 alpha e^2 / (4 pi eps0 E_cm)) for an ion other than the parent ion.
    alpha = species._polarizability[species_b]
    langevin = 1.105 * jnp.pi * jnp.sqrt(2 * alpha * ELEMENTARY_CHARGE / (4 * jnp.pi * EPSILON_0 * eps_ev))
    parent = (jnp.abs(ma - mb) < 0.05 * mb) | (alpha == 0)
    sigma = jnp.where(ma < 0.01 * PROTON_MASS, jnp.exp(log_se), jnp.where(parent, jnp.exp(log_si), langevin))
    return nb * sigma * v_rel


def _neutral_nu_D(ma, species_b, v, points, species: BackgroundSpecies):
    mb = species.mass[species_b]
    return (mb / (ma + mb)) ** 2 * _neutral_nu_mt(ma, species_b, v, points, species) + _neutral_nu_par(
        ma, species_b, v, points, species
    )


def _neutral_nu_s(ma, species_b, v, points, species: BackgroundSpecies):
    mb = species.mass[species_b]
    return (ma * mb / (ma + mb) ** 2) * _neutral_nu_mt(ma, species_b, v, points, species)


def _neutral_nu_par(ma, species_b, v, points, species: BackgroundSpecies):
    mb = species.mass[species_b]
    vtb = species.get_v_thermal(species_b, points)
    safe_v2 = jnp.maximum(v**2, 1e-30)
    return (mb**2 * vtb**2 / ((ma + mb) ** 2 * safe_v2)) * _neutral_nu_mt(ma, species_b, v, points, species)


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


@partial(jit, static_argnames=['species'])
def nu_D_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies) -> float:
    """Decay rate of the l=1 pitch moment; the angular operator is nu_D L/2."""
    nb = species.get_density(species_b,points)
    vtb = species.get_v_thermal(species_b,points)
    prefactor = gamma_ab(ma,ea, species_b, v,points,species) * nb 
    erf_part = (jax.scipy.special.erf(v / vtb) - chandrasekhar(v / vtb))/ v**3
    coulomb = prefactor * erf_part
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_D(ma, species_b, v, points, species), coulomb)


@partial(jit, static_argnames=['species'])
def d_nu_D_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies) -> float:
    """Speed derivative of the l=1 deflection rate."""
    nb = species.get_density(species_b,points)
    vtb = species.get_v_thermal(species_b,points)
    prefactor = gamma_ab(ma,ea, species_b, v,points,species) * nb 
    erf_part = (d_erf(v/vtb)-d_chandrasekhar(v/vtb))/vtb/v**3-3.*(jax.scipy.special.erf(v / vtb) - chandrasekhar(v / vtb))/ v**4
    dlog = dlog_coulomb_dv(ma, ea, species_b, v, points, species)
    coulomb = prefactor*(erf_part + dlog*(jax.scipy.special.erf(v / vtb) - chandrasekhar(v / vtb))/ v**3)
    if not species.has_neutrals:
        return coulomb
    _, d_neut = jax.jvp(lambda u: _neutral_nu_D(ma, species_b, u, points, species), (v,), (jnp.ones_like(v),))
    return jnp.where(species.charge[species_b] == 0.0, d_neut, coulomb)

@partial(jit, static_argnames=['species'])
def nu_par_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies) -> float:
    """Parallel collision frequency."""
    nb = species.get_density(species_b,points)
    vtb = species.get_v_thermal(species_b,points)
    coulomb = (
        2 * gamma_ab(ma,ea, species_b, v,points,species) * nb * chandrasekhar(v / vtb) / v**3
    )
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_par(ma, species_b, v, points, species), coulomb)

@partial(jit, static_argnames=['species'])
def d_nu_par_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies):
    """Speed derivative of the parallel collision frequency."""
    nb = species.get_density(species_b,points)
    vtb = species.get_v_thermal(species_b,points)
    coulomb = (
        2 *  gamma_ab(ma,ea, species_b,v, points,species) * nb  * (d_chandrasekhar(v / vtb)*v/vtb-3.*chandrasekhar(v / vtb)
                                                                + v*dlog_coulomb_dv(ma, ea, species_b, v, points, species)*chandrasekhar(v / vtb))/ v**4
    )
    if not species.has_neutrals:
        return coulomb
    _, d_neut = jax.jvp(lambda u: _neutral_nu_par(ma, species_b, u, points, species), (v,), (jnp.ones_like(v),))
    return jnp.where(species.charge[species_b] == 0.0, d_neut, coulomb)

@partial(jit, static_argnames=['species'])
def nu_s_ab(ma: float, ea: float,species_b: int,v:float, points,species: BackgroundSpecies) -> float:
    """Slowing-down collision frequency."""
    nb = species.get_density(species_b,points)
    vtb = species.get_v_thermal(species_b,points)
    mb = species.mass[species_b]   
    #Tb = species.get_temperature(species_b,points) 
    Tb = (mb*vtb**2) / 2.  
    coulomb = (
        gamma_ab(ma,ea, species_b, v, points,species)* nb * (ma+mb)/Tb * chandrasekhar(v / vtb) /v 
    )*(ma/(ma+mb))
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_s(ma, species_b, v, points, species), coulomb)

@partial(jit, static_argnames=['species'])
def coulomb_logarithm(ma:float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    """NRL Plasma Formulary (2019, p. 34) Coulomb logarithm of a test particle
    (mass ``ma``, charge ``ea``, speed ``v``) on background species ``species_b``.

    Electron-electron uses eq. (a) and electron-ion eq. (b), with the density and
    temperature of the background electrons. Ion-ion uses the mixed thermal
    eq. (c) with the test-particle temperature m_a v^2/3, or, when the test
    particle is faster than the rms speed of b, the fast-ion (beam) eq. (d).
    Without background electrons a quasineutral electron density at the
    test-particle temperature is assumed. Densities in cm^-3, temperatures in eV.
    Neutral species do not enter the Coulomb logarithm.
    """
    e, mp = ELEMENTARY_CHARGE, PROTON_MASS
    safe = lambda n: jnp.where(n == 0, 1.0, n)  # absent species: rate 0, finite log
    n = jnp.stack([species.get_density(s, points) for s in range(species.number_species)])*1e-6
    T = jnp.stack([species.get_temperature(s, points) for s in range(species.number_species)])
    Z_raw, is_e = jnp.abs(species.charge)/e, species.mass < 0.01*mp
    Z = jnp.where(Z_raw == 0, 1.0, Z_raw)  # neutral species b: finite and discarded by the callers
    mb, nb, Tb, Zb, Za = species.mass[species_b], n[species_b], T[species_b], Z[species_b], jnp.abs(ea)/e
    a_e, b_e, Ta = ma < 0.01*mp, is_e[species_b], ma*v**2/(3*e)
    ne = jnp.where(jnp.any(is_e), jnp.sum(jnp.where(is_e, n, 0.)), jnp.sum(jnp.where(is_e | (Z_raw == 0), 0., Z*n)))
    Te = jnp.where(jnp.any(is_e), jnp.sum(jnp.where(is_e, T, 0.))/jnp.maximum(jnp.sum(is_e), 1), Ta)
    ee = 23.5 - jnp.log(safe(ne)**0.5*Te**-1.25) - jnp.sqrt(1e-5 + (jnp.log(Te) - 2)**2/16)
    Zi = jnp.where(a_e, Zb, Za)
    ei = jnp.where(Te < 10*Zi**2, 23 - jnp.log(safe(ne)**0.5*Zi*Te**-1.5), 24 - jnp.log(safe(ne)**0.5/Te))
    mua, mub = ma/mp, mb/mp
    na = jnp.sum(jnp.where(jnp.isclose(species.mass, ma, atol=0) & jnp.isclose(species.charge, ea, atol=0), n, 0.))
    screening = safe(nb*Zb**2/Tb + jnp.where(na > 0, na*Za**2/Ta, 0.))
    ii_thermal = 23 - jnp.log(Za*Zb*(mua + mub)/(mua*Tb + mub*Ta)*screening**0.5)
    ii_beam = 43 - jnp.log(Za*Zb*(mua + mub)/(mua*mub*(v/SPEED_OF_LIGHT)**2)*(safe(ne)/Te)**0.5)
    ii = jnp.where(v**2 > 3*Tb*e/mb, ii_beam, ii_thermal)
    return jnp.where(a_e & b_e, ee, jnp.where(a_e | b_e, ei, ii))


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
