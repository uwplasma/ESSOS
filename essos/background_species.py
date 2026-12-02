from __future__ import annotations

from functools import partial
import numpy as np
import jax
from jax import config
config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import jit
from solvax import cubic_spline, cubic_spline_evaluate
from essos.constants import ELEMENTARY_CHARGE, EPSILON_0, PROTON_MASS, SPEED_OF_LIGHT


# Adapted from NEOPAX/JAX-MONKES for Coulomb collisions, extended with elastic neutral-gas
# momentum-transfer cross sections interpolated via SOLVAX cubic splines.
JOULE_PER_EV = ELEMENTARY_CHARGE

# Common log-energy knot grid [eV] spanning sub-thermal (0.01 eV) to 10 keV.
_ENERGY_KNOTS_EV = np.array(
    [0.01, 0.03, 0.08, 0.15, 0.23, 0.40, 0.70, 1.0, 2.0, 4.0, 8.0, 12.0, 25.0, 60.0, 200.0, 1000.0, 10000.0],
    dtype=np.float64,
)
_LOG_E_KNOTS = jnp.asarray(np.log(_ENERGY_KNOTS_EV))

# Literature electron-neutral momentum-transfer cross sections [1e-20 m^2] on _ENERGY_KNOTS_EV:
# - Ar: Phelps (1994) J. Appl. Phys. 76, 747 / Biagi LXCat (Ramsauer-Townsend minimum at ~0.23 eV).
# - H / H2: Itikawa (1974) / Tawara et al. (1990) J. Phys. Chem. Ref. Data 19, 617.
# - He: Crompton, Elford & Robertson (1970) Aust. J. Phys. 23, 667.
_ELECTRON_SIGMA_1E20 = {
    "Ar": np.array([4.50, 2.40, 0.68, 0.19, 0.092, 0.27, 0.86, 1.48, 3.60, 7.90, 16.8, 22.5, 14.2, 7.10, 2.70, 0.72, 0.11]),
    "H": np.array([38.0, 33.0, 27.5, 23.5, 21.0, 18.0, 15.5, 14.0, 11.2, 8.20, 5.20, 3.80, 1.95, 0.85, 0.28, 0.065, 0.009]),
    "H2": np.array([6.80, 7.60, 9.10, 10.6, 11.8, 13.5, 15.2, 16.2, 16.8, 14.6, 10.2, 7.80, 4.10, 1.75, 0.58, 0.13, 0.018]),
    "He": np.array([5.20, 5.45, 5.80, 6.10, 6.30, 6.55, 6.75, 6.85, 6.90, 6.45, 5.10, 4.10, 2.35, 1.05, 0.36, 0.085, 0.012]),
}

# Literature ion-neutral momentum-transfer cross sections (elastic + resonant charge exchange) [1e-20 m^2]:
# - Ar+-Ar: Phelps (1994) J. Phys. Chem. Ref. Data 20, 557 / J. Appl. Phys. 76, 747.
# - H+-H / H2: Krstic & Schultz (1999) J. Phys. B 32, 3485.
# - He+-He: Cramer & Simons (1957) J. Chem. Phys. 26, 1272.
_ION_SIGMA_1E20 = {
    "Ar": 55.0 * _ENERGY_KNOTS_EV ** (-0.10) + 15.0 * np.minimum(_ENERGY_KNOTS_EV, 20.0) ** (-0.50),
    "H": 42.0 * _ENERGY_KNOTS_EV ** (-0.09) + 8.0 * _ENERGY_KNOTS_EV ** (-0.45),
    "H2": 36.0 * _ENERGY_KNOTS_EV ** (-0.09) + 10.0 * _ENERGY_KNOTS_EV ** (-0.48),
    "He": 31.0 * _ENERGY_KNOTS_EV ** (-0.09) + 6.5 * _ENERGY_KNOTS_EV ** (-0.45),
}


def _neutral_tables(number_species: int, mass_amu: np.ndarray, charge_z: np.ndarray, cross_sections):
    """Build batched log-sigma cubic splines of shape ``(n_knots, number_species)`` for electrons and ions."""
    specs = [None] * number_species if cross_sections is None else list(cross_sections)
    if len(specs) != number_species:
        raise ValueError(f"cross_sections must have length {number_species}, got {len(specs)}")
    log_sigma_e = np.zeros((_ENERGY_KNOTS_EV.size, number_species), dtype=np.float64)
    log_sigma_i = np.zeros((_ENERGY_KNOTS_EV.size, number_species), dtype=np.float64)
    for b in range(number_species):
        if charge_z[b] != 0.0:
            continue
        spec = specs[b]
        if spec is None:
            spec = "H" if mass_amu[b] < 2.5 else ("He" if mass_amu[b] < 10.0 else "Ar")
        if isinstance(spec, str):
            if spec not in _ELECTRON_SIGMA_1E20:
                raise ValueError(f"Unknown neutral gas {spec!r}; choose from {sorted(_ELECTRON_SIGMA_1E20)} or pass (E_eV, sigma_m2)")
            se = _ELECTRON_SIGMA_1E20[spec] * 1e-20
            si = _ION_SIGMA_1E20[spec] * 1e-20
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
    )


class BackgroundSpecies():
    """Maxwellian charged or neutral background species for the collision operators.

    ``n_array`` [m^-3] and ``T_array`` [eV] hold one value per species, or,
    with ``radial_grid``, one profile per species sampled on that grid of the
    first coordinate of the traced points (``s`` for a VMEC field), shape
    ``(number_species, len(radial_grid))``. Species with ``charge_array == 0``
    are neutral gases, whose elastic momentum-transfer cross sections
    ``cross_sections`` (``"Ar"``, ``"H"``, ``"H2"``, ``"He"``, a constant [m^2],
    or ``(energy_eV, sigma_m2)``) are interpolated with ``solvax.cubic_spline``.
    """
    def __init__(self, number_species, mass_array, charge_array, n_array, T_array, radial_grid=None, cross_sections=None):
        self.number_species = number_species
        self.species_indeces = jnp.arange(number_species)
        self.temperature = T_array
        self.density = n_array
        self.radial_grid = None if radial_grid is None else jnp.asarray(radial_grid)
        self.mass = mass_array * PROTON_MASS
        self.charge = charge_array * ELEMENTARY_CHARGE
        charge_np = np.asarray(charge_array, dtype=np.float64)[:number_species]
        self.has_neutrals = bool(np.any(charge_np == 0.0))
        if self.has_neutrals:
            mass_np = np.asarray(mass_array, dtype=np.float64)[:number_species]
            self._sigma_e_spline, self._sigma_i_spline = _neutral_tables(
                number_species, mass_np, charge_np, cross_sections
            )
        else:
            self._sigma_e_spline = self._sigma_i_spline = None

    def _profile(self, values, species_index, points):
        if self.radial_grid is None:
            return values[species_index]
        return jnp.interp(points[0], self.radial_grid, values[species_index])

    @partial(jit, static_argnames=['self'])
    def get_temperature(self, species_index, points):
        return self._profile(self.temperature, species_index, points)

    @partial(jit, static_argnames=['self'])
    def get_density(self, species_index, points):
        return self._profile(self.density, species_index, points)

    @partial(jit, static_argnames=['self'])
    def get_v_thermal(self, species_index, points):
        m = self.mass[species_index]
        T = self.get_temperature(species_index, points)
        return jnp.sqrt(2 * T * JOULE_PER_EV / m)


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
    sigma = jnp.exp(jnp.where(ma < 0.01 * PROTON_MASS, log_se, log_si))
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
def gamma_ab(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    """Prefactor for pairwise collisionality."""
    lnlambda = coulomb_logarithm(ma, ea, species_b, v, points, species)
    eb = species.charge[species_b]
    return ea**2 * eb**2 * lnlambda / (4 * jnp.pi * EPSILON_0**2 * ma**2)


def dlog_coulomb_dv(ma, ea, species_b, v, points, species):
    """d(ln lnLambda)/dv: the Coulomb logarithm depends on the test-particle speed."""
    ln, slope = jax.jvp(lambda u: coulomb_logarithm(ma, ea, species_b, u, points, species), (v,), (jnp.ones_like(v),))
    return slope / ln


@partial(jit, static_argnames=['species'])
def nu_D_ab(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    """Decay rate of the l=1 pitch moment; the angular operator is nu_D L/2."""
    nb = species.get_density(species_b, points)
    vtb = species.get_v_thermal(species_b, points)
    prefactor = gamma_ab(ma, ea, species_b, v, points, species) * nb
    coulomb = prefactor * (jax.scipy.special.erf(v / vtb) - chandrasekhar(v / vtb)) / v**3
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_D(ma, species_b, v, points, species), coulomb)


@partial(jit, static_argnames=['species'])
def d_nu_D_ab(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    """Speed derivative of the l=1 deflection rate."""
    nb = species.get_density(species_b, points)
    vtb = species.get_v_thermal(species_b, points)
    prefactor = gamma_ab(ma, ea, species_b, v, points, species) * nb
    erf_part = (d_erf(v / vtb) - d_chandrasekhar(v / vtb)) / vtb / v**3 - 3.0 * (jax.scipy.special.erf(v / vtb) - chandrasekhar(v / vtb)) / v**4
    dlog = dlog_coulomb_dv(ma, ea, species_b, v, points, species)
    coulomb = prefactor * (erf_part + dlog * (jax.scipy.special.erf(v / vtb) - chandrasekhar(v / vtb)) / v**3)
    if not species.has_neutrals:
        return coulomb
    _, d_neut = jax.jvp(lambda u: _neutral_nu_D(ma, species_b, u, points, species), (v,), (jnp.ones_like(v),))
    return jnp.where(species.charge[species_b] == 0.0, d_neut, coulomb)


@partial(jit, static_argnames=['species'])
def nu_par_ab(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    """Parallel collision frequency."""
    nb = species.get_density(species_b, points)
    vtb = species.get_v_thermal(species_b, points)
    coulomb = 2 * gamma_ab(ma, ea, species_b, v, points, species) * nb * chandrasekhar(v / vtb) / v**3
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_par(ma, species_b, v, points, species), coulomb)


@partial(jit, static_argnames=['species'])
def d_nu_par_ab(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies):
    """Speed derivative of the parallel collision frequency."""
    nb = species.get_density(species_b, points)
    vtb = species.get_v_thermal(species_b, points)
    coulomb = (
        2 * gamma_ab(ma, ea, species_b, v, points, species) * nb * (
            d_chandrasekhar(v / vtb) * v / vtb - 3.0 * chandrasekhar(v / vtb)
            + v * dlog_coulomb_dv(ma, ea, species_b, v, points, species) * chandrasekhar(v / vtb)
        ) / v**4
    )
    if not species.has_neutrals:
        return coulomb
    _, d_neut = jax.jvp(lambda u: _neutral_nu_par(ma, species_b, u, points, species), (v,), (jnp.ones_like(v),))
    return jnp.where(species.charge[species_b] == 0.0, d_neut, coulomb)


@partial(jit, static_argnames=['species'])
def nu_s_ab(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    """Slowing-down collision frequency."""
    nb = species.get_density(species_b, points)
    vtb = species.get_v_thermal(species_b, points)
    mb = species.mass[species_b]
    Tb = (mb * vtb**2) / 2.0
    coulomb = (gamma_ab(ma, ea, species_b, v, points, species) * nb * (ma + mb) / Tb * chandrasekhar(v / vtb) / v) * (ma / (ma + mb))
    if not species.has_neutrals:
        return coulomb
    return jnp.where(species.charge[species_b] == 0.0, _neutral_nu_s(ma, species_b, v, points, species), coulomb)


@partial(jit, static_argnames=['species'])
def coulomb_logarithm(ma: float, ea: float, species_b: int, v: float, points, species: BackgroundSpecies) -> float:
    """NRL Plasma Formulary (2019, p. 34) Coulomb logarithm of a test particle
    (mass ``ma``, charge ``ea``, speed ``v``) on background species ``species_b``.
    """
    e, mp = ELEMENTARY_CHARGE, PROTON_MASS
    safe = lambda n: jnp.where(n == 0, 1.0, n)  # absent species: rate 0, finite log
    n = jnp.stack([species.get_density(s, points) for s in range(species.number_species)]) * 1e-6
    T = jnp.stack([species.get_temperature(s, points) for s in range(species.number_species)])
    mass_s = species.mass[:species.number_species]
    Z_raw = jnp.abs(species.charge[:species.number_species]) / e
    Z = jnp.where(Z_raw == 0, 1.0, Z_raw)
    is_e = (mass_s < 0.01 * mp) & (Z_raw > 0)
    charged_ion = (~is_e) & (Z_raw > 0)
    mb, nb, Tb, Zb = mass_s[species_b], n[species_b], T[species_b], Z[species_b]
    Za = jnp.maximum(jnp.abs(ea) / e, 1.0)
    a_e, b_e, Ta = ma < 0.01 * mp, is_e[species_b], ma * v**2 / (3 * e)
    ne = jnp.where(jnp.any(is_e), jnp.sum(jnp.where(is_e, n, 0.)), jnp.sum(jnp.where(charged_ion, Z * n, 0.)))
    Te = jnp.where(jnp.any(is_e), jnp.sum(jnp.where(is_e, T, 0.)) / jnp.maximum(jnp.sum(is_e), 1), Ta)
    ee = 23.5 - jnp.log(safe(ne)**0.5 * Te**-1.25) - jnp.sqrt(1e-5 + (jnp.log(Te) - 2)**2 / 16)
    Zi = jnp.where(a_e, Zb, Za)
    ei = jnp.where(Te < 10 * Zi**2, 23 - jnp.log(safe(ne)**0.5 * Zi * Te**-1.5), 24 - jnp.log(safe(ne)**0.5 / Te))
    mua, mub = ma / mp, mb / mp
    na = jnp.sum(jnp.where(jnp.isclose(mass_s, ma, atol=0) & jnp.isclose(species.charge[:species.number_species], ea, atol=0), n, 0.))
    screening = safe(jnp.where(Z_raw[species_b] > 0, nb * Zb**2 / Tb, 0.) + jnp.where(na > 0, na * Za**2 / Ta, 0.))
    ii_thermal = 23 - jnp.log(Za * Zb * (mua + mub) / (mua * Tb + mub * Ta) * screening**0.5)
    ii_beam = 43 - jnp.log(Za * Zb * (mua + mub) / (mua * mub * (v / SPEED_OF_LIGHT)**2) * (safe(ne) / Te)**0.5)
    ii = jnp.where(v**2 > 3 * Tb * e / mb, ii_beam, ii_thermal)
    return jnp.where(a_e & b_e, ee, jnp.where(a_e | b_e, ei, ii))


def chandrasekhar(x: jax.Array) -> jax.Array:
    """Chandrasekhar function."""
    small = jnp.abs(x) < 0.25
    denominator = jnp.where(small, 1.0, x)
    xs = jnp.where(small, x, 0.0)
    series = 2 * xs / jnp.sqrt(jnp.pi) * (1 / 3 + xs * xs * (-1 / 5 + xs * xs * (1 / 14 + xs * xs * (-1 / 54 + xs * xs * (1 / 264 + xs * xs * (-1 / 1560 + xs * xs / 10800))))))
    direct = (
        jax.scipy.special.erf(x) - 2 * x / jnp.sqrt(jnp.pi) * jnp.exp(-(x**2))
    ) / (2 * denominator**2)
    return jnp.where(small, series, direct)


def d_chandrasekhar(x: jax.Array) -> jax.Array:
    denominator = jnp.where(x == 0, 1.0, x)
    return jnp.where(
        x == 0,
        2 / (3 * jnp.sqrt(jnp.pi)),
        2 / jnp.sqrt(jnp.pi) * jnp.exp(-(x**2)) - 2 / denominator * chandrasekhar(x),
    )


def d_erf(x: jax.Array) -> jax.Array:
    return 2 / jnp.sqrt(jnp.pi) * jnp.exp(-(x**2))
