"""Elastic momentum-transfer cross sections of neutral gases for the collision operators of
:mod:`essos.background_species`.

The argon electron table has values of unverified provenance (attributed to the Hayashi set as
distributed by LXCat; the retrieval cannot be traced), cross-checked against Biagi's argon set in
Magboltz 11.17 to +-6% over 0.01-12 eV, the range in which it is supported.
"""
import numpy as np
import jax.numpy as jnp
from solvax import cubic_spline, cubic_spline_evaluate

# Elastic momentum-transfer cross sections of neutral gases [1e-20 m^2] on a log-energy grid [eV],
# interpolated by a cubic spline in (log E, log sigma); energies outside the grid are clipped to it.
_ENERGY_KNOTS_EV = np.array([0.001, 0.01, 0.03, 0.08, 0.15, 0.23, 0.40, 0.70, 1.0, 2.0, 4.0, 8.0, 12.0, 25.0,
                             60.0, 120.0, 250.0, 500.0, 1000.0, 3000.0, 10000.0])
_LOG_E_KNOTS = jnp.asarray(np.log(_ENERGY_KNOTS_EV))

# Electrons:
# - Ar: values of unverified provenance, attributed to M. Hayashi (2003) NIFS-DATA-72 via LXCat (Ramsauer
#   minimum 7.9e-22 m^2 near 0.23 eV).
#   Against Biagi's argon set in Magboltz 11.17 (gitlab.cern.ch/garfield/garfieldpp): within 6% from 0.01 to 12 eV
#   (peak 16.8e-20 m^2 at 11 eV), 19% below its 9.7e-22 m^2 Ramsauer minimum at 0.235 eV, 9-14% below at 25-60 eV,
#   about 35% above at 120-250 eV and 2-4.5 times above at 3-10 keV.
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
# Parent ions, at centre-of-mass energy. Only monatomic gases with a verified momentum-transfer tabulation
# (Ar+-Ar: Phelps 1991, J. Phys. Chem. Ref. Data 20, 557, Table 7 Q_m at lab energy 2 E_cm, extended as
# E^-1/2 below and E^-0.28 above the table) use a parent-ion table. All other ion-neutral pairs (including
# ions in H, H2 and He, non-parent ions such as D+ in H2 or H+ in Ar, and multiply charged ions) scatter on
# the polarization (Langevin) momentum-transfer cross section (Dalgarno, McDowell & Williams 1958, Phil.
# Trans. R. Soc. Lond. A 250, 411, eq. 25) from the CRC static dipole polarizabilities below: a low-energy
# model (for H+-Ar, 11% and 15% above Phelps 1992, J. Phys. Chem. Ref. Data 21, 883, Table 1 at 0.1 and 1 eV,
# and 5.6 times above it at 100 eV). Pass an explicit (energy_eV, sigma_m2) table for other resonant pairs.
_ION_SIGMA_1E20 = {
    "Ar": np.array([1110, 351, 203, 144, 129, 123, 115, 110, 107, 103, 97.5, 91.2, 87.9, 81.5, 73.1,
                    66.4, 58.7, 52, 45.3, 34.1, 24]),
}
# Static dipole polarizabilities [a_0^3], CRC Handbook of Chemistry and Physics, "Atomic and molecular
# polarizabilities".
_POLARIZABILITY_A0 = {"Ar": 11.08, "H": 4.5, "H2": 5.31, "He": 1.383}
_A0 = 5.29177210903e-11


def _neutral_tables(number_species, charge_z, cross_sections):
    """Batched log-sigma cubic splines of shape ``(n_knots, number_species)`` for electrons and ions,
    the polarizability [m^3] of each named gas (0 otherwise), and whether a parent-ion table exists."""
    specs = [None] * number_species if cross_sections is None else list(cross_sections)
    if len(specs) != number_species:
        raise ValueError(f"cross_sections must have length {number_species}, got {len(specs)}")
    log_sigma_e = np.zeros((_ENERGY_KNOTS_EV.size, number_species))
    log_sigma_i = np.zeros((_ENERGY_KNOTS_EV.size, number_species))
    alpha = np.zeros(number_species)
    has_parent_ion = np.zeros(number_species, dtype=bool)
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
            alpha[b] = _POLARIZABILITY_A0[spec] * _A0**3
            if spec in _ION_SIGMA_1E20:
                si = _ION_SIGMA_1E20[spec] * 1e-20
                has_parent_ion[b] = True
            else:
                si = np.ones_like(_ENERGY_KNOTS_EV)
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
        jnp.asarray(has_parent_ion),
    )
