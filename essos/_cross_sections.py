"""Elastic momentum-transfer cross sections of neutral argon for the collision operators of
:mod:`essos.background_species`.

The electron table agrees with Biagi's argon set in Magboltz 11.17 to +-6% over 0.01-12 eV, the range in
which it is supported. That set is by S. F. Biagi, "ARGON ISOTROPIC 2014" in the Fortran program MAGBOLTZ,
version 11.17 (2023), https://magboltz.web.cern.ch/magboltz/, retrieved 22 December 2026.

Cross sections for excitation and ionisation are not included: :func:`read_lxcat` and :func:`electron_collisions`
take a set the user provides and cites.
"""
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import jax.numpy as jnp
from solvax import cubic_spline, cubic_spline_evaluate

from essos.constants import ELEMENTARY_CHARGE

# Elastic momentum-transfer cross sections of neutral gases [1e-20 m^2] on a log-energy grid [eV],
# interpolated by a cubic spline in (log E, log sigma); energies outside the grid are clipped to it.
_ENERGY_KNOTS_EV = np.array([0.001, 0.01, 0.03, 0.08, 0.15, 0.23, 0.40, 0.70, 1.0, 2.0, 4.0, 8.0, 12.0, 25.0,
                             60.0, 120.0, 250.0, 500.0, 1000.0, 3000.0, 10000.0])
_LOG_E_KNOTS = jnp.asarray(np.log(_ENERGY_KNOTS_EV))

# Electrons: the Ramsauer minimum is 7.9e-22 m^2 near 0.23 eV. Against Biagi's argon set in Magboltz 11.17
# (gitlab.cern.ch/garfield/garfieldpp) the table is within 6% from 0.01 to 12 eV (peak 16.8e-20 m^2 at 11 eV),
# 19% below its 9.7e-22 m^2 Ramsauer minimum at 0.235 eV, 9-14% below at 25-60 eV, about 35% above at
# 120-250 eV and 2-4.5 times above at 3-10 keV.
_ELECTRON_SIGMA_1E20 = {
    "Ar": np.array([6.09, 4.2, 2.48, 0.913, 0.255, 0.0791, 0.31, 0.888, 1.42, 2.84, 5.78, 13.7, 16.4, 6.68, 2.54,
                    1.71, 0.873, 0.397, 0.161, 0.0627, 0.0217]),
}
# Parent ions, at centre-of-mass energy: Ar+-Ar uses Phelps 1991, J. Phys. Chem. Ref. Data 20, 557, Table 7 Q_m
# at lab energy 2 E_cm, extended as E^-1/2 below and E^-0.28 above the table. All other ion-neutral pairs
# (non-parent ions such as H+ in Ar and multiply charged ions) scatter on the polarization (Langevin)
# momentum-transfer cross section (Dalgarno, McDowell & Williams 1958, Phil. Trans. R. Soc. Lond. A 250, 411,
# eq. 25) from the CRC static dipole polarizability below: a low-energy model (for H+-Ar, 11% and 15% above
# Phelps 1992, J. Phys. Chem. Ref. Data 21, 883, Table 1 at 0.1 and 1 eV, and 5.6 times above it at 100 eV).
# Pass an explicit (energy_eV, sigma_m2) table for other resonant pairs.
_ION_SIGMA_1E20 = {
    "Ar": np.array([1110, 351, 203, 144, 129, 123, 115, 110, 107, 103, 97.5, 91.2, 87.9, 81.5, 73.1,
                    66.4, 58.7, 52, 45.3, 34.1, 24]),
}
# Static dipole polarizabilities [a_0^3], CRC Handbook of Chemistry and Physics, "Atomic and molecular
# polarizabilities".
_POLARIZABILITY_A0 = {"Ar": 11.08}
_A0 = 5.29177210903e-11


class ElectronCollisions(NamedTuple):
    """Electron collision channels of a gas for Monte Carlo collisions: per channel the energy loss [eV] and whether it
    ionises, and the cross sections [m^2] of shape ``(channels, energies)``, linear between the energies [eV]."""
    energy: np.ndarray
    sigma: np.ndarray
    loss: np.ndarray
    ionises: np.ndarray

    def max_rate(self):
        """Maximum over energy of ``sigma_total sqrt(2 E)`` with E in J: the peak rate per atom times the square root of
        the reduced mass. The rate is held above the last energy."""
        e, s = self.energy, self.sigma.sum(0)
        slope = np.diff(s) / np.diff(e)
        with np.errstate(divide="ignore", invalid="ignore"):  # sigma sqrt(E) can peak between two energies
            inner = np.nan_to_num(e[:-1] - s[:-1] / slope, nan=0.0, posinf=0.0, neginf=0.0) / 3
        inner = np.clip(inner, e[:-1], e[1:])
        peak = max(np.max(np.interp(x, e, s) * np.sqrt(x)) for x in (e, inner))
        return float(peak * np.sqrt(2 * ELEMENTARY_CHARGE))


def electron_collisions(channels):
    """:class:`ElectronCollisions` from ``(kind, threshold_eV, energy_eV, sigma_m2)`` tuples, with ``kind`` one of
    ``"elastic"`` (momentum transfer), ``"effective"`` (elastic plus all inelastic), ``"excitation"``, ``"ionization"``."""
    kinds = [c[0].lower() for c in channels]
    if set(kinds) - {"elastic", "effective", "excitation", "ionization"}:
        raise ValueError(f"Unknown collision kinds in {sorted(set(kinds))}")
    if sum(k in ("elastic", "effective") for k in kinds) != 1:
        raise ValueError("A gas needs exactly one elastic or effective cross section")
    tables = [(np.asarray(e, float), np.asarray(s, float)) for _, _, e, s in channels]
    for e, s in tables:
        if e.ndim != 1 or e.shape != s.shape or e.size < 2 or not np.all(np.isfinite(e) & np.isfinite(s)) \
                or np.any(np.diff(e) <= 0) or np.any(e < 0) or np.any(s < 0):
            raise ValueError("Each channel needs >= 2 increasing energies with finite cross sections >= 0")
    loss = np.array([0.0 if k in ("elastic", "effective") else float(c[1]) for k, c in zip(kinds, channels)])
    energy = np.unique(np.concatenate([e for e, _ in tables] + [loss]))
    sigma = np.stack([np.where(energy >= w, np.interp(energy, e, s, left=s[0] if w == 0 else 0.0), 0.0)
                      for (e, s), w in zip(tables, loss)])
    if "effective" in kinds:
        i = kinds.index("effective")
        sigma[i] = np.maximum(2 * sigma[i] - sigma.sum(0), 0.0)
    return ElectronCollisions(energy, sigma, loss, np.array([k == "ionization" for k in kinds]))


def read_lxcat(path):
    """:class:`ElectronCollisions` of the one gas in an LXCat text file (www.lxcat.net), which the user downloads and cites."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()]
    channels, gases, i = [], set(), 0
    while i < len(lines):
        if lines[i] not in ("ELASTIC", "EFFECTIVE", "EXCITATION", "IONIZATION", "ATTACHMENT"):
            i += 1
            continue
        if lines[i] == "ATTACHMENT":
            raise ValueError(f"{path}: attachment is not supported")
        start = next(j for j in range(i, len(lines)) if lines[j].startswith("-----"))
        end = next(j for j in range(start + 1, len(lines)) if lines[j].startswith("-----"))
        table = np.array([line.split()[:2] for line in lines[start + 1:end]], dtype=float)
        gases.add(re.split(r"\s*<?->", lines[i + 1])[0])
        channels.append((lines[i], lines[i + 2].split()[0], *table.T))
        i = end + 1
    if len(gases) != 1:
        raise ValueError(f"{path}: expected the cross sections of one gas, found {sorted(gases)}")
    return electron_collisions(channels)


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
        if isinstance(spec, ElectronCollisions):  # the elastic rate, for diagnostics; Tracing samples the channels
            elastic = spec.sigma[(spec.loss == 0) & ~spec.ionises].sum(0)
            se = si = np.maximum(np.interp(_ENERGY_KNOTS_EV, spec.energy, elastic), 1e-60)
        elif isinstance(spec, str):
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
