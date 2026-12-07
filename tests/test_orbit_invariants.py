"""Invariants of charged-particle orbits outside Boozer coordinates.

Solov'ev tokamak: psi = A (R^2 Z^2 + kappa^2 (R^2 - R0^2)^2 / 4), B = grad psi x grad phi + B0 R0 grad phi.
Grad-Shafranov holds with constant p' and FF' = 0, since Delta* psi = A R^2 (2 kappa^2 + 2) (Solov'ev 1968; Freidberg,
Ideal MHD, 2014). A = psi grad phi is the poloidal-field vector potential, so in axisymmetry the canonical toroidal
momentum P_phi = m R v_phi + q psi of a full orbit, and P_phi = m v_par R b_phi + q psi of the guiding centre with
B* = B + (m v_par / q) curl b (Littlejohn 1983; White, Theory of Toroidally Confined Plasmas, 2014), are exact
invariants: only the integrator moves them.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos.constants import ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart, ExternalField

R0, B0, KAPPA, Q0 = 1.7, 2.0, 1.7, 1.5
A = B0 / (2 * R0**2 * KAPPA * Q0)


def psi(R, Z):
    return A * (R**2 * Z**2 + KAPPA**2 / 4 * (R**2 - R0**2) ** 2)


class Solovev:
    def b_cyl(self, R, phi, Z):
        dpsi_dR, dpsi_dZ = jax.vmap(jax.grad(psi, 0))(R, Z), jax.vmap(jax.grad(psi, 1))(R, Z)
        return -dpsi_dZ / R, B0 * R0 / R, dpsi_dR / R


@pytest.mark.parametrize("model, rtol, bound", [("FullOrbitAdaptative", 1e-10, 1e-9),
                                                ("GuidingCenterAdaptative", 1e-12, 1e-8)])
def test_canonical_toroidal_momentum_is_conserved_in_a_solovev_tokamak(model, rtol, bound):
    # 10 keV protons, one trapped and two passing, for 1e-5 s (a few bounce times). Measured drift of P_phi relative to
    # m v R0: full orbit 6e-11 at rtol 1e-10; guiding centre 3.4e-6, 1.4e-7 and 3.6e-9 at rtol 1e-8, 1e-10 and 1e-12.
    field = ExternalField(Solovev())
    m, q = PROTON_MASS, ELEMENTARY_CHARGE
    particles = Particles(initial_xyz=jnp.array([[R0 + 0.15, 0, 0], [R0 + 0.25, 0, 0.05], [R0 - 0.2, 0, 0]]),
                          initial_vparallel_over_v=jnp.array([0.2, 0.7, -0.5]), mass=m, charge=q, energy=1e4 * ONE_EV,
                          field=field)
    y = np.asarray(Tracing(field=field, model=model, particles=particles, maxtime=1e-5, times_to_trace=100,
                           timestep=1e-10 if model.startswith("Full") else 1e-9, rtol=rtol, atol=rtol,
                           progress=False).trajectories)
    R, Z = np.hypot(y[..., 0], y[..., 1]), y[..., 2]
    if model.startswith("Full"):
        p_phi = m * (y[..., 0] * y[..., 4] - y[..., 1] * y[..., 3]) + q * psi(R, Z)
    else:
        B = np.asarray(jax.vmap(field.B)(jnp.asarray(y[..., :3].reshape(-1, 3)))).reshape(y.shape[:-1] + (3,))
        b_phi = (y[..., 0] * B[..., 1] - y[..., 1] * B[..., 0]) / (R * np.linalg.norm(B, axis=-1))
        p_phi = m * y[..., 3] * R * b_phi + q * psi(R, Z)
    assert np.ptp(R) > 0.3  # the orbits cross the plasma, so a sign error in q psi or in the drifts would show
    assert np.max(np.abs(p_phi - p_phi[:, :1])) / (m * float(particles.total_speed) * R0) < bound


@pytest.mark.slow
def test_magnetic_moment_drift_over_a_thousand_gyrations_scales_with_the_larmor_radius():
    """Full orbits of protons in the QA coils (|B| = 0.29 T at R = 1.23 m) for 1000 gyro-periods: mu = m v_perp^2 / 2B,
    averaged over each gyro-period, is an adiabatic invariant to first order in rho / L (Northrop, The Adiabatic Motion
    of Charged Particles, 1963), so its drift halves with the Larmor radius. Measured: 1.1e-3 at 100 eV (rho = 4.9 mm),
    5.2e-4 at 25 eV."""
    coils_file = os.path.join(os.path.dirname(__file__), "..", "examples", "input_files", "ESSOS_biot_savart_LandremanPaulQA.json")
    from essos.coils import Coils
    field = BiotSavart(Coils.from_json(coils_file))
    m, q = PROTON_MASS, ELEMENTARY_CHARGE
    xyz = jnp.array([[1.23, 0.0, 0.0], [1.25, 0.0, 0.02]])
    period = 2 * np.pi * m / (q * float(jnp.linalg.norm(field.B(xyz[0]))))
    drift = []
    for energy in (100.0, 25.0):
        particles = Particles(initial_xyz=xyz, initial_vparallel_over_v=jnp.array([0.5, -0.3]), mass=m, charge=q,
                              energy=energy * ONE_EV, field=field)
        y = np.asarray(Tracing(field=field, model="FullOrbitAdaptative", particles=particles, maxtime=1000 * period,
                               timestep=period / 50, times_to_trace=8001, rtol=1e-10, atol=1e-10,
                               progress=False).trajectories)
        B = np.asarray(jax.vmap(field.B)(jnp.asarray(y[..., :3].reshape(-1, 3)))).reshape(y.shape[:-1] + (3,))
        absB = np.linalg.norm(B, axis=-1)
        v_par = np.sum(y[..., 3:] * B, -1) / absB
        mu = m * (np.sum(y[..., 3:] ** 2, -1) - v_par**2) / (2 * absB)
        mu = mu[:, :8000].reshape(2, 1000, 8).mean(-1)  # 8 samples per gyro-period
        drift.append(np.max(np.ptp(mu, axis=1) / mu.mean(1)))
    assert drift[0] < 2e-3
    assert 0.3 < drift[1] / drift[0] < 0.7
