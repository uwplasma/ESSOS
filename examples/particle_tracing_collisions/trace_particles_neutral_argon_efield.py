"""Full-orbit collisional tracing in a partially ionized Argon plasma with Cartesian E and B(t).

Demonstrates:
- ``BackgroundSpecies`` mixing Coulomb species (``e^-``, ``Ar^+``) with neutral Argon (``Ar^0``)
  interpolated via SOLVAX cubic splines across the 0.23 eV Ramsauer-Townsend minimum;
- ``ElectricField`` built from a differentiable electrostatic potential ``Phi(x)``;
- ``TimeDependentField`` modulating coil currents in time with optional Faraday induction.

The inputs are read from the TOML file next to this script, and the figure goes to the file it names.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos.background_species import BackgroundSpecies, nu_D_ab, nu_par_ab, nu_s_ab
from essos.coils import Coils, Curves
from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.electric_field import ElectricField
from essos.fields import BiotSavart, TimeDependentField

with Path(__file__).with_suffix(".toml").open("rb") as case_file:
    case = tomllib.load(case_file)
COIL_RADIUS = case["coil_radius_m"]
COIL_CURRENT = case["coil_current_a"]
N_SEGMENTS = case["n_segments"]
MODULATION = case["current_modulation"]
FREQUENCY = case["current_frequency_hz"]
E_Z = case["e_z_vm"]
CURVATURE = case["potential_curvature_vm2"]
N_PARTICLES = case["n_particles"]
POSITION_SPREAD = case["position_spread_m"]
ION_TEMPERATURE_EV = case["ion_temperature_ev"]
ENERGY_RANGE_EV = (case["energy_min_ev"], case["energy_max_ev"], case["energy_samples"])
M_AR = case["species_mass_proton_masses"][1] * PROTON_MASS

dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(COIL_RADIUS).at[0, 1, 1].set(COIL_RADIUS)
base = BiotSavart(Coils(Curves(dofs, n_segments=N_SEGMENTS, nfp=1, stellsym=False), jnp.array([COIL_CURRENT])))
field = TimeDependentField([base], lambda t: jnp.array([1.0 + MODULATION * jnp.sin(2.0 * jnp.pi * FREQUENCY * t)]))
efield = ElectricField(potential=lambda x, ez: -ez * x[2] + CURVATURE * (x[0] ** 2 + x[1] ** 2), params=E_Z)
species = BackgroundSpecies(
    number_species=len(case["species_charge"]),
    mass_array=jnp.array(case["species_mass_proton_masses"]),
    charge_array=jnp.array(case["species_charge"]),
    n_array=jnp.array(case["species_density_m3"]),
    T_array=jnp.array(case["species_temperature_ev"]),
    cross_sections=[None, None, case["neutral_cross_section"]],
)

xyz = POSITION_SPREAD * jax.random.normal(jax.random.key(case["position_seed"]), (N_PARTICLES, 3))
vth = jnp.sqrt(2.0 * ION_TEMPERATURE_EV * ONE_EV / M_AR)
vel = vth * jax.random.normal(jax.random.key(case["velocity_seed"]), (N_PARTICLES, 3))
particles = Particles(initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=vel, mass=M_AR, charge=ELEMENTARY_CHARGE)

tracing = Tracing(
    field=field,
    electric_field=efield,
    particles=particles,
    species=species,
    model="FullOrbitCollisions",
    maxtime=case["maxtime_s"],
    timestep=case["timestep_s"],
    times_to_trace=case["times_to_trace"],
    rtol=case["rtol"],
    atol=case["atol"],
    progress=False,
)
mean_vz = float(jnp.mean(tracing.trajectories[:, -1, 5]))
print(f"Traced {N_PARTICLES} Ar+ ions; final ensemble <v_z> = {mean_vz:.1f} m/s")

energies_ev = jnp.geomspace(*ENERGY_RANGE_EV)
speeds_e = jnp.sqrt(2.0 * energies_ev * ONE_EV / ELECTRON_MASS)
nu_e_ar = jax.vmap(
    lambda v: nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
    + nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
    - nu_par_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
)(speeds_e)

collisionless = Tracing(
    field=field,
    electric_field=efield,
    particles=particles,
    model="FullOrbit_Boris",
    maxtime=case["maxtime_s"],
    timestep=case["timestep_s"],
    times_to_trace=case["times_to_trace"],
    progress=False,
)
times_us = tracing.times * 1e6
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
axes[0].loglog(energies_ev, nu_e_ar)
axes[0].set_xlabel("Electron energy [eV]")
axes[0].set_ylabel(r"$\nu_{m,e\mathrm{-Ar}}$ [s$^{-1}$]")
axes[0].set_title("Ramsauer-Townsend minimum in neutral Ar")
axes[1].plot(times_us, jnp.mean(collisionless.trajectories[:, :, 5], axis=0) * 1e-3, "--", label="collisionless Boris")
axes[1].plot(times_us, jnp.mean(tracing.trajectories[:, :, 5], axis=0) * 1e-3, label="collisional")
axes[1].set_xlabel(r"Time [$\mu$s]")
axes[1].set_ylabel(r"$\langle v_z \rangle$ [km/s]")
axes[1].set_title(r"Ar$^+$ mobility saturation in $E_z$")
axes[1].legend()
fig.tight_layout()
fig.savefig(Path(__file__).parent / case["figure_file"], dpi=case["figure_dpi"])
plt.show()
