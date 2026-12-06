"""Full-orbit collisional tracing in a partially ionized Argon plasma with Cartesian E and B(t).

Demonstrates:
- ``BackgroundSpecies`` mixing Coulomb species (``e^-``, ``Ar^+``) with neutral Argon (``Ar^0``)
  interpolated via SOLVAX cubic splines across the 0.23 eV Ramsauer-Townsend minimum;
- ``ElectricField`` built from a differentiable electrostatic potential ``Phi(x)``;
- ``TimeDependentField`` modulating coil currents in time with optional Faraday induction.
"""

import os
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from essos.background_species import BackgroundSpecies, nu_D_ab, nu_par_ab, nu_s_ab
from essos.coils import Coils, Curves
from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.electric_field import ElectricField
from essos.fields import BiotSavart, TimeDependentField

M_AR = 39.948 * PROTON_MASS


def build_setup(e_z_vm: float = 4000.0):
    dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(0.04).at[0, 1, 1].set(0.04)
    base = BiotSavart(Coils(Curves(dofs, n_segments=32, nfp=1, stellsym=False), jnp.array([800.0])))
    field = TimeDependentField([base], lambda t: jnp.array([1.0 + 0.25 * jnp.sin(2.0 * jnp.pi * 2e6 * t)]))
    efield = ElectricField(potential=lambda x, ez: -ez * x[2] + 40.0 * (x[0] ** 2 + x[1] ** 2), params=e_z_vm)
    species = BackgroundSpecies(
        number_species=3,
        mass_array=jnp.array([ELECTRON_MASS / PROTON_MASS, 39.948, 39.948]),
        charge_array=jnp.array([-1.0, 1.0, 0.0]),
        n_array=jnp.array([2.0e18, 2.0e18, 4.0e22]),
        T_array=jnp.array([2.0, 0.5, 0.1]),
        cross_sections=[None, None, "Ar"],
    )
    return field, efield, species


def main():
    field, efield, species = build_setup()
    n_particles = 24
    key = jax.random.key(7)
    xyz = 0.004 * jax.random.normal(key, (n_particles, 3))
    vth = jnp.sqrt(2.0 * 0.5 * ONE_EV / M_AR)
    vel = vth * jax.random.normal(jax.random.key(8), (n_particles, 3))
    particles = Particles(
        initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=vel, mass=M_AR, charge=ELEMENTARY_CHARGE
    )

    tracing = Tracing(
        field=field,
        electric_field=efield,
        particles=particles,
        species=species,
        model="FullOrbitCollisions",
        maxtime=4.0e-7,
        timestep=4.0e-9,
        times_to_trace=41,
        rtol=2e-3,
        atol=2e-3,
        progress=False,
    )
    mean_vz = float(jnp.mean(tracing.trajectories[:, -1, 5]))
    print(f"Traced {n_particles} Ar+ ions; final ensemble <v_z> = {mean_vz:.1f} m/s")

    energies_ev = jnp.geomspace(0.01, 100.0, 160)
    speeds_e = jnp.sqrt(2.0 * energies_ev * ONE_EV / ELECTRON_MASS)
    nu_e_ar = jax.vmap(
        lambda v: nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
        + nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
        - nu_par_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
    )(speeds_e)

    if os.environ.get("ESSOS_NO_SHOW", "0") != "1":
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
        axes[0].loglog(energies_ev, nu_e_ar)
        axes[0].set_xlabel("Electron energy [eV]")
        axes[0].set_ylabel(r"$\nu_{m,e\mathrm{-Ar}}$ [s$^{-1}$]")
        axes[0].set_title("Ramsauer-Townsend minimum in neutral Ar")
        for i in range(min(8, n_particles)):
            axes[1].plot(tracing.times * 1e6, tracing.trajectories[i, :, 2] * 1e3, lw=1.0)
        axes[1].set_xlabel(r"Time [$\mu$s]")
        axes[1].set_ylabel("z [mm]")
        axes[1].set_title("Collisional Ar+ drift in E(x) and B(t)")
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
