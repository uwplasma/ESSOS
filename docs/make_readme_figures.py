"""Regenerate the README figures.

Each panel is the shortest useful form of one workflow, and the README quotes
these same calls, so the pictures and the snippets cannot drift apart.

    python docs/make_readme_figures.py                        # every panel
    README_PANEL=fieldlines python docs/make_readme_figures.py   # just one

"""

import os
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, ONE_EV
from essos.dynamics import Particles, Tracing
from essos.fields import BiotSavart

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "examples" / "input_files"
COILS_JSON = INPUTS / "ESSOS_biot_savart_LandremanPaulQA.json"
DPI = 110
PANEL = os.environ.get("README_PANEL")  # one of PANELS, or None for every panel, each in its own process


def coil_optimization() -> None:
    """Fit coils to a VMEC boundary: normal field, length and curvature."""
    from scipy.optimize import minimize

    from essos.losses import custom_loss
    from essos.surfaces import BdotN_over_B, SurfaceRZFourier

    surface = SurfaceRZFourier.from_wout_file(
        str(INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"),
        s=1, ntheta=30, nphi=30, range_torus="half period")
    init_coils = Coils(curves=CreateEquallySpacedCurves(3, 3, 10.0, 5.6, n_segments=45,
                                                        nfp=2, stellsym=True),
                       currents=[1.0] * 3)
    init_field = BiotSavart(init_coils)

    L = (custom_loss(lambda field, surface: jnp.sum(jnp.abs(BdotN_over_B(surface, field))),
                     "field", surface=surface)
         + custom_loss(lambda field: jnp.mean(jnp.maximum(0, field.coils.length - 32.0)), "field")
         + custom_loss(lambda field: jnp.mean(jnp.maximum(0, field.coils.curvature - 0.4)), "field"))
    L.dependencies = {"field": init_field}

    before = float(L(L.starting_dofs))
    res = minimize(L.value_and_grad, L.starting_dofs, jac=True, method="L-BFGS-B", options={"maxfun": 400})
    after = float(L(res.x))
    opt_coils = L.dofs_to_pytree(res.x)["field"].coils

    fig = plt.figure(figsize=(7.4, 3.8))
    for k, (title, case) in enumerate((("initial", init_coils), ("optimized", opt_coils))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        case.plot(ax=ax, show=False)
        surface.plot(ax=ax, show=False)
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"coils fitted to a QA boundary: loss {before:.3g} $\\rightarrow$ {after:.3g}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "readme_coil_optimization.png", dpi=DPI)
    plt.close(fig)
    print(f"coil optimization: loss {before:.4g} -> {after:.4g}")


def field_line_tracing() -> None:
    """Poincare section of the vacuum field of a coil set."""
    field = BiotSavart(Coils.from_json(str(COILS_JSON)))
    R0 = jnp.linspace(1.21, 1.40, 8)
    zeros = jnp.zeros_like(R0)
    seeds = jnp.array([R0, zeros, zeros]).T

    tracing = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=seeds,
                      maxtime=8000, times_to_trace=40000, atol=1e-8, rtol=1e-8)

    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    tracing.poincare_plot(ax=ax, show=False, shifts=[0.0])
    ax.set_title("Poincare section, coil field", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "readme_fieldlines.png", dpi=DPI)
    plt.close(fig)
    print("field lines: wrote Poincare section")


def particle_tracing() -> None:
    """Guiding-centre alpha orbits in the same coil field."""
    field = BiotSavart(Coils.from_json(str(COILS_JSON)))
    R0 = jnp.linspace(1.23, 1.27, 4)
    zeros = jnp.zeros_like(R0)
    particles = Particles(initial_xyz=jnp.array([R0, zeros, zeros]).T,
                          mass=ALPHA_PARTICLE_MASS, charge=ALPHA_PARTICLE_CHARGE,
                          energy=4000 * ONE_EV)

    tracing = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles,
                      maxtime=1e-4, times_to_trace=800, atol=1e-7, rtol=1e-7)

    fig = plt.figure(figsize=(5.0, 4.0))
    ax = fig.add_subplot(projection="3d")
    tracing.plot(ax=ax, show=False)
    ax.set_title("guiding-centre alpha orbits, 4 keV", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "readme_particles.png", dpi=DPI)
    plt.close(fig)
    print("particles: wrote guiding-centre orbits")


def wall_tracing() -> None:
    """Guiding centres from a VMEX equilibrium through the LCFS to a wall (needs vmex)."""
    import dataclasses

    import jax
    import numpy as np
    import vmex
    from essos.constants import ELEMENTARY_CHARGE, PROTON_MASS
    from essos.surfaces import SurfaceRZFourier

    coils = Coils.from_json(str(COILS_JSON))
    grid = vmex.MgridField.from_coils(coils, rmin=0.45, rmax=1.55, zmin=-0.6, zmax=0.6,
                                      ir=96, jz=96, kp=32)
    inp = vmex.VmecInput.from_file(str(INPUTS / "input.LandremanPaul2021_QA_reactorScale_lowres"))
    inp = dataclasses.replace(inp, rbc=inp.rbc / 10.127, zbs=inp.zbs / 10.127, ns_array=[16],
                              niter_array=[4000], ftol_array=[1e-10], lfreeb=True,
                              mgrid_file="essos_coils(direct)", nzeta=16, nvacskip=6, phiedge=-0.025)
    res = vmex.solve_free_boundary_multigrid(inp, external_field=grid, raise_on_max_iterations=False)
    wout = vmex.wout_from_state(inp=inp, state=res.state, fsqr=float(res.fsqr), fsqz=float(res.fsqz),
                                fsql=float(res.fsql), niter=int(res.iterations),
                                converged=bool(res.converged), vacuum_output=res.vacuum)

    gap = WALL_GAP
    vmec = vmex.essos_vmec_field(wout)
    outside = vmex.VmecExtender.from_wout(wout, external_field=dataclasses.replace(grid, order=3),
                                          plasma="vacuum")
    n = WALL_N
    ks, kt, kp, kv = jax.random.split(jax.random.key(WALL_SEED), 4)
    seeds = jnp.stack([jax.random.uniform(ks, (n,), minval=0.7, maxval=0.95),
                       jax.random.uniform(kt, (n,), maxval=2 * jnp.pi),
                       jax.random.uniform(kp, (n,), maxval=2 * jnp.pi)], axis=1)
    particles = Particles(initial_xyz=seeds, mass=PROTON_MASS, charge=ELEMENTARY_CHARGE,
                          energy=WALL_ENERGY_EV * ONE_EV,
                          initial_vparallel_over_v=jax.random.uniform(kv, (n,), minval=-1, maxval=1))
    tracing = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles,
                      maxtime=4e-5, timestep=1e-9, times_to_trace=2000, atol=1e-8, rtol=1e-8,
                      exterior_field=outside, wall=gap)

    crossed = np.isfinite(np.asarray(tracing.lcfs_times))
    struck = np.asarray(tracing.wall_hits)
    fates = {"stay inside": ~crossed,
             "cross and return": crossed & ~struck & (np.asarray(tracing.returns) > 0),
             "strike the wall": struck}
    print("wall:", {k: int(v.sum()) for k, v in fates.items()}, "of", n)
    colors = {"stay inside": "#3b6fb6", "cross and return": "#e08a1e", "strike the wall": "#c0392b"}

    lcfs = SurfaceRZFourier.from_vmec(vmec, ntheta=48, nphi=96)
    wall = SurfaceRZFourier.from_vmec(vmec, ntheta=48, nphi=96, offset=gap)
    xyz = np.asarray(tracing.trajectories_xyz)
    hits = np.asarray(tracing.wall_positions)

    fig = plt.figure(figsize=(10.0, 4.6))
    grid_spec = fig.add_gridspec(1, 2, width_ratios=(1.5, 1.0), wspace=0.02)
    ax = fig.add_subplot(grid_spec[0], projection="3d")
    g = np.asarray(lcfs.gamma)
    ax.plot_surface(g[..., 0], g[..., 1], g[..., 2], color="0.75", alpha=0.25, linewidth=0)
    for label, mask in fates.items():
        for i in np.flatnonzero(mask)[:WALL_SHOW]:
            ax.plot(*xyz[i].T, lw=1.0, color=colors[label])
    ax.scatter(*hits[struck].T, color="k", marker="x", s=22, depthshade=False, label="wall strikes")
    lim = np.abs(g[..., :2]).max()
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-0.5 * lim, 0.5 * lim))
    ax.set_box_aspect((1, 1, 0.5), zoom=1.45)
    ax.set_axis_off()
    ax.view_init(elev=38, azim=-60)
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    ax = fig.add_subplot(grid_spec[1])
    for surface, style, label in ((lcfs, "-", "LCFS"), (wall, "--", f"wall, {gap * 100:.0f} cm out")):
        c = np.asarray(surface.gamma)[0]
        c = np.vstack([c, c[:1]])
        ax.plot(np.hypot(c[:, 0], c[:, 1]), c[:, 2], "k" + style, lw=1, label=label)
    period = 2 * np.pi / vmec.nfp
    phi = np.arctan2(xyz[..., 1], xyz[..., 0])
    near = np.abs(np.mod(phi + period / 2, period) - period / 2) < 0.03
    R, Z = np.hypot(xyz[..., 0], xyz[..., 1]), xyz[..., 2]
    for label, mask in fates.items():
        sel = near & mask[:, None]
        ax.scatter(R[sel], Z[sel], s=1.5, color=colors[label], label=f"{label} ({mask.sum()})")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_aspect("equal")
    ax.set_title(f"{n} protons, {WALL_ENERGY_EV / 1e3:.0f} keV, 40 $\\mu$s; points near $\\phi = 0$",
                 fontsize=9)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=5, frameon=False)
    fig.subplots_adjust(left=0.0, right=0.84, top=0.92, bottom=0.11)
    fig.savefig(HERE / "readme_wall.png", dpi=DPI)
    plt.close(fig)
    print("wall: wrote tracing to the wall")


WALL_GAP, WALL_N, WALL_SEED, WALL_ENERGY_EV, WALL_SHOW = 0.03, 64, 0, 3e3, 5


def neutral_collisions() -> None:
    """Neutral-gas Ramsauer-Townsend cross section and collisional drift in a Cartesian electric field."""
    import jax
    import numpy as np
    from essos.background_species import BackgroundSpecies, nu_D_ab, nu_par_ab, nu_s_ab
    from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS
    from essos.electric_field import ElectricField
    from essos.fields import TimeDependentField

    m_ar = 39.948 * PROTON_MASS
    species = BackgroundSpecies(
        3,
        jnp.array([ELECTRON_MASS / PROTON_MASS, 39.948, 39.948]),
        jnp.array([-1.0, 1.0, 0.0]),
        jnp.array([2e18, 2e18, 4e22]),
        jnp.array([2.0, 0.5, 0.1]),
        cross_sections=[None, None, "Ar"],
    )
    energies = jnp.geomspace(0.01, 100.0, 180)
    speeds = jnp.sqrt(2.0 * energies * ONE_EV / ELECTRON_MASS)
    nu_m = jax.vmap(
        lambda v: nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
        + nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
        - nu_par_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, jnp.zeros(3), species)
    )(speeds)
    sigma_20 = np.asarray(nu_m / (4e22 * speeds)) * 1e20

    base = BiotSavart(Coils(CreateEquallySpacedCurves(1, 1, 0.05, 0.02, n_segments=32, nfp=1, stellsym=False), [900.0]))
    field = TimeDependentField([base], lambda t: jnp.array([1.0 + 0.2 * jnp.sin(2.0 * jnp.pi * 2e6 * t)]))
    efield = ElectricField(potential=lambda x, ez: -ez * x[2], params=4000.0)
    n_p = 48
    xyz = jnp.zeros((n_p, 3))
    v0 = jnp.sqrt(2.0 * 0.1 * ONE_EV / m_ar) * jax.random.normal(jax.random.key(3), (n_p, 3))
    particles = Particles(initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=v0,
                          mass=m_ar, charge=ELEMENTARY_CHARGE)
    coll = Tracing(field=field, electric_field=efield, particles=particles, species=species,
                   model="FullOrbitCollisions", maxtime=4e-7, timestep=4e-9, times_to_trace=41,
                   rtol=2e-3, atol=2e-3, progress=False)
    free = Tracing(field=field, electric_field=efield, particles=particles,
                   model="FullOrbit_Boris", maxtime=4e-7, timestep=2e-9, times_to_trace=41, progress=False)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    ax0.loglog(np.asarray(energies), sigma_20, color="#1f5aa6", lw=1.8)
    ax0.axvline(0.23, color="0.45", ls="--", lw=0.9, label="0.23 eV minimum")
    ax0.set_xlabel("Electron energy [eV]", fontsize=9)
    ax0.set_ylabel(r"$\sigma_{\mathrm{mt}}$ [$10^{-20}$ m$^2$]", fontsize=9)
    ax0.set_title("e-Ar spline cross section", fontsize=9.5)
    ax0.legend(frameon=False, fontsize=8)
    ax0.grid(True, which="both", alpha=0.25)

    t_us = np.asarray(coll.times) * 1e6
    ax1.plot(t_us, np.asarray(jnp.mean(free.trajectories[:, :, 5], axis=0)) * 1e-3,
             "--", color="#c0392b", lw=1.5, label="collisionless Boris")
    ax1.plot(t_us, np.asarray(jnp.mean(coll.trajectories[:, :, 5], axis=0)) * 1e-3,
             color="#1f5aa6", lw=1.8, label=r"collisional ($\mathrm{e^- + Ar^+ + Ar^0}$)")
    ax1.set_xlabel(r"Time [$\mu$s]", fontsize=9)
    ax1.set_ylabel(r"$\langle v_z \rangle$ [km/s]", fontsize=9)
    ax1.set_title(r"Ar$^+$ mobility saturation in $E_z$", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=8)
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "readme_neutral_collisions.png", dpi=95)
    plt.close(fig)
    print("neutral: wrote Ramsauer-Townsend and mobility figure")


ALPHAS_TOML = """\
[field]
wout = "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
scale_to_aries_cs = true   # the default with a wout; this one is of ARIES-CS size already

[trace]
s = 0.25          # start surface: normalized toroidal flux, 0 the axis, 1 the boundary
particles = 64
time_s = 1e-3
"""


def command_line() -> None:
    """The two README case files, run with ``essos case.toml``; their figures are kept as small WebP images."""
    import shutil
    import tempfile

    from PIL import Image

    from essos.__main__ import main

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc", tmp)
        shutil.copy(INPUTS / "optimize_coils_2_distances.toml", tmp)
        (tmp / "alphas.toml").write_text(ALPHAS_TOML)
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            for case in ("alphas.toml", "optimize_coils_2_distances.toml"):
                assert main([case]) == 0
        finally:
            os.chdir(cwd)
        for source, target in (("alphas_orbits.png", "readme_cli_alphas.webp"),
                               ("optimize_coils_coils.png", "readme_cli_coils.webp")):
            image = Image.open(tmp / source).convert("RGB")
            image.thumbnail((900, 900))
            image.save(HERE / target, quality=80, method=6)
    print("command_line: wrote the case-file figures")


PANELS = {"command_line": command_line,
          "coils": coil_optimization,
          "fieldlines": field_line_tracing,
          "particles": particle_tracing,
          "wall": wall_tracing,
          "neutral": neutral_collisions}

if PANEL:
    # One panel per process: ESSOS caches jitted field kernels on the Coils
    # pytree, and two tracings of different models in one process trip the
    # cache's metadata equality check.
    PANELS[PANEL]()
else:
    for name in PANELS:
        subprocess.run([sys.executable, __file__], check=True, env=dict(os.environ, README_PANEL=name))
