"""Make the README gallery images and movies in docs/gallery.

    python docs/gallery/make_gallery.py                       # every panel
    GALLERY_PANEL=poincare python docs/gallery/make_gallery.py   # one panel

Each panel runs in its own process and prints its wall time. The wall panel
needs VMEX (pip install '.[vmex]'); the hero panel needs pyvista.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parents[1] / "examples" / "input_files"
COILS_JSON = INPUTS / "ESSOS_biot_savart_LandremanPaulQA.json"
WOUT = INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
PANEL = os.environ.get("GALLERY_PANEL")

# Okabe-Ito colours, safe for the common colour-vision deficiencies.
BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, YELLOW = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442")
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "savefig.facecolor": "white",
                     "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name, quality=82):
    """Save a figure as WebP through a PNG buffer, and print its size."""
    path = HERE / name
    png = path.with_suffix(".tmp.png")
    fig.savefig(png, dpi=fig.dpi)
    plt.close(fig)
    Image.open(png).convert("RGB").save(path, quality=quality, method=6)
    png.unlink()
    print(f"wrote {path.name}, {path.stat().st_size / 1e3:.0f} kB")


def save_movie(frames, name, ms_per_frame, quality=45):
    """Save RGB frames as an animated WebP that loops."""
    path = HERE / name
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms_per_frame,
                   loop=0, quality=quality, method=6)
    print(f"wrote {path.name}, {len(frames)} frames, {path.stat().st_size / 1e3:.0f} kB")


def frame(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def section_points(xyz, phi0, nfp):
    """R, Z where a Cartesian trajectory crosses the toroidal angle phi0 (mod one field period)."""
    period = 2 * np.pi / nfp
    phi = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
    k = np.floor((phi - phi0) / period)
    i = np.flatnonzero(np.diff(k) != 0)
    target = phi0 + period * np.maximum(k[i], k[i + 1])
    w = ((target - phi[i]) / (phi[i + 1] - phi[i]))[:, None]
    p = xyz[i] * (1 - w) + xyz[i + 1] * w
    return np.hypot(p[:, 0], p[:, 1]), p[:, 2]


def lcfs_section(vmec_or_surface, iphi):
    g = np.asarray(vmec_or_surface.gamma)[iphi]
    g = np.vstack([g, g[:1]])
    return np.hypot(g[:, 0], g[:, 1]), g[:, 2]


def poincare():
    """Field lines of the QA coils at the start and the middle of a field period."""
    from essos.coils import Coils
    from essos.dynamics import Tracing
    from essos.fields import BiotSavart

    coils = Coils.from_json(str(COILS_JSON))
    field = BiotSavart(coils)
    R0 = np.linspace(1.215, 1.42, 14)
    seeds = jnp.array([R0, 0 * R0, 0 * R0]).T
    t0 = time.perf_counter()
    trace = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=seeds,
                    maxtime=8000, times_to_trace=60000, atol=1e-9, rtol=1e-9, progress=False)
    xyz = np.asarray(trace.trajectories_xyz)
    print(f"poincare: traced {len(R0)} field lines in {time.perf_counter() - t0:.1f} s")
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(R0)))
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9), dpi=110, sharey=True)
    for ax, phi0, title in zip(axes, (0.0, np.pi / 2), (r"$\phi = 0$", r"$\phi = \pi/2$ (half period)")):
        for line, c in zip(xyz, colors):
            R, Z = section_points(line, phi0, coils.nfp)
            ax.scatter(R, Z, s=0.4, color=c, lw=0, rasterized=True)
        ax.set_aspect("equal")
        ax.set_xlabel("R [m]")
        ax.set_title(title)
    axes[0].set_ylabel("Z [m]")
    fig.suptitle(f"Field lines of the Landreman-Paul QA coils, {len(R0)} starts, 8 km each", y=0.98)
    fig.tight_layout()
    save(fig, "poincare.webp")


def orbits():
    """A passing and a trapped 3.5 MeV alpha in the QA equilibrium at reactor size."""
    from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, FUSION_ALPHA_PARTICLE_ENERGY
    from essos.dynamics import Particles, Tracing
    from essos.fields import Vmec

    vmec = Vmec(str(WOUT))
    start = jnp.array([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]])  # s, theta, phi
    pitch = jnp.array([0.9, 0.15])                         # v_parallel / v
    particles = Particles(initial_xyz=start, mass=ALPHA_PARTICLE_MASS, charge=ALPHA_PARTICLE_CHARGE,
                          energy=FUSION_ALPHA_PARTICLE_ENERGY, field=vmec, initial_vparallel_over_v=pitch)
    t0 = time.perf_counter()
    trace = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles,
                    maxtime=2e-4, times_to_trace=4000, atol=1e-9, rtol=1e-9, progress=False)
    s, theta, _, vpar = np.moveaxis(np.asarray(trace.trajectories), -1, 0)
    xyz = np.asarray(trace.trajectories_xyz)
    t = np.asarray(trace.times) * 1e3
    v = float(np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / ALPHA_PARTICLE_MASS))
    print(f"orbits: traced 2 alphas for 0.2 ms in {time.perf_counter() - t0:.1f} s")

    fig = plt.figure(figsize=(9.6, 3.6), dpi=100)
    gs = fig.add_gridspec(1, 3, width_ratios=(1.25, 1.0, 1.25), wspace=0.35)
    ax = fig.add_subplot(gs[0])
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color="0.6", lw=0.8)
    for k, (label, c) in enumerate((("passing", BLUE), ("trapped", VERMILION))):
        r = np.sqrt(s[k])
        ax.plot(r * np.cos(theta[k]), r * np.sin(theta[k]), color=c, lw=0.6, label=label)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\sqrt{s}\,\cos\theta$")
    ax.set_ylabel(r"$\sqrt{s}\,\sin\theta$")
    ax.set_title("orbit in VMEC coordinates")
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    ax = fig.add_subplot(gs[1])
    for k, c in enumerate((BLUE, VERMILION)):
        ax.plot(np.hypot(xyz[k, :, 0], xyz[k, :, 1]), xyz[k, :, 2], color=c, lw=0.4)
    ax.set_aspect("equal")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title("R, Z over all toroidal angles")

    ax = fig.add_subplot(gs[2])
    for k, c in enumerate((BLUE, VERMILION)):
        ax.plot(t, vpar[k] / v, color=c, lw=0.8)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("time [ms]")
    ax.set_ylabel(r"$v_\parallel / v$")
    ax.set_title("parallel velocity")
    fig.suptitle("Guiding centres of two 3.5 MeV alphas from s = 0.3, QA equilibrium at R = 10 m", y=1.0)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.15, top=0.84)
    save(fig, "orbits.webp")


def dipoles():
    """Two point dipoles outside the QA coils break the outer flux surfaces into islands."""
    from essos.coils import Coils
    from essos.dynamics import Tracing
    from essos.fields import BiotSavart, CombinedField, PointDipoleField

    coils = BiotSavart(Coils.from_json(str(COILS_JSON)))
    positions = np.array([[1.58, 0.0, 0.2], [1.75, 0.0, -0.1]])     # the field-line example's dipoles
    moments = np.array([[0.0, 200.0, 3000.0], [0.0, -100.0, 1600.0]])  # A m^2
    combined = CombinedField(coils, PointDipoleField(positions, moments))
    R0 = np.linspace(1.215, 1.40, 12)
    seeds = jnp.array([R0, 0 * R0, 0 * R0]).T
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9), dpi=110, sharey=True)
    t0 = time.perf_counter()
    for ax, (name, field) in zip(axes, (("coils", coils), ("coils and two dipoles", combined))):
        trace = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=seeds,
                        maxtime=6000, times_to_trace=40000, atol=1e-9, rtol=1e-9, progress=False)
        xyz = np.asarray(trace.trajectories_xyz)
        for line, c in zip(xyz, plt.cm.viridis(np.linspace(0, 0.92, len(R0)))):
            R, Z = section_points(line, 0.0, 2)
            ax.scatter(R, Z, s=0.4, color=c, lw=0, rasterized=True)
        ax.set_aspect("equal")
        ax.set_xlabel("R [m]")
        ax.set_title(name + r", $\phi = 0$")
    axes[1].scatter(np.hypot(positions[:, 0], positions[:, 1]), positions[:, 2], marker="^", s=40,
                    color=VERMILION, clip_on=False, zorder=3)
    axes[1].annotate("dipoles", (1.58, 0.2), xytext=(8, 8), textcoords="offset points", color=VERMILION)
    axes[0].set_ylabel("Z [m]")
    print(f"dipoles: traced {2 * len(R0)} field lines in {time.perf_counter() - t0:.1f} s")
    fig.tight_layout()
    save(fig, "dipoles.webp")


def cross_code():
    """Alpha losses and wall times of five codes, from the CPU comparison recorded in docs/reference/validation.md."""
    # 256 collisionless 3.5 MeV alphas per equilibrium, Apple M4, 8 cores per code; DESC ran 32 alphas.
    codes = ("ESSOS", "SIMPLE", "FIRM3D", "SIMSOPT", "DESC")
    cases = ("QA", "ARIES-CS", "W7-X")
    lost = {"QA": (7.0, 7.0, 7.4, 8.2, 6.2), "ARIES-CS": (22.7, 23.4, 21.5, 23.8, 34.4),
            "W7-X": (25.8, 27.3, 27.0, 28.9, 40.6)}  # percent lost
    error = {"QA": (1.6, 1.6, 1.6, 1.7, 4.3), "ARIES-CS": (2.6, 2.6, 2.6, 2.7, 8.4),
             "W7-X": (2.7, 2.8, 2.8, 2.8, 8.7)}  # binomial standard error, percent
    seconds = {"QA": (19, 17, 48, 17, 3859), "ARIES-CS": (36, 24, 146, 64, 23150),
               "W7-X": (26, 191, 191, 111, 21807)}
    colors = (BLUE, ORANGE, GREEN, PURPLE, VERMILION)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=110)
    y = np.arange(len(cases))
    for k, (code, c) in enumerate(zip(codes, colors)):
        off = (k - 2) * 0.13
        axes[0].errorbar([lost[e][k] for e in cases], y + off, xerr=[error[e][k] for e in cases], color=c,
                         fmt="o" if code != "DESC" else "s", ms=4.5, lw=1, label=code)
        axes[1].scatter([seconds[e][k] for e in cases], y + off, color=c, s=22,
                        marker="o" if code != "DESC" else "s")
    for ax in axes:
        ax.set_yticks(y, cases)
        ax.invert_yaxis()
        ax.grid(axis="x", color="0.9")
    axes[0].set_xlabel("alphas lost in 10 ms [%], with standard error")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("wall time [s], 8 CPU cores")
    axes[0].legend(fontsize=8, frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0.0, 1.02))
    axes[1].set_title("DESC traced 32 alphas, the others 256", fontsize=8, loc="right")
    fig.suptitle("256 collisionless 3.5 MeV alphas per equilibrium, five codes", y=0.99)
    fig.tight_layout()
    save(fig, "cross_code.webp")


def draw_coils_and_surface(ax, coils, surface, bn, vmax, title):
    """Coils as lines and the boundary coloured by B.n/|B| on one 3D axis."""
    g = np.asarray(surface.gamma)
    g = np.concatenate([g, g[:, :1]], axis=1)
    bn = np.concatenate([bn, bn[:, :1]], axis=1)
    colors = plt.cm.PuOr_r(0.5 + 0.5 * np.clip(bn / vmax, -1, 1))
    ax.plot_surface(g[..., 0], g[..., 1], g[..., 2], facecolors=colors, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)
    for curve in np.asarray(coils.gamma):
        curve = np.vstack([curve, curve[:1]])
        ax.plot(*curve.T, color="0.25", lw=1.6)
    ax.set(xlim=(-16, 16), ylim=(-16, 16), zlim=(-8, 8))
    ax.set_box_aspect((1, 1, 0.5), zoom=1.6)
    ax.view_init(elev=32, azim=-55)
    ax.set_axis_off()
    ax.set_title(title, y=0.92)


def coils():
    """Coil optimization for the QA boundary: a movie of the iterations, and the final coils to ParaView and a render."""
    import tempfile

    from scipy.optimize import minimize

    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart
    from essos.losses import custom_loss
    from essos.surfaces import BdotN_over_B, SurfaceRZFourier

    # The README coil-optimization snippet, recording every iterate.
    surface = SurfaceRZFourier.from_wout_file(str(WOUT), s=1, ntheta=30, nphi=30, range_torus="half period")
    coils = Coils(curves=CreateEquallySpacedCurves(3, 3, 10.0, 5.6, n_segments=45, nfp=2, stellsym=True),
                  currents=[1.0] * 3)
    L = (custom_loss(lambda field, surface: abs(BdotN_over_B(surface, field)).sum(), "field", surface=surface)
         + custom_loss(lambda field: (field.coils.length - 32.0).clip(0).mean(), "field")
         + custom_loss(lambda field: (field.coils.curvature - 0.4).clip(0).mean(), "field"))
    L.dependencies = {"field": BiotSavart(coils)}
    iterates = [np.asarray(L.starting_dofs)]
    t0 = time.perf_counter()
    result = minimize(L.value_and_grad, L.starting_dofs, jac=True, method="L-BFGS-B", options={"maxfun": 400},
                      callback=lambda x: iterates.append(np.array(x)))
    print(f"coils: {result.nfev} evaluations, {len(iterates) - 1} iterations in {time.perf_counter() - t0:.1f} s")
    losses = np.array([float(L(x)) for x in iterates])
    print(f"coils: loss {losses[0]:.4g} -> {losses[-1]:.4g}")

    full = SurfaceRZFourier.from_wout_file(str(WOUT), s=1, ntheta=36, nphi=96, range_torus="full torus")
    picks = np.unique(np.round(np.geomspace(1, len(iterates), 30)).astype(int) - 1)
    frames = []
    for k in list(picks) + [picks[-1]] * 8:  # hold the last frame
        coils_k = L.dofs_to_pytree(jnp.asarray(iterates[k]))["field"].coils
        bn = np.asarray(BdotN_over_B(full, BiotSavart(coils_k)))
        fig = plt.figure(figsize=(6.8, 3.1), dpi=90)
        gs = fig.add_gridspec(1, 2, width_ratios=(1.8, 1.0))
        ax3d = fig.add_subplot(gs[0], projection="3d")
        draw_coils_and_surface(ax3d, coils_k, full, bn, 0.1, f"iteration {k}, max |B.n|/|B| = {np.abs(bn).max():.3f}")
        bar = fig.colorbar(plt.cm.ScalarMappable(matplotlib.colors.Normalize(-0.1, 0.1), cmap="PuOr_r"), ax=ax3d,
                           shrink=0.55, pad=0.0, ticks=[-0.1, 0, 0.1])
        bar.ax.set_title("B.n/|B|", fontsize=8)
        ax = fig.add_subplot(gs[1])
        it = np.arange(1, len(losses) + 1)
        ax.loglog(it, losses, color="0.7", lw=1)
        ax.loglog(it[:k + 1], losses[:k + 1], color=BLUE, lw=1.8)
        ax.plot(k + 1, losses[k], "o", color=VERMILION, ms=5)
        ax.set_xlabel("L-BFGS-B iteration + 1")
        ax.set_ylabel("loss")
        ax.set_title("normal field, length, curvature", fontsize=9)
        fig.subplots_adjust(left=0.0, right=0.97, bottom=0.15, top=0.88, wspace=0.32)
        frames.append(frame(fig))
        plt.close(fig)
    save_movie(frames, "coil_optimization.webp", 150, quality=30)

    # The final coils and boundary as ParaView files, rendered with pyvista.
    import pyvista as pv

    final = L.dofs_to_pytree(jnp.asarray(iterates[-1]))["field"].coils
    with tempfile.TemporaryDirectory() as tmp:
        final.to_vtk(f"{tmp}/coils")                                # coils.vtu
        full.to_vtk(f"{tmp}/surface", field=BiotSavart(final))     # surface.vts, with B_dot_n_over_B
        coil_mesh = pv.read(f"{tmp}/coils.vtu")
        surf_mesh = pv.read(f"{tmp}/surface.vts")
    pv.OFF_SCREEN = True
    plotter = pv.Plotter(off_screen=True, window_size=(1400, 700))
    plotter.set_background("white")
    plotter.add_mesh(surf_mesh, scalars="B_dot_n_over_B", cmap="PuOr_r", clim=(-0.04, 0.04),
                     smooth_shading=True, scalar_bar_args=dict(title="B.n/|B|", color="black", vertical=True,
                                                                position_x=0.88, position_y=0.2, height=0.6,
                                                                title_font_size=22, label_font_size=18, fmt="%.2f"))
    plotter.add_mesh(coil_mesh.extract_geometry().tube(radius=0.25), color="#B0B0B0", smooth_shading=True)
    plotter.camera_position = [(26, -30, 22), (0, 0, -1), (0, 0, 1)]
    plotter.camera.zoom(1.0)
    image = Image.fromarray(plotter.screenshot(return_img=True)).convert("RGB")
    plotter.close()
    image.thumbnail((1000, 1000))
    image.save(HERE / "paraview_coils.webp", quality=80, method=6)
    print(f"wrote paraview_coils.webp, {(HERE / 'paraview_coils.webp').stat().st_size / 1e3:.0f} kB")


def particle_movie():
    """Thirty-two 3.5 MeV alphas in the QA equilibrium; lost orbits turn vermilion when they leave s = 1."""
    from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, FUSION_ALPHA_PARTICLE_ENERGY
    from essos.dynamics import Particles, Tracing
    from essos.fields import Vmec
    from essos.surfaces import SurfaceRZFourier

    vmec = Vmec(str(WOUT))
    n = 32
    rng = np.random.default_rng(1)
    start = jnp.array(np.stack([np.full(n, 0.5), rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)], 1))
    particles = Particles(initial_xyz=start, mass=ALPHA_PARTICLE_MASS, charge=ALPHA_PARTICLE_CHARGE,
                          energy=FUSION_ALPHA_PARTICLE_ENERGY, field=vmec,
                          initial_vparallel_over_v=jnp.array(rng.uniform(-1, 1, n)))
    t0 = time.perf_counter()
    trace = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles,
                    maxtime=1e-4, times_to_trace=400, atol=1e-8, rtol=1e-8, progress=False)
    xyz = np.asarray(trace.trajectories_xyz)
    s = np.asarray(trace.trajectories)[..., 0]
    t = np.asarray(trace.times) * 1e6
    lost_at = np.array([np.argmax(si >= 1) if np.any(si >= 1) else len(si) for si in s])
    print(f"particle movie: traced {n} alphas for 0.1 ms in {time.perf_counter() - t0:.1f} s, "
          f"{int((lost_at < len(t)).sum())} lost")

    lcfs = SurfaceRZFourier.from_wout_file(str(WOUT), s=1, ntheta=24, nphi=72)
    g = np.asarray(lcfs.gamma)
    g = np.concatenate([g, g[:, :1]], axis=1)
    frames, tail = [], 10
    for i in list(range(4, len(t), 8)) + [len(t) - 1] * 6:
        fig = plt.figure(figsize=(5.4, 3.4), dpi=90)
        ax = fig.add_subplot(projection="3d")
        ax.plot_surface(g[..., 0], g[..., 1], g[..., 2], color="0.55", alpha=0.25, linewidth=0, shade=False)
        for k in range(n):
            j = min(i, lost_at[k])
            seg = xyz[k, max(0, j - tail):j + 1]
            lost = lost_at[k] <= i
            ax.plot(*seg.T, color=VERMILION if lost else BLUE, lw=2.2 if lost else 1.2)
            ax.plot(*xyz[k, j], "o", color=VERMILION if lost else BLUE, ms=6 if lost else 4.5)
        ax.set(xlim=(-14, 14), ylim=(-14, 14), zlim=(-7, 7))
        ax.set_box_aspect((1, 1, 0.5), zoom=1.5)
        ax.view_init(elev=35, azim=-60 + 0.25 * i)
        ax.set_axis_off()
        lost_now = int((lost_at <= i).sum())
        ax.set_title(f"t = {t[i]:5.1f} $\\mu$s, {lost_now} of {n} lost", y=0.95)
        fig.subplots_adjust(0, 0, 1, 1)
        frames.append(frame(fig))
        plt.close(fig)
    save_movie(frames, "particle_movie.webp", 100)


def wall():
    """Protons from a VMEX free-boundary equilibrium of the QA coils, across the LCFS, to a wall 3 cm out."""
    import dataclasses

    import jax
    import vmex

    from essos.coils import Coils
    from essos.constants import ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
    from essos.dynamics import Particles, Tracing
    from essos.surfaces import SurfaceRZFourier

    n, energy_eV, gap = 128, 3e3, 0.03
    t0 = time.perf_counter()
    coils = Coils.from_json(str(COILS_JSON))
    grid = vmex.MgridField.from_coils(coils, rmin=0.45, rmax=1.55, zmin=-0.6, zmax=0.6, ir=96, jz=96, kp=32)
    inp = vmex.VmecInput.from_file(str(INPUTS / "input.LandremanPaul2021_QA_reactorScale_lowres"))
    inp = dataclasses.replace(inp, rbc=inp.rbc / 10.127, zbs=inp.zbs / 10.127, ns_array=[16], niter_array=[4000],
                              ftol_array=[1e-10], lfreeb=True, mgrid_file="essos_coils(direct)", nzeta=16,
                              nvacskip=6, phiedge=-0.025)
    res = vmex.solve_free_boundary_multigrid(inp, external_field=grid, raise_on_max_iterations=False)
    wout = vmex.wout_from_state(inp=inp, state=res.state, fsqr=float(res.fsqr), fsqz=float(res.fsqz),
                                fsql=float(res.fsql), niter=int(res.iterations), converged=bool(res.converged),
                                vacuum_output=res.vacuum)
    vmec = vmex.essos_vmec_field(wout)
    outside = vmex.VmecExtender.from_wout(wout, external_field=dataclasses.replace(grid, order=3), plasma="vacuum")
    lcfs = SurfaceRZFourier.from_vmec(vmec, ntheta=64, nphi=128)
    wall_surface = SurfaceRZFourier.from_vmec(vmec, ntheta=64, nphi=128, offset=gap)
    print(f"wall: VMEX free-boundary solve in {time.perf_counter() - t0:.1f} s")

    ks, kt, kp, kv = jax.random.split(jax.random.key(0), 4)
    seeds = jnp.stack([jax.random.uniform(ks, (n,), minval=0.5, maxval=0.95),
                       jax.random.uniform(kt, (n,), maxval=2 * jnp.pi),
                       jax.random.uniform(kp, (n,), maxval=2 * jnp.pi)], axis=1)
    particles = Particles(initial_xyz=seeds, mass=PROTON_MASS, charge=ELEMENTARY_CHARGE, energy=energy_eV * ONE_EV,
                          initial_vparallel_over_v=jax.random.uniform(kv, (n,), minval=-1, maxval=1))
    t0 = time.perf_counter()
    trace = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles, maxtime=4e-5, timestep=1e-9,
                    times_to_trace=2000, atol=1e-8, rtol=1e-8, exterior_field=outside, wall=wall_surface,
                    progress=False)
    crossed = np.isfinite(np.asarray(trace.lcfs_times))
    struck = np.asarray(trace.wall_hits)
    fates = {"stay inside": (~crossed, BLUE),
             "cross the LCFS and return": (crossed & ~struck & (np.asarray(trace.returns) > 0), ORANGE),
             "strike the wall": (struck, VERMILION)}
    print(f"wall: traced {n} protons for 40 us in {time.perf_counter() - t0:.1f} s;",
          {k: int(m.sum()) for k, (m, _) in fates.items()})

    xyz = np.asarray(trace.trajectories_xyz)
    hits = np.asarray(trace.wall_positions)[struck]
    fig = plt.figure(figsize=(9.6, 3.7), dpi=100)
    gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 2.1), wspace=0.25)

    ax = fig.add_subplot(gs[0])
    for surface, style, label in ((lcfs, "-", "LCFS"), (wall_surface, "--", f"wall, {gap * 100:.0f} cm out")):
        ax.plot(*lcfs_section(surface, 0), "k" + style, lw=1, label=label)
    period = 2 * np.pi / vmec.nfp
    phi = np.arctan2(xyz[..., 1], xyz[..., 0])
    near = np.abs(np.mod(phi + period / 2, period) - period / 2) < 0.03
    R, Z = np.hypot(xyz[..., 0], xyz[..., 1]), xyz[..., 2]
    for label, (mask, c) in fates.items():
        sel = near & mask[:, None]
        ax.scatter(R[sel], Z[sel], s=1.2, color=c, lw=0, label=f"{label} ({mask.sum()})", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title(r"orbit points near $\phi = 0$")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=5, markerscale=5,
               frameon=False)

    # Where on the wall: toroidal angle, and the poloidal angle about the centre of the wall's section.
    wg = np.asarray(wall_surface.gamma)
    wall_phi = np.arctan2(wg[:, 0, 1], wg[:, 0, 0])
    centre_R = np.hypot(wg[..., 0], wg[..., 1]).mean(1)
    centre_Z = wg[..., 2].mean(1)
    hit_phi = np.arctan2(hits[:, 1], hits[:, 0])
    j = np.argmin(np.abs(np.angle(np.exp(1j * (hit_phi[:, None] - wall_phi[None])))), axis=1)
    hit_theta = np.arctan2(hits[:, 2] - centre_Z[j], np.hypot(hits[:, 0], hits[:, 1]) - centre_R[j])
    ax = fig.add_subplot(gs[1])
    ax.scatter(np.degrees(np.mod(hit_phi, 2 * np.pi)), np.degrees(hit_theta), s=16, color=VERMILION,
               edgecolor="k", lw=0.3)
    ax.set_xlim(0, 360)
    ax.set_ylim(-180, 180)
    ax.set_xticks(np.arange(0, 361, 90))
    ax.set_yticks(np.arange(-180, 181, 90))
    ax.axvline(180, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel("toroidal angle of the strike [deg]")
    ax.set_ylabel("poloidal angle on the wall [deg]\n(0 outboard, 90 top)")
    ax.set_title(f"where the {len(hits)} strikes land on the wall (two field periods of 180 deg)")
    fig.suptitle(f"{n} protons, {energy_eV / 1e3:.0f} keV, 40 $\\mu$s, from s = 0.5 to 0.95 of a VMEX free-boundary QA",
                 y=0.99)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.25, top=0.86)
    save(fig, "wall.webp")


PANELS = {"poincare": poincare, "orbits": orbits, "dipoles": dipoles, "cross_code": cross_code,
          "coils": coils, "particle_movie": particle_movie,
          "wall": wall}

if PANEL:
    start = time.perf_counter()
    PANELS[PANEL]()
    print(f"{PANEL}: {time.perf_counter() - start:.0f} s")
else:
    for name in PANELS:
        subprocess.run([sys.executable, __file__], check=True, env=dict(os.environ, GALLERY_PANEL=name))
