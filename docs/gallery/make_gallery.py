"""Make every README and documentation figure in docs/gallery, in one style.

    python docs/gallery/make_gallery.py                        # every panel
    GALLERY_PANEL=poincare python docs/gallery/make_gallery.py    # one panel

Each panel reruns its calculation in its own process and prints its wall time.
The wall panel needs VMEX (pip install '.[vmex]'); the coils panel needs pyvista. The cross_code
panel runs only on request and needs SIMPLE, FIRM3D and SIMSOPT (see its docstring).
"""

import os
import shutil
import subprocess
import sys
import tempfile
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
DOCS = HERE.parent  # the figures of the docs pages
PANEL = os.environ.get("GALLERY_PANEL")

# One style for every panel. Okabe-Ito colours are safe for the common colour-vision deficiencies.
BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"
SEQUENTIAL, DIVERGING = "viridis", "PuOr_r"
WIDTH = 8.8  # inches at 100 dpi: the 880 px of a README column
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "lines.linewidth": 1.2, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.prop_cycle": matplotlib.cycler(color=[BLUE, VERMILION, GREEN, ORANGE, PURPLE, SKY]),
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "figure.dpi": 100, "mathtext.fontset": "dejavusans"})


def save(fig, name, quality=85):
    """Save a figure as WebP, or as a 256-colour PNG for a .png name, and print its size."""
    path = HERE / name
    png = path.with_suffix(".tmp.png")
    fig.savefig(png, dpi=fig.dpi)
    plt.close(fig)
    image = Image.open(png).convert("RGB")
    if path.suffix == ".png":
        image.quantize(256, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)
    else:
        image.save(path, quality=quality, method=6)
    png.unlink()
    print(f"wrote {path.name}, {path.stat().st_size / 1e3:.0f} kB")


def save_movie(frames, name, ms_per_frame, quality):
    """Save RGB frames as a looping animated WebP."""
    path = HERE / name
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms_per_frame,
                   loop=0, quality=quality, method=6)
    print(f"wrote {path.name}, {len(frames)} frames, {path.stat().st_size / 1e3:.0f} kB")


def frame(fig):
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return image


def label(ax, text):
    """A short label above the top-left corner of a panel."""
    ax.text(0.0, 1.02, text, transform=ax.transAxes, ha="left", va="bottom")


def run_case(case_text, name, wout=WOUT):
    """Run a case file with the essos command line in a temporary folder; return the folder."""
    from essos.__main__ import main

    folder = Path(tempfile.mkdtemp())
    shutil.copy(wout, folder)
    (folder / f"{name}.toml").write_text(case_text)
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        assert main([f"{name}.toml"]) == 0
    finally:
        os.chdir(cwd)
    return folder


def section_points(xyz, phi0, nfp):
    """R, Z where a Cartesian trajectory crosses the toroidal angle phi0, modulo one field period."""
    period = 2 * np.pi / nfp
    phi = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
    k = np.floor((phi - phi0) / period)
    i = np.flatnonzero(np.diff(k) != 0)
    target = phi0 + period * np.maximum(k[i], k[i + 1])
    w = ((target - phi[i]) / (phi[i + 1] - phi[i]))[:, None]
    p = xyz[i] * (1 - w) + xyz[i + 1] * w
    return np.hypot(p[:, 0], p[:, 1]), p[:, 2]


def closed_section(surface, iphi):
    g = np.asarray(surface.gamma)[iphi]
    g = np.vstack([g, g[:1]])
    return np.hypot(g[:, 0], g[:, 1]), g[:, 2]


def draw_coils_and_surface(ax, coils, surface, bn, vmax):
    """Coils as dark lines over the boundary coloured by B.n/|B|, on a 3D axis."""
    g = np.asarray(surface.gamma)
    g = np.concatenate([g, g[:, :1]], axis=1)
    bn = np.concatenate([bn, bn[:, :1]], axis=1)
    colors = plt.get_cmap(DIVERGING)(0.5 + 0.5 * np.clip(bn / vmax, -1, 1))
    ax.plot_surface(g[..., 0], g[..., 1], g[..., 2], facecolors=colors, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)
    for curve in np.asarray(coils.gamma):
        ax.plot(*np.vstack([curve, curve[:1]]).T, color="0.2", lw=1.4)
    ax.set(xlim=(-16, 16), ylim=(-16, 16), zlim=(-8, 8))
    ax.set_box_aspect((1, 1, 0.5), zoom=1.3)
    ax.view_init(elev=32, azim=-55)
    ax.set_axis_off()


def coils():
    """The command-line coil case, written as ParaView files and rendered with pyvista."""
    import json

    import pyvista as pv

    case = (INPUTS / "optimize_coils_2_distances.toml").read_text() + "\n[output]\nvtk = true\nfigures = false\n"
    t0 = time.perf_counter()
    folder = run_case(case, "coils")
    summary = json.loads((folder / "coils_summary.json").read_text())["optimize"]
    print(f"coils: essos optimize_coils_2_distances.toml in {time.perf_counter() - t0:.0f} s, mean |B.n|/|B| "
          f"{summary['mean_abs_B_dot_n_over_B']:.2e}, max {summary['max_abs_B_dot_n_over_B']:.2e}")
    boundary = pv.read(folder / "coils_boundary.vts")
    lines = pv.read(folder / "coils_coils.vtu").extract_geometry()
    wires = pv.merge([pv.Spline(np.vstack([c.points, c.points[:1]]), 400).tube(radius=0.25)  # closed coils
                      for c in (lines.extract_cells(i) for i in range(lines.n_cells))])
    shutil.rmtree(folder)
    vmax = 0.01
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    plotter.set_background("white")
    plotter.add_mesh(boundary, scalars="B_dot_n_over_B", cmap=DIVERGING, clim=(-vmax, vmax),
                     smooth_shading=True, show_scalar_bar=False)
    plotter.add_mesh(wires, color="#8C8C8C", smooth_shading=True)
    plotter.camera_position = [(27, -31, 22), (0, 0, -1), (0, 0, 1)]
    plotter.camera.zoom(0.8)
    image = plotter.screenshot(return_img=True)
    plotter.close()
    rows, cols = np.flatnonzero((image < 250).any(-1).any(1)), np.flatnonzero((image < 250).any(-1).any(0))
    image = image[max(rows[0] - 10, 0):rows[-1] + 10, max(cols[0] - 10, 0):cols[-1] + 10]  # crop the margins
    fig = plt.figure(figsize=(WIDTH, WIDTH * 0.86 * image.shape[0] / image.shape[1]))
    ax = fig.add_axes((0.0, 0.0, 0.86, 1.0))
    ax.imshow(image)
    ax.set_axis_off()
    cax = fig.add_axes((0.87, 0.25, 0.015, 0.5))
    bar = fig.colorbar(plt.cm.ScalarMappable(matplotlib.colors.Normalize(-vmax, vmax), cmap=DIVERGING), cax=cax,
                       ticks=[-vmax, 0, vmax])
    bar.set_label(r"$\mathbf{B}\cdot\mathbf{n}/|\mathbf{B}|$")
    save(fig, "coils.webp")


def command_line_trace():
    """Alphas from s = 0.5 of the QA equilibrium for 10 ms with the essos command line, summarized like vmex --trace."""
    from essos.fields import Vmec

    n, case = 192, """[field]
wout = "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"

[trace]
s = 0.5
particles = 192
time_s = 1e-2

[output]
figures = false
"""
    t0 = time.perf_counter()
    folder = run_case(case, "alphas")
    d = dict(np.load(folder / "alphas_trace.npz"))
    shutil.rmtree(folder)
    print(f"command line trace: {n} alphas for 10 ms in {time.perf_counter() - t0:.0f} s")
    t, lost_t, pitch = d["times"], d["lost_times"], d["pitch"]
    lost = lost_t >= 0
    end = d["end_state"]
    nfp = Vmec(str(WOUT)).nfp
    print(f"command line trace: {lost.sum()} lost, loss fraction {d['loss_fractions'][-1]:.4f}")

    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 5.0))
    ax = axes[0, 0]
    grid = np.geomspace(1e-6, t[-1], 400)
    f = (lost_t[lost, None] <= grid).sum(0) / n
    err = np.sqrt(f * (1 - f) / n)
    ax.fill_between(grid, 100 * (f - err), 100 * (f + err), color=SKY, alpha=0.35, lw=0, step="post",
                    label="standard error")
    ax.step(grid, 100 * f, color=BLUE, where="post", label="lost")
    ax.set_xscale("log")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("alphas lost [%]")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    zeta = np.mod(end[lost, 2], 2 * np.pi / nfp)
    theta = np.mod(end[lost, 1], 2 * np.pi)
    ax.scatter(zeta, theta, s=14, color=VERMILION, edgecolor="none")
    ax.set_xlim(0, 2 * np.pi / nfp)
    ax.set_ylim(0, 2 * np.pi)
    ax.set_xlabel(r"toroidal angle $\phi$, one period [rad]")
    ax.set_ylabel(r"poloidal angle $\theta$ [rad]")
    label(ax, "where losses leave s = 1")

    ax = axes[0, 2]
    bins = np.linspace(-1, 1, 21)
    ax.hist(pitch[~lost], bins, density=True, histtype="step", color=BLUE, lw=1.4, label="confined")
    ax.hist(pitch[lost], bins, density=True, histtype="step", color=VERMILION, lw=1.4, label="lost")
    ax.set_xlabel(r"birth pitch $v_\parallel/v$")
    ax.set_ylabel("density")
    ax.legend(loc="upper left")

    ax = axes[1, 0]
    s = d["trajectories"][..., 0]
    for k in np.flatnonzero(~lost)[:4]:
        ax.plot(t * 1e3, s[k], color=BLUE, lw=0.8)
    late = np.flatnonzero(lost & (lost_t > 1e-3))[:4]
    for k in late:
        ax.plot(t * 1e3, s[k], color=VERMILION, lw=0.8)
    ax.axhline(1, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("normalized flux s")
    ax.plot([], [], color=BLUE, label="confined")
    ax.plot([], [], color=VERMILION, label="lost")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.1)

    ax = axes[1, 1]
    ax.hist(lost_t[lost], np.geomspace(1e-6, t[-1], 21), color=VERMILION)
    ax.set_xscale("log")
    ax.set_xlabel("loss time [s]")
    ax.set_ylabel("lost alphas")

    ax = axes[1, 2]
    E = d["energy_eV"]
    error = np.abs(E / E[:, :1] - 1)
    error = np.where(np.isfinite(error), error, np.nan)
    ax.semilogy(t[1:] * 1e3, np.nanmax(error, axis=0)[1:], color=BLUE, label="largest")
    ax.semilogy(t[1:] * 1e3, np.nanmedian(error, axis=0)[1:], color=GREEN, label="median")
    ax.set_xlabel("time [ms]")
    ax.set_ylabel(r"energy error $|E/E_0 - 1|$")
    ax.legend(loc="lower right")
    fig.tight_layout(w_pad=1.5, h_pad=1.2)
    save(fig, "command_line_trace.webp")


def poincare():
    """Field lines of the QA coils at the start and the middle of a field period."""
    from essos.coils import Coils
    from essos.dynamics import Tracing
    from essos.fields import BiotSavart

    coils = Coils.from_json(str(COILS_JSON))
    R0 = np.linspace(1.215, 1.42, 14)
    t0 = time.perf_counter()
    trace = Tracing(field=BiotSavart(coils), model="FieldLineAdaptative",
                    initial_conditions=jnp.array([R0, 0 * R0, 0 * R0]).T,
                    maxtime=8000, times_to_trace=60000, atol=1e-9, rtol=1e-9, progress=False)
    xyz = np.asarray(trace.trajectories_xyz)
    print(f"poincare: {len(R0)} field lines of 8 km in {time.perf_counter() - t0:.0f} s")
    colors = plt.get_cmap(SEQUENTIAL)(np.linspace(0, 0.9, len(R0)))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6), gridspec_kw={"width_ratios": (0.55, 1.0)})
    for ax, phi0, text in zip(axes, (0.0, np.pi / 2), (r"$\phi = 0$", r"$\phi = \pi/2$")):
        for line, c in zip(xyz, colors):
            ax.scatter(*section_points(line, phi0, coils.nfp), s=0.3, color=c, lw=0, rasterized=True)
        ax.set_aspect("equal")
        ax.set_xlabel("R [m]")
        ax.set_ylabel("Z [m]")
        label(ax, text)
    fig.tight_layout()
    save(fig, "poincare.webp")


def orbits():
    """A passing and a trapped 3.5 MeV alpha in the QA equilibrium at reactor size."""
    from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, FUSION_ALPHA_PARTICLE_ENERGY
    from essos.dynamics import Particles, Tracing
    from essos.fields import Vmec

    vmec = Vmec(str(WOUT))
    particles = Particles(initial_xyz=jnp.array([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]]), mass=ALPHA_PARTICLE_MASS,
                          charge=ALPHA_PARTICLE_CHARGE, energy=FUSION_ALPHA_PARTICLE_ENERGY, field=vmec,
                          initial_vparallel_over_v=jnp.array([0.9, 0.15]))
    t0 = time.perf_counter()
    trace = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles,
                    maxtime=2e-4, times_to_trace=4000, atol=1e-9, rtol=1e-9, progress=False)
    s, theta, _, vpar = np.moveaxis(np.asarray(trace.trajectories), -1, 0)
    xyz = np.asarray(trace.trajectories_xyz)
    t = np.asarray(trace.times) * 1e3
    v = float(np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / ALPHA_PARTICLE_MASS))
    print(f"orbits: 2 alphas for 0.2 ms in {time.perf_counter() - t0:.0f} s")

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": (1.0, 0.8, 1.3)})
    th = np.linspace(0, 2 * np.pi, 200)
    axes[0].plot(np.cos(th), np.sin(th), color="0.6", lw=0.8)
    for k, (name, c) in enumerate((("passing", BLUE), ("trapped", VERMILION))):
        r = np.sqrt(s[k])
        axes[0].plot(r * np.cos(theta[k]), r * np.sin(theta[k]), color=c, lw=0.7, label=name)
        axes[1].plot(np.hypot(xyz[k, :, 0], xyz[k, :, 1]), xyz[k, :, 2], color=c, lw=0.4)
        axes[2].plot(t, vpar[k] / v, color=c)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel(r"$\sqrt{s}\,\cos\theta$")
    axes[0].set_ylabel(r"$\sqrt{s}\,\sin\theta$")
    axes[0].legend(loc="upper left", bbox_to_anchor=(-0.05, 1.08))
    axes[1].set_aspect("equal")
    axes[1].set_xlabel("R [m]")
    axes[1].set_ylabel("Z [m]")
    axes[2].axhline(0, color="0.6", lw=0.8)
    axes[2].set_xlabel("time [ms]")
    axes[2].set_ylabel(r"$v_\parallel / v$")
    fig.tight_layout(w_pad=2.0)
    save(fig, "orbits.webp")


def dipoles():
    """Field lines of the QA coils with two point dipoles; grey: the coils alone."""
    from essos.coils import Coils
    from essos.dynamics import Tracing
    from essos.fields import BiotSavart, CombinedField, PointDipoleField

    coils = BiotSavart(Coils.from_json(str(COILS_JSON)))
    positions = np.array([[1.58, 0.0, 0.2], [1.75, 0.0, -0.1]])        # the field-line example's dipoles [m]
    moments = np.array([[0.0, 200.0, 3000.0], [0.0, -100.0, 1600.0]])  # [A m^2]
    R0 = np.linspace(1.215, 1.40, 12)
    seeds = jnp.array([R0, 0 * R0, 0 * R0]).T
    fig, ax = plt.subplots(figsize=(WIDTH * 0.55, 3.8))
    t0 = time.perf_counter()
    for field, colors in ((coils, ["0.6"] * len(R0)),
                          (CombinedField(coils, PointDipoleField(positions, moments)),
                           plt.get_cmap(SEQUENTIAL)(np.linspace(0, 0.9, len(R0))))):
        trace = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=seeds,
                        maxtime=6000, times_to_trace=40000, atol=1e-9, rtol=1e-9, progress=False)
        for line, c in zip(np.asarray(trace.trajectories_xyz), colors):
            ax.scatter(*section_points(line, 0.0, 2), s=0.5, color=c, lw=0, rasterized=True)
    print(f"dipoles: {2 * len(R0)} field lines in {time.perf_counter() - t0:.0f} s")
    ax.scatter(np.hypot(positions[:, 0], positions[:, 1]), positions[:, 2], marker="^", s=36, color=VERMILION,
               zorder=3, label="point dipoles")
    ax.scatter([], [], s=12, color="0.6", label="coils alone")
    ax.set_aspect("equal")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.legend(loc="lower right", markerscale=1.2)
    label(ax, r"$\phi = 0$")
    fig.tight_layout()
    save(fig, "dipoles.webp")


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
    grid = vmex.MgridField.from_coils(Coils.from_json(str(COILS_JSON)), rmin=0.45, rmax=1.55, zmin=-0.6, zmax=0.6,
                                      ir=96, jz=96, kp=32)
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
    print(f"wall: VMEX free-boundary solve in {time.perf_counter() - t0:.0f} s")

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
    print(f"wall: {n} protons for 40 us in {time.perf_counter() - t0:.0f} s;",
          {k: int(m.sum()) for k, (m, _) in fates.items()})

    xyz = np.asarray(trace.trajectories_xyz)
    hits = np.asarray(trace.wall_positions)[struck]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5), gridspec_kw={"width_ratios": (0.42, 1.0)})
    ax = axes[0]
    ax.plot(*closed_section(lcfs, 0), color="k", lw=1, label="LCFS")
    ax.plot(*closed_section(wall_surface, 0), color="k", lw=1, ls="--", label="wall")
    period = 2 * np.pi / vmec.nfp
    phi = np.arctan2(xyz[..., 1], xyz[..., 0])
    near = np.abs(np.mod(phi + period / 2, period) - period / 2) < 0.03
    R, Z = np.hypot(xyz[..., 0], xyz[..., 1]), xyz[..., 2]
    for name, (mask, c) in fates.items():
        sel = near & mask[:, None]
        ax.scatter(R[sel], Z[sel], s=1.0, color=c, lw=0, label=f"{name} ({mask.sum()})", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    label(ax, r"$\phi \approx 0$")

    # Toroidal angle of each strike, and its poloidal angle about the centre of the wall's cross-section.
    wg = np.asarray(wall_surface.gamma)
    wall_phi = np.arctan2(wg[:, 0, 1], wg[:, 0, 0])
    centre_R = np.hypot(wg[..., 0], wg[..., 1]).mean(1)
    centre_Z = wg[..., 2].mean(1)
    hit_phi = np.arctan2(hits[:, 1], hits[:, 0])
    j = np.argmin(np.abs(np.angle(np.exp(1j * (hit_phi[:, None] - wall_phi[None])))), axis=1)
    hit_theta = np.arctan2(hits[:, 2] - centre_Z[j], np.hypot(hits[:, 0], hits[:, 1]) - centre_R[j])
    ax = axes[1]
    ax.scatter(np.degrees(np.mod(hit_phi, 2 * np.pi)), np.degrees(hit_theta), s=14, color=VERMILION,
               edgecolor="none")
    ax.set(xlim=(0, 360), ylim=(-180, 180), xticks=np.arange(0, 361, 90), yticks=np.arange(-180, 181, 90))
    ax.set_xlabel("toroidal angle of the strike [deg]")
    ax.set_ylabel("poloidal angle on the wall [deg]")
    label(ax, "0 deg outboard, 90 deg top")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, markerscale=6)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.0)
    save(fig, "wall.webp")


def coil_movie():
    """The README coil-optimization snippet, one frame per L-BFGS-B iterate."""
    from scipy.optimize import minimize

    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart
    from essos.losses import custom_loss
    from essos.surfaces import BdotN_over_B, SurfaceRZFourier

    surface = SurfaceRZFourier.from_wout_file(str(WOUT), s=1, ntheta=30, nphi=30, range_torus="half period")
    start = Coils(curves=CreateEquallySpacedCurves(3, 3, 10.0, 5.6, n_segments=45, nfp=2, stellsym=True),
                  currents=[1.0] * 3)
    L = (custom_loss(lambda field, surface: abs(BdotN_over_B(surface, field)).sum(), "field", surface=surface)
         + custom_loss(lambda field: (field.coils.length - 32.0).clip(0).mean(), "field")
         + custom_loss(lambda field: (field.coils.curvature - 0.4).clip(0).mean(), "field"))
    L.dependencies = {"field": BiotSavart(start)}
    iterates = [np.asarray(L.starting_dofs)]
    t0 = time.perf_counter()
    minimize(L.value_and_grad, L.starting_dofs, jac=True, method="L-BFGS-B", options={"maxfun": 400},
             callback=lambda x: iterates.append(np.array(x)))
    losses = np.array([float(L(x)) for x in iterates])
    print(f"coil movie: {len(iterates) - 1} iterations in {time.perf_counter() - t0:.1f} s, "
          f"loss {losses[0]:.4g} -> {losses[-1]:.4g}")

    full = SurfaceRZFourier.from_wout_file(str(WOUT), s=1, ntheta=48, nphi=128, range_torus="full torus")
    picks = np.unique(np.round(np.geomspace(1, len(iterates), 30)).astype(int) - 1)
    it = np.arange(1, len(losses) + 1)
    vmax, frames = 0.1, []
    for k in list(picks) + [picks[-1]] * 8:
        coils_k = L.dofs_to_pytree(jnp.asarray(iterates[k]))["field"].coils
        bn = np.asarray(BdotN_over_B(full, BiotSavart(coils_k)))
        fig = plt.figure(figsize=(6.8, 3.0), dpi=90)
        ax3d = fig.add_axes((0.0, 0.0, 0.52, 1.0), projection="3d")
        draw_coils_and_surface(ax3d, coils_k, full, bn, vmax)
        ax3d.text2D(0.03, 0.95, f"iteration {k}, max |B.n|/|B| = {np.abs(bn).max():.3f}", transform=ax3d.transAxes)
        cax = fig.add_axes((0.53, 0.25, 0.012, 0.5))
        bar = fig.colorbar(plt.cm.ScalarMappable(matplotlib.colors.Normalize(-vmax, vmax), cmap=DIVERGING),
                           cax=cax, ticks=[-vmax, 0, vmax])
        bar.set_label(r"$\mathbf{B}\cdot\mathbf{n}/|\mathbf{B}|$")
        ax = fig.add_axes((0.72, 0.17, 0.26, 0.75))
        ax.loglog(it, losses, color="0.8")
        ax.loglog(it[:k + 1], losses[:k + 1], color=BLUE)
        ax.plot(k + 1, losses[k], "o", color=VERMILION, ms=4)
        ax.set_xlabel("iteration + 1")
        ax.set_ylabel("loss")
        frames.append(frame(fig))
    save_movie(frames, "coil_optimization.webp", 150, quality=30)
    frames[-1].quantize(256, method=Image.Quantize.MEDIANCUT).save(DOCS / "readme_coil_optimization.png", optimize=True)
    print(f"wrote readme_coil_optimization.png, {(DOCS / 'readme_coil_optimization.png').stat().st_size / 1e3:.0f} kB")


def particle_movie():
    """Thirty-two 3.5 MeV alphas in the QA equilibrium; an orbit turns vermilion when it leaves s = 1."""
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
    print(f"particle movie: {n} alphas for 0.1 ms in {time.perf_counter() - t0:.0f} s, "
          f"{int((lost_at < len(t)).sum())} lost")

    g = np.asarray(SurfaceRZFourier.from_wout_file(str(WOUT), s=1, ntheta=24, nphi=72).gamma)
    g = np.concatenate([g, g[:, :1]], axis=1)
    frames, tail = [], 10
    for i in list(range(4, len(t), 8)) + [len(t) - 1] * 6:
        fig = plt.figure(figsize=(5.4, 3.4), dpi=90)
        ax = fig.add_axes((0, 0, 1, 1), projection="3d")
        ax.plot_surface(g[..., 0], g[..., 1], g[..., 2], color="0.55", alpha=0.25, linewidth=0, shade=False)
        for k in range(n):
            j = min(i, lost_at[k])
            gone = lost_at[k] <= i
            c = VERMILION if gone else BLUE
            ax.plot(*xyz[k, max(0, j - tail):j + 1].T, color=c, lw=2.2 if gone else 1.2)
            ax.plot(*xyz[k, j], "o", color=c, ms=6 if gone else 4.5)
        ax.set(xlim=(-14, 14), ylim=(-14, 14), zlim=(-7, 7))
        ax.set_box_aspect((1, 1, 0.5), zoom=1.5)
        ax.view_init(elev=35, azim=-60 + 0.25 * i)
        ax.set_axis_off()
        ax.text2D(0.03, 0.95, f"t = {t[i]:5.1f} $\\mu$s,  lost: {int((lost_at <= i).sum())} of {n}",
                  transform=ax.transAxes)
        frames.append(frame(fig))
    save_movie(frames, "particle_movie.webp", 100, quality=45)


def docs_snippets():
    """The README tracing snippets as written: 8 field lines and 8 guiding centres of 4 keV alphas in the QA coils."""
    from essos.coils import Coils
    from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, ONE_EV
    from essos.dynamics import Particles, Tracing
    from essos.fields import BiotSavart

    coils = Coils.from_json(str(COILS_JSON))
    field = BiotSavart(coils)
    R0 = jnp.linspace(1.21, 1.40, 8)
    seeds = jnp.array([R0, jnp.zeros_like(R0), jnp.zeros_like(R0)]).T
    t0 = time.perf_counter()
    lines = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=seeds,
                    maxtime=8000, times_to_trace=40000, atol=1e-8, rtol=1e-8, progress=False)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.45, 3.8))
    for line, c in zip(np.asarray(lines.trajectories_xyz), plt.get_cmap(SEQUENTIAL)(np.linspace(0, 0.9, 8))):
        ax.scatter(*section_points(line, 0.0, coils.nfp), s=0.3, color=c, lw=0, rasterized=True)
    ax.set_aspect("equal")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    label(ax, r"$\phi = 0$")
    fig.tight_layout()
    save(fig, "../readme_fieldlines.png")

    particles = Particles(initial_xyz=seeds, mass=ALPHA_PARTICLE_MASS, charge=ALPHA_PARTICLE_CHARGE,
                          energy=4000 * ONE_EV)
    orbits = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles,
                     maxtime=1e-4, times_to_trace=800, atol=1e-7, rtol=1e-7, progress=False)
    xyz = np.asarray(orbits.trajectories_xyz)
    print(f"docs snippets: 8 field lines and 8 orbits in {time.perf_counter() - t0:.0f} s")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH * 0.8, 3.4), gridspec_kw={"width_ratios": (1.0, 0.6)})
    for curve in np.asarray(coils.gamma):
        axes[0].plot(*np.vstack([curve, curve[:1]])[:, :2].T, color="0.8", lw=0.8)
    for k, c in enumerate(plt.get_cmap(SEQUENTIAL)(np.linspace(0, 0.9, 8))):
        axes[0].plot(xyz[k, :, 0], xyz[k, :, 1], color=c, lw=0.8)
        axes[1].plot(np.hypot(xyz[k, :, 0], xyz[k, :, 1]), xyz[k, :, 2], color=c, lw=0.5)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[1].set_aspect("equal")
    axes[1].set_xlabel("R [m]")
    axes[1].set_ylabel("Z [m]")
    fig.tight_layout(w_pad=2.0)
    save(fig, "../readme_particles.png")


def cross_code():
    """Alpha losses of ESSOS, SIMPLE, FIRM3D and SIMSOPT on the same births, from a fresh run of the benchmark driver.

    Needs SIMPLE_X (path to simple.x) and FIRM3D_PYTHON (a Python with firm3d) in the environment, and SIMSOPT
    importable here. Each code uses GALLERY_CORES cores (default 4); the QA equilibrium only.
    """
    import json
    import re

    saved = os.environ.get("GALLERY_RECORD")  # a record of an earlier run, to redraw it on another machine
    if saved:
        record = json.loads(Path(saved).read_text())
    else:
        driver = HERE.parents[1] / "examples" / "cross_code_benchmark" / "benchmark.py"
        folder = Path(tempfile.mkdtemp())
        (folder / "input_files").symlink_to(INPUTS)
        (folder / "run").mkdir()
        settings = {"SIMPLE_X": repr(os.environ["SIMPLE_X"]), "FIRM3D_PYTHON": repr(os.environ["FIRM3D_PYTHON"]),
                    "CORES": os.environ.get("GALLERY_CORES", "4"),
                    "CODES": '("ESSOS", "SIMSOPT", "FIRM3D", "SIMPLE")'}
        text = driver.read_text()
        for key, value in settings.items():
            text = re.sub(rf"^{key} = .*$", f"{key} = {value}", text, count=1, flags=re.M)
        text = text.replace("    equilibria = dict(EQUILIBRIA)", '    equilibria = {"QA": WOUT}')  # the QA case only
        (folder / "run" / "benchmark.py").write_text(text)
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "benchmark.py"], cwd=folder / "run", check=True)
        record = json.loads((folder / "run" / "cross_code_benchmark.json").read_text())
        keep = Path(tempfile.gettempdir()) / "essos_cross_code_record.json"
        keep.write_text(json.dumps(record))
        shutil.rmtree(folder)
        print(f"cross code: {time.perf_counter() - t0:.0f} s; record kept outside the repository in {keep}")

    colors = {"ESSOS": BLUE, "SIMPLE": ORANGE, "FIRM3D": GREEN, "SIMSOPT": PURPLE}
    rec = record["QA"]
    grid = np.geomspace(1e-6, rec["tmax"], 400)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.6, 3.0))
    for code, c in colors.items():
        r = rec["codes"][code]
        t_loss = np.array([np.inf if x is None else x for x in r["loss_times"]])
        ax.step(grid, 100 * (t_loss[:, None] <= grid).mean(0), where="post", color=c,
                label=f"{code}, {100 * r['loss_fraction']:.1f}%")
        print(f"cross code: {code} lost {100 * r['loss_fraction']:.1f} +- {100 * r['sigma']:.1f}%, "
              f"energy error {r['energy_error']}")
    ax.set_xscale("log")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("alphas lost [%]")
    ax.legend(loc="upper left", title=f"{rec['particles']} alphas from s = {rec['s']:.2f}", alignment="left")
    fig.tight_layout()
    save(fig, "cross_code.webp")


PANELS = {"coils": coils, "command_line_trace": command_line_trace, "poincare": poincare, "orbits": orbits,
          "dipoles": dipoles, "wall": wall, "coil_movie": coil_movie, "particle_movie": particle_movie,
          "docs_snippets": docs_snippets}
OPTIONAL = {"cross_code": cross_code}  # needs SIMPLE, FIRM3D and SIMSOPT; run with GALLERY_PANEL=cross_code

if PANEL:
    start = time.perf_counter()
    {**PANELS, **OPTIONAL}[PANEL]()
    print(f"{PANEL}: {time.perf_counter() - start:.0f} s")
else:
    for name in PANELS:
        subprocess.run([sys.executable, __file__], check=True, env=dict(os.environ, GALLERY_PANEL=name))
