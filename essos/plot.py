"""Reusable plotting and diagnostic helpers for ESSOS workflows."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from essos.constants import ONE_EV, SPEED_OF_LIGHT


def fix_matplotlib_3d(ax):
    """Give a 3D matplotlib axes equal scale on x, y and z.

    All three limits are reset to the same range, centred on the current limits.
    """
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    # The plot bounding box is a sphere in the sense of the infinity
    # norm, hence call half the max range the plot radius.
    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def _finite(values):
    arr = np.asarray(values, dtype=np.float64)
    return arr[np.isfinite(arr)]


def maxwellian_velocity_references(temperature_ev, mass):
    """Analytic Maxwellian and isotropic-pitch moments normalized by ``SPEED_OF_LIGHT``."""
    vth_c = float(np.sqrt(temperature_ev * ONE_EV / mass) / SPEED_OF_LIGHT)
    return {
        "vth_c": vth_c,
        "v_mean": float(vth_c * np.sqrt(8.0 / np.pi)),
        "v_sigma": float(vth_c * np.sqrt((3.0 * np.pi - 8.0) / np.pi)),
        "vpar_mean": 0.0,
        "vpar_sigma": vth_c,
        "vperp_mean": float(vth_c * np.sqrt(np.pi / 2.0)),
        "vperp_sigma": float(vth_c * np.sqrt(2.0 - np.pi / 2.0)),
        "pitch_mean": 0.0,
        "pitch_sigma": float(np.sqrt(4.0 / 12.0)),
    }


def velocity_statistics(tracing):
    """Extract normalized speed, parallel/perpendicular speeds, and pitch arrays from a ``Tracing``."""
    energy = np.asarray(tracing.energy(), dtype=np.float64)
    trajectories = np.asarray(tracing.trajectories, dtype=np.float64)
    v = np.sqrt(np.maximum(energy, 0.0) * 2.0 / float(tracing.particles.mass))
    v = np.where(np.isfinite(energy), v, np.nan)
    vpar = trajectories[:, :, 3] * SPEED_OF_LIGHT
    vpar = np.where(np.isfinite(vpar), vpar, np.nan)
    vperp = np.asarray(tracing.v_perp(), dtype=np.float64)
    vperp = np.where(np.isfinite(vperp), vperp, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        pitch = np.where(v > 0.0, vpar / v, np.nan)
    return {
        "v": v / SPEED_OF_LIGHT,
        "vpar": vpar / SPEED_OF_LIGHT,
        "vperp": vperp / SPEED_OF_LIGHT,
        "pitch": pitch,
    }


def slowing_down_times(times, speed, ratio=0.6):
    """First time at which each particle's speed drops below ``ratio`` times its initial speed."""
    times_arr = np.asarray(times, dtype=np.float64)
    speed_arr = np.asarray(speed, dtype=np.float64)
    threshold = float(ratio) * speed_arr[:, :1]
    crossed = speed_arr < threshold
    has_crossed = np.any(crossed, axis=1)
    first_idx = np.argmax(crossed, axis=1)
    return np.where(has_crossed, times_arr[first_idx], np.nan)


def plot_trajectory_summary(
    tracing,
    *,
    subset_size=10,
    save_path=None,
    seed=None,
    energy_ylabel=r"$\frac{E-E_0}{E_0}$",
    bold=True,
):
    """Plot a 4-panel summary (3D orbit, relative energy change, pitch, R-Z) for a particle subset."""
    import matplotlib.pyplot as plt

    trajectories = np.asarray(tracing.trajectories, dtype=np.float64)
    times = np.asarray(tracing.times, dtype=np.float64)
    energy = np.asarray(tracing.energy(), dtype=np.float64)
    mass = float(tracing.particles.mass)

    n_select = min(int(subset_size), len(trajectories))
    rng = np.random.default_rng(seed)
    subset_indices = rng.choice(len(trajectories), n_select, replace=False)

    fig = plt.figure(figsize=(9, 8))
    ax1 = fig.add_subplot(221, projection="3d")
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224)

    for i in subset_indices:
        traj = trajectories[i]
        speed_i = np.sqrt(np.maximum(energy[i], 0.0) * 2.0 / mass)
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=f"Particle {i + 1}")
        ax2.plot(times, (energy[i] - energy[i, 0]) / energy[i, 0], label=f"Particle {i + 1}")
        with np.errstate(divide="ignore", invalid="ignore"):
            ax3.plot(times, SPEED_OF_LIGHT * traj[:, 3] / speed_i, label=f"Particle {i + 1}")
        ax4.plot(np.hypot(traj[:, 0], traj[:, 1]), traj[:, 2], label=f"Particle {i + 1}")

    weight = "bold" if bold else "normal"
    if bold:
        for ax in (ax1, ax2, ax3, ax4):
            ax.xaxis.label.set_fontweight("bold")
            ax.yaxis.label.set_fontweight("bold")
            ax.title.set_fontweight("bold")
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontweight("bold")

    ax2.set_xlabel(r"$t~[\mathrm{s}]$", fontweight=weight)
    ax2.set_ylabel(energy_ylabel, fontweight=weight)
    ax3.set_ylabel(r"$v_{\parallel}/v$", fontweight=weight)
    ax3.set_xlabel(r"$t~[\mathrm{s}]$", fontweight=weight)
    ax4.set_xlabel(r"$R~[\mathrm{m}]$", fontweight=weight)
    ax4.set_ylabel(r"$Z~[\mathrm{m}]$", fontweight=weight)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)
    return fig


def plot_velocity_moment_series(
    times,
    values,
    mean_ref,
    std_ref,
    *,
    title_mean,
    title_std,
    xlabel,
    ylabel_mean,
    ylabel_std=None,
    save_path=None,
    linewidth=5,
):
    """Plot ensemble mean and standard deviation over time against analytic reference lines."""
    import matplotlib.pyplot as plt

    times_arr = np.asarray(times, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        mean_curve = np.nanmean(vals, axis=0)
        std_curve = np.nanstd(vals, axis=0)

    fig = plt.figure(figsize=(7, 5))
    ax_mean = fig.add_subplot(211)
    ax_std = fig.add_subplot(212)
    for ax in (ax_mean, ax_std):
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")

    ax_mean.plot(times_arr, mean_curve, linewidth=linewidth)
    ax_mean.axhline(y=mean_ref, color="r", linestyle="--", linewidth=linewidth)
    ax_mean.set_title(title_mean, fontweight="bold")
    ax_mean.set_xlabel(xlabel, fontweight="bold")
    ax_mean.set_ylabel(ylabel_mean, fontweight="bold")

    ax_std.plot(times_arr, std_curve, linewidth=linewidth)
    ax_std.axhline(y=std_ref, color="r", linestyle="--", linewidth=linewidth)
    ax_std.set_title(title_std, fontweight="bold")
    ax_std.set_xlabel(xlabel, fontweight="bold")
    ax_std.set_ylabel(ylabel_std or ylabel_mean, fontweight="bold")

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_velocity_moments_grid(times, stats, refs, *, save_path=None):
    """Plot a 2x4 grid of ensemble mean and standard deviation for v/c, pitch, vpar/c, vperp/c."""
    import matplotlib.pyplot as plt

    times_arr = np.asarray(times, dtype=np.float64)
    panels = (
        ("v", "v_mean", "v_sigma", "Mean speed", "sigma speed", "v/c"),
        ("pitch", "pitch_mean", "pitch_sigma", "Mean pitch", "sigma pitch", "pitch"),
        ("vpar", "vpar_mean", "vpar_sigma", "Mean vpar", "sigma vpar", "vpar/c"),
        ("vperp", "vperp_mean", "vperp_sigma", "Mean vperp", "sigma vperp", "vperp/c"),
    )
    fig, axes = plt.subplots(2, 4, figsize=(9, 8))
    flat = axes.flat
    for idx, (key, mean_key, std_key, mean_title, std_title, ylabel) in enumerate(panels):
        vals = np.asarray(stats[key], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            mean_curve = np.nanmean(vals, axis=0)
            std_curve = np.nanstd(vals, axis=0)
        ax_m = flat[2 * idx]
        ax_s = flat[2 * idx + 1]
        ax_m.plot(times_arr, mean_curve)
        ax_m.axhline(y=refs[mean_key], color="r", linestyle="--")
        ax_m.set_title(mean_title)
        ax_m.set_xlabel("time")
        ax_m.set_ylabel(ylabel)
        ax_s.plot(times_arr, std_curve)
        ax_s.axhline(y=refs[std_key], color="r", linestyle="--")
        ax_s.set_title(std_title)
        ax_s.set_xlabel("time")
        ax_s.set_ylabel(ylabel)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)
    return fig


def plot_velocity_histograms(
    stats,
    *,
    nbins=64,
    output_dir=".",
    save_individual=True,
    slowing_down=None,
):
    """Save final velocity/pitch (and optional slowing-down time) distribution histograms."""
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = []

    if save_individual:
        specs = (
            ("v", "b", "r", r"$v/c$ Distribution", r"$v/c$", "dist_v.pdf"),
            ("pitch", "g", "r", "Pitch Distribution", "Pitch", "dist_pitch.pdf"),
            ("vpar", "#FA7000", "b", r"$v_{\parallel}/c$ Distribution", r"$v_{\parallel}/c$", "dist_vpar.pdf"),
            ("vperp", "m", "b", r"$v_{\perp}/c$ Distribution", r"$v_{\perp}/c$", "dist_vperp.pdf"),
            ("vperp", "#FA7000", "b", r"$v_{\perp}/c$ Distribution", r"$v_{\perp}/c$", "dist_vperp_color.pdf"),
        )
        for key, bar_color, line_color, title, xlabel, filename in specs:
            init_vals = _finite(stats[key][:, 0])
            final_vals = _finite(stats[key][:, -1])
            fig, ax = plt.subplots(figsize=(7, 5))
            if final_vals.size:
                ax.hist(final_vals, bins=nbins, color=bar_color, edgecolor="black", alpha=0.7)
            if init_vals.size:
                ax.axvline(float(np.mean(init_vals)), color=line_color, linestyle="--", linewidth=3, label="Initial Mean")
                ax.legend(fontsize=14)
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel(xlabel, fontweight="bold")
            ax.set_ylabel("Counts", fontweight="bold")
            fig.tight_layout()
            path = out / filename
            fig.savefig(path, dpi=300)
            plt.close(fig)
            saved.append(path)

    if slowing_down is not None:
        good_t = _finite(slowing_down)
        fig, ax = plt.subplots(figsize=(7, 5))
        if good_t.size:
            ax.hist(good_t, bins=nbins, color="c", edgecolor="black", alpha=0.7)
        ax.set_title(r"$t_{final}$ Distribution", fontweight="bold")
        ax.set_xlabel(r"$t_{final}$", fontweight="bold")
        ax.set_ylabel("Counts", fontweight="bold")
        fig.tight_layout()
        path = out / "dist_time.pdf"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        saved.append(path)

    return saved


def plot_collision_velocity_diagnostics(
    tracing,
    refs,
    *,
    output_dir=".",
    subset_size=10,
    nbins=64,
    seed=None,
    individual_moments=True,
    slowing_down=None,
    traj_filename="traj.pdf",
    energy_ylabel=r"$\frac{E-E_0}{E_0}$",
):
    """Run the full collisional velocity-distribution plotting suite for a ``Tracing`` result."""
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = velocity_statistics(tracing)

    with plt.rc_context({"font.size": 16}):
        plot_trajectory_summary(
            tracing,
            subset_size=subset_size,
            save_path=out / traj_filename,
            seed=seed,
            energy_ylabel=energy_ylabel,
            bold=individual_moments,
        )

    if individual_moments:
        with plt.rc_context({"font.size": 18, "font.weight": "bold"}):
            moment_specs = (
                ("v", "v_mean", "v_sigma", r"$\langle v \rangle$", r"$\sigma(v)$", "time", r"$v/c$", r"$v/c$", "statistics_v.pdf"),
                ("pitch", "pitch_mean", "pitch_sigma", r"$\langle \mathrm{pitch} \rangle$", r"$\sigma(\mathrm{pitch})$", "time", "pitch", "pitch", "statistics_pitch.pdf"),
                ("vpar", "vpar_mean", "vpar_sigma", r"$\langle v_{\parallel}/c \rangle$", r"$\sigma(v_{\parallel}/c)$", r"$t~[\mathrm{s}]$", r"$v_{\parallel}/c$", r"$\sigma_{v_{\parallel}/c}$", "statistics_vpar.pdf"),
                ("vperp", "vperp_mean", "vperp_sigma", r"$\langle v_{\perp}/c \rangle$", r"$\sigma(v_{\perp}/c)$", r"$t~[\mathrm{s}]$", r"$v_{\perp}/c$", r"$\sigma_{v_{\perp}/c}$", "statistics_vperp.pdf"),
            )
            for key, m_key, s_key, m_title, s_title, xlabel, m_ylabel, s_ylabel, filename in moment_specs:
                plot_velocity_moment_series(
                    tracing.times,
                    stats[key],
                    refs[m_key],
                    refs[s_key],
                    title_mean=m_title,
                    title_std=s_title,
                    xlabel=xlabel,
                    ylabel_mean=m_ylabel,
                    ylabel_std=s_ylabel,
                    save_path=out / filename,
                )
            plot_velocity_histograms(stats, nbins=nbins, output_dir=out, save_individual=True, slowing_down=slowing_down)
    else:
        plot_velocity_moments_grid(tracing.times, stats, refs, save_path=out / "statistics.pdf")
        with plt.rc_context({"font.size": 18, "font.weight": "bold"}):
            plot_velocity_histograms(stats, nbins=nbins, output_dir=out, save_individual=False, slowing_down=slowing_down)

    return stats


def evaluate_boozer_surface(booz, theta, varphi, *, js=None, radial_extension=0.0):
    """Evaluate Boozer Fourier harmonics ``(R, Z, nu, |B|)`` on a ``(theta, varphi)`` grid."""
    theta_arr = np.asarray(theta, dtype=np.float64)
    varphi_arr = np.asarray(varphi, dtype=np.float64)
    R = np.zeros_like(theta_arr)
    Z = np.zeros_like(theta_arr)
    nu = np.zeros_like(theta_arr)
    modB = np.zeros_like(theta_arr)
    dR_dtheta = np.zeros_like(theta_arr)
    dZ_dtheta = np.zeros_like(theta_arr)

    for jmn in range(int(booz.mnboz)):
        m = booz.xm_b[jmn]
        n = booz.xn_b[jmn]
        angle = m * theta_arr - n * varphi_arr
        sin_a = np.sin(angle)
        cos_a = np.cos(angle)
        rmnc = np.squeeze(booz.rmnc_b[jmn, js])
        zmns = np.squeeze(booz.zmns_b[jmn, js])
        numns = np.squeeze(booz.numns_b[jmn, js])
        bmnc = np.squeeze(booz.bmnc_b[jmn, js])
        R += rmnc * cos_a
        Z += zmns * sin_a
        nu += numns * sin_a
        modB += bmnc * cos_a
        dR_dtheta += -m * rmnc * sin_a
        dZ_dtheta += m * zmns * cos_a

    if radial_extension != 0.0:
        denom = np.hypot(dR_dtheta, dZ_dtheta)
        R = R - radial_extension * (dZ_dtheta / denom)
        Z = Z + radial_extension * (dR_dtheta / denom)

    return R, Z, nu, modB


def plot_boozer_coils_and_fieldlines(
    *,
    Xsurf,
    Ysurf,
    Zsurf,
    coils_xyz,
    fieldlines_list,
    extra_coils=(),
    show=True,
):
    """Build an interactive Plotly 3D figure of a flux surface, coil curves, and traced field lines."""
    import plotly.graph_objects as go

    color = "#C5B6A7"
    data = [
        go.Surface(
            x=Xsurf,
            y=Ysurf,
            z=Zsurf,
            colorscale=[[0, color], [1, color]],
            opacity=0.3,
            showscale=False,
            lighting={"specular": 0.3, "diffuse": 0.9},
        )
    ]

    for curves, line_color, line_width, name in (
        [(coils_xyz, "#5B2222", 12, "Boozer coils")] + list(extra_coils)
    ):
        marker = {"color": line_color, "width": line_width}
        for x_col, y_col, z_col in zip(curves[0].T, curves[1].T, curves[2].T):
            data.append(go.Scatter3d(x=x_col, y=y_col, z=z_col, mode="lines", line=marker, showlegend=False, name=name))

    for trajectories, line_color, name in fieldlines_list:
        for traj in trajectories:
            data.append(
                go.Scatter3d(
                    x=traj[:, 0],
                    y=traj[:, 1],
                    z=traj[:, 2],
                    mode="lines",
                    line={"color": line_color, "width": 0.2},
                    opacity=1.0,
                    name=name,
                    showlegend=False,
                )
            )

    fig = go.Figure(data=data)
    fig.update_traces(contours_x_highlight=False, contours_y_highlight=False, contours_z_highlight=False, selector={"type": "surface"})
    fig.update_layout(
        scene={
            "aspectmode": "data",
            "xaxis_showspikes": False,
            "yaxis_showspikes": False,
            "zaxis_showspikes": False,
            "xaxis_visible": False,
            "yaxis_visible": False,
            "zaxis_visible": False,
        },
        hovermode=False,
        margin={"l": 0, "r": 0, "t": 25, "b": 0},
    )
    if show:
        fig.show()
    return fig


def plot_boozer_poincare_and_modb(
    *,
    tracing_main,
    booz,
    vmec,
    theta1D,
    phi1D,
    phi_boozer,
    theta_boozer,
    modB_boozer,
    ncoils,
    nfieldlines,
    poincare_shifts,
    shift_surface_phi,
    js=None,
    tracing_extra=None,
    modb_path="modB_Boozerplot.png",
):
    """Plot a 2D Poincare cross-section with VMEC reference surfaces and save ``|B|`` contours."""
    import matplotlib.pyplot as plt

    fig_poincare, ax = plt.subplots(figsize=(6, 5))
    tracing_main.poincare_plot(ax=ax, show=False, shifts=poincare_shifts, color="b", s=0.15)
    if tracing_extra is not None:
        tracing_extra.poincare_plot(ax=ax, show=False, shifts=poincare_shifts, color="r", s=0.15)

    Rsurf_phi0, Zsurf_phi0, _, _ = evaluate_boozer_surface(
        booz, theta1D, np.full_like(theta1D, float(shift_surface_phi)), js=js
    )
    ax.plot(Rsurf_phi0, Zsurf_phi0, color="black", alpha=1.0, linewidth=2, label="Surface of Constant Boozer Angle")
    ax.set_xlabel("R (m)")
    ax.set_ylabel("Z (m)")
    ax.plot([], [], color="blue", label="Fieldlines")
    if tracing_extra is not None:
        ax.plot([], [], color="red", label="Fieldlines (constant phi)")

    rmnc_sum = np.sum(vmec.wout.rmnc, axis=0)
    s_fieldlines = (np.linspace(rmnc_sum[0], rmnc_sum[-1], nfieldlines) - rmnc_sum[0]) / (rmnc_sum[-1] - rmnc_sum[0])
    s_vmec = np.sqrt(np.linspace(0.0, 1.0, vmec.wout.ns))
    iradii = np.array([int(np.abs(s_vmec - s).argmin()) for s in s_fieldlines])
    for idx, iradius in enumerate(iradii):
        R_ref = np.zeros_like(theta1D, dtype=np.float64)
        Z_ref = np.zeros_like(theta1D, dtype=np.float64)
        for imode, xnn in enumerate(vmec.wout.xn):
            angle = vmec.wout.xm[imode] * theta1D - xnn * float(shift_surface_phi)
            R_ref += vmec.wout.rmnc[imode, iradius] * np.cos(angle)
            Z_ref += vmec.wout.zmns[imode, iradius] * np.sin(angle)
        ax.plot(R_ref, Z_ref, "r--", linewidth=1.5, label="Surfaces of Constant Cylindrical Angle" if idx == 0 else "_nolegend_")
    ax.legend()
    fig_poincare.tight_layout()

    fig_modb, ax_modb = plt.subplots()
    contour = ax_modb.contourf(phi_boozer, theta_boozer, modB_boozer, levels=6)
    ax_modb.set_xlabel(r"Boozer toroidal angle $\varphi$")
    ax_modb.set_ylabel(r"Boozer poloidal angle $\theta$")
    for i in range(int(ncoils)):
        ax_modb.axvline(x=float(phi1D[i]), color="black", linewidth=2.5)
    fig_modb.colorbar(contour, ax=ax_modb, label="|B| (T)")
    if modb_path is not None:
        Path(modb_path).parent.mkdir(parents=True, exist_ok=True)
        fig_modb.savefig(modb_path, dpi=300)
        plt.close(fig_modb)
    return fig_poincare, fig_modb
