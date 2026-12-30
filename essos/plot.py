"""Reusable plotting and diagnostic helpers for ESSOS workflows."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from essos.constants import ONE_EV, SPEED_OF_LIGHT

CROSS_CODE_ORDER = ("ESSOS", "SIMPLE", "FIRM3D", "SIMSOPT", "DESC")
CROSS_CODE_COLORS = dict(zip(CROSS_CODE_ORDER, ("#2a6fdb", "#e0803a", "#3a9e5c", "#8a5cc2", "#c94f6d")))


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


_NON_INTERACTIVE_BACKENDS = frozenset({
    "agg",
    "cairo",
    "pdf",
    "pgf",
    "ps",
    "svg",
    "template",
})


def is_interactive_backend(backend=None):
    """Return True when the active (or specified) Matplotlib backend is interactive."""
    import matplotlib.pyplot as plt

    name = (plt.get_backend() if backend is None else str(backend)).strip().lower()
    if name.startswith("module://"):
        return False
    return name not in _NON_INTERACTIVE_BACKENDS


def maybe_show(*, close_all=False):
    """Call ``plt.show()`` when an interactive Matplotlib backend is active, then optionally close figures."""
    import matplotlib.pyplot as plt

    if is_interactive_backend():
        plt.show()
    if close_all:
        plt.close("all")


def _finalize_figure(fig, *, save_path=None, dpi=None, transparent=False, show=False, close=True):
    """Save, optionally display (before closing), and optionally close a Matplotlib figure."""
    import matplotlib.pyplot as plt

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        save_kw = {}
        if dpi is not None:
            save_kw["dpi"] = dpi
        if transparent:
            save_kw["transparent"] = True
        fig.savefig(save_path, **save_kw)
    if show:
        maybe_show()
    if close:
        plt.close(fig)
    return fig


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


def tolerance_labels(tolerances):
    """Format solver tolerances as LaTeX power-of-ten labels."""
    return [fr"tol=$10^{{{int(np.log10(float(tol)) - 1e-3)}}}$" for tol in tolerances]


def interpolate_reference_trajectory(ref_trajectory, times):
    """Linearly interpolate a reference trajectory ``[t, state...]`` onto ``times``."""
    ref = np.asarray(ref_trajectory, dtype=np.float64)
    target_times = np.asarray(times, dtype=np.float64)
    t_ref = ref[:, 0]
    cols = [np.interp(target_times, t_ref, ref[:, j]) for j in range(1, ref.shape[1])]
    return np.column_stack(cols)


def plot_energy_error_comparison(
    times_list,
    essos_errors,
    ref_trajectories,
    ref_errors,
    tolerances,
    *,
    save_path=None,
    ref_label="SIMSOPT",
    colors=None,
    dpi=150,
    show=False,
    close=True,
):
    """Plot ESSOS (solid) vs reference (dashed) mean relative energy error across tolerances."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    palette = list(colors or ("blue", "orange", "green", "red", "purple"))
    labels = tolerance_labels(tolerances)

    fig, ax = plt.subplots(figsize=(9, 6))
    for idx, _label in enumerate(labels):
        color = palette[idx % len(palette)]
        times_arr = np.asarray(times_list[idx], dtype=np.float64)
        interp_ref = np.stack([
            np.interp(times_arr, np.asarray(ref_trajectories[idx][p])[:, 0], np.asarray(ref_errors[idx][p]))
            for p in range(len(ref_trajectories[idx]))
        ])
        ax.plot(times_arr * 1000.0, np.mean(interp_ref, axis=0), "--", color=color)
        ax.plot(times_arr * 1000.0, np.mean(np.asarray(essos_errors[idx]), axis=0), "-", color=color)

    handles = [Line2D([0], [0], color=palette[i % len(palette)], linestyle="-", label=lbl) for i, lbl in enumerate(labels)]
    ax.legend(handles=handles, loc="lower right", title=f"ESSOS (-), {ref_label} (--)", fontsize=14, title_fontsize=14)
    ax.set_yscale("log")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Average relative energy error")
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, dpi=dpi, show=show, close=close)


def plot_single_bars(
    labels,
    values,
    *,
    ylabel,
    ylim=None,
    color="darkorange",
    bar_width=0.6,
    legend_label=None,
    save_path=None,
    transparent=False,
    dpi=150,
    legend_fontsize=14,
    show=False,
    close=True,
):
    """Plot a single-series log-scale bar chart."""
    import matplotlib.pyplot as plt

    x_axis = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x_axis, np.asarray(values, dtype=np.float64), bar_width, label=legend_label, color=color, edgecolor="black")
    ax.set_xticks(x_axis)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", which="both", linestyle="--", linewidth=0.6)
    if legend_label is not None:
        ax.legend(fontsize=legend_fontsize)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, dpi=dpi, transparent=transparent, show=show, close=close)


def plot_grouped_bars(
    labels,
    values_a,
    values_b,
    *,
    label_a="ESSOS",
    label_b="SIMSOPT",
    ylabel,
    ylim=None,
    save_path=None,
    transparent=False,
    legend_fontsize=14,
    dpi=150,
    show=False,
    close=True,
):
    """Plot a paired log-scale bar chart comparing two series."""
    import matplotlib.pyplot as plt

    x_axis = np.arange(len(labels))
    bar_width = 0.35
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x_axis - bar_width / 2.0, np.asarray(values_a, dtype=np.float64), bar_width, label=label_a, color="red", edgecolor="black")
    ax.bar(x_axis + bar_width / 2.0, np.asarray(values_b, dtype=np.float64), bar_width, label=label_b, color="blue", edgecolor="black")
    ax.set_xticks(x_axis)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", which="both", linestyle="--", linewidth=0.6)
    ax.legend(fontsize=legend_fontsize)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, dpi=dpi, transparent=transparent, show=show, close=close)


def plot_trajectory_error_comparison(
    times_list,
    essos_trajectories,
    ref_trajectories,
    tolerances,
    *,
    velocity_ylabel=None,
    time_scale=1000.0,
    time_xlabel="Time (ms)",
    save_xyz_path=None,
    save_v_path=None,
    dpi=150,
    show=False,
    close=True,
):
    """Compare ESSOS and reference trajectories in position (and optional velocity) over time."""
    import matplotlib.pyplot as plt

    labels = tolerance_labels(tolerances)
    xyz_fig, xyz_ax = plt.subplots(figsize=(9, 6))
    v_fig, v_ax = (plt.subplots(figsize=(9, 6)) if velocity_ylabel is not None else (None, None))

    avg_xyz_errors = []
    avg_v_errors = []
    for idx, label in enumerate(labels):
        times_arr = np.asarray(times_list[idx], dtype=np.float64)
        essos_traj = np.asarray(essos_trajectories[idx], dtype=np.float64)
        ref_interp = np.stack([
            interpolate_reference_trajectory(ref_trajectories[idx][p], times_arr)
            for p in range(len(ref_trajectories[idx]))
        ])

        rel_xyz = np.linalg.norm(essos_traj[:, :, :3] - ref_interp[:, :, :3], axis=2) / (
            np.linalg.norm(ref_interp[:, :, :3], axis=2) + 1e-12
        )
        mean_xyz = np.mean(rel_xyz, axis=0)
        avg_xyz_errors.append(float(np.mean(mean_xyz)))
        xyz_ax.plot(times_arr * time_scale, mean_xyz, label=label)

        if v_ax is not None:
            if essos_traj.shape[2] == 4:
                rel_v = np.abs(ref_interp[:, :, 3] - essos_traj[:, :, 3]) / (np.abs(ref_interp[:, :, 3]) + 1e-12)
            else:
                rel_v = np.linalg.norm(essos_traj[:, :, 3:] - ref_interp[:, :, 3:], axis=2) / (
                    np.linalg.norm(ref_interp[:, :, 3:], axis=2) + 1e-12
                )
            mean_v = np.mean(rel_v, axis=0)
            avg_v_errors.append(float(np.mean(mean_v)))
            v_ax.plot(times_arr * time_scale, mean_v, label=label)

    xyz_ax.legend()
    xyz_ax.set_xlabel(time_xlabel)
    xyz_ax.set_ylabel(r"Relative $x,y,z$ Error")
    xyz_ax.set_yscale("log")
    xyz_fig.tight_layout()
    _finalize_figure(xyz_fig, save_path=save_xyz_path, dpi=dpi, show=False, close=False)

    if v_ax is not None:
        v_ax.legend()
        v_ax.set_xlabel(time_xlabel)
        v_ax.set_ylabel(velocity_ylabel)
        v_ax.set_yscale("log")
        v_fig.tight_layout()
        _finalize_figure(v_fig, save_path=save_v_path, dpi=dpi, show=False, close=False)

    if show:
        maybe_show()
    if close:
        plt.close(xyz_fig)
        if v_fig is not None:
            plt.close(v_fig)

    return avg_xyz_errors, avg_v_errors


def save_quantized_png(fig, path, *, colors=32):
    """Render a Matplotlib figure to a compact palette-quantized PNG."""
    from PIL import Image

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(int(colors)).save(out, optimize=True)


def cross_code_fate_agreement(record, *, ref_codes=("SIMPLE", "FIRM3D")):
    """Per-code fraction of particles whose fate matches ``ref_codes`` where those two agree."""
    lost = {k: np.array([t is not None for t in c["loss_times"]]) for k, c in record["codes"].items()}
    ref, other = lost[ref_codes[0]], lost[ref_codes[1]]
    agree = ref == other
    return {k: float((v == ref[: v.size])[agree[: v.size]].mean()) for k, v in lost.items()}


def plot_cross_code_benchmark(record_data, output_dir, *, order=CROSS_CODE_ORDER, colors=None):
    """Render ``cross_code_losses.png`` and ``cross_code_bars.png`` from benchmark JSON data."""
    import matplotlib.pyplot as plt

    palette = colors or CROSS_CODE_COLORS
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = {k: v for k, v in record_data.items() if k != "anchors"}

    fig_losses, axes = plt.subplots(1, len(data), figsize=(3.2 * len(data), 2.6), sharey=True, constrained_layout=True)
    axes_arr = np.atleast_1d(axes)
    for ax, (label, rec) in zip(axes_arr, data.items()):
        for name in (k for k in order if k in rec["codes"]):
            code = rec["codes"][name]
            tag = f"{name} ({code['particles']})" if code["particles"] < rec["particles"] else name
            ax.plot(
                1e3 * np.asarray(rec["times"]),
                100.0 * np.asarray(code["curve"]),
                label=tag,
                color=palette[name],
                lw=1.2,
                ls="--" if name == "ESSOS" else "-",
                zorder=3 if name == "ESSOS" else 2,
            )
        ax.set(title=label, xlabel="t [ms]", xscale="log", xlim=(1e3 * rec["times"][1], 1e3 * rec["tmax"]))
        ax.legend(frameon=False, fontsize=7)
    axes_arr[0].set_ylabel("alphas lost [%]")
    losses_path = out / "cross_code_losses.png"
    save_quantized_png(fig_losses, losses_path)
    plt.close(fig_losses)

    fig_bars, bar_axes = plt.subplots(1, 2, figsize=(6.4, 2.6), constrained_layout=True)
    width = 0.8 / len(order)
    for i, (_label, rec) in enumerate(data.items()):
        fates = cross_code_fate_agreement(rec)
        for k, name in enumerate(order):
            code = rec["codes"].get(name)
            if code is None:
                continue
            x = i + (k - (len(order) - 1) / 2.0) * width
            values = (code["energy_error"], None if name in ("SIMPLE", "FIRM3D") else 100.0 * fates[name])
            for ax, v in zip(bar_axes, values):
                if v is not None:
                    ax.bar(x, v, width, color=palette[name], label=name if i == 0 else None)
    for ax, title, scale in zip(bar_axes, ("max |E/E0 - 1|", "fate agreement [%]"), ("log", "linear")):
        ax.set(title=title, yscale=scale, xticks=range(len(data)), xticklabels=list(data))
    bar_axes[1].set_ylim(80, 100)
    bar_axes[0].legend(frameon=False, fontsize=7, ncol=2)
    bars_path = out / "cross_code_bars.png"
    save_quantized_png(fig_bars, bars_path)
    plt.close(fig_bars)
    return losses_path, bars_path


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


def pitch_invariant_drift(vpar, speed, mod_b, pitch0):
    """Max absolute drift of ``(1 - (v_parallel / speed)^2) * B_0 / B`` from ``1 - pitch0^2``."""
    vpar_arr = np.asarray(vpar, dtype=np.float64)
    b_arr = np.asarray(mod_b, dtype=np.float64)
    pitch0_arr = np.asarray(pitch0, dtype=np.float64)
    invariant = (1.0 - (vpar_arr / float(speed)) ** 2) * b_arr[..., :1] / b_arr
    return float(np.max(np.abs(invariant - (1.0 - pitch0_arr**2))))


def desc_fates(x, v, times, completed, lcfs_event):
    """Return loss-time upper bounds, unresolved markers, and valid interior samples for DESC traces."""
    finite = np.isfinite(x).all(axis=-1) & np.isfinite(v).all(axis=-1)
    crossed = finite & (x[..., 0] >= 1)
    stop = crossed | ~finite
    first = np.argmax(stop, axis=1)
    rows = np.arange(len(x))
    observed = stop.any(axis=1)
    lost = (observed & crossed[rows, first]) | lcfs_event
    failed = ~lost & (observed | ~completed)
    upper = np.where(observed, times[first], times[-1])
    return np.where(lost, upper, np.inf), failed, ~np.maximum.accumulate(stop, axis=1)


def scale_wout(src, dst, like):
    """Copy VMEC ``wout`` ``src`` to ``dst`` scaled to the minor radius and volume-averaged ``|B|`` of ``like``."""
    import shutil

    import netCDF4

    shutil.copy(src, dst)
    with netCDF4.Dataset(like) as ref, netCDF4.Dataset(dst, "a") as ds:
        length_scale = float(ref["Aminor_p"][:]) / float(ds["Aminor_p"][:])
        field_scale = float(ref["volavgB"][:]) / float(ds["volavgB"][:])
        if "chi" not in ds.variables:
            phi, iota = ds["phi"][:], ds["iotaf"][:]
            ds.createVariable("chi", "f8", ("radius",))[:] = np.concatenate(
                [[0], np.cumsum(0.5 * (iota[1:] + iota[:-1]) * np.diff(phi))]
            )
            ds.createVariable("chipf", "f8", ("radius",))[:] = iota * ds["phipf"][:]
        powers = {
            (1, 0): "rmnc zmns raxis_cc zaxis_cs Rmajor_p Aminor_p rmax_surf rmin_surf zmax_surf",
            (3, 0): "volume_p gmnc vp",
            (2, 1): "phi phipf phips chi chipf",
            (0, 1): "bmnc b0 volavgB",
            (-1, 1): "bsupumnc bsupvmnc",
            (1, 1): "bsubumnc bsubvmnc bsubsmns buco bvco rbtor rbtor0",
            (0, 2): "presf pres",
            (3, 2): "wb wp",
        }
        for (p, q), names in powers.items():
            for k in set(names.split()) & set(ds.variables):
                ds[k][:] = ds[k][:] * length_scale**p * field_scale**q


def boozer_to_vmec_angles(wout, bx, j, _s, theta_b, zeta_b):
    """Map Boozer ``(theta_b, zeta_b)`` on half-grid surface ``j`` to VMEC ``(theta, phi)``."""
    import netCDF4

    with netCDF4.Dataset(wout) as ds:
        xm, xn = ds["xm"][:], ds["xn"][:]
        lmns = ds["lmns"][:][j + 1]
    mb, nb = np.asarray(bx.xm_b), np.asarray(bx.xn_b)
    nu = np.sin(np.outer(theta_b, mb) - np.outer(zeta_b, nb)) @ np.asarray(bx.numns_b)[:, j]
    iota = float(np.asarray(bx.iota)[j])
    phi = zeta_b - nu
    theta_star = theta_b - iota * nu
    theta = theta_star.copy()
    for _ in range(50):
        ang = np.outer(theta, xm) - np.outer(phi, xn)
        theta -= (theta + np.sin(ang) @ lmns - theta_star) / (1 + np.cos(ang) @ (xm * lmns))
    return theta, phi


def record_benchmark_json(path, key, value):
    """Update ``key`` in a JSON benchmark record file on disk."""
    import json

    target = Path(path)
    data = json.loads(target.read_text()) if target.exists() else {}
    data[key] = value
    target.write_text(json.dumps(data, indent=1) + "\n")


def benchmark_host_metadata(cores):
    """Return platform, machine, core count, and ISO date metadata for benchmark records."""
    import platform
    import time

    return {
        "machine": platform.machine(),
        "system": platform.system(),
        "processor": platform.processor() or None,
        "cores": cores,
        "date": time.strftime("%Y-%m-%d"),
    }


def summarize_loss_record(t_loss, run_s, energy_error, method, times):
    """Build a JSON-serializable loss-curve summary entry for one tracer."""
    t_arr = np.asarray(t_loss, dtype=np.float64)
    loss_frac = float(np.isfinite(t_arr).mean())
    return {
        "method": method,
        "loss_fraction": loss_frac,
        "particles": len(t_arr),
        "sigma": float(np.sqrt(loss_frac * (1.0 - loss_frac) / len(t_arr))),
        "run_s": float(run_s),
        "energy_error": energy_error,
        "curve": [float((t_arr <= t).mean()) for t in times],
        "loss_times": [float(t) if np.isfinite(t) else None for t in t_arr],
    }
