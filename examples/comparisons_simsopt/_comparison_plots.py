"""Comparison plots shared by the SIMSOPT scripts in this folder. Each script shows or closes the figures."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def tolerance_labels(tolerances):
    """Format solver tolerances as LaTeX power-of-ten labels."""
    return [fr"tol=$10^{{{int(np.log10(float(tol)) - 1e-3)}}}$" for tol in tolerances]


def interpolate_reference_trajectory(ref_trajectory, times):
    """Linearly interpolate a reference trajectory ``[t, state...]`` onto ``times``."""
    ref = np.asarray(ref_trajectory, dtype=np.float64)
    return np.column_stack([np.interp(times, ref[:, 0], ref[:, j]) for j in range(1, ref.shape[1])])


def _finish(fig, save_path, transparent=False):
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, transparent=transparent)


def plot_energy_error_comparison(times_list, essos_errors, ref_trajectories, ref_errors, tolerances, *,
                                 save_path=None):
    """Plot ESSOS (solid) against SIMSOPT (dashed) mean relative energy error for each tolerance."""
    colors = ("blue", "orange", "green", "red", "purple")
    fig, ax = plt.subplots(figsize=(9, 6))
    handles = []
    for idx, label in enumerate(tolerance_labels(tolerances)):
        color = colors[idx % len(colors)]
        times = np.asarray(times_list[idx], dtype=np.float64)
        reference = [np.interp(times, np.asarray(trajectory)[:, 0], np.asarray(error))
                     for trajectory, error in zip(ref_trajectories[idx], ref_errors[idx])]
        ax.plot(times * 1000.0, np.mean(reference, axis=0), "--", color=color)
        ax.plot(times * 1000.0, np.mean(np.asarray(essos_errors[idx]), axis=0), "-", color=color)
        handles.append(Line2D([0], [0], color=color, linestyle="-", label=label))
    ax.legend(handles=handles, loc="lower right", title="ESSOS (-), SIMSOPT (--)", fontsize=14, title_fontsize=14)
    ax.set_yscale("log")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Average relative energy error")
    _finish(fig, save_path)


def _finish_bars(fig, ax, labels, ylabel, ylim, save_path, transparent):
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", which="both", linestyle="--", linewidth=0.6)
    _finish(fig, save_path, transparent)


def plot_single_bars(labels, values, *, ylabel, ylim=None, bar_width=0.6, legend_label=None, save_path=None,
                     transparent=False):
    """Plot a single-series log-scale bar chart and return the figure."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(np.arange(len(labels)), np.asarray(values, dtype=np.float64), bar_width, label=legend_label,
           color="darkorange", edgecolor="black")
    if legend_label is not None:
        ax.legend(fontsize=14)
    _finish_bars(fig, ax, labels, ylabel, ylim, save_path, transparent)
    return fig


def plot_grouped_bars(labels, values_a, values_b, *, label_a="ESSOS", label_b="SIMSOPT", ylabel, ylim=None,
                      save_path=None, transparent=False, legend_fontsize=14):
    """Plot a paired log-scale bar chart comparing two series and return the figure."""
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 6))
    for offset, values, label, color in ((-0.175, values_a, label_a, "red"), (0.175, values_b, label_b, "blue")):
        ax.bar(x + offset, np.asarray(values, dtype=np.float64), 0.35, label=label, color=color, edgecolor="black")
    ax.legend(fontsize=legend_fontsize)
    _finish_bars(fig, ax, labels, ylabel, ylim, save_path, transparent)
    return fig


def plot_trajectory_error_comparison(times_list, essos_trajectories, ref_trajectories, tolerances, *,
                                     velocity_ylabel=None, time_scale=1000.0, time_xlabel="Time (ms)",
                                     save_xyz_path=None, save_v_path=None):
    """Plot position (and optionally velocity) errors against the reference; return their time averages."""
    xyz_fig, xyz_ax = plt.subplots(figsize=(9, 6))
    v_fig, v_ax = plt.subplots(figsize=(9, 6)) if velocity_ylabel is not None else (None, None)
    xyz_errors, v_errors = [], []
    for idx, label in enumerate(tolerance_labels(tolerances)):
        times = np.asarray(times_list[idx], dtype=np.float64)
        essos = np.asarray(essos_trajectories[idx], dtype=np.float64)
        ref = np.stack([interpolate_reference_trajectory(trajectory, times) for trajectory in ref_trajectories[idx]])
        xyz = np.linalg.norm(essos[:, :, :3] - ref[:, :, :3], axis=2) / (np.linalg.norm(ref[:, :, :3], axis=2) + 1e-12)
        mean = np.mean(xyz, axis=0)
        xyz_errors.append(float(np.mean(mean)))
        xyz_ax.plot(times * time_scale, mean, label=label)
        if v_ax is None:
            continue
        if essos.shape[2] == 4:
            velocity = np.abs(ref[:, :, 3] - essos[:, :, 3]) / (np.abs(ref[:, :, 3]) + 1e-12)
        else:
            velocity = np.linalg.norm(essos[:, :, 3:] - ref[:, :, 3:], axis=2) / (
                np.linalg.norm(ref[:, :, 3:], axis=2) + 1e-12)
        mean = np.mean(velocity, axis=0)
        v_errors.append(float(np.mean(mean)))
        v_ax.plot(times * time_scale, mean, label=label)
    for fig, ax, ylabel, path in ((xyz_fig, xyz_ax, r"Relative $x,y,z$ Error", save_xyz_path),
                                  (v_fig, v_ax, velocity_ylabel, save_v_path)):
        if ax is None:
            continue
        ax.legend()
        ax.set_xlabel(time_xlabel)
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
        _finish(fig, path)
    return xyz_errors, v_errors
