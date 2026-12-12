"""Extract Poincaré sections and estimate signed rotational transform from saved trajectories."""

import numpy as np

__all__ = ["section_crossings", "iota_from_crossings"]

_TURN = 2 * np.pi


def _field_period_count(nfp):
    if not isinstance(nfp, (int, np.integer)) or isinstance(nfp, bool) or nfp < 1:
        raise ValueError("nfp must be a positive integer")
    return int(nfp)


def _crossing_steps(phase, phi, *, incoming, period=_TURN):
    """Return each crossing's step index, linear fraction, and integer section level."""
    turns = (phase - phi) / period
    if incoming:
        nearest = np.rint(turns)
        on_section = np.abs(turns - nearest) <= 8 * np.spacing(np.maximum(np.abs(turns), 1.0))
        turns = np.where(on_section, nearest, turns)
        before, after = turns[:-1], turns[1:]
        increasing = after > before
        levels = np.where(increasing, np.floor(before) + 1, np.ceil(before) - 1)
        crossings = np.where(increasing, levels <= after, levels >= after) & (after != before)
        index = np.flatnonzero(crossings)
        levels = levels[index]
        if period < np.pi:
            direction = np.where(increasing[index], 1, -1)
            count = np.floor(direction * (after[index] - levels)).astype(int) + 1
            if np.any(count > 1):
                offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
                levels = np.repeat(levels, count) + offset * np.repeat(direction, count)
                index = np.repeat(index, count)
        fraction = (levels - before[index]) / (after[index] - before[index])
    else:
        # The existing plot and CLI sections use floor bins. An exact hit belongs
        # to the incoming step for increasing phase and to the outgoing step otherwise.
        bins = np.floor(turns)
        index = np.flatnonzero(np.diff(bins))
        delta = phase[index + 1] - phase[index]
        levels = bins[index] + (delta > 0)
        fraction = (phi + period * levels - phase[index]) / delta
    return index, fraction, levels


def _interpolate(values, index, fraction):
    return values[index] + fraction * (values[index + 1] - values[index])


def section_crossings(trajectory, *, phi=0.0, nfp=1):
    """Return signed section levels and (R, Z) where a Cartesian trace crosses phi.

    trajectory has columns x, y, z in metres. Further columns are ignored.
    phi is the section angle in radians, measured from positive X toward
    positive Y. The saved azimuth must change by less than pi between samples
    for unwrapping to recover the toroidal phase. The trace ends at its first
    non-finite point. A sample on the section belongs to the incoming step, and
    a trace starting on the section contributes after its first advance.
    For an nfp-fold toroidally symmetric field, use nfp to sample symmetry-
    equivalent sections at phi + k * 2*pi/nfp. The signed integers k
    count full toroidal turns when nfp = 1 and field periods otherwise.
    """
    nfp = _field_period_count(nfp)
    xyz = np.asarray(trajectory)[:, :3]
    invalid = np.flatnonzero(~np.isfinite(xyz).all(axis=1))
    if invalid.size:
        xyz = xyz[:invalid[0]]
    x, y, z = xyz.T
    phase = np.unwrap(np.arctan2(y, x))
    index, fraction, levels = _crossing_steps(phase, phi, incoming=True, period=_TURN / nfp)
    return levels.astype(int), _interpolate(np.hypot(x, y), index, fraction), _interpolate(z, index, fraction)


def iota_from_crossings(winding, radius, height, axis_radius, axis_height, *, nfp=1):
    """Estimate poloidal turns per toroidal turn about the magnetic axis on the section.

    The geometric poloidal angle increases from the outboard side toward positive Z.
    Its advance between consecutive crossings must be less than pi in magnitude.
    Supply the same nfp used to find the crossings. Returns None for crossings
    on the axis, fewer than two crossings, or zero net toroidal winding.
    """
    nfp = _field_period_count(nfp)
    if len(winding) < 2:
        return None
    toroidal_turns = (winding[-1] - winding[0]) / nfp
    if toroidal_turns == 0:
        return None
    dr = np.asarray(radius) - axis_radius
    dz = np.asarray(height) - axis_height
    if np.any((dr == 0) & (dz == 0)):
        return None
    theta = np.unwrap(np.arctan2(dz, dr))
    return (theta[-1] - theta[0]) / (_TURN * toroidal_turns)


def _cartesian_sections(trajectories, phi):
    """CLI sections with Cartesian interpolation and one line index per point."""
    radius, height, line = [], [], []
    for i, xyz in enumerate(trajectories):
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        angle = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
        index, fraction, _ = _crossing_steps(angle, phi, incoming=False)
        x, y, z = _interpolate(xyz, index, fraction[:, None]).T
        radius.append(np.hypot(x, y))
        height.append(z)
        line.append(np.full(index.size, i))
    return np.concatenate(radius), np.concatenate(height), np.concatenate(line)


def _plot_sections(trajectories, times, native_angles, shifts, orientation, length, ax, show, color, **kwargs):
    import matplotlib.pyplot as plt
    from matplotlib.colors import is_color_like

    kwargs.setdefault('s', 0.5)
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot()
    shifts = np.asarray(shifts, dtype=float)
    trajectories = np.asarray(trajectories)
    times = np.asarray(times)
    plotting_data = []
    for shift in shifts:
        sections = []
        for trace_index, trace in enumerate(trajectories):
            x, y, z = trace[:, :3].T
            if orientation == 'toroidal':
                phase = (np.asarray(native_angles[trace_index]) if native_angles is not None
                         else np.unwrap(np.arctan2(y, x)))
                indices, fraction, _ = _crossing_steps(phase, shift, incoming=False)
                first, second = np.hypot(x, y), z
            elif orientation == 'z':
                values = z - shift
                indices = np.flatnonzero(values[:-1] * values[1:] <= 0.0)
                denominator = values[indices] - values[indices + 1]
                valid = denominator != 0.0
                indices = indices[valid]
                fraction = values[indices] / denominator[valid]
                first, second = x, y
            else:
                raise ValueError("orientation must be 'toroidal' or 'z'")
            fraction = np.clip(fraction, 0.0, 1.0)
            section_time = _interpolate(times, indices, fraction)
            first_section = _interpolate(first, indices, fraction)
            second_section = _interpolate(second, indices, fraction)
            count = int(len(indices) * length)
            sections.append((first_section[:count], second_section[:count], section_time[:count]))

        colors = plt.cm.ocean(np.linspace(0, 0.8, len(sections)))
        color_is_time = isinstance(color, str) and color == "time"
        per_trajectory_color = (color is not None and not color_is_time
                                and not is_color_like(color) and len(color) == len(sections))
        for i, (X_plot, Y_plot, T_plot) in enumerate(sections):
            plotting_data.append((X_plot, Y_plot, T_plot))
            if color_is_time:
                ax.scatter(X_plot, Y_plot, c=T_plot, **kwargs)
            else:
                if color is None:
                    c = [colors[i]]
                elif per_trajectory_color:
                    c = color[i]
                else:
                    c = color
                ax.scatter(X_plot, Y_plot, c=c, **kwargs)

    if orientation == 'toroidal':
        plt.xlabel('R',fontsize = 18)
        plt.ylabel('Z',fontsize = 18)
    elif orientation == 'z':
        plt.xlabel('X',fontsize = 18)
        plt.xlabel('Y',fontsize = 18)
    plt.axis('equal')
    plt.grid()
    plt.tight_layout()
    if show:
        plt.show()

    return plotting_data
