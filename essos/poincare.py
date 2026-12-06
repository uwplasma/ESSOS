"""Rotational transform from the phi = 0 crossings of a traced field line."""

import numpy as np


def section_crossings(trajectory):
    """Return the signed toroidal turns and (R, Z) at the phi = 0 section.

    ``trajectory`` has columns ``x, y, z`` (more columns are ignored). The saved
    toroidal phase must advance by less than pi between samples so that the
    azimuth can be unwrapped. The trace is cut at its first non-finite point. A
    trace that starts on the section contributes after its first advance, not at
    its initial point, and an endpoint exactly on the section belongs to its
    incoming step. The returned winding is negative when the trace runs toward
    decreasing phi, so a reversed trace unwinds.
    """
    trajectory = np.asarray(trajectory)
    finite = np.isfinite(trajectory[:, :3]).all(axis=1)
    if not finite.all():
        trajectory = trajectory[:np.flatnonzero(~finite)[0]]
    x, y, z = trajectory[:, :3].T
    turns = np.unwrap(np.arctan2(y, x)) / (2 * np.pi)
    nearest_turn = np.rint(turns)
    at_section = np.abs(turns - nearest_turn) <= 8 * np.spacing(np.maximum(np.abs(turns), 1.0))
    turns = np.where(at_section, nearest_turn, turns)
    before, after = turns[:-1], turns[1:]
    increasing = after > before
    level = np.where(increasing, np.floor(before) + 1, np.ceil(before) - 1)
    crosses = np.where(increasing, level <= after, level >= after) & (after != before)
    index = np.flatnonzero(crosses)
    winding = level[index].astype(int)
    fraction = (level[index] - before[index]) / (after[index] - before[index])
    radius = np.hypot(x, y)
    return winding, radius[index] + fraction * np.diff(radius)[index], z[index] + fraction * np.diff(z)[index]


def rotational_transform(winding, radius, height, axis_radius, axis_height):
    """Estimate iota from section crossings around the axis point (R, Z).

    Consecutive section angles must differ by less than pi. Returns ``None`` when
    the net toroidal winding is zero.
    """
    toroidal_turns = winding[-1] - winding[0]
    if toroidal_turns == 0:
        return None
    theta = np.unwrap(np.arctan2(height - axis_height, radius - axis_radius))
    return (theta[-1] - theta[0]) / (2 * np.pi * toroidal_turns)
