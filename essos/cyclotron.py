"""Cold cyclotron resonance geometry in VMEC poloidal sections.

The model uses the field magnitude and the nonrelativistic resonance
2π f = h |q| |B| / m. It describes resonance locations for zero parallel
Doppler shift. Wave propagation, coupling, and absorbed power require additional
physics and inputs.
"""

from collections.abc import Mapping
from math import isfinite, pi
from numbers import Integral, Real

from .constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS

# Ion masses are nuclear masses. The deuteron mass is from CODATA 2022.
_SPECIES = {
    "electron": (ELECTRON_MASS, -ELEMENTARY_CHARGE),
    "proton": (PROTON_MASS, ELEMENTARY_CHARGE),
    "deuteron": (3.3435837768e-27, ELEMENTARY_CHARGE),
    "alpha": (ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE),
}
_RHO_MIN = 1e-4


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _integer(value, minimum):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


def cold_resonant_field(frequency_hz, species, harmonic):
    """Return the cold resonant |B| in tesla for a frequency in hertz."""
    if not isinstance(species, str) or species not in _SPECIES:
        raise ValueError("species must be electron, proton, deuteron, or alpha")
    if not _finite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be finite and positive")
    if not _integer(harmonic, 1):
        raise ValueError("harmonic must be a positive integer")
    mass, charge = _SPECIES[species]
    return float(frequency_hz) * (2 * pi * mass / abs(charge)) / int(harmonic)


def cold_detuning(field, points, frequency_hz, species, harmonic):
    """Return |B| minus the cold target in tesla for VMEC points (..., 3).

    Differentiate with respect to a positive scalar frequency, smooth field
    parameters or coordinates away from the axis. Species and harmonic are
    static. Invalid frequencies give NaN. Zero marks a resonance. Derivatives
    of a crossing location require a simple root on a tracked branch.
    """
    import jax
    import jax.numpy as jnp

    if getattr(field, "coordinates", None) != "vmec":
        raise ValueError("Cyclotron sections require a VMEC-coordinate equilibrium")
    scale = cold_resonant_field(1.0, species, harmonic)
    f = jnp.asarray(frequency_hz)
    if f.ndim or f.dtype.kind not in "iuf":
        raise ValueError("frequency_hz must be a real scalar")
    target = jnp.where(jnp.isfinite(f) & (f > 0), f, jnp.nan) * scale
    points = jnp.asarray(points)
    if points.shape[-1:] != (3,):
        raise ValueError("points must have shape (..., 3)")
    b = jax.lax.map(field.AbsB, points.reshape(-1, 3), batch_size=32)
    return b.reshape(points.shape[:-1]) - target


def validate_cyclotron(settings):
    """Validate cyclotron settings from Python or a parsed TOML table."""
    if not isinstance(settings, Mapping):
        raise ValueError("[cyclotron] must be a table")
    unknown = settings.keys() - {"toroidal_angles_deg", "radial_points", "poloidal_points", "resonances"}
    if unknown:
        raise ValueError(f"[cyclotron] unknown keys: {', '.join(sorted(unknown))}")
    angles = settings.get("toroidal_angles_deg", (0.0, 45.0))
    if not isinstance(angles, (list, tuple)) or not angles or not all(map(_finite, angles)):
        raise ValueError("[cyclotron] toroidal_angles_deg must be a nonempty list of finite angles")
    for name, default, minimum in (("radial_points", 65, 2), ("poloidal_points", 193, 3)):
        if not _integer(settings.get(name, default), minimum):
            raise ValueError(f"[cyclotron] {name} must be an integer of at least {minimum}")
    resonances = settings.get("resonances")
    if not isinstance(resonances, (list, tuple)) or not resonances:
        raise ValueError("[cyclotron] requires at least one [[cyclotron.resonances]] table")
    required = {"frequency_hz", "species", "harmonic"}
    for resonance in resonances:
        if (not isinstance(resonance, Mapping) or not required <= resonance.keys()
                or resonance.keys() - required - {"label"}):
            raise ValueError("[[cyclotron.resonances]] requires frequency_hz, species, harmonic, and allows label")
        try:
            cold_resonant_field(resonance["frequency_hz"], resonance["species"], resonance["harmonic"])
        except ValueError as error:
            raise ValueError(f"[[cyclotron.resonances]] {error}") from error
        if "label" in resonance and (not isinstance(resonance["label"], str) or not resonance["label"].strip()):
            raise ValueError("[[cyclotron.resonances]] label must be a nonempty string")


def cyclotron_layers(field, settings):
    """Sample VMEC sections and return a dict of named NumPy arrays.

    The R_m, Z_m, and B_T arrays are indexed by toroidal angle, radial point,
    and poloidal angle. s = rho² is normalized toroidal flux. The radial grid
    starts just off the magnetic axis, and the poloidal grid repeats the seam.
    The target fields and resonance metadata follow the input order. The
    contour_in_sampled_range array gives the strict range test for each
    (toroidal angle, resonance) pair.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    validate_cyclotron(settings)
    if getattr(field, "coordinates", None) != "vmec":
        raise ValueError("Cyclotron sections require a VMEC-coordinate equilibrium")
    angles = np.asarray(settings.get("toroidal_angles_deg", (0.0, 45.0)), dtype=float)
    s = np.linspace(_RHO_MIN, 1, settings.get("radial_points", 65))**2
    theta = np.linspace(0, 2 * pi, settings.get("poloidal_points", 193))
    ss, tt = np.meshgrid(s, theta, indexing="ij")

    def sample(point):
        xyz = field.to_xyz(point)
        return jnp.stack((jnp.hypot(xyz[0], xyz[1]), xyz[2], field.AbsB(point)))

    # Reuse one compilation for the sections, keeping the Fourier work arrays bounded.
    evaluate = jax.jit(lambda points: jax.lax.map(sample, points, batch_size=32))
    sections = []
    for phi in np.deg2rad(angles):
        points = jnp.asarray(np.stack((ss, tt, np.full_like(ss, phi)), axis=-1).reshape(-1, 3))
        sections.append(np.asarray(evaluate(points)).reshape(*ss.shape, 3))
    R, Z, B = np.moveaxis(np.stack(sections), -1, 0)
    if not (np.isfinite(R).all() and np.isfinite(Z).all() and np.isfinite(B).all()):
        raise ValueError("Cyclotron section sampling produced nonfinite geometry or |B|")
    resonances = settings["resonances"]
    targets = np.array([cold_resonant_field(r["frequency_hz"], r["species"], r["harmonic"]) for r in resonances])
    labels = [r.get("label", f'{r["species"]}, {r["frequency_hz"]:.5g} Hz (h={r["harmonic"]})')
              for r in resonances]
    b_min, b_max = B.min(axis=(1, 2)), B.max(axis=(1, 2))
    return {
        "s": s, "theta_rad": theta, "toroidal_angles_deg": angles, "R_m": R, "Z_m": Z, "B_T": B,
        "species": np.asarray([r["species"] for r in resonances]),
        "frequency_hz": np.asarray([r["frequency_hz"] for r in resonances], dtype=float),
        "harmonic": np.asarray([r["harmonic"] for r in resonances]),
        "label": np.asarray(labels), "resonant_B_T": targets, "b_min_T": b_min, "b_max_T": b_max,
        "contour_in_sampled_range": (b_min[:, None] < targets) & (targets < b_max[:, None]),
    }


def _figure(data):
    import matplotlib.pyplot as plt
    import numpy as np

    from matplotlib.lines import Line2D

    count = len(data["toroidal_angles_deg"])
    cols = min(count, 3)
    rows = (count + cols - 1) // cols
    legend_cols = min(len(data["label"]) + 1, cols)
    legend_height = 0.30 * ((len(data["label"]) + legend_cols) // legend_cols)
    height_ratios = [4.1] * rows + [legend_height]
    fig = plt.figure(figsize=(4.6 * cols, sum(height_ratios) + 0.3), layout="constrained")
    grid = fig.add_gridspec(rows + 1, cols, height_ratios=height_ratios)
    styles = [(f"C{j % 10}", ("solid", "dashed", "dotted", "dashdot")[j % 4])
              for j in range(len(data["label"]))]
    handles = [Line2D([], [], color="0.2", linewidth=1.3, label="Plasma boundary")]
    for (color, style), label, target in zip(styles, data["label"], data["resonant_B_T"]):
        handles.append(Line2D([], [], color=color, linestyle=style, linewidth=1.8, label=f"{label} · {target:.4g} T"))

    for i, angle in enumerate(data["toroidal_angles_deg"]):
        ax = fig.add_subplot(grid[i // cols, i % cols])
        R, Z, B = (data[name][i] for name in ("R_m", "Z_m", "B_T"))
        flux = np.broadcast_to(data["s"][:, None], B.shape)
        ax.contour(R, Z, flux, levels=[0.25, 0.5, 0.75], colors="0.8", linewidths=0.8)
        ax.plot(R[-1], Z[-1], color="0.2", linewidth=1.3)
        exists = data["contour_in_sampled_range"][i]
        for j in np.flatnonzero(exists):
            color, style = styles[j]
            ax.contour(R, Z, B, levels=[data["resonant_B_T"][j]], colors=[color], linestyles=style, linewidths=1.8)
        title = f"φ = {angle:g}° · sampled |B| {data['b_min_T'][i]:.3g}–{data['b_max_T'][i]:.3g} T"
        if not exists.all():
            title += "\nNo contour for " + ", ".join(data["label"][~exists])
        ax.set(xlabel="R (m)", ylabel="Z (m)", aspect="equal", title=title)
    legend = fig.add_subplot(grid[-1, :])
    legend.set_axis_off()
    legend.legend(handles=handles, loc="center", ncol=legend_cols, frameon=False, fontsize="small")
    fig.suptitle("Cold cyclotron resonance layers")
    return fig


def run_cyclotron(field, settings, out, *, equilibrium=None):
    """Write the section archive and optional figure and return a JSON-ready summary.

    The output object provides path(name), figure(name, figure), and a
    settings mapping with the figures flag, as in the ESSOS command line.
    Pass the source name as equilibrium to record it in the outputs.
    """
    import numpy as np

    data = cyclotron_layers(field, settings)
    np.savez_compressed(out.path("cyclotron_layers.npz"), **data, equilibrium=equilibrium or "")
    if out.settings["figures"]:
        out.figure("cyclotron_layers", _figure(data))
    return {
        "model": "cold_cyclotron_geometry",
        "equilibrium": equilibrium,
        "grid": {"radial_points": len(data["s"]), "poloidal_points": len(data["theta_rad"]),
                 "s_min": float(data["s"][0]), "s_max": float(data["s"][-1])},
        "resonances": [
            {"species": str(species), "frequency_hz": float(f), "harmonic": int(h), "label": str(label),
             "resonant_B_T": float(target)}
            for species, f, h, label, target in zip(
                data["species"], data["frequency_hz"], data["harmonic"], data["label"], data["resonant_B_T"])
        ],
        "sections": [
            {"toroidal_angle_deg": float(phi), "b_min_T": float(low), "b_max_T": float(high),
             "contour_in_sampled_range": included.tolist()}
            for phi, low, high, included in zip(data["toroidal_angles_deg"], data["b_min_T"], data["b_max_T"],
                                                data["contour_in_sampled_range"])
        ],
    }
