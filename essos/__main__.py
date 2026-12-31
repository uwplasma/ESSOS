"""ESSOS command line: ``essos case.toml`` (or ``python -m essos case.toml``).

A case file has a [field] table and one or more of [optimize], [qfm], [dipoles], [cyclotron] and [trace]; [[species]] tables add a collisional
background and [output] names the files. Every key has a default unless it is marked required: quantities ESSOS
defines (alpha mass, charge and energy, tolerances, step limits) are read from the library, coil sizes and penalty
thresholds are derived from the equilibrium. Relative input paths are read from the folder of the case file,
outputs go to [output] directory, named after the case file. 500 3.52 MeV alphas born at random on the surface
s = 0.25 (normalized toroidal flux, 0 the axis, 1 the boundary) of a VMEC equilibrium, with a random pitch, traced for
10 ms; orbits leaving the boundary are lost::

    [field]
    wout = "wout.nc"

    [trace]
    s = 0.25
    particles = 500
    time_s = 1e-2

Tables and keys:

"""
import math
import sys
import warnings
from pathlib import Path
from typing import NamedTuple

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


class Library(NamedTuple):
    """The default of keyword ``name`` of ``owner`` in ESSOS, in units of the constant ``unit`` of essos.constants."""
    owner: str
    name: str
    unit: str = ""

    def value(self):
        import inspect

        import essos.constants
        import essos.dynamics
        import essos.objective_functions
        import essos.surfaces
        owner = (getattr(essos.dynamics, self.owner, None) or getattr(essos.objective_functions, self.owner, None)
                 or getattr(essos.surfaces, self.owner))
        value = inspect.signature(owner).parameters[self.name].default
        return value / getattr(essos.constants, self.unit) if self.unit else value


class Derived(str):
    """A default computed from the other inputs; the text says how."""


REQUIRED = Derived("required")


class Key(NamedTuple):
    kind: str
    default: object
    unit: str
    meaning: str


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _numbers(v):
    return v if isinstance(v, list) else [v]


KINDS = {
    "path": ("a file path", lambda v: isinstance(v, str) and v.strip() != ""),
    "text": ("a string", lambda v: isinstance(v, str)),
    "flag": ("true or false", lambda v: isinstance(v, bool)),
    "count": ("a positive integer", lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0),
    "signed": ("an integer", lambda v: isinstance(v, int) and not isinstance(v, bool)),
    "real": ("a number", _number),
    "integer": ("a non-negative integer", lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0),
    "positive": ("a positive number", lambda v: _number(v) and v > 0),
    "weight": ("a non-negative number", lambda v: _number(v) and v >= 0),
    "nonzero": ("a non-zero number", lambda v: _number(v) and v != 0),
    "s": ("a number in [0, 1] or a list of them",
          lambda v: _numbers(v) != [] and all(_number(x) and 0 <= x <= 1 for x in _numbers(v))),
    "pitch": ("a number in [-1, 1] or a list of them",
              lambda v: _numbers(v) != [] and all(_number(x) and -1 <= x <= 1 for x in _numbers(v))),
    "profile": ("a positive number or a list of them",
                lambda v: _numbers(v) != [] and all(_number(x) and x > 0 for x in _numbers(v))),
    "grid": ("an increasing list of numbers in [0, 1]", lambda v: isinstance(v, list) and len(v) > 1
             and all(_number(x) and 0 <= x <= 1 for x in v) and all(a < b for a, b in zip(v, v[1:]))),
    "points": ("a list of [x, y, z] or [s, theta, phi] triples", lambda v: isinstance(v, list) and v != []
               and all(isinstance(p, list) and len(p) == 3 and all(map(_number, p)) for p in v)),
    "angles": ("a list of angles in degrees", lambda v: isinstance(v, list) and v and all(map(_number, v))),
    "layers": ("a list of resonance tables", lambda v: isinstance(v, list) and v and all(isinstance(r, dict) for r in v)),
    "birth": ('"surface" or "volume"', lambda v: v in ("surface", "volume")),
    "collision_solver": ('"native" or "diffrax"', lambda v: v in ("native", "diffrax")),
    "model": ('"guiding_center", "boozer", "full_orbit" or "field_line"',
              lambda v: v in ("guiding_center", "boozer", "full_orbit", "field_line")),
}

SCHEMA = {
    "field": {
        "wout": Key("path", None, "", "VMEC wout, DESC output (.h5) or GVEC state (*_State_*.dat) file; orbits "
                     "leaving its boundary are lost"),
        "coils": Key("path", None, "", "coils saved by Coils.to_json, traced in instead of the wout field"),
        "electric_field": Key("path", None, "V/m", "HDF5 file of Er(rho), datasets rho and Er; needs wout, no coils"),
        "scale_to_aries_cs": Key("flag", Derived("true; false with coils"), "",
                                 "scale the wout to ARIES-CS size (<B> 5.8646 T, a 1.7044 m); "
                                 "true with coils is an error"),
    },
    "optimize": {
        "coils_per_half_period": Key("count", Library("optimize_coils_for_wout", "coils_per_half_period"), "",
                                     "coils optimized for the wout boundary, per half field period"),
        "order": Key("count", Library("optimize_coils_for_wout", "order"), "", "Fourier modes of each coil coordinate"),
        "segments": Key("count", Library("optimize_coils_for_wout", "segments"), "", "points along each coil"),
        "major_radius_m": Key("positive", Derived("R"), "m", "major radius of the initial circular coils"),
        "minor_radius_m": Key("positive", Derived("R / 2"), "m", "minor radius of the initial circular coils"),
        "max_length_m": Key("positive", Derived("3 pi minor_radius_m"), "m", "coil length above which it is penalized"),
        "max_curvature_per_m": Key("positive", Derived("5 / R"), "1/m", "curvature above which it is penalized"),
        "min_coil_distance_m": Key("positive", Derived("R / 10"), "m",
                                   "coil-coil distance below which it is penalized"),
        "min_surface_distance_m": Key("positive", Derived("3 R / 10"), "m",
                                      "coil-boundary distance below which it is penalized"),
        "max_force_per_m": Key("positive", Derived("P R, P = B^2 / (2 mu_0)"), "N/m",
                               "force per unit length above which it is penalized; B the mean on-axis field"),
        "max_net_force_N": Key("positive", Derived("P R^2"), "N", "net force on a coil above which it is penalized"),
        "max_net_torque_N_m": Key("positive", Derived("P R^3 / 10"), "N m",
                                  "net torque on a coil, about its centroid, above which it is penalized"),
        "conductor_radius_m": Key("positive", Derived("R / 20"), "m",
                                  "radius of the circular conductor, for the self force"),
        "length_weight": Key("weight", Library("optimize_coils_for_wout", "length_weight"), "",
                             "weight of the length penalty; 0 turns it off"),
        "curvature_weight": Key("weight", Library("optimize_coils_for_wout", "curvature_weight"), "",
                                "weight of the curvature penalty"),
        "coil_distance_weight": Key("weight", Library("optimize_coils_for_wout", "coil_distance_weight"), "",
                                    "weight of the coil-coil distance penalty"),
        "surface_distance_weight": Key("weight", Library("optimize_coils_for_wout", "surface_distance_weight"), "",
                                       "weight of the coil-boundary distance penalty"),
        "arclength_weight": Key("weight", Library("optimize_coils_for_wout", "arclength_weight"), "",
                                "weight of the variance of the arclength element along each coil"),
        "force_weight": Key("weight", Library("optimize_coils_for_wout", "force_weight"), "",
                            "weight of the force per unit length penalty"),
        "net_force_weight": Key("weight", Library("optimize_coils_for_wout", "net_force_weight"), "",
                                "weight of the net force penalty"),
        "net_torque_weight": Key("weight", Library("optimize_coils_for_wout", "net_torque_weight"), "",
                                 "weight of the net torque penalty"),
        "max_evaluations": Key("count", Library("optimize_coils_for_wout", "max_evaluations"), "",
                               "L-BFGS-B evaluations of the objective and its gradient at each order. A line search can "
                               "end slightly past it. Lower it for a quick run"),
        "start_order": Key("count", Library("optimize_coils_for_wout", "start_order"), "",
                           "optimize at this order first, then raise it by two up to order, each from the coils of the "
                           "order below. A value of order or more starts at order directly"),
    },
    "trace": {
        "s": Key("s", 0.25, "", "start surface s = psi / psi_edge: 0 axis, 1 boundary; a list is dealt to the particles "
                 "in turn (needs wout)"),
        "birth": Key("birth", "surface", "", "surface: on s, with density sqrt(g); volume: the D-T alpha source "
                     "n^2 <sigma v>(T) sqrt(g) over 0 < s < 1, n = 1 - s^birth_density_exponent, T = "
                     "birth_temperature_keV (1 - s)"),
        "birth_density_exponent": Key("positive", 5.0, "", "volume births: D and T densities ~ 1 - s^k"),
        "birth_temperature_keV": Key("positive", 11.5, "keV", "volume births: on-axis ion temperature"),
        "model": Key("model", "guiding_center", "", "guiding_center, boozer (guiding centers in Boozer coordinates, "
                     "from the wout), full_orbit (needs coils) or field_line"),
        "boozer_modes": Key("count", 16, "", "model boozer: poloidal and toroidal harmonics of the Boozer transform"),
        "particles": Key("count", 500, "", "particles (field lines) launched"),
        "time_s": Key("positive", 1e-2, "s", "time traced"),
        "toroidal_turns": Key("positive", 50.0, "", "field lines: toroidal turns traced"),
        "energy_eV": Key("positive", Library("Particles", "energy", "ONE_EV"), "eV", "kinetic energy"),
        "mass_amu": Key("positive", Library("Particles", "mass", "ATOMIC_MASS_UNIT"), "amu", "mass"),
        "charge_e": Key("nonzero", Library("Particles", "charge", "ELEMENTARY_CHARGE"), "e", "charge"),
        "positions": Key("points", None, "m", "start points instead: x, y, z, or s, theta, phi in a wout field"),
        "pitch": Key("pitch", Derived("random in [-1, 1)"), "", "v_parallel / v, one value or one per particle"),
        "seed": Key("integer", 42, "", "seed of the random births, pitches and collisions"),
        "tolerance": Key("positive", Library("Tracing", "rtol"), "", "relative error per step"),
        "timestep_s": Key("positive", 1e-8, "s", "first trial step; the smallest step with collisions "
                          "(Tracing in Python: at most 0.15 / nu_max with single collisions in a gas)"),
        "saved_times": Key("count", Derived("100, or 100 per turn for field lines"), "",
                           "equally spaced times at which the states are saved"),
        "max_steps": Key("count", Library("Tracing", "max_steps"), "", "steps after which an orbit has failed"),
        "collision_solver": Key("collision_solver", Library("Tracing", "collision_solver"), "",
                                "native for Cartesian guiding centres with Coulomb collisions, diffrax otherwise"),
        "spatial_diffusion": Key("flag", Library("Tracing", "spatial_diffusion"), "",
                                 "collisions: the cross-field step of the guiding centre (requires coils and species)"),
    },
    "perturbation": {
        "m": Key("integer", REQUIRED, "", "poloidal mode number of the wave"),
        "n": Key("signed", REQUIRED, "", "toroidal mode number, including the field-period factor: the phase is m theta - n phi + omega t"),
        "omega_rad_s": Key("nonzero", REQUIRED, "rad/s", "angular frequency"),
        "amplitude_V": Key("real", REQUIRED, "V", "coefficient of the electrostatic potential Phi = amplitude s^(m/2) sin(phase); the "
                           "vector potential alpha follows from E_parallel = 0"),
        "phase_rad": Key("real", 0.0, "rad", "phase at t = 0"),
        "radial_center": Key("real", 0.5, "", "center in s of the Gaussian envelope"),
        "radial_width": Key("positive", None, "", "width in s of the Gaussian envelope; without it the wave has none"),
    },
    "cyclotron": {
        "toroidal_angles_deg": Key("angles", [0.0, 45.0], "deg", "toroidal sections of the equilibrium"),
        "radial_points": Key("count", 65, "", "radial samples per section"),
        "poloidal_points": Key("count", 193, "", "poloidal samples per surface"),
        "resonances": Key("layers", REQUIRED, "", "tables with species, frequency_hz, harmonic and optional label"),
    },
    "qfm": {
        "s": Key("positive", 1.0, "", "flux surface of the wout where the search starts, 0 < s <= 1; it also sets "
                 "the Fourier resolution"),
        "volume_m3": Key("positive", Derived("that of the start surface"), "m^3", "volume enclosed by the QFM surface"),
        "ntheta": Key("count", 40, "", "poloidal grid points of the quadratic flux"),
        "nphi": Key("count", Derived("20 nfp"), "", "toroidal grid points over the torus"),
        "max_iterations": Key("count", Library("qfm_surface", "maxiter"), "", "Levenberg-Marquardt steps"),
        "tolerance": Key("positive", Library("qfm_surface", "tol"), "",
                         "quadratic flux, half the area mean of ``(B.n/|B|)^2``, at which the search stops"),
    },
    "dipoles": {
        "max_moment_A_m2": Key("positive", REQUIRED, "A m^2", "largest magnitude of each dipole moment"),
        "offset_m": Key("positive", Derived("a, the minor radius"), "m",
                        "distance of the dipole surface outside the wout boundary"),
        "ntheta": Key("count", 16, "", "dipoles poloidally"),
        "nphi": Key("count", Derived("32 nfp"), "", "dipoles toroidally over the torus"),
        "toroidal_field_T": Key("positive", Derived("<B> of the wout"), "T",
                                "background B0 R0 / R at the major radius, without coils; with coils they are the "
                                "background"),
        "plasma_ntheta": Key("count", 32, "", "poloidal points of the normal field on the boundary"),
        "plasma_nphi": Key("count", Derived("32 nfp"), "", "toroidal points of the normal field on the boundary"),
        "max_iterations": Key("count", 500, "", "L-BFGS-B iterations"),
    },
    "species": {
        "name": Key("text", "", "", "label"),
        "charge_e": Key("nonzero", REQUIRED, "e", "charge"),
        "mass_amu": Key("positive", REQUIRED, "amu", "mass"),
        "density_m3": Key("profile", REQUIRED, "m^-3", "density, or its values on s"),
        "temperature_eV": Key("profile", REQUIRED, "eV", "temperature, or its values on s"),
        "s": Key("grid", None, "", "radial grid of list-valued densities and temperatures"),
    },
    "output": {
        "directory": Key("path", ".", "", "folder of the outputs, created if missing"),
        "prefix": Key("text", Derived("name of the case file"), "", "start of every output file name"),
        "figures": Key("flag", True, "", "PNG figures of the coils, optimization, orbits, losses, energy or Poincare"),
        "vtk": Key("flag", False, "", "VTK files for ParaView: coils, boundary with ``|B|``, ``B.n/|B|``, orbits, lines"),
        "vtk_particles": Key("count", 100, "", "orbits or field lines written to VTK, evenly picked"),
    },
}
LINE_ONLY = {"toroidal_turns"}
BOOZER_ONLY = {"boozer_modes"}
PARTICLE_ONLY = {"s", "birth", "birth_density_exponent", "birth_temperature_keV", "time_s", "energy_eV", "mass_amu",
                 "charge_e", "pitch", "timestep_s"}
TRACING = {"tolerance": "rtol", "timestep_s": "timestep", "saved_times": "times_to_trace", "max_steps": "max_steps",
           "spatial_diffusion": "spatial_diffusion", "collision_solver": "collision_solver"}
PARTICLES = {"energy_eV": ("energy", "ONE_EV"), "mass_amu": ("mass", "ATOMIC_MASS_UNIT"),
             "charge_e": ("charge", "ELEMENTARY_CHARGE")}


def _shown(default):
    if isinstance(default, Library):
        default = default.value()
    if default is None or isinstance(default, Derived):
        return default or "none"
    if isinstance(default, bool):
        return str(default).lower()
    if isinstance(default, str):
        return f'"{default}"'
    return f"{default:.6g}" if isinstance(default, float) else str(default)


def reference():
    """The tables and keys with their defaults, units and meanings, as reStructuredText simple tables."""
    blocks = []
    for table, keys in SCHEMA.items():
        rows = [("key", "default", "unit", "meaning")] + [(k, _shown(key.default), key.unit, key.meaning)
                                                          for k, key in keys.items()]
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        rule = "  ".join("=" * w for w in widths)
        lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
        blocks.append(f"``[{'[species]' if table == 'species' else table}]``\n\n"
                      + "\n".join([rule, lines[0], rule, *lines[1:], rule]))
    return "\n\n".join(blocks) + "\n"


def _check_table(section, table, keys):
    if not isinstance(table, dict):
        raise ValueError(f"{section} must be a table")
    for key, value in table.items():
        if key not in keys:
            import difflib
            hint = "".join(f" (did you mean {m}?)" for m in difflib.get_close_matches(key, keys, 1))
            raise ValueError(f"{section}: unknown key {key}{hint}; valid keys: {', '.join(keys)}")
        description, valid = KINDS[keys[key].kind]
        if not valid(value):
            shown = repr(value) if len(repr(value)) < 60 else repr(value)[:57] + "..."
            raise ValueError(f"{section} {key}: expected {description}, got {shown}")
    missing = [k for k, key in keys.items() if key.default is REQUIRED and k not in table]
    if missing:
        raise ValueError(f"{section} needs {', '.join(missing)}")


def settings(table, given):
    """The keys of ``table`` that have a value: those given, then the plain and library defaults."""
    values = {k: key.default.value() if isinstance(key.default, Library) else key.default
              for k, key in SCHEMA[table].items() if not isinstance(key.default, Derived) and key.default is not None}
    return {**values, **given}


def check(parameters, folder="."):
    """Raise ValueError, naming the table and key, unless ``parameters`` (a parsed case file) can run."""
    for name in parameters:
        if name not in SCHEMA:
            import difflib
            hint = "".join(f" (did you mean {m}?)" for m in difflib.get_close_matches(name, SCHEMA, 1))
            raise ValueError(f"unknown table [{name}]{hint}; valid tables: {', '.join(SCHEMA)}")
    species = parameters.get("species", [])
    if not isinstance(species, list):
        raise ValueError("[[species]] must be an array of tables: write [[species]] above each species")
    for i, table in enumerate(species):
        _check_table(f"[[species]] {i + 1}", table, SCHEMA["species"])
    for name, table in parameters.items():
        if name != "species":
            _check_table(f"[{name}]", table, SCHEMA[name])
    field, trace = parameters.get("field", {}), parameters.get("trace")
    if not field:
        raise ValueError("needs a [field] table with wout and/or coils")
    if not parameters.keys() & {"optimize", "qfm", "dipoles", "cyclotron", "trace"}:
        raise ValueError("needs an [optimize], [qfm], [dipoles], [cyclotron] or [trace] table")
    for key, path in field.items():
        if SCHEMA["field"][key].kind == "path" and not (Path(folder) / path).is_file():
            raise ValueError(f"[field] {key}: no file {Path(folder) / path}")
    if "wout" not in field and "coils" not in field:
        raise ValueError("[field] needs wout and/or coils")
    if "optimize" in parameters and ("wout" not in field or "coils" in field):
        raise ValueError("[optimize] needs [field] wout and no coils: it optimizes coils for the wout boundary")
    if field.get("scale_to_aries_cs") and ("wout" not in field or "coils" in field):
        raise ValueError("[field] scale_to_aries_cs = true needs wout and no coils: coils have a size of their own")
    if "electric_field" in field and ("wout" not in field or "coils" in field or "optimize" in parameters):
        raise ValueError("[field] electric_field needs wout and no coils: Er is given on its flux surfaces")
    if "cyclotron" in parameters:
        from essos.cyclotron import validate_cyclotron
        if "wout" not in field or "coils" in field or "optimize" in parameters:
            raise ValueError("[cyclotron] needs a wout without coils or coil optimization")
        validate_cyclotron(settings("cyclotron", parameters["cyclotron"]))
    if "qfm" in parameters:
        if "wout" not in field or ("coils" not in field and "optimize" not in parameters):
            raise ValueError("[qfm] needs [field] wout, for the start surface, and coils from [field] coils or "
                             "[optimize]: it finds a flux surface of the coil field")
        if not parameters["qfm"].get("s", 1.0) <= 1:
            raise ValueError("[qfm] s: expected a number in (0, 1]")
    if "dipoles" in parameters and ("wout" not in field or "optimize" in parameters or "electric_field" in field):
        raise ValueError("[dipoles] needs [field] wout, the target boundary, with coils or alone, and no [optimize] or "
                         "electric_field")
    if "dipoles" in parameters and "coils" in field and "toroidal_field_T" in parameters["dipoles"]:
        raise ValueError("[dipoles] toroidal_field_T is unused when [field] coils supplies the background")
    if species and trace is None:
        raise ValueError("[[species]] needs a [trace] table")
    if trace is None:
        if "perturbation" in parameters:
            raise ValueError("[perturbation] needs a [trace] table")
        return
    model = trace.get("model", "guiding_center")
    if trace.get("collision_solver") == "native" and (not species or model != "guiding_center"):
        raise ValueError("[trace] collision_solver = 'native' requires guiding_center with [[species]]")
    if trace.get("spatial_diffusion") and (not species or model != "guiding_center" or
                                            not ("coils" in field or "optimize" in parameters)):
        raise ValueError("[trace] spatial_diffusion requires guiding_center with coils and [[species]]")
    wrong = set(trace) & (PARTICLE_ONLY if model == "field_line" else LINE_ONLY)
    wrong |= set(trace) & (BOOZER_ONLY if model != "boozer" else set())
    if wrong:
        raise ValueError(f"[trace] {', '.join(sorted(wrong))}: not used by model {model}")
    if model == "field_line" and (species or "electric_field" in field):
        raise ValueError("field lines take no [[species]] or electric_field")
    if model == "boozer" and ("wout" not in field or "coils" in field or "optimize" in parameters or species
                              or "electric_field" in field or "positions" in trace or trace.get("birth") == "volume"
                              or "dipoles" in parameters):
        raise ValueError('[trace] model "boozer" needs [field] wout and no coils or [dipoles]; it takes surface births from s and no '
                         "[[species]], electric_field or positions")
    if "perturbation" in parameters and (model not in ("guiding_center", "boozer") or species or "wout" not in field
                                         or "coils" in field or parameters.keys() & {"optimize", "dipoles"}):
        raise ValueError('[perturbation] needs a [trace] with model "guiding_center" or "boozer", [field] wout, no coils, '
                         "[optimize] or [dipoles], and no [[species]]")
    if model == "full_orbit" and "coils" not in field and "optimize" not in parameters:
        raise ValueError('[trace] model "full_orbit" needs coils: [field] coils or an [optimize] table')
    if trace.get("birth") == "volume" and "s" in trace:
        raise ValueError('[trace] s: not used by birth = "volume"')
    if "positions" in trace and ("particles" in trace or "s" in trace or "birth" in trace):
        raise ValueError("[trace] positions sets the starts: leave out particles and s, and birth")
    if "positions" not in trace and "wout" not in field:
        raise ValueError("[trace] needs positions when [field] has no wout to give birth surfaces")
    n = len(trace.get("positions", [])) or trace.get("particles", SCHEMA["trace"]["particles"].default)
    if isinstance(trace.get("pitch"), list) and len(trace["pitch"]) != n:
        raise ValueError(f"[trace] pitch: {len(trace['pitch'])} values for {n} particles")
    grids = {tuple(t["s"]) for t in species if "s" in t}
    if len(grids) > 1:
        raise ValueError("[[species]] s: every species needs the same grid")
    for i, t in enumerate(species):
        for key in ("density_m3", "temperature_eV"):
            if isinstance(t[key], list) and len(t[key]) != len(next(iter(grids), ())):
                raise ValueError(f"[[species]] {i + 1} {key}: a list needs one value per point of an s grid")


# Figures: one style for every product, saved without a display.
STYLE = {"savefig.dpi": 160, "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "axes.grid": True,
         "grid.alpha": 0.3, "figure.constrained_layout.use": True}
COLORS = {"confined": "tab:blue", "lost": "tab:red", "failed": "0.55"}


def _file_stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


class Outputs:
    """Files of one run, named ``<stem>_<name>``, and the summary that lists them."""

    def __init__(self, stem, settings):
        self.stem, self.settings, self.summary = stem, settings, {"files": {}}
        self.before = {}

    def path(self, name):
        path = Path(f"{self.stem}_{name}")
        if path not in self.before:
            self.before[path] = _file_stamp(path) if path.is_file() else None
        self.summary["files"][name] = None
        return str(path)

    def figure(self, name, fig):
        import matplotlib.pyplot as plt
        fig.savefig(self.path(name + ".png"))
        plt.close(fig)

    def write_summary(self):
        import json
        for name in self.summary["files"]:
            self.summary["files"][name] = Path(f"{self.stem}_{name}").stat().st_size
        with open(f"{self.stem}_summary.json", "w") as f:
            json.dump(self.summary, f, indent=1, default=float)


def _boundary(vmec, n=48):
    """The boundary of ``vmec`` on a full-torus grid for figures and VTK: n poloidal by n nfp toroidal points."""
    from essos.surfaces import SurfaceRZFourier
    return SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=n, nphi=n * vmec.nfp)


def _section(vmec, phi):
    """R and Z of the wout boundary at toroidal angle ``phi``."""
    import jax
    import jax.numpy as jnp
    theta = jnp.linspace(0, 2 * jnp.pi, 129)
    xyz = jax.vmap(vmec.to_xyz)(jnp.stack([jnp.ones_like(theta), theta, jnp.full_like(theta, phi)], axis=1))
    return jnp.hypot(xyz[:, 0], xyz[:, 1]), xyz[:, 2]


def _boundary_vtk(out, vmec, coils):
    """VTK of the boundary with |B| and, for coils, B.n/|B| and |B| of the coils."""
    import jax
    import numpy as np
    from essos.fields import BiotSavart
    surface = _boundary(vmec)
    shape = (1, surface.nphi, surface.ntheta)
    points = np.stack([np.ones(surface.theta2d.size), np.ravel(surface.theta2d), np.ravel(surface.phi2d)], 1)
    B = np.asarray(jax.vmap(vmec.AbsB)(points)).reshape(shape)
    surface.to_vtk(out.path("boundary.vts")[:-4], extra_data={"B_VMEC": B},
                   field=None if coils is None else BiotSavart(coils))


def _coils_figure(coils, vmec, title):
    """Coils over the boundary coloured by B.n/|B| on a 64 x 64 nfp grid. mplot3d orders whole artists by depth, so
    the surface is drawn in toroidal sectors and each coil in pieces: the pieces behind the plasma are then hidden."""
    import matplotlib.pyplot as plt
    import numpy as np
    from essos.fields import BiotSavart
    from essos.surfaces import BdotN_over_B
    surface = _boundary(vmec, 64)
    g, bn = np.asarray(surface.gamma), np.asarray(BdotN_over_B(surface, BiotSavart(coils)))
    limit = max(float(np.max(np.abs(bn))), 1e-12)
    norm, cmap = plt.Normalize(-limit, limit), plt.get_cmap("RdBu_r")
    fig = plt.figure(figsize=(6.4, 4.6))
    ax = fig.add_subplot(projection="3d")
    for k in range(0, len(g) - 1, 8):
        part = slice(k, k + 10)  # one cell into the next sector, so that no crack shows between them
        ax.plot_surface(*g[part].transpose(2, 0, 1), facecolors=cmap(norm(bn[part])), rcount=10, ccount=g.shape[1],
                        linewidth=0, antialiased=False, shade=False)
    for c in np.asarray(coils.gamma):
        c = np.vstack([c, c[:1]])
        for k in range(0, len(c) - 1, max(1, len(c) // 16)):
            ax.plot(*c[k:k + len(c) // 16 + 1].T, color="0.15", lw=1.3)
    extent = np.ptp(np.asarray(coils.gamma).reshape(-1, 3), axis=0)
    ax.set_box_aspect(extent / extent.max(), zoom=1.5)
    ax.view_init(elev=40, azim=-60)
    ax.set_axis_off()
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, shrink=0.6, label=r"$B\cdot n/|B|$ on the boundary")
    ax.set_title(title)
    return fig


def optimize(o, vmec, out):
    """Coils from :func:`essos.objective_functions.optimize_coils_for_wout`, with their files, figures and a line."""
    import numpy as np

    from essos.objective_functions import optimize_coils_for_wout
    from essos.tasks import Heartbeat
    print("Starting coil optimization. The first objective evaluation may compile.")

    def progress(iteration, evaluations, loss):
        print(f"optimize: iteration {iteration}, {evaluations} evaluations, loss {loss:.6g}")

    with Heartbeat("optimize"):
        coils, summary = optimize_coils_for_wout(vmec, **o, progress=progress)
    print(f"Optimizer stopped: {summary['message']}")
    history = summary.pop("history")
    coils.to_json(out.path("coils.json"))
    out.summary["optimize"] = summary
    length, curvature = summary["inputs"]["max_length_m"], summary["inputs"]["max_curvature_per_m"]
    print(f"Coils after {summary['evaluations']} evaluations: loss {summary['loss_initial']:.4g} -> "
          f"{summary['loss_final']:.4g}, mean |B.n|/|B| {summary['mean_abs_B_dot_n_over_B']:.3g}, length "
          f"{min(summary['lengths_m']):.3g}-{max(summary['lengths_m']):.3g} m (max {length:.3g}), curvature up to "
          f"{max(summary['max_curvatures_per_m']):.3g}/m (max {curvature:.3g}), coil-coil "
          f"{summary['min_coil_coil_distance_m']:.3g} m, coil-boundary {summary['min_coil_boundary_distance_m']:.3g} m, "
          f"force up to {max(summary['max_forces_per_m']) / 1e6:.3g} MN/m, linking number {summary['linking_number']}, "
          f"on-axis |B| {summary['on_axis_B_T']:.4g} T")
    if out.settings["vtk"]:
        current = np.repeat(np.asarray(coils.currents), np.asarray(coils.gamma).shape[1] + 1)
        coils.to_vtk(out.path("coils.vtu")[:-4], extra_data={"current_A": current})
        _boundary_vtk(out, vmec, coils)
    if out.settings["figures"]:
        import matplotlib.pyplot as plt
        title = (f"{len(coils.gamma)} coils: $|B\\cdot n|/|B|$ mean {summary['mean_abs_B_dot_n_over_B']:.2g}, "
                 f"max {summary['max_abs_B_dot_n_over_B']:.2g}")
        out.figure("coils", _coils_figure(coils, vmec, title))
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.semilogy(history.sum(1), color="0.4", lw=3, alpha=0.5, label="total")
        for k, name in enumerate(summary["loss_terms_final"]):
            if history[:, k].max() > 0:
                ax.semilogy(np.where(history[:, k] > 0, history[:, k], np.nan), label=name)
        ax.set(xlabel="L-BFGS-B iteration", ylabel="weighted term", title="coil optimization",
               ylim=(history.sum(1).min() * 1e-4, None))
        ax.legend()
        out.figure("optimization", fig)
    return coils


def _rz(surface, phi):
    """R and Z of a Fourier surface at toroidal angle ``phi``, closed, on 129 poloidal points."""
    import numpy as np
    theta = np.linspace(0, 2 * np.pi, 129)[:, None]
    angle = np.asarray(surface.xm) * theta - np.asarray(surface.xn) * phi
    R, Z = np.cos(angle) @ np.asarray(surface.rc), np.sin(angle) @ np.asarray(surface.zs)
    if surface.rs is not None:
        R = R + np.sin(angle) @ np.asarray(surface.rs)
    if surface.zc is not None:
        Z = Z + np.cos(angle) @ np.asarray(surface.zc)
    return R, Z


def _on_a_finer_grid(surface, field):
    """``surface`` with at least 96 x 48 nfp points and twice its own, its quadratic flux there and ``|B.n|/|B|``."""
    import copy

    import numpy as np

    from essos.surfaces import BdotN_over_B, SquaredFlux
    fine = copy.copy(surface)  # keeps every coefficient family and the order of the modes
    fine.ntheta, fine.nphi = max(96, 2 * surface.ntheta), max(48 * surface.nfp, 2 * surface.nphi)
    fine.reset_cache()  # the setters keep the positions and normals of the old grid
    return fine, float(SquaredFlux(fine, field, "local") / fine.area), np.abs(np.asarray(BdotN_over_B(fine, field)))


def _fine_flux_warning(flux, fine_flux, largest, tolerance):
    """What to tell the user when the finer grid does not confirm the search, else None."""
    if not (math.isfinite(fine_flux) and math.isfinite(largest)):
        return "Warning: the quadratic flux or |B.n|/|B| on the finer grid is not finite."
    if fine_flux > 10 * max(flux, tolerance):
        return (f"Warning: the quadratic flux is {fine_flux:.3g} on the finer grid and {flux:.3g} on the search grid. The "
                "surface fits the field at the searched points, not between them: raise [qfm] ntheta and nphi.")
    return None


def qfm(o, vmec, coils, out):
    """Quadratic-flux-minimizing surface of the coil field (:func:`essos.surfaces.qfm_surface`), started on flux
    surface ``s`` of the wout, with its files, figures and lines."""
    import json

    import numpy as np

    from essos.fields import BiotSavart
    from essos.surfaces import SquaredFlux, SurfaceRZFourier, qfm_surface
    from essos.tasks import Heartbeat
    field = BiotSavart(coils)
    start = SurfaceRZFourier.from_vmec(vmec, s=o["s"], ntheta=o["ntheta"], nphi=o.get("nphi", 20 * vmec.nfp),
                                       close=False)
    volume = o.get("volume_m3", float(start.volume))
    initial = float(SquaredFlux(start, field, "local") / start.area)
    print(f"Starting the QFM search on s = {o['s']:.6g} of the wout: {len(start.dofs)} coefficients, "
          f"{start.ntheta} x {start.nphi} grid points, target volume "
          f"{volume:.6g} m^3, quadratic flux {initial:.4g}. The first step compiles.")
    history = [initial]

    def progress(step, flux, error):
        history.append(flux)
        print(f"qfm: step {step}, quadratic flux {flux:.4g}, volume error {error:.2g}")

    with Heartbeat("qfm"):
        surface, result = qfm_surface(field, start, volume, maxiter=o["max_iterations"], tol=o["tolerance"],
                                      callback=progress)
    fine, fine_flux, bn = _on_a_finer_grid(surface, field)
    finite = lambda value: float(value) if np.isfinite(value) else None  # JSON has no NaN
    summary = {"s": o["s"], "volume_m3": volume, "quadratic_flux_initial": initial,
               "quadratic_flux_final": result.quadratic_flux, "quadratic_flux_fine_grid": finite(fine_flux),
               "fine_grid": [fine.ntheta, fine.nphi], "volume_error": result.volume_error,
               "steps": result.iterations, "message": result.message, "success": result.success,
               "mean_abs_B_dot_n_over_B": finite(bn.mean()), "max_abs_B_dot_n_over_B": finite(bn.max())}
    out.summary["qfm"] = summary
    print(f"QFM search stopped ({result.message}) after {result.iterations} steps: quadratic flux {initial:.4g} -> "
          f"{result.quadratic_flux:.4g}, volume error {result.volume_error:.2g}")
    print(f"On a finer grid of {fine.ntheta} x {fine.nphi} points: quadratic flux {fine_flux:.4g}, |B.n|/|B| mean "
          f"{bn.mean():.3g} and max {bn.max():.3g}")
    warning = _fine_flux_warning(result.quadratic_flux, fine_flux, float(bn.max()), o["tolerance"])
    if warning:
        print(warning)
    with open(out.path("qfm_surface.json"), "w") as f:
        json.dump({"nfp": surface.nfp, "mpol": surface.mpol, "ntor": surface.ntor,
                   "xm": np.asarray(surface.xm).tolist(), "xn": np.asarray(surface.xn).tolist(),
                   **{name: np.asarray(getattr(surface, name)).tolist() for name in ("rc", "zs", "rs", "zc")
                      if getattr(surface, name) is not None},
                   "volume_m3": volume}, f, indent=1)
    surface.to_vmec(out.path("qfm_input.vmec"))
    if out.settings["vtk"]:
        surface.to_vtk(out.path("qfm_surface.vts")[:-4], field=field)
    if out.settings["figures"]:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
        for ax, phi in zip(axes, np.pi / vmec.nfp * np.array([0, 0.5, 1])):
            ax.plot(*_rz(start, phi), color="0.55", ls="--", label=f"wout, s = {o['s']:.3g}")
            ax.plot(*_rz(surface, phi), color="tab:blue", label="QFM surface")
            ax.set(aspect="equal", xlabel="R (m)", title=f"phi = {phi:.3g}")
        axes[0].set_ylabel("Z (m)")
        axes[0].legend()
        out.figure("qfm_sections", fig)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.semilogy(history, marker="o")
        ax.set(xlabel="step", ylabel="quadratic flux", title="QFM search")
        out.figure("qfm_convergence", fig)
    return surface


def dipoles(o, vmec, coils, out):
    """Point dipoles outside the wout boundary, normal to it, that cancel the normal field of the coils (or of a
    toroidal field) on the boundary (:func:`essos.dipoles.optimize_dipoles`), with their files, figure and lines.
    Returns the background and the dipole field together, for [trace]."""
    import numpy as np

    from essos.dipoles import dipole_sites, optimize_dipoles, toroidal_field
    from essos.fields import BiotSavart, CombinedField
    from essos.surfaces import SurfaceRZFourier
    from essos.tasks import Heartbeat
    R0, a = float(vmec.r_axis), float(vmec.Aminor_p)
    if coils is None:
        B0 = o.get("toroidal_field_T", float(vmec.volavgB))
        background, label = toroidal_field(B0, R0), f"toroidal field {B0:.4g} T at R0 = {R0:.4g} m"
    else:
        background, label = BiotSavart(coils), f"{len(coils.gamma)} coils"
    offset = o.get("offset_m", a)
    winding = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=o["ntheta"], nphi=o.get("nphi", 32 * vmec.nfp), close=False)
    target = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=o["plasma_ntheta"], nphi=o.get("plasma_nphi", 32 * vmec.nfp),
                                        close=False)
    # The normal field is reported on a finer grid with other points than the fit, so that a fit exact only at
    # the fitted points shows.
    check = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=2 * target.ntheta + 3, nphi=2 * target.nphi + 3, close=False)
    positions, directions = dipole_sites(winding, offset)
    print(f"Optimizing {len(positions)} dipoles {offset:.4g} m outside the boundary, |m| <= {o['max_moment_A_m2']:.4g} "
          f"A m^2 each, against the {label}, on {target.gamma.shape[0] * target.gamma.shape[1]} boundary points.")

    def progress(iteration, value):
        print(f"dipoles: iteration {iteration}, objective {value:.6g} T^2 m^2")

    with Heartbeat("dipoles"):
        field, amplitudes, summary = optimize_dipoles(target, background, positions, directions, o["max_moment_A_m2"],
                                                      o["max_iterations"], progress, check)
    print(f"Optimizer stopped after {summary['iterations']} iterations ({summary['message']}).")
    before, after = summary["before"], summary["after"]
    print(f"Dipoles: {summary['dipoles']}, total |m| {summary['total_moment_A_m2']:.4g} A m^2, "
          f"{100 * summary['fraction_at_bound']:.1f}% at the bound; |B.n|/|B| on the boundary (finer grid) mean "
          f"{before['mean_abs_Bn_over_B']:.3g} -> {after['mean_abs_Bn_over_B']:.3g}, max {before['max_abs_Bn_over_B']:.3g} -> "
          f"{after['max_abs_Bn_over_B']:.3g} (dimensionless); rms B.n {before['rms_Bn_T']:.3g} -> {after['rms_Bn_T']:.3g} T")
    out.summary["dipoles"] = dict(summary, offset_m=offset, max_moment_A_m2=o["max_moment_A_m2"], background=label)
    np.savez_compressed(out.path("dipoles.npz"), positions_m=positions, moments_A_m2=amplitudes[:, None] * directions)
    if out.settings["figures"]:
        import matplotlib.pyplot as plt
        from essos.surfaces import BdotN_over_B
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
        maps = [np.asarray(BdotN_over_B(target, f)) for f in (background, CombinedField(background, field))]
        limit = max(float(np.abs(m).max()) for m in maps)
        for ax, values, title in zip(axes, maps, ("background", "background + dipoles")):
            image = ax.imshow(values.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit,
                              extent=(0, 2 * np.pi, 0, 2 * np.pi))
            ax.set(xlabel="phi", title=title)
        axes[0].set_ylabel("theta")
        fig.colorbar(image, ax=axes, label=r"$B\cdot n/|B|$ on the boundary")
        out.figure("dipoles_bn", fig)
    return CombinedField(background, field)


def _polylines(path, xyz, point_data, cell_data):
    """Finite points of each line as VTK polylines (pyevtk, raw binary), single precision."""
    import numpy as np
    from pyevtk.hl import polyLinesToVTK
    keep = np.isfinite(xyz).all(-1)
    points = np.asarray(xyz[keep], dtype=np.float32)
    polyLinesToVTK(path, *(np.ascontiguousarray(points[:, i]) for i in range(3)), pointsPerLine=keep.sum(1),
                   pointData={k: np.ascontiguousarray(v[keep], dtype=np.float32) for k, v in point_data.items()},
                   cellData=cell_data)


def _births(vmec, s, n, rng, jacobian=None):
    """Angles (theta, phi) of ``n`` births on the surface ``s`` of ``vmec``, with a density proportional to the volume
    element sqrt(g), or to ``jacobian(point)``: the weight of the births of a uniform source. One field period is
    sampled on a 128 x 128 grid of cells and repeated."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    theta, phi = np.meshgrid((np.arange(128) + 0.5) * 2 * np.pi / 128, (np.arange(128) + 0.5) * 2 * np.pi / vmec.nfp / 128)
    weight = np.abs(np.asarray(jax.vmap(jacobian or vmec.sqrtg)(jnp.stack([np.full(theta.size, s), theta.ravel(), phi.ravel()], 1))))
    cell = rng.choice(weight.size, n, p=weight / weight.sum())
    jitter = rng.uniform(-0.5, 0.5, (2, n)) * np.array([[2 * np.pi / 128], [2 * np.pi / vmec.nfp / 128]])
    return theta.ravel()[cell] + jitter[0], phi.ravel()[cell] + jitter[1] + 2 * np.pi / vmec.nfp * rng.integers(0, vmec.nfp, n)


def _wave(table, boozer):
    """The prescribed wave of a ``[perturbation]`` table, in Boozer angles or in the VMEC angles of the wout."""
    from essos.perturbations import AnalyticalAlfvenMode, AnalyticalVmecAlfvenMode
    table = settings("perturbation", table)
    return (AnalyticalAlfvenMode if boozer else AnalyticalVmecAlfvenMode)(
        table["m"], table["n"], table["omega_rad_s"], table["amplitude_V"], phase=table["phase_rad"],
        radial_center=table["radial_center"], radial_width=table.get("radial_width"))


def trace(o, species, vmec, coils, electric_field, out, field=None, wave=None, wout=None):
    """Trace particles or field lines; save the times, states and, with a boundary, the losses. Returns a message
    naming the failed orbits, or None. ``wave`` is the ``[perturbation]`` table."""
    if o["model"] == "boozer":
        return trace_in_boozer_coordinates(o, vmec, out, wave, wout)
    import jax
    import jax.numpy as jnp
    import numpy as np

    from essos import constants
    from essos.dynamics import Particles, Tracing
    from essos.fields import BiotSavart

    if field is None:  # a Cartesian field given by the caller (coils with dipoles) replaces the coils
        field = vmec if coils is None else BiotSavart(coils)
    flux = field is vmec
    lines, rng = o["model"] == "field_line", np.random.default_rng(o["seed"])
    n = len(o["positions"]) if "positions" in o else o["particles"]
    print(f"Preparing {n} {'field-line' if lines else 'particle'} starts.")
    if "positions" in o:
        start = np.asarray(o["positions"], dtype=float)
    elif o.get("birth") == "volume":
        from essos.dynamics import sample_births
        k, T0 = o["birth_density_exponent"], o["birth_temperature_keV"]
        births = np.asarray(sample_births(vmec, n, jax.random.key(o["seed"]), density=lambda s: 1 - s**k,
                                          temperature_keV=lambda s: T0 * (1 - s)))
        start, born_pitch = births[:, :3], births[:, 3]
        if not flux:
            start = np.asarray(jax.vmap(vmec.to_xyz)(jnp.asarray(start)))
    else:
        s = (np.arange(n) + 0.5) / n if lines else np.resize(o["s"], n)
        angles = np.zeros((2, n))
        for value in () if lines else np.unique(s):
            on = s == value
            angles[:, on] = _births(vmec, value, on.sum(), rng)
        start = np.stack([s, *angles], axis=1)
        if not flux:
            start = np.asarray(jax.vmap(vmec.to_xyz)(jnp.asarray(start)))
    kwargs = {name: o[key] for key, name in TRACING.items() if key in o}
    kwargs["progress"] = True
    if lines:
        # Flux coordinates: phi is the parameter. Cartesian: the arclength, 2 pi R per turn at the mean start radius.
        turns, model = o["toroidal_turns"], "FieldLineToroidal" if flux else "FieldLineArclength"
        kwargs.setdefault("times_to_trace", max(2, round(100 * turns)))
        maxtime = 2 * np.pi * turns * (1 if flux else np.mean(np.hypot(start[:, 0], start[:, 1])))
        tracing = Tracing(field=field, model=model, initial_conditions=jnp.asarray(start), maxtime=maxtime, **kwargs)
    else:
        pitch = (np.broadcast_to(o["pitch"], n) if "pitch" in o
                 else born_pitch if o.get("birth") == "volume" else rng.uniform(-1, 1, n))
        particles = Particles(initial_xyz=jnp.asarray(start), initial_vparallel_over_v=jnp.asarray(pitch, dtype=float),
                              field=field if o["model"] == "full_orbit" else None,
                              **{name: o[key] * getattr(constants, unit) for key, (name, unit) in PARTICLES.items()})
        particles.random_keys = jax.random.split(jax.random.key(o["seed"]), n)
        if species:
            from essos.background_species import BackgroundSpecies
            grid = next((t["s"] for t in species if "s" in t), None)

            def profile(key):
                return jnp.asarray([np.broadcast_to(t[key], len(grid)) if grid else t[key] for t in species],
                                   dtype=float)

            kwargs["species"] = BackgroundSpecies(
                len(species), jnp.asarray([t["mass_amu"] for t in species]) * constants.ATOMIC_MASS_UNIT
                / constants.PROTON_MASS, jnp.asarray([t["charge_e"] for t in species], dtype=float),
                profile("density_m3"), profile("temperature_eV"), grid)
        if not flux and vmec is not None:
            from essos.surfaces import SurfaceClassifier
            kwargs["boundary"] = SurfaceClassifier(vmec.surface)
        if wave is not None:
            kwargs["perturbation"] = _wave(wave, False)
        if electric_field:
            from essos.electric_field import Electric_field_flux
            kwargs["electric_field"] = Electric_field_flux(electric_field, vmec)
        model = {"guiding_center": ("GuidingCenterAdaptative", "GuidingCenterCollisionsMuAdaptative"),
                 "full_orbit": ("FullOrbitAdaptative", "FullOrbitCollisions")}[o["model"]][bool(species)]
        maxtime = o["time_s"]
        tracing = Tracing(field=field, model=model, particles=particles, maxtime=maxtime, **kwargs)
    # States and positions in single precision: 6e-8 relative, below every tolerance the CLI accepts by default.
    times, states, xyz = (np.asarray(a, dtype=np.float64)
                          for a in (tracing.times, tracing.trajectories, tracing.trajectories_xyz))
    last = np.maximum(np.isfinite(states).all(-1).cumsum(1).argmax(1), 0)
    saved = {"times": times, "trajectories": states.astype(np.float32), "start": start,
             "end_state": states[np.arange(n), last], "end_time": times[last], "failed": np.asarray(tracing.failed)}
    summary = {"inputs": {**o, "library_model": model, "maxtime": float(maxtime)}, "launched": n}
    lost = np.zeros(n, bool)
    if hasattr(tracing, "loss_fractions"):  # lost_times: -1 confined, nan failed before any loss
        saved.update(loss_fractions=np.asarray(tracing.loss_fractions), lost_times=np.asarray(tracing.lost_times))
        saved["failed"] = np.isnan(saved["lost_times"])
        lost = saved["lost_times"] >= 0
        if hasattr(tracing, "lost_energies"):
            saved["lost_energies_eV"] = np.asarray(tracing.lost_energies) / constants.ONE_EV
        summary.update(lost=int(lost.sum()), loss_fraction=float(saved["loss_fractions"][-1]))
    failed = saved["failed"]
    nonfinite = failed & np.asarray(getattr(tracing, "nonfinite", np.zeros(n, bool)))
    summary["failed"] = int(nonfinite.sum())  # a non-finite state or criterion: neither lost nor confined
    summary["unresolved"] = int((failed & ~nonfinite).sum())  # the step budget ran out or no step could advance time
    if not lines:
        saved["pitch"] = np.asarray(pitch, dtype=float)
        # Double precision: an energy error of 1e-8 is below the 6e-8 resolution of single precision.
        saved["energy_eV"] = energy = np.asarray(tracing.energy(), dtype=np.float64) / constants.ONE_EV
        E0 = o["energy_eV"]
        error = np.abs(energy / E0 - 1)
        with warnings.catch_warnings():  # every orbit lost before a first save: no value
            warnings.simplefilter("ignore", RuntimeWarning)
            summary.update({"mean_final_energy_eV": float(np.nanmean(energy[np.arange(n), last])),
                            "max_relative_energy_change": float(np.nanmax(np.where(np.isfinite(error), error, np.nan)))})
    if "lost" in summary:
        paths = "field lines" if lines else "orbits"
        unit = {"FieldLineToroidal": "rad", "FieldLineArclength": "m"}.get(model, "s")
        print(f"Lost {summary['lost']} of {n}, unresolved {summary['unresolved']}, failed {summary['failed']}; loss fraction over resolved "
              f"{paths} at {times[-1]:.3g} {unit}: {summary['loss_fraction']:.4g}")
    if not lines and np.isfinite(summary["mean_final_energy_eV"]):
        change = "change" if species or wave is not None else "error"
        print(f"Energy: {E0:.4g} eV at launch, mean {summary['mean_final_energy_eV']:.4g} eV at the end of each orbit; "
              f"largest relative {change} {summary['max_relative_energy_change']:.3g}")
    nfp = vmec.nfp if vmec is not None else coils.nfp
    sections = (0.0, np.pi / (2 * nfp), np.pi / nfp)
    if lines:
        from essos.poincare import _cartesian_sections

        crossings = [_cartesian_sections(xyz, p) for p in sections]
        R, Z, line = (np.concatenate(a) for a in zip(*crossings))
        phi = np.concatenate([np.full(len(c[0]), p) for c, p in zip(crossings, sections)])
        saved.update(poincare_R=R.astype(np.float32), poincare_Z=Z.astype(np.float32), poincare_line=line,
                     poincare_phi=phi)
    np.savez_compressed(out.path("trace.npz"), **saved)
    out.summary["trace"] = summary
    if out.settings["vtk"]:
        pick = np.unique(np.linspace(0, n - 1, min(n, out.settings["vtk_particles"])).round().astype(int))
        point_data = {"time": np.broadcast_to(times, xyz.shape[:2])[pick]}
        if not lines:
            point_data["energy_eV"] = saved["energy_eV"][pick]
        _polylines(out.path("lines.vtu" if lines else "orbits.vtu")[:-4], xyz[pick], point_data,
                   {"index": pick.astype(np.int32), "lost": lost[pick].astype(np.uint8)})
        if vmec is not None:
            _boundary_vtk(out, vmec, coils)
    if out.settings["figures"]:
        _trace_figures(out, lines, times, xyz, saved, lost, failed, sections, vmec, flux, summary)
    if failed.any():
        return (f"{int(failed.sum())} of {n} trajectories failed (non-finite state or max_steps, not lost): particles "
                f"{np.flatnonzero(failed).tolist()}")
    return None


def trace_in_boozer_coordinates(o, vmec, out, wave, wout):
    """``model = "boozer"``: alphas from the surface births in the Boozer field of the wout, traced by
    ``essos.boozer.trace_boozer`` with the wave of ``[perturbation]``, if any. States are (s, theta, zeta, v_par, v)
    in Boozer angles. Returns a message naming the failed orbits, or None."""
    import numpy as np
    from netCDF4 import Dataset

    from essos import constants
    from essos.boozer import BoozerField, trace_boozer

    try:
        from booz_xform_jax import Booz_xform
    except ImportError as error:
        raise ImportError('model "boozer" needs booz_xform_jax: pip install "essos[booz]"') from error
    n, rng = o["particles"], np.random.default_rng(o["seed"])
    print(f"Transforming the wout to Boozer coordinates ({o['boozer_modes']} x {o['boozer_modes']} harmonics).")
    booz = Booz_xform(verbose=0, mboz=o["boozer_modes"], nboz=o["boozer_modes"])
    booz.read_wout(wout, flux=False)
    booz.run()
    scale = out.summary.get("aries_cs_scaling", {})  # the field of the scaled equilibrium: B times b, lengths times a
    b, a = scale.get("b_scale", 1.0), scale.get("r_scale", 1.0)
    with Dataset(wout) as nc:
        dpsi_ds = float(nc.variables["phi"][-1]) / (2 * np.pi) * a * a * b
        signgs = int(nc.variables["signgs"][:]) if "signgs" in nc.variables else -1
    sine = getattr(booz, "bmns_b", None)
    if bool(getattr(booz, "asym", False)) and sine is None:
        raise ValueError("Asymmetric Boozer transform requires bmns_b")
    bmns = None if sine is None else np.asarray(sine) * b
    field = BoozerField.from_booz(booz.s_b, np.asarray(booz.bmnc_b) * b, booz.xm_b, booz.xn_b, booz.iota,
                                  np.asarray(booz.Boozer_G) * a * b, np.asarray(booz.Boozer_I) * a * b,
                                  dpsi_ds=dpsi_ds, nfp=int(booz.nfp), bmns=bmns, angle_grid=None, signgs=signgs)
    print(f"Preparing {n} particle starts.")
    s = np.resize(o["s"], n)
    angles = np.zeros((2, n))
    for value in np.unique(s):
        on = s == value
        angles[:, on] = _births(field, value, on.sum(), rng, lambda p: 1 / field.modB(*p) ** 2)
    pitch = np.broadcast_to(o["pitch"], n) if "pitch" in o else rng.uniform(-1, 1, n)
    mass, charge = o["mass_amu"] * constants.ATOMIC_MASS_UNIT, o["charge_e"] * constants.ELEMENTARY_CHARGE
    speed = np.sqrt(2 * o["energy_eV"] * constants.ONE_EV / mass)
    perturbation = None if wave is None else _wave(wave, True)
    result = trace_boozer(field, s, angles[0], angles[1], pitch, speed=speed, mass=mass, charge=charge,
                          tmax=o["time_s"], timestep=o["timestep_s"], n_save=o.get("saved_times", 100),
                          method="adaptive8", tolerance=o["tolerance"], seed=o["seed"], perturbation=perturbation)
    energy = 0.5 * mass * result.states[:, :, 4] ** 2 / constants.ONE_EV
    change = result.kinetic_energy_change if wave is not None else result.energy_error
    failed = result.failed
    saved = {"times": result.times, "trajectories": result.states.astype(np.float32),
             "start": np.stack([s, *angles], 1), "failed": failed, "pitch": np.asarray(pitch, dtype=float),
             "energy_eV": energy, "lost_times": np.where(failed, np.nan, result.loss_times),
             "loss_fractions": result.loss_fractions()}
    lost = result.lost
    summary = {"inputs": {**o, "library_model": "trace_boozer", "maxtime": float(o["time_s"])}, "launched": n,
               "lost": int(lost.sum()), "loss_fraction": float(saved["loss_fractions"][-1]),
               "unresolved": int(failed.sum()), "mean_final_energy_eV": float(np.mean(energy[:, -1])),
               "max_relative_energy_change": float(np.max(change))}
    print(f"Lost {summary['lost']} of {n}, unresolved {summary['unresolved']}; loss fraction over resolved orbits "
          f"at {result.times[-1]:.3g} s: {summary['loss_fraction']:.4g}")
    kind = "change" if wave is not None else "error"
    print(f"Energy: {o['energy_eV']:.4g} eV at launch, mean {summary['mean_final_energy_eV']:.4g} eV at the end of each "
          f"orbit; largest relative {kind} {summary['max_relative_energy_change']:.3g}")
    np.savez_compressed(out.path("trace.npz"), **saved)
    out.summary["trace"] = summary
    if out.settings["figures"]:
        import matplotlib.pyplot as plt
        fig, radial = plt.subplots(figsize=(4.6, 3.2))
        for i in range(n):
            state = "failed" if failed[i] else "lost" if lost[i] else "confined"
            radial.plot(result.times, result.states[i, :, 0], color=COLORS[state], lw=0.6, alpha=0.6)
        radial.axhline(1, color="0.3", ls="--", lw=0.8)
        radial.set(xlabel="time (s)", ylabel="$s$ (normalized toroidal flux)", title="radial position")
        out.figure("orbits", fig)
        fig, loss = plt.subplots(figsize=(4.6, 3.2))
        loss.step(result.times, 100 * saved["loss_fractions"], where="post", color=COLORS["lost"])
        loss.set(xlabel="time (s)", ylabel="lost (%)", title=f"lost {summary['lost']} of {n}")
        out.figure("losses", fig)
        fig, work = plt.subplots(figsize=(4.6, 3.2))
        work.plot(result.times, (energy / o["energy_eV"] - 1).T, color="tab:blue", lw=0.5, alpha=0.5)
        work.set(xlabel="time (s)", ylabel="$E/E_0 - 1$", title="kinetic energy")
        out.figure("energy", fig)
    if failed.any():
        return (f"{int(failed.sum())} of {n} trajectories failed (non-finite state or max_steps, not lost): particles "
                f"{np.flatnonzero(failed).tolist()}")
    return None


def _trace_figures(out, lines, times, xyz, saved, lost, failed, sections, vmec, flux, summary):
    import jax
    import matplotlib.pyplot as plt
    import numpy as np
    if lines:
        fig, axes = plt.subplots(1, len(sections), figsize=(3.2 * len(sections), 3.4))
        colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(xyz)))
        for ax, phi in zip(axes, sections):
            on = saved["poincare_phi"] == phi
            ax.scatter(saved["poincare_R"][on], saved["poincare_Z"][on], s=1.5, c=colors[saved["poincare_line"][on]])
            if vmec is not None:
                ax.plot(*_section(vmec, phi), color="0.3", lw=0.8)
            ax.set(xlabel="R (m)", ylabel="Z (m)", title=f"$\\phi$ = {np.degrees(phi):.0f}$^\\circ$")
            ax.set_aspect("equal", adjustable="datalim")
        out.figure("poincare", fig)
        return
    state = np.where(failed, "failed", np.where(lost, "lost", "confined"))
    fig, (radial, top) = plt.subplots(1, 2, figsize=(8.4, 3.8), width_ratios=(1.3, 1))
    # The radial coordinate: s in a wout field, else the distance from its axis at the same angle, else R.
    if flux:
        r, label = saved["trajectories"][:, :, 0], "$s$ (normalized toroidal flux)"
        radial.axhline(1, color="0.3", ls="--", lw=0.8)
    elif vmec is not None:
        phi = np.nan_to_num(np.arctan2(xyz[..., 1], xyz[..., 0]))
        axis = np.asarray(jax.vmap(vmec.to_xyz)(np.stack([0 * phi, 0 * phi, phi], -1).reshape(-1, 3)))
        r, label = np.linalg.norm(xyz - axis.reshape(xyz.shape), axis=-1), "distance from the magnetic axis (m)"
    else:
        r, label = np.hypot(xyz[..., 0], xyz[..., 1]), "R (m)"
    lost_times = saved.get("lost_times", np.full(len(r), -1.0))
    for i in np.argsort(state == "lost", kind="stable"):  # lost orbits on top
        t, y = times, r[i]
        if lost[i]:  # up to the loss: the crossing of s = 1, or the last saved point
            last = np.flatnonzero(np.isfinite(y))[-1]
            t, y = np.append(times[:last + 1], lost_times[i]), np.append(y[:last + 1], 1.0 if flux else y[last])
            radial.plot(t[-1], y[-1], "o", color=COLORS["lost"], ms=3)
        radial.plot(t, y, color=COLORS[state[i]], lw=0.6, alpha=0.9 if lost[i] else 0.5)
    radial.set(xlabel="time (s)", ylabel=label, xlim=(0, times[-1]), title="radial position")
    cloud = xyz.reshape(-1, 3)
    top.scatter(cloud[:, 0], cloud[:, 1], s=0.3, color="0.75", lw=0)
    if vmec is not None:  # the boundary at the midplane, outboard and inboard
        phi = np.linspace(0, 2 * np.pi, 257)
        for theta in (0.0, np.pi):
            edge = np.asarray(jax.vmap(vmec.to_xyz)(np.stack([np.ones_like(phi), np.full_like(phi, theta), phi], -1)))
            top.plot(edge[:, 0], edge[:, 1], color="0.4", ls="--", lw=0.7)
    rest = np.flatnonzero(state != "lost")
    shown = np.concatenate([np.flatnonzero(state == "lost")[:8], rest[np.linspace(0, len(rest) - 1, 8).astype(int)]
                            if len(rest) else rest])[:8]
    for i in np.unique(shown):  # a few orbits, interpolated in toroidal angle between saves so they follow the torus
        x = xyz[i][np.isfinite(xyz[i]).all(1)]
        R, phi = np.hypot(x[:, 0], x[:, 1]), np.unwrap(np.arctan2(x[:, 1], x[:, 0]))
        t = np.linspace(0, len(x) - 1, 8 * len(x))
        R, phi = np.interp(t, np.arange(len(x)), R), np.interp(t, np.arange(len(x)), phi)
        top.plot(R * np.cos(phi), R * np.sin(phi), color=COLORS[state[i]], lw=0.6)
    top.set(xlabel="x (m)", ylabel="y (m)", aspect="equal", title=f"top view, {len(np.unique(shown))} orbits")
    shown_kinds = [k for k in COLORS if np.any(state == k) or k == "confined" or k == "lost" and "lost_times" in saved]
    fig.legend(handles=[plt.Line2D([], [], color=COLORS[k], label=f"{k} ({np.sum(state == k)})") for k in shown_kinds],
               loc="outside lower center", ncol=3)
    out.figure("orbits", fig)
    if "loss_fractions" in saved:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.step(times[1:], 100 * saved["loss_fractions"][1:], where="post", color=COLORS["lost"])
        ax.set(xscale="log", xlabel="time (s)", ylabel="lost (%)", xlim=(times[1], times[-1]),
               ylim=(0, max(5, 105 * saved["loss_fractions"].max())),
               title=f"lost {summary['lost']} of {summary['launched']} by {times[-1]:.3g} s")
        if not summary["lost"]:
            ax.text(0.5, 0.5, "no particle lost", ha="center", transform=ax.transAxes)
        out.figure("losses", fig)
    energy, E0 = saved["energy_eV"], summary["inputs"]["energy_eV"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    if "lost_energies_eV" in saved:  # collisions: the energy itself
        ax.plot(times, energy.T / 1e3, color="tab:blue", lw=0.5, alpha=0.4)
        ax.plot(times, np.nanmean(energy, 0) / 1e3, "k", lw=1.8, label="mean")
        ax.set(xlabel="time (s)", ylabel="energy (keV)",
               title=f"slowing down: mean {E0 / 1e3:.4g} to {np.nanmean(energy[:, -1]) / 1e3:.4g} keV")
        ax.legend()
    else:
        error = np.abs(energy / E0 - 1)
        error = np.where(error[:, 1:] > 0, error[:, 1:], np.nan)
        ax.plot(times[1:], error.T, color="tab:blue", lw=0.5, alpha=0.4)
        if np.isfinite(error).any():
            ax.plot(times[1:], np.fmax.reduce(error, 0), "k", lw=1.5, label="largest")
            ax.set_yscale("log")
            ax.legend()
        else:
            ax.text(0.5, 0.5, "energy conserved to rounding", ha="center", transform=ax.transAxes)
        ax.set(xlabel="time (s)", ylabel="$|E/E_0 - 1|$", title="relative energy error")
    out.figure("energy", fig)


def _show(value):
    """A setting as it reads in a case file: numbers in short form, long lists by their length."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        flat = [v for row in value for v in (row if isinstance(row, (list, tuple)) else [row])]
        if len(flat) > 6:
            return f"[{len(value)} entries]"
        return "[" + ", ".join(_show(v) for v in value) + "]"
    return f'"{value}"' if isinstance(value, str) else str(value)


def _unused(trace):
    """Keys of the resolved ``[trace]`` table that this run does not read: those of the other model and birth mode."""
    lines, given = trace["model"] == "field_line", "positions" in trace
    if trace["model"] == "boozer":
        return {"toroidal_turns", "birth", "birth_density_exponent", "birth_temperature_keV", "max_steps"}
    unused = {"s", "birth", "birth_density_exponent", "birth_temperature_keV", "time_s", "energy_eV", "mass_amu",
              "charge_e", "pitch", "seed"} if lines else {"toroidal_turns"}
    unused.add("boozer_modes")
    if given:
        unused |= {"particles", "s", "birth", "birth_density_exponent", "birth_temperature_keV"}
    elif not lines and trace.get("birth") == "volume":
        unused |= {"s"}
    elif not lines:
        unused |= {"birth_density_exponent", "birth_temperature_keV"}
    return unused


def echo(parameters, device, output):
    """Print the settings the run uses, defaults filled in, before any work starts."""
    print(f"ESSOS case on {device}; settings with the defaults filled in:")
    for table in ("field", "optimize", "qfm", "dipoles", "cyclotron", "trace", "perturbation"):
        if table in parameters:
            values = settings(table, parameters[table])
            if table == "trace":
                values = {k: v for k, v in values.items() if k not in _unused(values)}
            print(f"  [{table}] " + ", ".join(f"{k} = {_show(v)}" for k, v in values.items()))
    for table in parameters.get("species", []):
        print("  [[species]] " + ", ".join(f"{k} = {_show(v)}" for k, v in table.items()))
    print("  [output] " + ", ".join(f"{k} = {_show(v)}" for k, v in output.items()))


def run(parameters, folder=".", name="essos"):
    """Run a parsed case file; relative input paths are read from ``folder``, outputs are named after ``name``.
    Returns the summary that is also written to ``<prefix>_summary.json``."""
    import platform
    import time
    check(parameters, folder)
    output = settings("output", parameters.get("output", {}))
    Path(output["directory"]).mkdir(parents=True, exist_ok=True)
    out = Outputs(str(Path(output["directory"]) / output.get("prefix", name)), output)
    files = {key: str(Path(folder) / path) for key, path in parameters["field"].items()
             if SCHEMA["field"][key].kind == "path"}
    import jax
    import matplotlib.pyplot as plt

    import essos
    from essos.coils import Coils
    from essos.tasks import clock
    from essos.fields import ARIES_CS, Vmec
    device = jax.devices()[0]
    out.summary.update(versions={"essos": getattr(essos, "__version__", None) or _version(), "jax": jax.__version__,
                                 "python": platform.python_version()},
                       device=f"{device.platform}{'' if device.platform == 'cpu' else ' ' + device.device_kind} "
                              f"x{jax.device_count()}", wall_time_s={})
    echo(parameters, out.summary["device"], output)
    print("Loading magnetic field inputs.")
    started = time.perf_counter()
    vmec = Vmec(files["wout"]) if "wout" in files else None
    if parameters["field"].get("scale_to_aries_cs", vmec is not None and "coils" not in files):
        before = {"volavgB_T": vmec.volavgB, "minor_radius_m": float(vmec.Aminor_p)}
        vmec = vmec.scaled_to_aries_cs()
        out.summary["aries_cs_scaling"] = {**before, "b_scale": ARIES_CS[0] / before["volavgB_T"],
                                           "r_scale": ARIES_CS[1] / before["minor_radius_m"]}
    coils = Coils.from_json(files["coils"]) if "coils" in files else None
    failure = None
    try:
        with plt.rc_context(STYLE):
            if "optimize" in parameters:
                t = time.perf_counter()
                coils = optimize(settings("optimize", parameters["optimize"]), vmec, out)
                out.summary["wall_time_s"]["optimize"] = time.perf_counter() - t
            if "cyclotron" in parameters:
                from essos.cyclotron import run_cyclotron
                from essos.tasks import Heartbeat
                t = time.perf_counter()
                with Heartbeat("cyclotron"):
                    out.summary["cyclotron"] = run_cyclotron(
                        vmec, settings("cyclotron", parameters["cyclotron"]), out, equilibrium=Path(files["wout"]).name)
                for section in out.summary["cyclotron"]["sections"]:
                    print(f"Section {section['toroidal_angle_deg']:g} deg, "
                          f"|B| = {section['b_min_T']:.5g} to {section['b_max_T']:.5g} T.")
                out.summary["wall_time_s"]["cyclotron"] = time.perf_counter() - t
            if "qfm" in parameters:
                t = time.perf_counter()
                qfm(settings("qfm", parameters["qfm"]), vmec, coils, out)
                out.summary["wall_time_s"]["qfm"] = time.perf_counter() - t
            traced_field = None
            if "dipoles" in parameters:
                t = time.perf_counter()
                traced_field = dipoles(settings("dipoles", parameters["dipoles"]), vmec, coils, out)
                out.summary["wall_time_s"]["dipoles"] = time.perf_counter() - t
            if "trace" in parameters:
                t = time.perf_counter()
                failure = trace(settings("trace", parameters["trace"]), parameters.get("species", []), vmec, coils,
                                files.get("electric_field"), out, traced_field, parameters.get("perturbation"),
                                files.get("wout"))
                out.summary["wall_time_s"]["trace"] = time.perf_counter() - t
    except Exception:
        _written(out, failed=True)
        print(f"Stopped by an error after {clock(time.perf_counter() - started)}.")
        raise
    out.write_summary()
    _written(out)
    print(f"{'Finished with failed orbits' if failure else 'Finished'} in {clock(time.perf_counter() - started)}.")
    if failure:
        raise RuntimeError(failure)
    return out.summary


def _written(out, failed=False):
    """On error, exclude old files whose paths were requested but never written."""
    paths = [p for p, old in out.before.items() if p.is_file() and (not failed or _file_stamp(p) != old)]
    if not failed:
        paths.append(Path(f"{out.stem}_summary.json"))
    if paths:
        print("Wrote:")
        for p in paths:
            print(f"  {p.resolve()} ({p.stat().st_size} bytes)")


def _version():
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("essos")
    except PackageNotFoundError:
        return None


def main(cl_args=None):
    cl_args = sys.argv[1:] if cl_args is None else cl_args
    if cl_args in (["-h"], ["--help"]):
        print(__doc__ + reference())
        return 0
    if len(cl_args) != 1 or cl_args[0].startswith("-"):
        print("usage: essos case.toml; essos --help lists every table and key", file=sys.stderr)
        return 2
    import matplotlib
    matplotlib.use("Agg")  # figures are only saved
    if hasattr(sys.stdout, "reconfigure"):  # each status line shows at once, also through a pipe
        sys.stdout.reconfigure(line_buffering=True)
    path = Path(cl_args[0])
    try:
        with open(path, "rb") as f:
            parameters = tomllib.load(f)
        run(parameters, path.parent, path.stem)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as error:
        print(f"essos: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
