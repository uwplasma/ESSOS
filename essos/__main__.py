"""ESSOS command line: ``essos case.toml`` (or ``python -m essos case.toml``).

A case file has a [field] table and an [optimize] and/or a [trace] table; [[species]] tables add a collisional
background and [output] names the files. Every key has a default unless it is marked required: quantities ESSOS
defines (alpha mass, charge and energy, tolerances, step limits) are read from the library, coil sizes and penalty
thresholds are derived from the equilibrium. Relative input paths are read from the folder of the case file,
outputs go to [output] directory, named after the case file. Thirty-two 3.52 MeV alphas born at random on the
s = 0.5 surface of a VMEC equilibrium, with a random pitch, traced for 0.1 ms; orbits leaving the boundary are lost::

    [field]
    wout = "wout.nc"

    [trace]
    particles = 32
    time_s = 1e-4

Tables and keys:

"""
import math
import sys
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

        import essos.coils
        import essos.constants
        import essos.dynamics
        owner = getattr(essos.dynamics, self.owner.split(".")[0], None) or getattr(essos.coils, self.owner)
        for attribute in self.owner.split(".")[1:]:
            owner = getattr(owner, attribute)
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
    "integer": ("a non-negative integer", lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0),
    "positive": ("a positive number", lambda v: _number(v) and v > 0),
    "weight": ("a non-negative number", lambda v: _number(v) and v >= 0),
    "nonzero": ("a non-zero number", lambda v: _number(v) and v != 0),
    "s": ("a number in [0, 1]", lambda v: _number(v) and 0 <= v <= 1),
    "pitch": ("a number in [-1, 1] or a list of them",
              lambda v: _numbers(v) != [] and all(_number(x) and -1 <= x <= 1 for x in _numbers(v))),
    "profile": ("a positive number or a list of them",
                lambda v: _numbers(v) != [] and all(_number(x) and x > 0 for x in _numbers(v))),
    "grid": ("an increasing list of numbers in [0, 1]", lambda v: isinstance(v, list) and len(v) > 1
             and all(_number(x) and 0 <= x <= 1 for x in v) and all(a < b for a, b in zip(v, v[1:]))),
    "points": ("a list of [x, y, z] or [s, theta, phi] triples", lambda v: isinstance(v, list) and v != []
               and all(isinstance(p, list) and len(p) == 3 and all(map(_number, p)) for p in v)),
    "model": ('"guiding_center", "full_orbit" or "field_line"',
              lambda v: v in ("guiding_center", "full_orbit", "field_line")),
}

SCHEMA = {
    "field": {
        "wout": Key("path", None, "", "VMEC wout file; orbits leaving its boundary are lost"),
        "coils": Key("path", None, "", "coils saved by Coils.to_json, traced in instead of the wout field"),
        "electric_field": Key("path", None, "V/m", "HDF5 file of Er(rho), datasets rho and Er; needs wout, no coils"),
    },
    "optimize": {
        "coils_per_half_period": Key("count", 4, "", "coils fitted to the wout boundary, per half field period"),
        "order": Key("count", 5, "", "Fourier modes of each coil coordinate"),
        "segments": Key("count", Library("CreateEquallySpacedCurves", "n_segments"), "", "points along each coil"),
        "major_radius_m": Key("positive", Derived("R"), "m", "major radius of the initial circular coils"),
        "minor_radius_m": Key("positive", Derived("R / 2"), "m", "minor radius of the initial circular coils"),
        "max_length_m": Key("positive", Derived("3 pi minor_radius_m"), "m", "coil length above which it is penalized"),
        "max_curvature_per_m": Key("positive", Derived("5 / R"), "1/m", "curvature above which it is penalized"),
        "min_coil_distance_m": Key("positive", Derived("R / 10"), "m",
                                   "coil-coil distance below which it is penalized"),
        "min_surface_distance_m": Key("positive", Derived("3 R / 10"), "m",
                                      "coil-boundary distance below which it is penalized"),
        "length_weight": Key("weight", 1.0, "", "weight of the length penalty; 0 turns it off"),
        "curvature_weight": Key("weight", 1.0, "", "weight of the curvature penalty"),
        "coil_distance_weight": Key("weight", 1.0, "", "weight of the coil-coil distance penalty"),
        "surface_distance_weight": Key("weight", 1.0, "", "weight of the coil-boundary distance penalty"),
        "max_evaluations": Key("count", 200, "", "L-BFGS-B evaluations of the objective and its gradient"),
    },
    "trace": {
        "model": Key("model", "guiding_center", "", "guiding_center, full_orbit (needs coils) or field_line"),
        "particles": Key("count", 32, "", "particles (field lines) launched"),
        "time_s": Key("positive", 1e-4, "s", "time traced"),
        "toroidal_turns": Key("positive", 50.0, "", "field lines: toroidal turns traced"),
        "energy_eV": Key("positive", Library("Particles", "energy", "ONE_EV"), "eV", "kinetic energy"),
        "mass_amu": Key("positive", Library("Particles", "mass", "ATOMIC_MASS_UNIT"), "amu", "mass"),
        "charge_e": Key("nonzero", Library("Particles", "charge", "ELEMENTARY_CHARGE"), "e", "charge"),
        "birth_s": Key("s", 0.5, "", "flux surface of the births, at random theta and phi (needs wout)"),
        "positions": Key("points", None, "m", "start points instead: x, y, z, or s, theta, phi in a wout field"),
        "pitch": Key("pitch", Derived("random in [-1, 1]"), "", "v_parallel / v, one value or one per particle"),
        "seed": Key("integer", Library("Particles.InitializeParticlesAroundSurfaceAxis", "random_seed"), "",
                    "seed of the random births, pitches and collisions"),
        "tolerance": Key("positive", Library("Tracing", "rtol"), "", "relative error per step"),
        "timestep_s": Key("positive", Library("Tracing", "timestep"), "s",
                          "first trial step; the smallest step with collisions"),
        "saved_times": Key("count", Derived("100, or 100 per turn for field lines"), "",
                           "equally spaced times at which the states are saved"),
        "max_steps": Key("count", Library("Tracing", "max_steps"), "", "steps after which an orbit has failed"),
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
        "figures": Key("flag", True, "", "save PNG figures of the coils, orbits and losses"),
    },
}
LINE_ONLY = {"toroidal_turns"}
PARTICLE_ONLY = {"time_s", "energy_eV", "mass_amu", "charge_e", "birth_s", "pitch", "timestep_s"}
TRACING = {"tolerance": "rtol", "timestep_s": "timestep", "saved_times": "times_to_trace", "max_steps": "max_steps"}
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
    if "optimize" not in parameters and trace is None:
        raise ValueError("needs an [optimize] or a [trace] table")
    for key, path in field.items():
        if not (Path(folder) / path).is_file():
            raise ValueError(f"[field] {key}: no file {Path(folder) / path}")
    if "wout" not in field and "coils" not in field:
        raise ValueError("[field] needs wout and/or coils")
    if "optimize" in parameters and ("wout" not in field or "coils" in field):
        raise ValueError("[optimize] needs [field] wout and no coils: it fits coils to the wout boundary")
    if "electric_field" in field and ("wout" not in field or "coils" in field or "optimize" in parameters):
        raise ValueError("[field] electric_field needs wout and no coils: Er is given on its flux surfaces")
    if species and trace is None:
        raise ValueError("[[species]] needs a [trace] table")
    if trace is None:
        return
    model = trace.get("model", "guiding_center")
    wrong = set(trace) & (PARTICLE_ONLY if model == "field_line" else LINE_ONLY)
    if wrong:
        raise ValueError(f"[trace] {', '.join(sorted(wrong))}: not used by model {model}")
    if model == "field_line" and (species or "electric_field" in field):
        raise ValueError("field lines take no [[species]] or electric_field")
    if model == "full_orbit" and "coils" not in field and "optimize" not in parameters:
        raise ValueError('[trace] model "full_orbit" needs coils: [field] coils or an [optimize] table')
    if model != "guiding_center" and "electric_field" in field:
        raise ValueError('[field] electric_field needs model "guiding_center"')
    if "positions" in trace and ("particles" in trace or "birth_s" in trace):
        raise ValueError("[trace] positions sets the starts: leave out particles and birth_s")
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


def optimize(o, wout, vmec, stem, figures):
    """Coils that minimize the mean |B.n|/|B| on the boundary of ``wout``, with length, curvature and distance penalties
    above or below their thresholds, all dimensionless. The currents are then scaled to the on-axis |B| of ``wout``."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.optimize import minimize

    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart
    from essos.losses import custom_loss
    from essos.objective_functions import loss_coil_curvature, loss_coil_separation, loss_coil_surface_distance
    from essos.surfaces import BdotN_over_B, SurfaceRZFourier

    R = float(vmec.rmnc[-1, 0])
    radius = o.get("minor_radius_m", R / 2)
    length, curvature = o.get("max_length_m", 3 * np.pi * radius), o.get("max_curvature_per_m", 5 / R)
    d_coils, d_surface = o.get("min_coil_distance_m", R / 10), o.get("min_surface_distance_m", 0.3 * R)
    surface = SurfaceRZFourier.from_wout_file(wout, s=1, ntheta=30, nphi=30, range_torus="half period")
    torus = SurfaceRZFourier.from_wout_file(wout, s=1, ntheta=30, nphi=30 * vmec.nfp)
    curves = CreateEquallySpacedCurves(o["coils_per_half_period"], o["order"], o.get("major_radius_m", R), radius,
                                       n_segments=o["segments"], nfp=vmec.nfp, stellsym=True)

    def objective(field, surface, torus):
        c = field.coils
        mean = jnp.mean(c.length)
        return (jnp.mean(jnp.abs(BdotN_over_B(surface, field)))
                + o["length_weight"] * jnp.mean(jnp.maximum(0, c.length / length - 1) ** 2)
                + o["curvature_weight"] * loss_coil_curvature(c, curvature) / (curvature**2 * mean * len(c.length))
                + o["coil_distance_weight"] * loss_coil_separation(c, d_coils) / (d_coils * mean) ** 2
                + o["surface_distance_weight"] * loss_coil_surface_distance(c, torus, d_surface)
                / (d_surface**2 * mean))

    loss = custom_loss(objective, "field", surface=surface, torus=torus)
    loss.dependencies = {"field": BiotSavart(Coils(curves=curves, currents=[1.0] * o["coils_per_half_period"]))}
    result = minimize(loss.value_and_grad, loss.starting_dofs, jac=True, method="L-BFGS-B",
                      options={"maxfun": o["max_evaluations"]})
    if not (np.isfinite(result.fun) and np.all(np.isfinite(result.x))):
        raise RuntimeError(f"coil optimization failed after {result.nfev} evaluations: loss {result.fun}, "
                           f"{result.message}")
    coils = loss.dofs_to_pytree(result.x)["field"].coils
    # The loss does not depend on the current scale: fix it by the toroidal mean of |B| on the wout axis (s = 0).
    phi = jnp.linspace(0, 2 * jnp.pi / vmec.nfp, 16, endpoint=False)
    axis = jnp.stack([0 * phi, 0 * phi, phi], axis=1)
    B_axis = jnp.mean(jax.vmap(vmec.AbsB)(axis))
    scale = B_axis / jnp.mean(jax.vmap(BiotSavart(coils).AbsB)(jax.vmap(vmec.to_xyz)(axis)))
    coils = Coils(curves=coils.curves, currents=coils.dofs_currents_raw * scale)
    lengths, kappa = np.asarray(coils.length), np.max(np.asarray(coils.curvature))
    print(f"Coils after {result.nfev} evaluations: loss {float(loss(loss.starting_dofs)):.4g} -> {result.fun:.4g}, "
          f"mean |B.n|/|B| {float(jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(coils))))):.3g}, length "
          f"{lengths.min():.3g}-{lengths.max():.3g} m (max {length:.3g}), curvature up to {kappa:.3g}/m "
          f"(max {curvature:.3g}), on-axis |B| {float(B_axis):.4g} T", flush=True)
    coils.to_json(f"{stem}_coils.json")
    print(f"Coils saved to {stem}_coils.json", flush=True)
    if figures:
        import matplotlib.pyplot as plt
        ax = plt.figure().add_subplot(projection="3d")
        coils.plot(ax=ax, show=False)
        vmec.surface.plot(ax=ax, show=False)
        plt.savefig(f"{stem}_coils.png")
        plt.close("all")
    return coils


def trace(o, species, vmec, coils, electric_field, stem, figures):
    """Trace particles or field lines; save the times, states and, with a boundary, the losses."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from essos import constants
    from essos.dynamics import Particles, Tracing
    from essos.fields import BiotSavart

    field = vmec if coils is None else BiotSavart(coils)
    lines, rng = o["model"] == "field_line", np.random.default_rng(o["seed"])
    n = len(o["positions"]) if "positions" in o else o["particles"]
    if "positions" in o:
        start = np.asarray(o["positions"], dtype=float)
    else:
        s = (np.arange(n) + 0.5) / n if lines else np.full(n, o["birth_s"])
        angles = np.zeros((2, n)) if lines else rng.uniform(0, 2 * np.pi, (2, n))
        start = np.stack([s, *angles], axis=1)
        if coils is not None:
            start = np.asarray(jax.vmap(vmec.to_xyz)(jnp.asarray(start)))
    kwargs = {name: o[key] for key, name in TRACING.items() if key in o}
    if lines:
        # Flux coordinates: phi is the parameter. Cartesian: the arclength, 2 pi R per turn at the mean start radius.
        turns, model = o["toroidal_turns"], "FieldLineToroidal" if coils is None else "FieldLineArclength"
        kwargs.setdefault("times_to_trace", max(2, round(100 * turns)))
        maxtime = 2 * np.pi * turns * (1 if coils is None else np.mean(np.hypot(start[:, 0], start[:, 1])))
        tracing = Tracing(field=field, model=model, initial_conditions=jnp.asarray(start), maxtime=maxtime, **kwargs)
    else:
        pitch = np.broadcast_to(o["pitch"], n) if "pitch" in o else rng.uniform(-1, 1, n)
        particles = Particles(initial_xyz=jnp.asarray(start), initial_vparallel_over_v=jnp.asarray(pitch, dtype=float),
                              field=field if o["model"] == "full_orbit" else None,
                              **{name: o[key] * getattr(constants, unit) for key, (name, unit) in PARTICLES.items()})
        particles.random_keys = jax.random.split(jax.random.key(o["seed"]), n)
        if species:
            import diffrax
            if tuple(map(int, diffrax.__version__.split(".")[:3])) < (0, 7, 1):
                # diffrax 0.7.0, the last release for Python 3.10, returns non-finite states for these SDEs.
                raise ImportError("collisions need diffrax>=0.7.1, which needs Python>=3.11")
            from essos.background_species import BackgroundSpecies
            grid = next((t["s"] for t in species if "s" in t), None)

            def profile(key):
                return jnp.asarray([np.broadcast_to(t[key], len(grid)) if grid else t[key] for t in species],
                                   dtype=float)

            kwargs["species"] = BackgroundSpecies(
                len(species), jnp.asarray([t["mass_amu"] for t in species]) * constants.ATOMIC_MASS_UNIT
                / constants.PROTON_MASS, jnp.asarray([t["charge_e"] for t in species], dtype=float),
                profile("density_m3"), profile("temperature_eV"), grid)
        if coils is not None and vmec is not None:
            from essos.surfaces import SurfaceClassifier
            kwargs["boundary"] = SurfaceClassifier(vmec.surface)
        if electric_field:
            from essos.electric_field import Electric_field_flux
            kwargs["electric_field"] = Electric_field_flux(electric_field, vmec)
        model = {"guiding_center": ("GuidingCenterAdaptative", "GuidingCenterCollisionsMuAdaptative"),
                 "full_orbit": ("FullOrbitAdaptative", "FullOrbitCollisions")}[o["model"]][bool(species)]
        tracing = Tracing(field=field, model=model, particles=particles, maxtime=o["time_s"], **kwargs)
    results = {"times": tracing.times, "trajectories": tracing.trajectories, "start": start, "failed": tracing.failed}
    failed = np.asarray(tracing.failed)
    if hasattr(tracing, "loss_fractions"):  # lost_times: -1 confined, nan failed before any loss
        results.update(loss_fractions=tracing.loss_fractions, lost_times=tracing.lost_times)
        failed = np.isnan(np.asarray(tracing.lost_times))
        if hasattr(tracing, "lost_energies"):
            results["lost_energies_eV"] = np.asarray(tracing.lost_energies) / constants.ONE_EV
        print(f"Lost {int(tracing.total_particles_lost)} of {n}, unresolved {int(failed.sum())}; loss fraction over "
              f"resolved orbits at {float(tracing.times[-1]):.3g} s: {float(tracing.loss_fractions[-1]):.4g}",
              flush=True)
    if not lines:
        results["pitch"] = pitch
    np.savez(f"{stem}_trace.npz", **{k: np.asarray(v) for k, v in results.items()})
    print(f"Trajectories saved to {stem}_trace.npz", flush=True)
    if figures:
        import matplotlib.pyplot as plt
        if lines:
            tracing.trajectories = tracing.trajectories_xyz
            tracing.poincare_plot(shifts=[0], show=False)
            plt.savefig(f"{stem}_poincare.png")
        else:
            ax = plt.figure().add_subplot(projection="3d")
            if vmec is not None:
                vmec.surface.plot(ax=ax, show=False, alpha=0.2)
            tracing.plot(ax=ax, show=False)
            plt.savefig(f"{stem}_orbits.png")
        if hasattr(tracing, "loss_fractions"):
            plt.figure()
            plt.semilogx(np.asarray(tracing.times[1:]), np.asarray(tracing.loss_fractions[1:]))
            plt.xlabel("time (s)")
            plt.ylabel("loss fraction")
            plt.savefig(f"{stem}_losses.png")
        plt.close("all")
    if failed.any():
        raise RuntimeError(f"{int(failed.sum())} of {len(failed)} trajectories failed (non-finite state or max_steps, "
                           f"not lost): particles {np.flatnonzero(failed).tolist()}")
    return tracing


def run(parameters, folder=".", name="essos"):
    """Run a parsed case file; relative input paths are read from ``folder``, outputs are named after ``name``."""
    check(parameters, folder)
    output = settings("output", parameters.get("output", {}))
    Path(output["directory"]).mkdir(parents=True, exist_ok=True)
    stem = str(Path(output["directory"]) / output.get("prefix", name))
    files = {key: str(Path(folder) / path) for key, path in parameters["field"].items()}
    from essos.coils import Coils
    from essos.fields import Vmec
    vmec = Vmec(files["wout"]) if "wout" in files else None
    coils = Coils.from_json(files["coils"]) if "coils" in files else None
    if "optimize" in parameters:
        coils = optimize(settings("optimize", parameters["optimize"]), files["wout"], vmec, stem, output["figures"])
    if "trace" in parameters:
        trace(settings("trace", parameters["trace"]), parameters.get("species", []), vmec, coils,
              files.get("electric_field"), stem, output["figures"])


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
