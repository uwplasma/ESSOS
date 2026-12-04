"""ESSOS command line: ``essos case.toml`` (or ``python -m essos case.toml``).

The file has a ``[field]`` table, an ``[optimize]`` and/or a ``[trace]`` table and, for the collision
models, a ``[species]`` table::

    [field]
    wout = "wout.nc"            # a VMEC equilibrium, and/or
    coils = "coils.json"        # coils saved with Coils.to_json; with a wout, orbits leaving its boundary are lost

    [optimize]                  # fit coils to the boundary of `wout`; the trace then uses them
    n_coils = 3                 # per half field period
    order = 3
    major_radius = 10.0         # of the initial circular coils, m
    minor_radius = 5.6
    max_length = 32.0           # penalty thresholds, m and 1/m
    max_curvature = 0.1
    n_segments = 45             # optional, as max_nfev (L-BFGS-B evaluations) and output
    output = "coils.json"       # currents scaled so that the mean |B| on the axis of `wout` is the wout's

    [trace]
    model = "GuidingCenterAdaptative"   # any Tracing model; FieldLine* models trace field lines
    initial_conditions = [[10.5, 0.0, 0.0], [11.0, 0.0, 0.0]]   # xyz; (s, theta, phi) in a VMEC field
    energy_eV = 3.52e6          # optional; the pitch v_par / v is drawn uniformly unless `vpar_over_v` is given
    maxtime = 1e-5
    times_to_trace = 100
    output = "trace.npz"
    figure = "trace.png"        # optional: the orbits in 3D

    [species]                   # background plasma of the *Collisions* models
    mass = [0.000544617, 2.0]   # proton masses
    charge = [-1, 1]            # elementary charges
    density = [1e20, 1e20]      # m^-3, or profiles on radial_grid
    temperature = [1e4, 1e4]    # eV

Every other key of ``[trace]`` is a scalar keyword of ``Tracing`` (rtol, atol, timestep, ...); keys left out take
the library defaults. Unknown tables and keys are errors. Relative ``wout`` and ``coils`` paths are read from the
folder of the TOML file, outputs are written to the current folder.
"""
import difflib
import inspect
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

# Tracing keywords that take objects, not TOML values; the CLI builds them from the tables.
_OBJECTS = {"trajectories_input", "initial_conditions", "field", "electric_field", "particles", "condition", "species",
            "boundary", "solver", "stopping_criteria", "devices", "exterior_field", "wall", "adjoint"}


def _check(section, table, allowed, required=()):
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        hints = [k + "".join(f" (did you mean {m}?)" for m in difflib.get_close_matches(k, allowed, 1)) for k in unknown]
        raise ValueError(f"{section}: unknown key(s) {', '.join(hints)}; valid: {', '.join(sorted(allowed))}")
    missing = [k for k in required if k not in table]
    if missing:
        raise ValueError(f"{section} needs {', '.join(missing)}")


def _keys(function, skip=()):
    """Keywords of ``function`` and those without a default."""
    parameters = {k: p for k, p in inspect.signature(function).parameters.items() if k not in skip}
    return list(parameters), [k for k, p in parameters.items() if p.default is p.empty]


def optimize(wout, n_coils, order, major_radius, minor_radius, max_length, max_curvature, n_segments=None,
             max_nfev=None, output="coils.json"):
    """Coils that minimize B.n/|B| on the boundary of ``wout`` with length and curvature penalties."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.optimize import minimize
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import BiotSavart, Vmec
    from essos.losses import custom_loss
    from essos.surfaces import BdotN_over_B, SurfaceRZFourier

    surface = SurfaceRZFourier.from_wout_file(wout, s=1, ntheta=30, nphi=30, range_torus="half period")
    curves = CreateEquallySpacedCurves(n_coils, order, major_radius, minor_radius, nfp=surface.nfp, stellsym=True,
                                       **({} if n_segments is None else {"n_segments": n_segments}))
    loss = (custom_loss(lambda field, surface: jnp.mean(jnp.abs(BdotN_over_B(surface, field))), "field", surface=surface)
            + custom_loss(lambda field: jnp.mean(jnp.maximum(0, field.coils.length - max_length)), "field")
            + custom_loss(lambda field: jnp.mean(jnp.maximum(0, field.coils.curvature - max_curvature)), "field"))
    loss.dependencies = {"field": BiotSavart(Coils(curves=curves, currents=[1.0] * n_coils))}
    result = minimize(loss.value_and_grad, loss.starting_dofs, jac=True, method="L-BFGS-B",
                      options={} if max_nfev is None else {"maxfun": max_nfev})
    if not (np.isfinite(result.fun) and np.all(np.isfinite(result.x))):
        raise RuntimeError(f"coil optimization failed after {result.nfev} evaluations: loss {result.fun}, {result.message}")
    print(f"Optimized {result.nfev} evaluations: loss {float(loss(loss.starting_dofs)):.4g} -> {result.fun:.4g}", flush=True)
    coils = loss.dofs_to_pytree(result.x)["field"].coils
    # The loss does not depend on the current scale: fix it by the toroidal mean of |B| on the wout axis (s = 0).
    # The wout's b0 = rbtor0 / R(phi = 0) omits the poloidal field.
    vmec, phi = Vmec(wout), jnp.linspace(0, 2 * jnp.pi / surface.nfp, 16, endpoint=False)
    axis = jnp.stack([0 * phi, 0 * phi, phi], axis=1)
    B_axis = jnp.mean(jax.vmap(vmec.AbsB)(axis))
    scale = B_axis / jnp.mean(jax.vmap(BiotSavart(coils).AbsB)(jax.vmap(vmec.to_xyz)(axis)))
    coils = Coils(curves=coils.curves, currents=coils.dofs_currents_raw * scale)
    print(f"Currents scaled to a mean on-axis |B| of {float(B_axis):.4g} T", flush=True)
    coils.to_json(output)
    print(f"Coils saved to {output}", flush=True)
    return coils


def trace(field, model, initial_conditions, energy_eV=None, vpar_over_v=None, output="trace.npz", figure=None,
          **kwargs):
    """Trace field lines or particles and save the times, trajectories and, with a boundary, the losses."""
    import jax.numpy as jnp
    import numpy as np
    from essos.constants import ONE_EV
    from essos.dynamics import Particles, Tracing

    if model.startswith("FieldLine"):
        kwargs["initial_conditions"] = jnp.asarray(initial_conditions, dtype=float)
    else:
        energy = {} if energy_eV is None else {"energy": energy_eV * ONE_EV}
        kwargs["particles"] = Particles(initial_xyz=jnp.asarray(initial_conditions, dtype=float),
                                        initial_vparallel_over_v=vpar_over_v,
                                        field=field if model.startswith("FullOrbit") else None, **energy)
    tracing = Tracing(field=field, model=model, **kwargs)
    results = {"times": tracing.times, "trajectories": tracing.trajectories, "failed": tracing.failed}
    failed = np.asarray(tracing.failed)
    if hasattr(tracing, "loss_fractions"):  # lost_times: -1 confined, nan failed before any loss
        results.update(loss_fractions=tracing.loss_fractions, lost_times=tracing.lost_times)
        failed = np.isnan(np.asarray(tracing.lost_times))
        print(f"Lost {int(tracing.total_particles_lost)} of {len(failed)}, unresolved "
              f"{int(tracing.total_particles_unresolved)}; loss fraction over resolved orbits "
              f"{float(tracing.loss_fractions[-1]):.4g}", flush=True)
    np.savez(output, **{k: np.asarray(v) for k, v in results.items()})
    print(f"Trajectories saved to {output}", flush=True)
    if figure:
        import matplotlib.pyplot as plt
        tracing.plot(show=False)
        plt.savefig(figure)
        print(f"Figure saved to {figure}", flush=True)
    if failed.any():
        raise RuntimeError(f"{int(failed.sum())} of {len(failed)} trajectories failed (non-finite state or max_steps, "
                           f"not lost): particles {np.flatnonzero(failed).tolist()}")
    return tracing


def run(parameters, folder="."):
    """Run the tables of a parsed TOML file; relative input paths are read from ``folder``."""
    _check("tables", parameters, ["field", "optimize", "trace", "species"])
    if "field" not in parameters:
        raise ValueError("needs a [field] table")
    if "optimize" not in parameters and "trace" not in parameters:
        raise ValueError("needs an [optimize] or a [trace] table")
    _check("[field]", parameters["field"], ["wout", "coils"])
    source = {key: str(Path(folder) / path) for key, path in parameters["field"].items()}
    if not source:
        raise ValueError("[field] needs wout and/or coils")
    if "optimize" in parameters:
        if "wout" not in source or "coils" in source:
            raise ValueError("[optimize] needs [field] wout = <VMEC wout file> and no coils: the coils are fitted to "
                             "its boundary")
        _check("[optimize]", parameters["optimize"], *_keys(optimize, {"wout"}))
    if "species" in parameters:
        _check("[species]", parameters["species"], ["mass", "charge", "density", "temperature", "radial_grid"],
               ["mass", "charge", "density", "temperature"])
    if "trace" in parameters:
        from essos.dynamics import Tracing
        allowed, required = _keys(trace, {"field", "kwargs"})
        _check("[trace]", parameters["trace"], set(allowed) | set(inspect.signature(Tracing).parameters) - _OBJECTS,
               required)

    from essos.coils import Coils
    from essos.fields import BiotSavart, Vmec
    field = BiotSavart(Coils.from_json(source["coils"])) if "coils" in source else Vmec(source["wout"])
    if "optimize" in parameters:
        field = BiotSavart(optimize(source["wout"], **parameters["optimize"]))
    if "trace" in parameters:
        options = dict(parameters["trace"])
        if "species" in parameters:
            import jax.numpy as jnp
            from essos.background_species import BackgroundSpecies
            s = {k: jnp.asarray(v, dtype=float) for k, v in parameters["species"].items()}
            options["species"] = BackgroundSpecies(len(s["mass"]), s["mass"], s["charge"], s["density"],
                                                   s["temperature"], s.get("radial_grid"))
        if isinstance(field, BiotSavart) and "wout" in source and not options["model"].startswith("FieldLine"):
            from essos.surfaces import SurfaceClassifier
            options["boundary"] = SurfaceClassifier(Vmec(source["wout"]).surface)
        trace(field, **options)


def main(cl_args=None):
    cl_args = sys.argv[1:] if cl_args is None else cl_args
    if len(cl_args) != 1 or cl_args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if cl_args in (["-h"], ["--help"]) else 2
    import matplotlib
    matplotlib.use("Agg")  # figures are only saved
    try:
        with open(cl_args[0], "rb") as f:
            parameters = tomllib.load(f)
        run(parameters, Path(cl_args[0]).parent)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f"essos: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
