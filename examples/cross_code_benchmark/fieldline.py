"""Compare field-line winding on one surface of an axisymmetric VMEC equilibrium."""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from netCDF4 import Dataset

os.environ.setdefault("BENCHMARK_WORKER", "library")  # import the functions without running a mode
import benchmark as bench

TRACER = os.environ.get("TRACER", "ESSOS")
WOUT = Path(os.environ["WOUT"]).resolve()
SAMPLES = 65
OUTPUT = Path(os.environ.get("TRACE_OUTPUT", "."))
SIMPLE = os.environ.get("SIMPLE_EXE")

with Dataset(WOUT) as ds:
    if int(ds["ntor"][:]) != 0:
        raise ValueError("Use an axisymmetric equilibrium for the winding comparison")
    ns = int(ds["ns"][:])
    j = round((ns - 1) / 2 - 0.5)
    s = (j + 0.5) / (ns - 1)
    iota = float(ds["iotas"][j + 1])
    xm = np.asarray(ds["xm"][:])
    lmns = np.asarray(ds["lmns"][j + 1])

bench.WOUT = WOUT
OUTPUT.mkdir(parents=True, exist_ok=True)
angles = np.linspace(0, 2 * np.pi, SAMPLES)
for phase in ("cold", "warm"):
    print(f"{TRACER} {phase} tracing field line at s={s:g}", flush=True)
    start = perf_counter()
    if TRACER == "SIMPLE":
        method = "sampled VMEC field line"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "wout.nc").symlink_to(WOUT)
            (folder / "simple.in").write_text(
                f"&config\nnetcdffile='wout.nc'\nsbeg={s}\nntestpart={SAMPLES}\n"
                "nper=1\nnpoiper=129\nphibeg=0\nthetabeg=0\nisw_field_type=1\nintegmode=-1\n"
                "startmode=1\ngenerate_start_only=.true.\ndeterministic=.true.\n/\n")
            subprocess.run([SIMPLE, "simple.in"], cwd=folder, check=True)
            samples = np.loadtxt(folder / "start.dat")
        phi = samples[:, 2]
        theta = samples[:, 1]
        pest = theta + np.sin(np.outer(theta, xm)) @ lmns
    elif TRACER == "ESSOS":
        import jax
        jax.config.update("jax_enable_x64", True)
        from essos.dynamics import Tracing
        from essos.fields import Vmec

        method = "VMEC toroidal-angle integration"
        trace = Tracing(field=Vmec(str(WOUT)), model="FieldLineToroidal",
                        initial_conditions=np.array([[s, 0., 0.]]), maxtime=angles[-1],
                        times_to_trace=SAMPLES, timestep=0.02, atol=1e-9, rtol=1e-9)
        _, theta, phi = np.asarray(trace.trajectories)[0].T
        pest = theta + np.sin(np.outer(theta, xm)) @ lmns
    elif TRACER == "DESC":
        import jax
        jax.config.update("jax_enable_x64", True)
        from desc.equilibrium.coords import get_rtz_grid
        from desc.vmec import VMECIO

        method = "constant-alpha coordinate inversion"
        eq = VMECIO.load(str(WOUT), L=24, M=8, N=0)
        grid = get_rtz_grid(eq, np.array([np.sqrt(s)]), np.array([0.]), angles, coordinates="raz")
        data = eq.compute(["theta_PEST", "phi"], grid=grid)
        pest, phi = -np.asarray(data["theta_PEST"]), np.asarray(data["phi"])
    elif TRACER in ("FIRM3D", "SIMSOPT"):
        method = "exact straight line from Boozer iota"
        bench._boozer_field(TRACER.lower())
        field = bench._FIELD["field"]
        field.set_points(np.array([[s, 0., 0.]]))
        phi = angles
        pest = float(np.asarray(field.iota()).item()) * phi
    else:
        raise ValueError(f"Unknown tracer {TRACER}")

    # Only the winding is common to all coordinate systems.
    order = np.argsort(phi)
    phi = np.unwrap(phi[order], period=2 * np.pi) if TRACER != "SIMPLE" else phi[order]
    theta_unwrapped = np.unwrap(pest[order])
    if np.ptp(phi) < np.pi or not np.isfinite(theta_unwrapped).all():
        raise ValueError("Field-line samples do not span a finite half turn")
    winding = float(np.polyfit(phi, theta_unwrapped, 1)[0])
    wall = perf_counter() - start
    row = dict(code=TRACER, phase=phase, method=method, wall_s=wall, iota=winding,
               reference=iota, error=abs(winding - iota), surface=s, samples=len(phi))
    (OUTPUT / f"fieldline-{TRACER}-{phase}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
    print(f"{TRACER} {phase} winding {winding:.9f}, VMEC {iota:.9f}, {wall:.3f} s", flush=True)
