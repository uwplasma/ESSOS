"""Measure strong and weak scaling of tracing and of the coil objective, and draw the README figure.

    python docs/scaling.py trace 4096      # one point: trace 4096 guiding centres, append it to docs/scaling.jsonl
    python docs/scaling.py coil 16384      # one point: value and gradient of the coil objective on 16384 points
    python docs/scaling.py                 # draw docs/readme_scaling.png from docs/scaling.jsonl

Each point runs in its own process on the devices it sees (CUDA_VISIBLE_DEVICES, ESSOS_CPU_DEVICES). Under Slurm
every task does its share and records its own line: ``trace`` splits the particles over the tasks, ``coil``
evaluates one coil set per task (a weak-scaling batch, e.g. the starts of a multistart optimization); the figure
takes the slowest task of each run. Tracing: guiding centres of 4 keV protons in the QA coils of the README, fixed
step 1e-8 s for 1e-5 s. Coil objective: ``value_and_grad`` of the normalized normal field on a full-torus surface
plus coil length and curvature, 16 coils of 200 segments.
"""

import json
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "scaling.jsonl"
INPUTS = HERE.parent / "examples" / "input_files"


def _peak_mib(jax):
    gpus = [d for d in jax.local_devices() if d.platform != "cpu"]
    if gpus:
        return max(d.memory_stats()["peak_bytes_in_use"] for d in gpus) / 2**20
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


def measure(workload, size):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.constants import ONE_EV, PROTON_MASS, ELEMENTARY_CHARGE
    from essos.dynamics import Particles, Tracing
    from essos.fields import BiotSavart

    task, tasks = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    if workload == "trace":
        coils = Coils.from_json(INPUTS / "ESSOS_biot_savart_LandremanPaulQA.json")
        rng = np.random.default_rng(0)
        R, phi, Z = 1.2 + 0.08 * rng.random(size), 2 * np.pi * rng.random(size), 0.04 * rng.standard_normal(size)
        xyz = np.array_split(np.stack([R * np.cos(phi), R * np.sin(phi), Z], -1), tasks)[task]
        particles = Particles(initial_xyz=jnp.asarray(xyz), mass=PROTON_MASS, charge=ELEMENTARY_CHARGE, energy=4e3 * ONE_EV)
        run = lambda: Tracing(field=BiotSavart(coils), model="GuidingCenter", particles=particles, maxtime=1e-5,
                              timestep=1e-8, times_to_trace=10, progress=False).trajectories.block_until_ready()
    else:
        from essos.surfaces import BdotN_over_B, SurfaceRZFourier
        nphi = int(np.sqrt(size / 2))
        surface = SurfaceRZFourier.from_wout_file(str(INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"),
                                                  s=1, ntheta=size // nphi, nphi=nphi, range_torus="full torus")
        coils = Coils(curves=CreateEquallySpacedCurves(4, 4, 10.0, 5.6, n_segments=200, nfp=2, stellsym=True),
                      currents=[1.0 + 0.1 * task] * 4)

        def loss(dofs):
            c = coils.with_dofs(dofs)
            return (jnp.sum(BdotN_over_B(surface, BiotSavart(c)) ** 2) + jnp.mean(jnp.maximum(0, c.length - 40.0))
                    + jnp.mean(jnp.maximum(0, c.curvature - 0.5)))

        step = jax.jit(jax.value_and_grad(loss))
        run = lambda: jax.block_until_ready(step(coils.dofs))
    start = perf_counter()
    run()
    first = perf_counter() - start
    times = []
    for _ in range(3):
        start = perf_counter()
        run()
        times.append(perf_counter() - start)
    devices = jax.devices()
    machine = f"{len(devices)} x {devices[0].device_kind}" if devices[0].platform != "cpu" else (
        f"{len(devices)} CPU devices, {platform.machine()}")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    record = dict(workload=workload, size=size, devices=len(devices), tasks=tasks, task=task,
                  run=os.environ.get("SLURM_JOB_ID", "local") + "." + os.environ.get("SLURM_STEP_ID", "0"),
                  first_s=round(first, 3), time_s=round(min(times), 4), peak_mib=round(_peak_mib(jax)), machine=machine,
                  commit=commit, jax=jax.__version__, command=f"python docs/scaling.py {workload} {size}")
    with open(RECORDS, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(record)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {}
    for line in RECORDS.read_text().splitlines():
        r = json.loads(line)
        key = (r["workload"], r["size"], r["devices"], r["tasks"], r["machine"].split(" x ")[-1], r["run"])
        old = runs.get(key)
        runs[key] = r if old is None or r["time_s"] > old["time_s"] else old  # the slowest task
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex="col")
    for col, workload in enumerate(("trace", "coil")):
        series = {}
        for (w, size, devices, tasks, kind, _), r in sorted(runs.items()):
            if w == workload:
                series.setdefault((kind, size), []).append((devices * tasks, r["time_s"], r["peak_mib"]))
        for (kind, size), points in series.items():
            points.sort()
            n, t, m = zip(*points)
            label = f"{size} {'particles' if workload == 'trace' else 'points'}, {kind}"
            axes[0, col].plot(n, t, "o-", label=label)
            axes[1, col].plot(n, m, "o-", label=label)
        axes[0, col].set_title("Guiding-centre tracing" if workload == "trace" else "Coil objective and gradient")
        axes[0, col].set_ylabel("time per call [s]")
        axes[1, col].set_ylabel("peak memory per device [MiB]")
        axes[1, col].set_xlabel("GPUs (one Slurm task per node)")
        for ax in axes[:, col]:
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.grid(alpha=0.3, which="both")
        axes[0, col].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "readme_scaling.png", dpi=90)


if __name__ == "__main__":
    measure(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else plot()
