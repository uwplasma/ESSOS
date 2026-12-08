"""Measure strong and weak scaling of tracing and of the coil objective, and draw the README figure.

    SCALING_WORKLOAD=trace SCALING_SIZE=4096 python docs/scaling.py   # one point: trace 4096 guiding centres, append it to docs/scaling.jsonl
    SCALING_WORKLOAD=coil SCALING_SIZE=16384 python docs/scaling.py   # one point: value and gradient of the coil objective on 16384 points
    python docs/scaling.py                                            # draw docs/readme_scaling.png from docs/scaling.jsonl
    pngquant --quality=80-95 --force --output docs/readme_scaling.png docs/readme_scaling.png   # 60 kB -> 18 kB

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
WORKLOAD = os.environ.get("SCALING_WORKLOAD")  # "trace" or "coil" measures one point; None draws the figure
SIZE = int(os.environ.get("SCALING_SIZE", "0"))  # guiding centres, or surface points of the coil objective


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
                  commit=commit, jax=jax.__version__, command=f"SCALING_WORKLOAD={workload} SCALING_SIZE={size} python docs/scaling.py")
    with open(RECORDS, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(record)


def plot():
    """Strong and weak scaling against the GPU count, from the records of the most frequent GPU kind."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from collections import Counter

    records = [json.loads(line) for line in RECORDS.read_text().splitlines() if line.strip()]
    kind = Counter(r["machine"].split(" x ")[-1] for r in records).most_common(1)[0][0]
    runs = {}
    for r in records:
        if r["machine"].split(" x ")[-1] == kind:
            key = (r["workload"], r["size"], r["devices"] * r["tasks"], r["run"])
            if key not in runs or r["time_s"] > runs[key]["time_s"]:
                runs[key] = r  # the slowest task of the run
    series = {
        ("trace", "16384 particles in total"): lambda size, n: size == 16384,
        ("trace", "4096 particles per GPU"): lambda size, n: size == 4096 * n,
        ("coil", "65536 surface points per node"): lambda size, n: size == 65536,
    }
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex=True)
    for (workload, label), keep in series.items():
        col = 0 if workload == "trace" else 1
        best = {}
        for (w, size, n, _), r in runs.items():
            if w == workload and keep(size, n) and (n not in best or r["time_s"] < best[n]["time_s"]):
                best[n] = r  # the fastest repeat of the same point
        n = sorted(best)
        axes[0, col].plot(n, [best[k]["time_s"] for k in n], "o-", label=label)
        axes[1, col].plot(n, [best[k]["peak_mib"] for k in n], "o-", label=label)
    for col, title in enumerate(("Guiding-centre tracing, 1e-5 s", "Coil objective and its gradient")):
        axes[0, col].set_title(title)
        axes[0, col].set_ylabel("time per call [s]")
        axes[1, col].set_ylabel("peak memory per GPU [MiB]")
        axes[1, col].set_xlabel("GPUs (4 per node, one Slurm task per node)")
        for ax in axes[:, col]:
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=7)
            values = [v for line in ax.lines for v in line.get_ydata()]
            ax.set_ylim(min(values) / 2, max(values) * 2)  # at least a decade, so flat lines look flat
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    fig.suptitle(f"ESSOS on {kind}", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "readme_scaling.png", dpi=90)


if WORKLOAD:
    measure(WORKLOAD, SIZE)
else:
    plot()
