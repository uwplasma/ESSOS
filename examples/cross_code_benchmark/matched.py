"""Run one tracer twice on identical alpha births. Set TRACER for each installation."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

os.environ.setdefault("BENCHMARK_WORKER", "library")  # import the functions without running a mode
import benchmark as bench

TRACER = os.environ.get("TRACER", "ESSOS")
WOUT = Path(os.environ.get("WOUT", bench.WOUT)).resolve()
PARTICLES = 256
SEED = 0
TMAX = 1e-2
CORES = int(os.environ.get("TRACE_CORES", "8"))
SIMPLE = os.environ.get("SIMPLE_EXE")
SIMPLE_FIELD = int(os.environ.get("SIMPLE_FIELD", "2"))
DESC_DEVICE = os.environ.get("TRACE_DEVICE", "gpu" if os.environ.get("CUDA_VISIBLE_DEVICES") not in
                             (None, "", "-1") else "cpu")
OUTPUT = Path(os.environ.get("TRACE_OUTPUT", "."))
SOURCE_HASH = hashlib.sha256(Path(bench.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest()
BIRTH_FILE = OUTPUT / f"{WOUT.stem}-births.npz"

OUTPUT.mkdir(parents=True, exist_ok=True)
bench.WOUT = WOUT
print(f"{TRACER} {WOUT.name} {PARTICLES} alpha particles", flush=True)
if TRACER == "births":
    from netCDF4 import Dataset

    from essos import constants

    with Dataset(WOUT) as ds:
        ns = int(ds["ns"][:])
    j = round(0.5 * (ns - 1) - 0.5)
    s = (j + 0.5) / (ns - 1)
    rng = np.random.default_rng(SEED)
    births = np.column_stack((np.full(PARTICLES, s), rng.uniform(0, 2*np.pi, PARTICLES),
                              rng.uniform(0, 2*np.pi, PARTICLES), rng.uniform(-1, 1, PARTICLES)))
    theta, phi = bench.vmec_angles(WOUT, bench._booz_xform(WOUT), j, s, births[:, 1], births[:, 2])
    mass = constants.ALPHA_PARTICLE_MASS
    energy = 3.5e6 * constants.ONE_EV
    np.savez(BIRTH_FILE, births=births, theta_v=theta, phi_v=phi, speed=np.sqrt(2*energy/mass),
             tmax=TMAX, seed=SEED, consts=(mass, constants.ALPHA_PARTICLE_CHARGE, energy), wout=str(WOUT))
    print(f"Wrote {PARTICLES} matched births", flush=True)
else:
    with np.load(BIRTH_FILE) as data:
        births, speed, consts = data["births"], float(data["speed"]), data["consts"]
        theta, phi = data["theta_v"], data["phi_v"]
        if births.shape != (PARTICLES, 4) or float(data["tmax"]) != TMAX:
            raise ValueError("Saved particle count or horizon differs from this run")
        if Path(str(data["wout"])).name != WOUT.name:
            raise ValueError("Saved particles belong to a different equilibrium")
        seed = int(data["seed"]) if "seed" in data else None
        birth_hash = hashlib.sha256(np.column_stack((births, theta, phi)).astype("<f8").tobytes()).hexdigest()
    if TRACER == "DESC":
        from desc import set_device
        set_device(DESC_DEVICE)
        import jax
        if jax.devices()[0].platform != DESC_DEVICE:
            raise RuntimeError(f"DESC requested {DESC_DEVICE}, found {jax.devices()}")
        print(f"DESC using {jax.devices()[0].device_kind}", flush=True)
    for phase in ("cold", "warm"):
        print(f"{TRACER} {phase} starting field setup and trace", flush=True)
        diagnostics = {}
        start = perf_counter()
        if TRACER == "ESSOS":
            loss, trace_s, error, _ = bench.run_essos(births, speed, TMAX, consts, warmup=False, diagnostics=diagnostics)
        elif TRACER in ("SIMSOPT", "FIRM3D"):
            loss, trace_s, error, _ = bench.run_boozer_code(TRACER.lower(), births, speed, TMAX, consts, CORES, diagnostics=diagnostics)
        elif TRACER == "SIMPLE":
            loss, trace_s, error, _ = bench.run_simple(SIMPLE, births, theta, phi, TMAX, CORES, consts,
                                                       diagnostics=diagnostics, field_type=SIMPLE_FIELD)
            diagnostics["simple_field_type"] = SIMPLE_FIELD
            error = diagnostics.pop("endpoint_energy_error", None)
        elif TRACER == "DESC":
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "in.npz").symlink_to(BIRTH_FILE.resolve())
                bench._desc_worker(tmp, warmup=False)
                with np.load(Path(tmp) / "out.npz") as out:
                    diagnostics["pitch_drift"] = float(out["pitch_drift"])
                    diagnostics["unresolved_indices"] = out["unresolved_indices"].tolist()
                    diagnostics["desc_resolution"] = [24, int(out["m"]), int(out["n"])]
                    loss, trace_s, error = out["t_loss"], float(out["run"]), float(out["energy"])
        else:
            raise ValueError(f"Unknown tracer {TRACER}")
        wall = perf_counter() - start
        if loss.shape != (PARTICLES,) or np.isnan(loss).any():
            raise ValueError("Incomplete particle fates")
        lost = np.isfinite(loss)
        resolved = PARTICLES - len(diagnostics.get("unresolved_indices", []))
        row = dict(code=TRACER, equilibrium=WOUT.name, phase=phase, wall_s=wall, trace_s=trace_s,
                   source_sha256=SOURCE_HASH, birth_sha256=birth_hash, seed=seed, horizon_s=TMAX,
                   particles=PARTICLES, lost=int(lost.sum()), loss_fraction=float(lost.sum() / resolved) if resolved else None,
                   max_energy_error=error, lost_indices=np.flatnonzero(lost).tolist(), **diagnostics)
        (OUTPUT / f"{WOUT.stem}-{TRACER}-{phase}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
        print(f"{TRACER} {phase} {wall:.3f} s, {lost.sum()}/{PARTICLES} lost", flush=True)
