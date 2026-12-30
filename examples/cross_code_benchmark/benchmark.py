"""Matched alpha-loss benchmark of ESSOS against SIMSOPT, FIRM3D, SIMPLE and DESC.

Set ``mode`` and the inputs in ``benchmark.toml`` beside this script, then run
``python benchmark.py``.  ``mode = "alphas"`` runs the benchmark, ``"figure"``
draws the figures and ``"anchors"`` the published loss counts.

``mode = "alphas"`` traces the same 3.5 MeV alpha guiding centres (one half-grid
surface near ``s = 0.5``, uniform Boozer angles and pitch, ``s = 1`` loss,
collisionless) in the Landreman-Paul QA reactor-scale ``wout``, the ARIES-CS
``n3are`` ``wout`` and, with ``w7x``, the W7-X standard configuration scaled to
the minor radius and volume-averaged ``|B|`` of the QA, across ESSOS, SIMSOPT,
FIRM3D, SIMPLE and DESC.

``mode = "anchors"`` traces ESSOS on every local device for the published loss
counts in ``ANCHORS``.  Results go to ``cross_code_benchmark.json`` beside this
script; ``mode = "figure"`` renders ``cross_code_losses.png`` and
``cross_code_bars.png``.
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


def _pitch_drift(vpar, speed, field, pitch0):
    """Max absolute drift of (1 - v_parallel^2/v_birth^2) B_birth/B."""
    invariant = (1 - (vpar / speed) ** 2) * field[..., :1] / field
    return float(np.max(np.abs(invariant - (1 - pitch0**2))))


def _desc_fates(x, v, times, completed, lcfs_event):
    """Return loss-time upper bounds, unresolved markers and valid interior samples."""
    finite = np.isfinite(x).all(axis=-1) & np.isfinite(v).all(axis=-1)
    crossed = finite & (x[..., 0] >= 1)
    stop = crossed | ~finite
    first = np.argmax(stop, axis=1)
    rows = np.arange(len(x))
    observed = stop.any(axis=1)
    lost = (observed & crossed[rows, first]) | lcfs_event
    failed = ~lost & (observed | ~completed)
    upper = np.where(observed, times[first], times[-1])
    return np.where(lost, upper, np.inf), failed, ~np.maximum.accumulate(stop, axis=1)


def scale_wout(src, dst, like):
    """Copy ``src`` to ``dst`` with the minor radius and volume-averaged ``|B|`` of ``like``."""
    from essos.plot import scale_wout as _scale_wout

    return _scale_wout(src, dst, like)


def vmec_angles(wout, bx, j, s, theta_b, zeta_b):
    """VMEC ``(theta, phi)`` of Boozer ``(theta_b, zeta_b)`` on half-grid surface ``j``."""
    from essos.plot import boozer_to_vmec_angles

    return boozer_to_vmec_angles(wout, bx, j, s, theta_b, zeta_b)

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "input_files"
RECORD = HERE / "cross_code_benchmark.json"
WOUT = INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
EQUILIBRIA = {"QA": WOUT, "ARIES-CS": INPUTS / "wout_n3are_R7.75B5.7.nc"}
MBOOZ, NINTERP, N_TIMES, N_ENERGY, TOL = 32, 24, 200, 32, 1e-9

if "BENCHMARK_WORKER" not in os.environ:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    with (HERE / "benchmark.toml").open("rb") as case_file:
        case = tomllib.load(case_file)
    MODE = case["mode"]
    SIMPLE_X, FIRM3D_PYTHON, DESC_PYTHON, SIMSOPT_PYTHON, W7X = (
        case[k] or None for k in ("simple_x", "firm3d_python", "desc_python", "simsopt_python", "w7x")
    )
    PARTICLES, TMAX, CORES = case["particles"], case["tmax"], case["cores"]
    CODES, CASES = tuple(case["codes"]), tuple(case["cases"])
    DESC_PARTICLES, ANCHOR_PARTICLES, RUN_ESSOS = (
        case["desc_particles"], case["anchor_particles"] or None, case["run_essos"]
    )


def _run_worker(python_exe, worker, tmp, *, extra_env=None, **payload):
    tmp_path = Path(tmp)
    np.savez(tmp_path / "in.npz", **payload)
    env = dict(os.environ, BENCHMARK_WORKER=worker, BENCHMARK_TMP=str(tmp_path))
    if extra_env:
        env.update(extra_env)
    subprocess.run([python_exe, __file__], check=True, env=env)
    return np.load(tmp_path / "out.npz")


def _load_essos_boozer_field(wout, *, with_signgs=True):
    from booz_xform_jax import Booz_xform
    from netCDF4 import Dataset

    from essos.boozer import BoozerField

    booz = Booz_xform(verbose=0, mboz=MBOOZ, nboz=MBOOZ)
    booz.read_wout(str(wout), flux=False)
    with Dataset(wout) as ds:
        dpsi_ds = float(ds["phi"][-1]) / (2 * np.pi)
        kw = {"signgs": int(ds["signgs"][:])} if with_signgs else {}
    return BoozerField.from_booz_xform(booz, dpsi_ds=dpsi_ds, **kw)


def _booz_xform(wout):
    import booz_xform

    bx = booz_xform.Booz_xform()
    bx.verbose = 0
    bx.read_wout(str(wout))
    bx.mboz, bx.nboz = MBOOZ, MBOOZ
    bx.run()
    return bx


def run_essos(births, speed, tmax, consts, *, warmup=True, diagnostics=None):
    import jax

    from essos.boozer import trace_boozer

    jax.config.update("jax_enable_x64", True)
    field = _load_essos_boozer_field(WOUT, with_signgs=True)
    mass, charge, _ = consts
    kw = {"speed": speed, "mass": mass, "charge": charge, "tmax": tmax, "n_save": N_TIMES}
    if warmup:
        trace_boozer(field, *births.T, **kw, progress=False)
    start = time.perf_counter()
    if diagnostics is not None:
        print(f"ESSOS starting trace on {jax.devices()[0].device_kind}")
        kw["progress"] = lambda done, total: print(f"ESSOS saved intervals {done}/{total}")
    res = trace_boozer(field, *births.T, **kw)
    run = time.perf_counter() - start
    if diagnostics is None and res.failed.any():
        raise RuntimeError(f"{res.failed.sum()} unresolved ESSOS trajectories")
    if diagnostics is not None:
        diagnostics["unresolved_indices"] = np.flatnonzero(res.failed).tolist()
        states = res.states[:N_ENERGY]
        B = np.asarray(jax.vmap(field.modB)(*states[..., :3].reshape(-1, 3).T)).reshape(states.shape[:2])
        diagnostics["pitch_drift"] = _pitch_drift(states[..., 3], speed, B, births[:N_ENERGY, 3:4])
    t_loss = np.where(res.lost, res.loss_times, np.inf)
    dt = 0.5 * abs(float(field.profiles(0.0)[0][1] / field.modB(0.0, 0.0, 0.0))) / (field.nfp * speed)
    resolved_errors = res.energy_error[~res.failed]
    energy_error = float(resolved_errors.max()) if resolved_errors.size else None
    return t_loss, run, energy_error, f"Dopri8, dt = {dt:.1e} s (defaults)"


_FIELD = {}


def _boozer_chunk(args):
    """Trace one chunk with SIMSOPT or FIRM3D (same API); return loss times."""
    stz, vpar, tmax, mass, charge, energy, keep = args
    trace, stop = _FIELD["trace"], _FIELD["stop"]
    start = time.perf_counter()
    tys, hits = trace(
        _FIELD["field"], stz, vpar, tmax=tmax, mass=mass, charge=charge, Ekin=energy,
        tol=TOL, mode="gc_noK", forget_exact_path=not keep,
        stopping_criteria=[stop(1.0)], **_FIELD.get("extra", {}),
    )
    t_loss = np.array([h[0, 0] if len(h) and h[0, 1] < 0 else np.inf for h in hits])
    err = pitch_err = 0.0
    if keep:
        field, v2 = _FIELD["field"], 2 * energy / mass
        for y, v0 in zip(tys, vpar):
            field.set_points(np.ascontiguousarray(y[:, 1:4]))
            B = field.modB()[:, 0]
            mu = (v2 - v0**2) / (2 * B[0])
            err = max(err, float(np.abs((y[:, 4] ** 2 + 2 * mu * B) / v2 - 1).max()))
            pitch_err = max(pitch_err, _pitch_drift(y[:, 4], np.sqrt(v2), B, v0 / np.sqrt(v2)))
    return t_loss, time.perf_counter() - start, err, pitch_err


def _boozer_field(code):
    if code == "firm3d":
        from mpi4py import MPI  # noqa: F401  (firm3d needs MPI initialised first)

        _FIELD["extra"] = {"dt_save": 1e-6}
        from firm3d.field.boozermagneticfield import InterpolatedBoozerField
        from firm3d.field.tracing import (
            MaxToroidalFluxStoppingCriterion,
            trace_particles_boozer,
        )

        field = InterpolatedBoozerField.from_booz_xform(
            str(WOUT), mpol=MBOOZ, ntor=MBOOZ, degree=3, ns=NINTERP, ntheta=NINTERP, nzeta=NINTERP
        )
    else:
        from types import SimpleNamespace

        import netCDF4
        import simsopt.field.boozermagneticfield as bmf
        from simsopt.field import (
            BoozerRadialInterpolant,
            InterpolatedBoozerField,
            MaxToroidalFluxStoppingCriterion,
            trace_particles_boozer,
        )

        bx = _booz_xform(WOUT)
        with netCDF4.Dataset(WOUT) as ds:
            flux = SimpleNamespace(phi=ds["phi"][:].data, chi=ds["chi"][:].data)
        boozer = type("Boozer", (), {})()
        boozer.__dict__.update(
            bx=bx, mpi=None, need_to_run_code=False,
            equil=SimpleNamespace(s_half_grid=np.asarray(bx.s_in), wout=flux),
        )
        bmf.Vmec, bmf.Boozer = type("Vmec", (), {}), type(boozer)
        bri = BoozerRadialInterpolant(boozer, order=3, no_K=True, mpol=MBOOZ, ntor=MBOOZ)
        nfp = int(bx.nfp)
        field = InterpolatedBoozerField(
            bri, degree=3, srange=(0, 1, NINTERP), thetarange=(0, np.pi, NINTERP),
            zetarange=(0, 2 * np.pi / nfp, NINTERP), extrapolate=True, nfp=nfp, stellsym=True,
        )
        _FIELD["interpolant"] = bri
    _FIELD.update(field=field, trace=trace_particles_boozer, stop=MaxToroidalFluxStoppingCriterion)


def run_boozer_code(code, births, speed, tmax, consts, cores, *, diagnostics=None):
    """SIMSOPT or FIRM3D on ``cores`` forked processes; field set-up excluded."""
    import multiprocessing as mp

    _boozer_field(code)
    if diagnostics is not None:
        from netCDF4 import Dataset

        with Dataset(WOUT) as ds:
            expected = float(ds["signgs"][:]) * float(ds["phi"][-1]) / (2 * np.pi)
        psi0 = float(_FIELD["field"].psi0)
        diagnostics.update(psi0=psi0, vmec_psi0=expected, flux_sign_matches=bool(np.sign(psi0) == np.sign(expected)))
        print(f"{code} Boozer flux factor {psi0:.8g}, VMEC reference {expected:.8g}")
    stz, vpar = births[:, :3], births[:, 3] * speed
    _boozer_chunk((stz[:1], vpar[:1], 1e-7, *consts, False))
    jobs = [(stz[i], vpar[i], tmax, *consts, False) for i in np.array_split(np.arange(len(births)), cores)]
    jobs += [(stz[i], vpar[i], tmax, *consts, True) for i in np.array_split(np.arange(min(N_ENERGY, len(births))), cores)]
    with mp.get_context("fork").Pool(cores) as pool:
        out = []
        for result in pool.imap(_boozer_chunk, jobs, chunksize=1):
            out.append(result)
            if diagnostics is not None:
                print(f"{code} finished chunk {len(out)}/{len(jobs)}")
    loss, energy = out[:cores], out[cores:]
    if diagnostics is not None:
        diagnostics["pitch_drift"] = max(o[3] for o in energy)
    return (
        np.concatenate([o[0] for o in loss]), max(o[1] for o in loss),
        max(o[2] for o in energy), f"RK45, tol = {TOL:g} (gc_noK)",
    )


def run_simple(simple_x, births, theta_v, phi_v, tmax, cores, consts, *, diagnostics=None, field_type=2):
    mass, _, energy = consts
    n = len(births)
    with tempfile.TemporaryDirectory(prefix="simple_") as tmp:
        tmp = Path(tmp)
        (tmp / "wout.nc").symlink_to(WOUT)
        np.savetxt(tmp / "start.dat", np.column_stack([births[:, 0], theta_v, phi_v, np.ones(n), births[:, 3]]), fmt="%.16e")
        proton, e = 1.67262192595e-27, 1.602176634e-19
        (tmp / "simple.in").write_text(
            f"&config\ntrace_time = {tmax:.6e}\nntestpart = {n}\nnetcdffile = 'wout.nc'\n"
            f"isw_field_type = {field_type}\nstartmode = 2\ncontr_pp = -1d10\ndeterministic = .True.\n"
            f"n_d = {mass / proton:.8f}\nn_e = 2\nfacE_al = {3.5e6 * e / energy:.8f}\n/\n"
        )
        process = subprocess.run(
            [str(Path(simple_x).resolve()), "simple.in"], cwd=tmp, check=False,
            env=dict(os.environ, OMP_NUM_THREADS=str(cores)),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if process.returncode:
            print(process.stdout)
            process.check_returncode()
        log, codes = process.stdout, np.loadtxt(tmp / "orbit_exit_code.dat")
        if diagnostics is not None:
            from netCDF4 import Dataset

            end = np.loadtxt(tmp / "times_lost.dat")
            end = end[np.argsort(end[:, 0])]
            completed = end[:, 1] >= tmax * (1 - 1e-10)
            endpoints = end[completed, -5:]
            if len(endpoints):
                with Dataset(WOUT) as ds:
                    bm = np.asarray(ds["bmnc"][1:])
                    xm, xn = np.asarray(ds["xm_nyq"][:]), np.asarray(ds["xn_nyq"][:])
                    if bool(ds["lasym__logical__"].getValue()):
                        raise ValueError("Endpoint diagnostic requires stellarator symmetry")
                grid = (np.arange(len(bm)) + 0.5) / len(bm)

                def mod_b(s, theta, phi):
                    coeff = np.column_stack([np.interp(s, grid, mode) for mode in bm.T])
                    return np.sum(coeff * np.cos(np.outer(theta, xm) - np.outer(phi, xn)), axis=1)

                start_B = mod_b(births[completed, 0], theta_v[completed], phi_v[completed])
                end_B = mod_b(*endpoints[:, :3].T)
                pabs, pitch = endpoints[:, 3:].T
                diagnostics["pitch_drift"] = float(
                    np.max(np.abs((1 - (pabs * pitch) ** 2) * start_B / end_B - (1 - births[completed, 3] ** 2)))
                )
                diagnostics["endpoint_energy_error"] = float(np.max(np.abs(pabs**2 - 1)))
            diagnostics["unresolved_indices"] = (codes[~np.isin(codes[:, 1], [0, 1]), 0].astype(int) - 1).tolist()
    run = next(float(line.split("completed")[1].split()[0]) for line in log.splitlines() if "tracing completed" in line)
    codes = codes[np.argsort(codes[:, 0])]
    return np.where(codes[:, 1].astype(int) == 1, codes[:, 2], np.inf), run, None, "symplectic (SIMPLE defaults)"


ANCHORS = {
    "QA": (WOUT, 0.5, 3000, 5e-2, 194, "SIMPLE docs (Landreman-Paul QA, reactor scale)"),
    "ARIES-CS-Paul": (EQUILIBRIA["ARIES-CS"], 0.3, 10000, 0.2, 2470, "Paul et al., NF 62 126054 (2022), Table 2"),
    "ARIES-CS-VMEX": (EQUILIBRIA["ARIES-CS"], 0.25, 1000, 1e-2, 136, "vmex --trace, 13.6 +- 1.1%"),
}


def simple_on_surface(simple_x, wout, s, n, tmax, cores):
    """SIMPLE with its own random births on the surface ``s`` (``startmode = 1``)."""
    with tempfile.TemporaryDirectory(prefix="simple_") as tmp:
        tmp = Path(tmp)
        (tmp / "wout.nc").symlink_to(Path(wout).resolve())
        (tmp / "simple.in").write_text(
            f"&config\ntrace_time = {tmax:.6e}\nntestpart = {n}\nnetcdffile = 'wout.nc'\nsbeg = {s}\n"
            "startmode = 1\ncontr_pp = -1d10\ndeterministic = .True.\n/\n"
        )
        start = time.perf_counter()
        subprocess.run(
            [str(Path(simple_x).resolve()), "simple.in"], cwd=tmp, check=True,
            env=dict(os.environ, OMP_NUM_THREADS=str(cores)), capture_output=True,
        )
        run = time.perf_counter() - start
        codes = np.loadtxt(tmp / "orbit_exit_code.dat")
    return {"lost": int((codes[:, 1].astype(int) == 1).sum()), "run_s": run, "cores": cores}


def _desc_worker(tmp, *, warmup=True):
    """DESC ``trace_particles`` (vacuum guiding centre, flux frame, Tsit5)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from desc.grid import Grid
    from desc.particles import (
        ManualParticleInitializerFlux,
        VacuumGuidingCenterTrajectory,
        trace_particles,
    )
    from desc.vmec import VMECIO
    from diffrax import RESULTS
    from netCDF4 import Dataset

    d = np.load(Path(tmp) / "in.npz")
    m = n = 8
    if not warmup:
        with Dataset(str(d["wout"])) as ds:
            m, n = min(m, int(ds["mpol"][:]) - 1), min(n, int(ds["ntor"][:]))
    print(f"DESC fitting VMEC spectrum with L=24, M={m}, N={n}")
    eq = VMECIO.load(str(d["wout"]), L=24, M=m, N=n)
    b, mass, speed = d["births"], float(d["consts"][0]), float(d["speed"])
    ini = ManualParticleInitializerFlux(
        np.sqrt(b[:, 0]), -d["theta_v"], d["phi_v"], b[:, 3], E=3.5e6, m=mass / 1.67262192595e-27, q=2
    )
    ts = np.linspace(0, float(d["tmax"]), N_TIMES)
    model = VacuumGuidingCenterTrajectory(frame="flux")
    kw = {"rtol": 1e-7, "atol": 1e-7, "throw": False, "max_steps": 10**7}
    if warmup:
        trace_particles(eq, ini, model, ts * 1e-6, **kw)
    start = time.perf_counter()
    if not warmup:
        print(f"DESC starting trace on {jax.devices()[0].device_kind}")
    x, v, (_, _, result) = trace_particles(eq, ini, model, ts, return_aux=True, **kw)
    x, v, run = np.asarray(x), np.asarray(v), time.perf_counter() - start
    t_loss, failed, inside = _desc_fates(
        x, v, ts, np.asarray(result == RESULTS.successful), np.asarray(result == RESULTS.event_occurred)
    )
    if warmup and failed.any():
        raise RuntimeError(f"{failed.sum()} unresolved DESC trajectories")
    if not inside[:, 0].all():
        raise RuntimeError("Invalid DESC initial state")
    nodes = np.where(inside[..., None], x[..., :3], x[:, :1, :3]).reshape(-1, 3)
    B = np.concatenate(
        [np.asarray(eq.compute("|B|", grid=Grid(batch, sort=False))["|B|"])
         for batch in np.array_split(nodes, (len(nodes) + 511) // 512)]
    ).reshape(x.shape[:2])
    w = speed**2 * (1 - b[:, 3:4] ** 2)
    e = (v[..., 0] ** 2 + w * B / B[:, :1]) / (v[:, :1, 0] ** 2 + w) - 1
    pitch_residual = (1 - (v[..., 0] / speed) ** 2) * B[:, :1] / B - (1 - b[:, 3:4] ** 2)
    np.savez(
        Path(tmp) / "out.npz", t_loss=t_loss, run=run, energy=float(np.abs(e[inside]).max()),
        pitch_drift=float(np.abs(pitch_residual[inside]).max()), unresolved_indices=np.flatnonzero(failed), m=m, n=n,
    )


WORKER = os.environ.get("BENCHMARK_WORKER")
if WORKER == "_desc":
    _desc_worker(os.environ["BENCHMARK_TMP"], warmup=True)
elif WORKER == "library":
    pass  # imported by matched.py and fieldline.py
elif WORKER == "_firm3d":
    TMP = Path(os.environ["BENCHMARK_TMP"])
    d = np.load(TMP / "in.npz")
    WOUT = Path(str(d["wout"]))
    t_loss, run, energy, _ = run_boozer_code(
        str(d["code"]) if "code" in d else "firm3d", d["births"], float(d["speed"]),
        float(d["tmax"]), tuple(float(x) for x in d["consts"]), int(d["cores"]),
    )
    np.savez(TMP / "out.npz", t_loss=t_loss, run=run, energy=energy)
elif MODE == "alphas":
    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={CORES}"
    os.environ["OMP_NUM_THREADS"] = "1"
    import netCDF4

    from essos import constants as c
    from essos.plot import (
        benchmark_host_metadata as _host,
    )
    from essos.plot import (
        record_benchmark_json,
        summarize_loss_record,
    )

    consts = (c.ALPHA_PARTICLE_MASS, c.ALPHA_PARTICLE_CHARGE, 3.5e6 * c.ONE_EV)
    speed = float(np.sqrt(2 * consts[2] / consts[0]))
    tmp = Path(tempfile.mkdtemp())
    equilibria = dict(EQUILIBRIA)
    if W7X:
        scale_wout(W7X, tmp / "wout_w7x_scaled.nc", WOUT)
        equilibria["W7-X"] = tmp / "wout_w7x_scaled.nc"
    for label, WOUT in equilibria.items():
        with netCDF4.Dataset(WOUT) as ds:
            ns = int(ds["ns"][:])
        j = round(0.5 * (ns - 1) - 0.5)
        s = (j + 0.5) / (ns - 1)
        rng = np.random.default_rng(0)
        births = np.column_stack([
            np.full(PARTICLES, s), rng.uniform(0, 2 * np.pi, PARTICLES),
            rng.uniform(0, 2 * np.pi, PARTICLES), rng.uniform(-1, 1, PARTICLES),
        ])
        results = {}
        if "ESSOS" in CODES:
            results["ESSOS"] = run_essos(births, speed, TMAX, consts)
        if "SIMSOPT" in CODES:
            results["SIMSOPT"] = run_boozer_code("simsopt", births, speed, TMAX, consts, CORES)
        if FIRM3D_PYTHON and "FIRM3D" in CODES:
            out = _run_worker(
                FIRM3D_PYTHON, "_firm3d", tmp, births=births, speed=speed, tmax=TMAX, consts=consts, cores=CORES, wout=str(WOUT)
            )
            results["FIRM3D"] = (out["t_loss"], float(out["run"]), float(out["energy"]), f"RK45, tol = {TOL:g} (gc_noK)")
        theta_v, phi_v = vmec_angles(WOUT, _booz_xform(WOUT), j, s, births[:, 1], births[:, 2])
        if SIMPLE_X and "SIMPLE" in CODES:
            results["SIMPLE"] = run_simple(SIMPLE_X, births, theta_v, phi_v, TMAX, CORES, consts)
        if DESC_PYTHON and "DESC" in CODES:
            k = slice(0, DESC_PARTICLES)
            out = _run_worker(
                DESC_PYTHON, "_desc", tmp, births=births[k], theta_v=theta_v[k], phi_v=phi_v[k],
                speed=speed, tmax=TMAX, consts=consts, wout=str(WOUT),
            )
            results["DESC"] = (
                out["t_loss"], float(out["run"]), float(out["energy"]),
                f"Tsit5, tol = 1e-7, L = 24, M = N = 8, first {DESC_PARTICLES}",
            )
        times = np.linspace(0, TMAX, N_TIMES)
        record = (json.loads(RECORD.read_text()).get(label, {}) if RECORD.exists() else {}).get("codes", {})
        for name, (t_loss, run, energy, method) in results.items():
            record[name] = summarize_loss_record(t_loss, run, energy, method, times)
            print(f"{label:8s} {name:8s} lost {100 * record[name]['loss_fraction']:5.1f}%  dE/E {energy}")
        record_benchmark_json(
            RECORD, label,
            {"wout": Path(WOUT).name, "s": s, "particles": PARTICLES, "tmax": TMAX,
             "times": times.tolist(), "codes": record, "host": _host(CORES)},
        )
elif MODE == "anchors":
    import jax

    from essos import constants as c
    from essos.boozer import trace_boozer
    from essos.dynamics import sample_births
    from essos.objective_functions import alpha_loss_objective
    from essos.plot import benchmark_host_metadata as _host

    jax.config.update("jax_enable_x64", True)
    speed = float(np.sqrt(2 * 3.5e6 * c.ONE_EV / c.ALPHA_PARTICLE_MASS))
    consts = (c.ALPHA_PARTICLE_MASS, c.ALPHA_PARTICLE_CHARGE, 3.5e6 * c.ONE_EV)
    for label in CASES:
        wout, s, n, tmax, published, source = ANCHORS[label]
        n = ANCHOR_PARTICLES or n
        field = _load_essos_boozer_field(wout, with_signgs=False)
        births = np.asarray(sample_births(field, n, jax.random.key(0), s=s))
        rows = {}
        if RUN_ESSOS:
            kw = {"speed": speed, "mass": c.ALPHA_PARTICLE_MASS, "charge": c.ALPHA_PARTICLE_CHARGE, "n_save": N_TIMES, "progress": False}
            trace_boozer(field, *births[:8].T, tmax=tmax / 1000, **kw)
            start = time.perf_counter()
            res = trace_boozer(field, *births.T, tmax=tmax, **kw)
            run, lost = time.perf_counter() - start, int(res.lost.sum())
            f = lost / n
            rows["ESSOS"] = {
                "wout": Path(wout).name, "s": s, "particles": n, "tmax": tmax, "lost": lost,
                "sigma": float(np.sqrt(f * (1 - f) / n)), "failed": int(res.failed.sum()),
                "published": published, "source": source, "run_s": run,
                "energy_loss_fraction": res.energy_loss_fraction(),
                "objective": float(alpha_loss_objective(res.loss_times, tmax=tmax)),
                "device": str(jax.devices()[0].device_kind), "devices": jax.device_count(), "host": _host(None),
            }
        with tempfile.TemporaryDirectory() as tmp:
            for code, python in (("firm3d", FIRM3D_PYTHON), ("simsopt", SIMSOPT_PYTHON)):
                if python:
                    out = _run_worker(
                        python, "_firm3d", tmp, extra_env={"OMP_NUM_THREADS": "1"},
                        births=births, speed=speed, tmax=tmax, consts=consts, cores=CORES, wout=str(wout), code=code,
                    )
                    rows[code.upper()] = {"lost": int(np.isfinite(out["t_loss"]).sum()), "run_s": float(out["run"]), "cores": CORES}
        if SIMPLE_X:
            rows["SIMPLE"] = simple_on_surface(SIMPLE_X, wout, s, n, tmax, CORES)
        for code, r in rows.items():
            k = r["lost"] / n
            r.update(particles=n, sigma=float(np.sqrt(k * (1 - k) / n)))
            print(f"{label:14s} {code:8s} lost {r['lost']}/{n} = {100 * k:.2f} +- {100 * r['sigma']:.2f}% (published {published})")
        data = json.loads(RECORD.read_text()) if RECORD.exists() else {}
        data.setdefault("anchors", {}).setdefault(label, {}).update(rows)
        RECORD.write_text(json.dumps(data, indent=1) + "\n")
elif MODE == "figure":
    from essos.plot import plot_cross_code_benchmark

    plot_cross_code_benchmark(json.loads(RECORD.read_text()), HERE)
