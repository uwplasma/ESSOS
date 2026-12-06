"""Matched alpha-loss benchmark of ESSOS against SIMSOPT, FIRM3D, SIMPLE and DESC.

Set ``MODE`` and the inputs in the block below the imports, then run
``python benchmark.py``.  ``MODE = "alphas"`` runs the benchmark, ``"figure"``
draws the figures and ``"anchors"`` the published loss counts.

``MODE = "alphas"`` traces the same 3.5 MeV alpha guiding centres (one half-grid surface
near ``s = 0.5``, uniform Boozer angles and pitch, ``s = 1`` loss,
collisionless) in the Landreman-Paul QA reactor-scale ``wout``, the ARIES-CS
``n3are`` ``wout`` and, with ``W7X``, the W7-X standard configuration
(``equilibria/wout_w7x_standardConfig.nc`` of github.com/landreman/sfincs)
scaled to the minor radius and volume-averaged ``|B|`` of the QA, with

* ESSOS ``trace_boozer`` (defaults: Dopri8, ``dt = R0 / (2 nfp v)``),
* SIMSOPT ``trace_particles_boozer`` (``gc_noK``, RK45, ``tol = 1e-9``),
* FIRM3D ``trace_particles_boozer`` (same settings; run with
  ``FIRM3D_PYTHON``, a Python with ``firm3d`` installed, since FIRM3D and
  SIMSOPT ship overlapping compiled modules),
* SIMPLE ``simple.x`` (its default symplectic integrator; starts are mapped
  from Boozer to VMEC angles),
* DESC ``trace_particles`` (vacuum guiding centre in the flux frame, Tsit5,
  ``tol = 1e-7``) on ``VMECIO.load(wout, L=24, M=8, N=8)``; run with
  ``DESC_PYTHON`` (a DESC with the half-mesh lambda fix of DESC PR 2352) on
  the first ``DESC_PARTICLES`` particles only, as it is slow on CPU.

The three Boozer codes use the same ``booz_xform`` resolution.  Each code runs
on ``CORES`` CPU cores (JAX devices, OpenMP threads, or forked processes);
compilation and field set-up are excluded.  The energy error is
``max |E/E0 - 1|`` over the horizon (SIMSOPT and FIRM3D: first 32 particles,
traced again with their paths kept; SIMPLE not reported).  ``CODES`` reruns
only the listed codes and keeps the others' records.

``MODE = "anchors"`` traces ESSOS on every local device (GPU when present) for the published loss
counts in ``ANCHORS``: 3.5 MeV alphas born on one surface with density ``sqrt(g)`` and
uniform pitch (``essos.dynamics.sample_births``), collisionless, lost at ``s = 1``.

Results go to ``cross_code_benchmark.json``; ``MODE = "figure"`` draws
``docs/cross_code_losses.png`` and ``docs/cross_code_bars.png`` from it, with
the fate agreement taken over the particles on which SIMPLE and FIRM3D agree.
"""

import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

# Inputs. Paths of the other codes are optional; a code without a path is skipped.
MODE = "alphas"  # "alphas", "anchors" or "figure"
SIMPLE_X = None  # path to SIMPLE's simple.x
FIRM3D_PYTHON = None  # Python interpreter with firm3d installed
DESC_PYTHON = None  # Python interpreter with DESC installed
SIMSOPT_PYTHON = None  # Python interpreter with simsopt installed (anchors)
W7X = None  # wout_w7x_standardConfig.nc (github.com/landreman/sfincs), adds W7-X (alphas)
PARTICLES = 256  # alphas per equilibrium (alphas)
TMAX = 1e-2  # horizon [s] (alphas)
CORES = 8  # CPU cores of every code
CODES = ("ESSOS", "SIMSOPT", "FIRM3D", "SIMPLE", "DESC")  # codes to run in "alphas"; the others keep their records
DESC_PARTICLES = 32  # DESC traces only the first particles (alphas)
CASES = ("QA", "ARIES-CS-Paul", "ARIES-CS-VMEX")  # anchors to run (anchors)
ANCHOR_PARTICLES = None  # overrides the published marker count (anchors)
RUN_ESSOS = True  # False: only the other codes (anchors)

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "input_files"
RECORD = HERE / "cross_code_benchmark.json"
WOUT = INPUTS / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
EQUILIBRIA = {"QA": WOUT, "ARIES-CS": INPUTS / "wout_n3are_R7.75B5.7.nc"}
MBOOZ = 32
NINTERP = 24
N_TIMES = 200
N_ENERGY = 32
TOL = 1e-9


def _record(key, value):
    data = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    data[key] = value
    RECORD.write_text(json.dumps(data, indent=1) + "\n")


def _host(cores):
    return dict(machine=platform.machine(), system=platform.system(),
                processor=platform.processor() or None, cores=cores,
                date=time.strftime("%Y-%m-%d"))


# ---------------------------------------------------------------- alpha losses

def _booz_xform(wout):
    import booz_xform

    bx = booz_xform.Booz_xform()
    bx.verbose = 0
    bx.read_wout(str(wout))
    bx.mboz, bx.nboz = MBOOZ, MBOOZ
    bx.run()
    return bx


def scale_wout(src, dst, like):
    """Copy ``src`` to ``dst`` with the minor radius and volume-averaged ``|B|`` of ``like``."""
    import shutil

    import netCDF4

    shutil.copy(src, dst)
    with netCDF4.Dataset(like) as ref, netCDF4.Dataset(dst, "a") as ds:
        L = float(ref["Aminor_p"][:]) / float(ds["Aminor_p"][:])
        F = float(ref["volavgB"][:]) / float(ds["volavgB"][:])
        if "chi" not in ds.variables:
            phi, iota = ds["phi"][:], ds["iotaf"][:]
            ds.createVariable("chi", "f8", ("radius",))[:] = np.concatenate(
                [[0], np.cumsum(0.5 * (iota[1:] + iota[:-1]) * np.diff(phi))])
            ds.createVariable("chipf", "f8", ("radius",))[:] = iota * ds["phipf"][:]
        powers = {(1, 0): "rmnc zmns raxis_cc zaxis_cs Rmajor_p Aminor_p rmax_surf rmin_surf zmax_surf",
                  (3, 0): "volume_p gmnc vp", (2, 1): "phi phipf phips chi chipf",
                  (0, 1): "bmnc b0 volavgB", (-1, 1): "bsupumnc bsupvmnc",
                  (1, 1): "bsubumnc bsubvmnc bsubsmns buco bvco rbtor rbtor0",
                  (0, 2): "presf pres", (3, 2): "wb wp"}
        for (p, q), names in powers.items():
            for k in set(names.split()) & set(ds.variables):
                ds[k][:] = ds[k][:] * L**p * F**q


def vmec_angles(wout, bx, j, s, theta_b, zeta_b):
    """VMEC ``(theta, phi)`` of Boozer ``(theta_b, zeta_b)`` on half-grid surface ``j``."""
    import netCDF4

    with netCDF4.Dataset(wout) as ds:
        xm, xn = ds["xm"][:], ds["xn"][:]
        lmns = ds["lmns"][:][j + 1]
    mb, nb = np.asarray(bx.xm_b), np.asarray(bx.xn_b)
    nu = np.sin(np.outer(theta_b, mb) - np.outer(zeta_b, nb)) @ np.asarray(bx.numns_b)[:, j]
    iota = float(np.asarray(bx.iota)[j])
    phi = zeta_b - nu
    theta_star = theta_b - iota * nu
    theta = theta_star.copy()
    for _ in range(50):
        ang = np.outer(theta, xm) - np.outer(phi, xn)
        theta -= (theta + np.sin(ang) @ lmns - theta_star) / (1 + np.cos(ang) @ (xm * lmns))
    return theta, phi


def _pitch_drift(vpar, speed, field, pitch0):
    """Max absolute drift of (1 - v_parallel²/v_birth²) B_birth/B."""
    invariant = (1 - (vpar / speed)**2) * field[..., :1] / field
    return float(np.max(np.abs(invariant - (1 - pitch0**2))))


def run_essos(births, speed, tmax, consts, *, warmup=True, diagnostics=None):
    import jax
    from booz_xform_jax import Booz_xform
    from netCDF4 import Dataset

    from essos.boozer import BoozerField, trace_boozer

    jax.config.update("jax_enable_x64", True)
    booz = Booz_xform(verbose=0, mboz=MBOOZ, nboz=MBOOZ)
    booz.read_wout(str(WOUT), flux=False)
    with Dataset(WOUT) as ds:
        dpsi_ds = float(ds["phi"][-1]) / (2 * np.pi)
        signgs = int(ds["signgs"][:])
    field = BoozerField.from_booz_xform(booz, dpsi_ds=dpsi_ds, signgs=signgs)
    mass, charge, _ = consts
    kw = dict(speed=speed, mass=mass, charge=charge, tmax=tmax, n_save=N_TIMES)
    if warmup:
        trace_boozer(field, *births.T, **kw, progress=False)  # compile
    start = time.perf_counter()
    if diagnostics is not None:
        print(f"ESSOS starting trace on {jax.devices()[0].device_kind}", flush=True)
        kw["progress"] = lambda done, total: print(f"ESSOS saved intervals {done}/{total}", flush=True)
    res = trace_boozer(field, *births.T, **kw)
    run = time.perf_counter() - start
    if diagnostics is None and res.failed.any():
        raise RuntimeError(f"{res.failed.sum()} unresolved ESSOS trajectories")
    if diagnostics is not None:
        diagnostics["unresolved_indices"] = np.flatnonzero(res.failed).tolist()
        states = res.states[:N_ENERGY]
        points = states[..., :3].reshape(-1, 3)
        B = np.asarray(jax.vmap(field.modB)(*points.T)).reshape(states.shape[:2])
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
    tys, hits = trace(_FIELD["field"], stz, vpar, tmax=tmax, mass=mass, charge=charge, Ekin=energy,
                      tol=TOL, mode="gc_noK", forget_exact_path=not keep,
                      stopping_criteria=[stop(1.0)], **_FIELD.get("extra", {}))
    t_loss = np.array([h[0, 0] if len(h) and h[0, 1] < 0 else np.inf for h in hits])
    err = pitch_err = 0.0
    if keep:
        field = _FIELD["field"]
        v2 = 2 * energy / mass
        for y, v0 in zip(tys, vpar):
            field.set_points(np.ascontiguousarray(y[:, 1:4]))
            B = field.modB()[:, 0]
            mu = (v2 - v0**2) / (2 * B[0])
            err = max(err, float(np.abs((y[:, 4]**2 + 2 * mu * B) / v2 - 1).max()))
            pitch_err = max(pitch_err, _pitch_drift(y[:, 4], np.sqrt(v2), B, v0 / np.sqrt(v2)))
    return t_loss, time.perf_counter() - start, err, pitch_err


def _boozer_field(code):
    if code == "firm3d":
        from mpi4py import MPI  # noqa: F401  (firm3d needs MPI initialised first)
        from firm3d.field.boozermagneticfield import InterpolatedBoozerField
        from firm3d.field.tracing import MaxToroidalFluxStoppingCriterion, trace_particles_boozer

        field = InterpolatedBoozerField.from_booz_xform(str(WOUT), mpol=MBOOZ, ntor=MBOOZ,
                                                        degree=3, ns=NINTERP,
                                                        ntheta=NINTERP, nzeta=NINTERP)
        _FIELD["extra"] = dict(dt_save=1e-6)
    else:
        from types import SimpleNamespace

        import netCDF4
        import simsopt.field.boozermagneticfield as bmf
        from simsopt.field import (BoozerRadialInterpolant, InterpolatedBoozerField,
                                   MaxToroidalFluxStoppingCriterion, trace_particles_boozer)

        bx = _booz_xform(WOUT)
        with netCDF4.Dataset(WOUT) as ds:
            flux = SimpleNamespace(phi=ds["phi"][:].data, chi=ds["chi"][:].data)
        # simsopt.mhd.Boozer needs MPI and the VMEC wrapper; the interpolant
        # reads only these attributes of it.
        boozer = type("Boozer", (), {})()
        boozer.__dict__.update(bx=bx, mpi=None, need_to_run_code=False,
                               equil=SimpleNamespace(s_half_grid=np.asarray(bx.s_in), wout=flux))
        bmf.Vmec, bmf.Boozer = type("Vmec", (), {}), type(boozer)
        bri = BoozerRadialInterpolant(boozer, order=3, no_K=True, mpol=MBOOZ, ntor=MBOOZ)
        nfp = int(bx.nfp)
        field = InterpolatedBoozerField(bri, degree=3, srange=(0, 1, NINTERP),
                                        thetarange=(0, np.pi, NINTERP),
                                        zetarange=(0, 2 * np.pi / nfp, NINTERP),
                                        extrapolate=True, nfp=nfp, stellsym=True)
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
        diagnostics.update(psi0=psi0, vmec_psi0=expected,
                           flux_sign_matches=bool(np.sign(psi0) == np.sign(expected)))
        print(f"{code} Boozer flux factor {psi0:.8g}, VMEC reference {expected:.8g}", flush=True)
    stz, vpar = births[:, :3], births[:, 3] * speed
    _boozer_chunk((stz[:1], vpar[:1], 1e-7, *consts, False))  # build interpolation tables
    chunks = np.array_split(np.arange(len(births)), cores)
    jobs = [(stz[i], vpar[i], tmax, *consts, False) for i in chunks]
    sub = np.array_split(np.arange(min(N_ENERGY, len(births))), cores)
    jobs += [(stz[i], vpar[i], tmax, *consts, True) for i in sub]
    with mp.get_context("fork").Pool(cores) as pool:
        out = []
        for result in pool.imap(_boozer_chunk, jobs, chunksize=1):
            out.append(result)
            if diagnostics is not None:
                print(f"{code} finished chunk {len(out)}/{len(jobs)}", flush=True)
    loss, energy = out[:cores], out[cores:]
    if diagnostics is not None:
        diagnostics["pitch_drift"] = max(o[3] for o in energy)
    return (np.concatenate([o[0] for o in loss]), max(o[1] for o in loss),
            max(o[2] for o in energy), f"RK45, tol = {TOL:g} (gc_noK)")


def run_simple(simple_x, births, theta_v, phi_v, tmax, cores, consts, *, diagnostics=None, field_type=2):
    mass, _, energy = consts
    n = len(births)
    with tempfile.TemporaryDirectory(prefix="simple_") as tmp:
        tmp = Path(tmp)
        (tmp / "wout.nc").symlink_to(WOUT)
        np.savetxt(tmp / "start.dat", np.column_stack([births[:, 0], theta_v, phi_v, np.ones(n),
                                                       births[:, 3]]), fmt="%.16e")
        proton, e = 1.67262192595e-27, 1.602176634e-19
        (tmp / "simple.in").write_text(
            "&config\n"
            f"trace_time = {tmax:.6e}\nntestpart = {n}\nnetcdffile = 'wout.nc'\n"
            f"isw_field_type = {field_type}\nstartmode = 2\ncontr_pp = -1d10\ndeterministic = .True.\n"
            f"n_d = {mass / proton:.8f}\nn_e = 2\nfacE_al = {3.5e6 * e / energy:.8f}\n/\n")
        process = subprocess.run([str(Path(simple_x).resolve()), "simple.in"], cwd=tmp,
                                 env=dict(os.environ, OMP_NUM_THREADS=str(cores)),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if process.returncode:
            print(process.stdout, flush=True)
            process.check_returncode()
        log = process.stdout
        codes = np.loadtxt(tmp / "orbit_exit_code.dat")
        if diagnostics is not None:
            from netCDF4 import Dataset

            end = np.loadtxt(tmp / "times_lost.dat")
            end = end[np.argsort(end[:, 0])]
            completed = end[:, 1] >= tmax * (1 - 1e-10)
            endpoints = end[completed, -5:]
            if len(endpoints):
                # VMEC stores |B| on the radial half mesh in the Nyquist basis.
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
                diagnostics["pitch_drift"] = float(np.max(np.abs(
                    (1 - (pabs * pitch)**2) * start_B / end_B - (1 - births[completed, 3]**2))))
                diagnostics["endpoint_energy_error"] = float(np.max(np.abs(pabs**2 - 1)))
            diagnostics["unresolved_indices"] = (codes[~np.isin(codes[:, 1], [0, 1]), 0].astype(int) - 1).tolist()
    run = next(float(line.split("completed")[1].split()[0])
               for line in log.splitlines() if "tracing completed" in line)
    codes = codes[np.argsort(codes[:, 0])]
    return (np.where(codes[:, 1].astype(int) == 1, codes[:, 2], np.inf), run, None,
            "symplectic (SIMPLE defaults)")


# label: wout, birth surface, particles, horizon [s], published lost count and its source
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
            "&config\n"
            f"trace_time = {tmax:.6e}\nntestpart = {n}\nnetcdffile = 'wout.nc'\nsbeg = {s}\n"
            "startmode = 1\ncontr_pp = -1d10\ndeterministic = .True.\n/\n")
        start = time.perf_counter()
        subprocess.run([str(Path(simple_x).resolve()), "simple.in"], cwd=tmp, check=True,
                       env=dict(os.environ, OMP_NUM_THREADS=str(cores)), capture_output=True)
        run = time.perf_counter() - start
        codes = np.loadtxt(tmp / "orbit_exit_code.dat")
    return dict(lost=int((codes[:, 1].astype(int) == 1).sum()), run_s=run, cores=cores)


def agreement(rec):
    """Per code: fraction of particles whose fate matches SIMPLE and FIRM3D where those two agree."""
    lost = {k: np.array([t is not None for t in c["loss_times"]]) for k, c in rec["codes"].items()}
    ref, other = lost["SIMPLE"], lost["FIRM3D"]
    agree = ref == other
    return {k: float((v == ref[:v.size])[agree[:v.size]].mean()) for k, v in lost.items()}


ORDER = ("ESSOS", "SIMPLE", "FIRM3D", "SIMSOPT", "DESC")
COLORS = dict(zip(ORDER, ("#2a6fdb", "#e0803a", "#3a9e5c", "#8a5cc2", "#c94f6d")))


def _save(fig, name):
    from PIL import Image

    fig.canvas.draw()
    Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(32).save(
        HERE.parents[1] / "docs" / name, optimize=True)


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
    # DESC pads saved states after an event. The next scheduled save bounds
    # its time even when no exterior state appears in the saved trajectory.
    upper = np.where(observed, times[first], times[-1])
    return np.where(lost, upper, np.inf), failed, ~np.maximum.accumulate(stop, axis=1)


def _desc_worker(tmp, *, warmup=True):
    """DESC ``trace_particles`` (vacuum guiding centre, flux frame, Tsit5)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from desc.grid import Grid
    from desc.particles import (ManualParticleInitializerFlux, VacuumGuidingCenterTrajectory,
                                trace_particles)
    from desc.vmec import VMECIO

    d = np.load(Path(tmp) / "in.npz")
    from netCDF4 import Dataset

    m = n = 8
    if not warmup:
        with Dataset(str(d["wout"])) as ds:
            m = min(m, int(ds["mpol"][:]) - 1)
            n = min(n, int(ds["ntor"][:]))
    print(f"DESC fitting VMEC spectrum with L=24, M={m}, N={n}", flush=True)
    eq = VMECIO.load(str(d["wout"]), L=24, M=m, N=n)
    b, mass, speed = d["births"], float(d["consts"][0]), float(d["speed"])
    # VMECIO.load reverses the poloidal angle.
    ini = ManualParticleInitializerFlux(np.sqrt(b[:, 0]), -d["theta_v"], d["phi_v"], b[:, 3],
                                        E=3.5e6, m=mass / 1.67262192595e-27, q=2)
    ts = np.linspace(0, float(d["tmax"]), N_TIMES)
    model = VacuumGuidingCenterTrajectory(frame="flux")
    kw = dict(rtol=1e-7, atol=1e-7, throw=False, max_steps=10**7)
    if warmup:
        trace_particles(eq, ini, model, ts * 1e-6, **kw)  # compile
    start = time.perf_counter()
    if not warmup:
        print(f"DESC starting trace on {jax.devices()[0].device_kind}", flush=True)
    from diffrax import RESULTS

    x, v, (_, _, result) = trace_particles(eq, ini, model, ts, return_aux=True, **kw)
    x, v = np.asarray(x), np.asarray(v)
    run = time.perf_counter() - start
    t_loss, failed, inside = _desc_fates(x, v, ts, np.asarray(result == RESULTS.successful),
                                        np.asarray(result == RESULTS.event_occurred))
    if warmup and failed.any():
        raise RuntimeError(f"{failed.sum()} unresolved DESC trajectories")
    if not inside[:, 0].all():
        raise RuntimeError("Invalid DESC initial state")
    nodes = np.where(inside[..., None], x[..., :3], x[:, :1, :3]).reshape(-1, 3)
    B = np.concatenate([np.asarray(eq.compute("|B|", grid=Grid(batch, sort=False))["|B|"])
                        for batch in np.array_split(nodes, (len(nodes) + 511) // 512)]).reshape(x.shape[:2])
    w = speed**2 * (1 - b[:, 3:4] ** 2)
    e = (v[..., 0] ** 2 + w * B / B[:, :1]) / (v[:, :1, 0] ** 2 + w) - 1
    pitch_residual = (1 - (v[..., 0] / speed)**2) * B[:, :1] / B - (1 - b[:, 3:4]**2)
    np.savez(Path(tmp) / "out.npz", t_loss=t_loss, run=run, energy=float(np.abs(e[inside]).max()),
             pitch_drift=float(np.abs(pitch_residual[inside]).max()),
             unresolved_indices=np.flatnonzero(failed), m=m, n=n)


WORKER = os.environ.get("BENCHMARK_WORKER")  # set in the FIRM3D and DESC subprocesses this script starts; "library" only defines the functions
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
        float(d["tmax"]), tuple(float(x) for x in d["consts"]), int(d["cores"]))
    np.savez(TMP / "out.npz", t_loss=t_loss, run=run, energy=energy)
elif MODE == "alphas":
    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={CORES}"
    os.environ["OMP_NUM_THREADS"] = "1"
    import netCDF4

    from essos import constants as c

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
        j = int(round(0.5 * (ns - 1) - 0.5))
        s = (j + 0.5) / (ns - 1)
        rng = np.random.default_rng(0)
        n = PARTICLES
        births = np.column_stack([np.full(n, s), rng.uniform(0, 2 * np.pi, n),
                                  rng.uniform(0, 2 * np.pi, n), rng.uniform(-1, 1, n)])
        results = {}
        if "ESSOS" in CODES:
            results["ESSOS"] = run_essos(births, speed, TMAX, consts)
        if "SIMSOPT" in CODES:
            results["SIMSOPT"] = run_boozer_code("simsopt", births, speed, TMAX, consts, CORES)
        if FIRM3D_PYTHON and "FIRM3D" in CODES:
            np.savez(tmp / "in.npz", births=births, speed=speed, tmax=TMAX, consts=consts,
                     cores=CORES, wout=str(WOUT))
            subprocess.run([FIRM3D_PYTHON, __file__], check=True,
                           env=dict(os.environ, BENCHMARK_WORKER="_firm3d", BENCHMARK_TMP=str(tmp)))
            out = np.load(tmp / "out.npz")
            results["FIRM3D"] = (out["t_loss"], float(out["run"]), float(out["energy"]),
                                 f"RK45, tol = {TOL:g} (gc_noK)")
        theta_v, phi_v = vmec_angles(WOUT, _booz_xform(WOUT), j, s, births[:, 1], births[:, 2])
        if SIMPLE_X and "SIMPLE" in CODES:
            results["SIMPLE"] = run_simple(SIMPLE_X, births, theta_v, phi_v, TMAX,
                                           CORES, consts)
        if DESC_PYTHON and "DESC" in CODES:
            k = slice(0, DESC_PARTICLES)
            np.savez(tmp / "in.npz", births=births[k], theta_v=theta_v[k], phi_v=phi_v[k],
                     speed=speed, tmax=TMAX, consts=consts, wout=str(WOUT))
            subprocess.run([DESC_PYTHON, __file__], check=True,
                           env=dict(os.environ, BENCHMARK_WORKER="_desc", BENCHMARK_TMP=str(tmp)))
            out = np.load(tmp / "out.npz")
            results["DESC"] = (out["t_loss"], float(out["run"]), float(out["energy"]),
                               f"Tsit5, tol = 1e-7, L = 24, M = N = 8, first {DESC_PARTICLES}")
        times = np.linspace(0, TMAX, N_TIMES)
        old = json.loads(RECORD.read_text()).get(label, {}) if RECORD.exists() else {}
        record = old.get("codes", {})
        for name, (t_loss, run, energy, method) in results.items():
            f = float(np.isfinite(t_loss).mean())
            record[name] = dict(method=method, loss_fraction=f, particles=len(t_loss),
                                sigma=float(np.sqrt(f * (1 - f) / len(t_loss))), run_s=float(run),
                                energy_error=energy, curve=[float((t_loss <= t).mean()) for t in times],
                                loss_times=[float(t) if np.isfinite(t) else None for t in t_loss])
            print(f"{label:8s} {name:8s} lost {100 * f:5.1f}%  run {run:8.2f} s  dE/E {energy}", flush=True)
        _record(label, dict(wout=Path(WOUT).name, s=s, particles=n, tmax=TMAX,
                            times=times.tolist(), codes=record, host=_host(CORES)))

elif MODE == "anchors":
    import jax
    from booz_xform_jax import Booz_xform
    from netCDF4 import Dataset

    from essos import constants as c
    from essos.boozer import BoozerField, trace_boozer
    from essos.dynamics import sample_births
    from essos.objective_functions import alpha_loss_objective

    jax.config.update("jax_enable_x64", True)
    speed = float(np.sqrt(2 * 3.5e6 * c.ONE_EV / c.ALPHA_PARTICLE_MASS))
    for label in CASES:
        wout, s, n, tmax, published, source = ANCHORS[label]
        n = ANCHOR_PARTICLES or n
        booz = Booz_xform(verbose=0, mboz=MBOOZ, nboz=MBOOZ)
        booz.read_wout(str(wout), flux=False)
        with Dataset(wout) as ds:
            field = BoozerField.from_booz_xform(booz, dpsi_ds=float(ds["phi"][-1]) / (2 * np.pi))
        births = np.asarray(sample_births(field, n, jax.random.key(0), s=s))
        rows = {}
        if RUN_ESSOS:
            kw = dict(speed=speed, mass=c.ALPHA_PARTICLE_MASS, charge=c.ALPHA_PARTICLE_CHARGE, n_save=N_TIMES,
                      progress=False)
            trace_boozer(field, *births[:8].T, tmax=tmax / 1000, **kw)  # compile
            start = time.perf_counter()
            res = trace_boozer(field, *births.T, tmax=tmax, **kw)
            run = time.perf_counter() - start
            lost = int(res.lost.sum())
            f = lost / n
            row = dict(wout=Path(wout).name, s=s, particles=n, tmax=tmax, lost=lost, sigma=float(np.sqrt(f * (1 - f) / n)),
                       failed=int(res.failed.sum()), published=published, source=source, run_s=run,
                       energy_loss_fraction=res.energy_loss_fraction(),
                       objective=float(alpha_loss_objective(res.loss_times, tmax=tmax)),
                       device=str(jax.devices()[0].device_kind), devices=jax.device_count(), host=_host(None))
            rows["ESSOS"] = row
        consts = (c.ALPHA_PARTICLE_MASS, c.ALPHA_PARTICLE_CHARGE, 3.5e6 * c.ONE_EV)
        with tempfile.TemporaryDirectory() as tmp:
            for code, python in (("firm3d", FIRM3D_PYTHON), ("simsopt", SIMSOPT_PYTHON)):
                if python:
                    np.savez(Path(tmp) / "in.npz", births=births, speed=speed, tmax=tmax, consts=consts,
                             cores=CORES, wout=str(wout), code=code)
                    subprocess.run([python, __file__], check=True, env=dict(os.environ, OMP_NUM_THREADS="1",
                                                           BENCHMARK_WORKER="_firm3d", BENCHMARK_TMP=tmp))
                    out = np.load(Path(tmp) / "out.npz")
                    rows[code.upper()] = dict(lost=int(np.isfinite(out["t_loss"]).sum()), run_s=float(out["run"]),
                                              cores=CORES)
        if SIMPLE_X:  # its own births on the same surface, as in its documentation
            rows["SIMPLE"] = simple_on_surface(SIMPLE_X, wout, s, n, tmax, CORES)
        for code, r in rows.items():
            k = r["lost"] / n
            r.update(particles=n, sigma=float(np.sqrt(k * (1 - k) / n)))
            print(f"{label:14s} {code:8s} lost {r['lost']}/{n} = {100 * k:.2f} +- {100 * r['sigma']:.2f}% "
                  f"(published {published})  run {r['run_s']:.0f} s", flush=True)
        data = json.loads(RECORD.read_text()) if RECORD.exists() else {}
        data.setdefault("anchors", {}).setdefault(label, {}).update(rows)
        RECORD.write_text(json.dumps(data, indent=1) + "\n")
elif MODE == "figure":
    import matplotlib.pyplot as plt

    data = {k: v for k, v in json.loads(RECORD.read_text()).items() if k != "anchors"}
    fig, axes = plt.subplots(1, len(data), figsize=(3.2 * len(data), 2.6), sharey=True,
                             constrained_layout=True)
    for ax, (label, rec) in zip(np.atleast_1d(axes), data.items()):
        for name in (k for k in ORDER if k in rec["codes"]):
            code = rec["codes"][name]
            tag = f"{name} ({code['particles']})" if code["particles"] < rec["particles"] else name
            ax.plot(1e3 * np.asarray(rec["times"]), 100 * np.asarray(code["curve"]), label=tag,
                    color=COLORS[name], lw=1.2, ls="--" if name == "ESSOS" else "-",
                    zorder=3 if name == "ESSOS" else 2)
        ax.set(title=label, xlabel="t [ms]", xscale="log", xlim=(1e3 * rec["times"][1], 1e3 * rec["tmax"]))
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("alphas lost [%]")
    _save(fig, "cross_code_losses.png")

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6), constrained_layout=True)
    width = 0.8 / len(ORDER)
    for i, (label, rec) in enumerate(data.items()):
        fates = agreement(rec)
        for k, name in enumerate(ORDER):
            code = rec["codes"].get(name)
            if code is None:
                continue
            x = i + (k - (len(ORDER) - 1) / 2) * width
            # DESC runs fewer particles: its time is scaled to the full ensemble
            values = (code["run_s"] * rec["particles"] / code["particles"], code["energy_error"],
                      None if name in ("SIMPLE", "FIRM3D") else 100 * fates[name])
            for ax, v in zip(axes, values):
                if v is not None:
                    ax.bar(x, v, width, color=COLORS[name], label=name if i == 0 else None)
    for ax, title, scale in zip(axes, ("run time [s]", "max |E/E0 - 1|", "fate agreement [%]"),
                                ("log", "log", "linear")):
        ax.set(title=title, yscale=scale, xticks=range(len(data)), xticklabels=list(data))
    axes[2].set_ylim(80, 100)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    _save(fig, "cross_code_bars.png")
