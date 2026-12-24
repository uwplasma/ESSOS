"""A pool of slots to trace many independent orbits with one adaptive solver.

``vmap`` of an adaptive solver advances every orbit in lockstep, so a batch lasts as long as its slowest orbit and the
lanes of the finished ones idle: with 1e5 alpha particles in a stellarator most lanes are idle most of the time. Here
``slots`` lanes each hold one orbit. A sweep takes every active slot through one DOPRI8(7) trial step with its own step
size, in blocks, so its cost follows the number of active slots. A slot whose orbit ended (end time, boundary crossing,
or a step too small to advance time) stores the result and takes the next orbit that is waiting. Active slots are kept
at the front, so the sweeps shrink with the tail of long orbits: below a sixteenth of ``block`` active
slots the sweep is one block of that width, as a GPU runs the blocks of a sweep one after the other.

Saves at ``times`` are the dense output of each accepted step, the interpolant that Diffrax's Dopri8 also uses. A
change of sign of any of the real criteria ``values`` is found by bisection on that interpolant, after the sweeps, and
ends the orbit there. A step over which a criterion keeps its sign but changes by more than half its smaller end value
is rejected, so that a shallow excursion through zero is not skipped.
"""
import os
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import PartitionSpec as P
from solvax import ode
from solvax.ode import DOPRI8_7, PIController, erk_step, error_norm, step_factor

# An I controller steps closer to its tolerance than Diffrax's PIDController(pcoeff=0.4, icoeff=0.3), so it gets 0.3 of
# it: the largest error of a trace is then Diffrax's (measured 1.6e-8 against 1.5e-8 m at rtol 1e-8) in 17% fewer steps.
_CONTROL = PIController(k_i=1.0, k_p=0.0, fac_max=10.0)
_TOLERANCE = 0.3


def _cuda_free_bytes():
    """Physical free CUDA memory, including memory used by unrelated processes."""
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,uuid,memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True, timeout=2)
        rows = sorted(tuple(field.strip() for field in line.split(",")) for line in query.stdout.splitlines())
        visible = [entry.strip() for entry in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
        # Without an explicit mapping, CUDA's fastest-first ordering may differ from nvidia-smi's PCI order.
        # The minimum across all devices is conservative when a GPU cannot be mapped unambiguously.
        selected = rows
        if all(entry.startswith("GPU-") for entry in visible):
            selected = [row for row in rows if any(row[1].startswith(entry) for entry in visible)] or rows
        elif os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and all(entry.isdigit() for entry in visible):
            selected = [row for i, row in enumerate(rows) if str(i) in visible] or rows
        return min((int(row[2]) * 2**20 for row in selected), default=None)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def suggested_batch_size(y0, saves, devices, coil_nodes=0):
    """Estimate a GPU batch from the currently available memory; keep room for allocator and postprocessing overhead."""
    if not all(d.platform == "gpu" for d in devices):
        return None
    stats = [d.memory_stats() or {} for d in devices]
    allocator = [s["bytes_limit"] - s.get("bytes_in_use", 0) for s in stats if s.get("bytes_limit")]
    physical = _cuda_free_bytes()
    if physical is not None:
        # CUDA's free memory excludes blocks already reserved by this allocator, including its unused blocks.
        reusable = min(max(0, max(s.get("bytes_reserved", 0), s.get("pool_bytes", 0)) - s.get("bytes_in_use", 0))
                       for s in stats)
        allocator.append(physical + reusable)
    if not allocator:
        return None
    state = y0.shape[1]
    # Dense saves, RK stages and event records. For coil fields allow multiple temporary vectors per quadrature
    # point for the initial batched field evaluation and its Jacobian, before the pool advances in blocks.
    per_orbit = y0.dtype.itemsize * (4 * saves * (state + 4) + 128 * state + 16 * coil_nodes)
    per_device = max(1, min(allocator) // (2 * per_orbit))
    limit = per_device * len(devices)
    return limit if limit < len(y0) else None


def _dense(y, h, ks, s):
    """The state at the fraction ``s`` of a DOPRI8 step of size ``h`` from ``y`` with stages ``ks``."""
    return ode.erk_dense(DOPRI8_7, y, h, ks, s)


def _rows(mask, a):
    """``mask`` (one entry per slot) broadcast against the rows of ``a``."""
    return mask.reshape(mask.shape + (1,) * (a.ndim - 1))


def _pool(rhs, y0, times, tmax, dt0, rtol, atol, values, max_steps, slots, block, serial=False):
    N, n = y0.shape
    T, eps = len(times), jnp.finfo(y0.dtype).eps
    B = min(block, -(-N // 16) * 16)  # a multiple of 16, so that the narrow block of a sweep, B/16, divides it
    S = -(-min(slots, N) // B) * B
    start = dict(t=jnp.zeros(N), y=y0, h=jnp.full(N, dt0), k=jax.vmap(lambda y: rhs(0.0, y))(y0), ep=jnp.ones(N),
                 g=jax.vmap(lambda y: values(0.0, y))(y0), trials=jnp.zeros(N, jnp.int32), ns=jnp.ones(N, jnp.int32),
                 bad=jnp.zeros(N, bool))

    def stages(t, y, h, k):
        """The step of one slot: the new state, its error norm and the stages."""
        y1, err, ks = erk_step(rhs, t, y, h, DOPRI8_7, k1=k, stages=True, unroll=False)
        return y1, error_norm(err, y, y1, _TOLERANCE * rtol, _TOLERANCE * atol), ks

    def settle(s, h, y1, e, ks):
        """Accept or reject the step of slot ``s``: its new state and a code (0 on, 1 end, 2 crossing, 3 failed before acceptance, 4 failed after acceptance)."""
        g0, g1 = s["g"], values(s["t"] + h, y1)
        valid_start = jnp.isfinite(g0).all()
        ok = valid_start & jnp.isfinite(y1).all() & jnp.isfinite(e) & jnp.isfinite(g1).all()
        m = jnp.minimum(jnp.abs(g0), jnp.abs(g1))  # a shallow crossing inside the step, see the docstring
        coarse = jnp.any((g0 * g1 > 0) & (m > 1e-10) & (jnp.abs(g1 - g0) > 0.5 * m))
        accept = ok & (e <= 1) & ~coarse
        e = jnp.where(ok, e, 1e10)
        fac = step_factor(_CONTROL, e, s["ep"], 7)
        h1 = h * jnp.where(accept, fac, jnp.minimum(fac, jnp.where(coarse, 0.5, 0.9)))
        last = h >= tmax - s["t"]
        crossed = accept & jnp.any(g0 * g1 <= 0)
        stalled = ~(h1 > 8 * eps * jnp.abs(s["t"]))  # as dynamics._EventSteps: a step that cannot advance time
        # A smaller trial cannot repair the level at the unchanged starting point.
        stalled |= ~valid_start | (s["trials"] + 1 >= max_steps)
        code = jnp.where(crossed, 2, jnp.where(accept & last, 1, jnp.where(stalled, jnp.where(accept, 4, 3), 0)))
        new = dict(s, t=jnp.where(accept, jnp.where(last, tmax, s["t"] + h), s["t"]), y=jnp.where(accept, y1, s["y"]),
                   h=h1, k=jnp.where(accept, ks[-1], s["k"]), ep=jnp.where(accept, e, s["ep"]),
                   g=jnp.where(accept, g1, g0), trials=s["trials"] + 1, bad=~ok)
        return new, code.astype(jnp.int32)

    def sweep(slots, n_active):
        """``stages`` of the active slots in blocks of ``B``; when few are left, in one block of B/16."""
        def blocks(width):
            def run(carry):
                def one_block(i, carry):
                    cut = lambda a: lax.dynamic_slice_in_dim(a, i * width, width)
                    out = jax.vmap(stages)(*[cut(slots[name]) for name in ("t", "y", "h", "k")])
                    return jax.tree.map(lambda a, o: lax.dynamic_update_slice_in_dim(a, o, i * width, 0), carry, out)
                return lax.fori_loop(0, (n_active + width - 1) // width, one_block, carry)
            return run
        carry = (jnp.zeros_like(slots["y"]), jnp.zeros(S), jnp.zeros((S, 14, n), y0.dtype))
        if serial:  # one slot at a time: on CPU devices faster than a vmapped block, whose idle lanes also cost memory
            return blocks(1)(carry)
        return lax.cond(n_active > B // 16, blocks(B), blocks(B // 16), carry)

    def save_steps_inside(ys, old, new, ks, pid, going):
        """The dense output at the save times inside the steps of the slots that go on, one save per slot at a time."""
        def due(ns):
            return going & (ns < T) & (times[jnp.minimum(ns, T - 1)] <= new["t"])

        def save(carry):
            ys, ns = carry
            tn = times[jnp.minimum(ns, T - 1)]
            y = jax.vmap(_dense)(old["y"], new["t"] - old["t"], ks, (tn - old["t"]) / (new["t"] - old["t"]))
            return ys.at[jnp.where(due(ns), pid, N), ns].set(y, mode="drop"), ns + due(ns)
        return lax.while_loop(lambda carry: due(carry[1]).any(), save, (ys, old["ns"]))

    def body(carry):
        slots, nxt, ys, fin = carry
        pid, active = slots["pid"], slots["pid"] >= 0
        h = jnp.where(slots["h"] >= tmax - slots["t"], tmax - slots["t"], slots["h"])  # the last step ends at tmax
        y1, e, ks = sweep(dict(slots, h=h), jnp.sum(active))
        new, code = jax.vmap(settle)(slots, h, y1, e, ks)
        code = jnp.where(active, code, 0)
        # The last step of an orbit is dealt with after the sweeps; the saves of the steps before it are made here.
        ys, new["ns"] = save_steps_inside(ys, slots, new, ks, pid, active & (code == 0))
        done = active & (code > 0)
        row = jnp.concatenate([slots["t"][:, None], new["t"][:, None], code[:, None].astype(y0.dtype), new["bad"][:, None].astype(y0.dtype),
                               slots["g"], new["g"], slots["y"], new["y"], ks.reshape(S, -1)], 1)
        fin = fin.at[jnp.where(done, pid, N)].set(row, mode="drop")
        # A finished slot takes the next waiting orbit.
        take = nxt + jnp.cumsum(done) - 1
        new["pid"] = jnp.where(done, jnp.where(take < N, take, -1), pid).astype(jnp.int32)
        fresh, j = done & (new["pid"] >= 0), jnp.maximum(new["pid"], 0)
        for name in start:
            new[name] = jnp.where(_rows(fresh, new[name]), start[name][j], new[name])
        # The active slots to the front.
        live = new["pid"] >= 0
        dest = jnp.where(live, jnp.cumsum(live) - 1, jnp.sum(live) + jnp.cumsum(~live) - 1)
        new = jax.tree.map(lambda a: jnp.zeros_like(a).at[dest].set(a), new)
        return new, nxt + jnp.sum(done, dtype=nxt.dtype), ys, fin

    pid = jnp.where(jnp.arange(S) < N, jnp.arange(S), -1).astype(jnp.int32)
    slots = dict(jax.tree.map(lambda a: a[jnp.maximum(pid, 0)], start), pid=pid)
    ys = jnp.full((N, T, n), jnp.inf, y0.dtype)
    ys = ys.at[:, 0].set(jnp.where(jnp.any(start["g"] == 0, 1)[:, None], jnp.inf, y0))  # an orbit that begins stopped
    fin = jnp.zeros((N, 4 + 2 * start["g"].shape[1] + 2 * n + 14 * n), y0.dtype)
    slots, _, ys, fin = lax.while_loop(lambda c: jnp.any(c[0]["pid"] >= 0), body,
                                       (slots, jnp.sum(pid >= 0, dtype=jnp.int32), ys, fin))

    # The last step of every orbit: where in it the orbit ended and its saves.
    K = start["g"].shape[1]
    t0, t1, code, bad, g0, g1, y_0, y_1, ks = jnp.split(fin, np.cumsum([1, 1, 1, 1, K, K, n, n]), axis=1)
    t0, t1, code, bad, ks = t0[:, 0], t1[:, 0], code[:, 0], bad[:, 0] > 0, ks.reshape(N, 14, n)
    h = t1 - t0
    dense = lambda t: jax.vmap(_dense)(y_0, h, ks, (t - t0) / h)

    def bisect(_, bracket):  # the first time in the step at which a criterion has changed sign, and which ones have
        lo, hi, hit = bracket
        mid = (lo + hi) / 2
        changed = jax.vmap(values)(t0 + mid * h, dense(t0 + mid * h)) * g0 <= 0
        crossed = changed.any(1)
        return jnp.where(crossed, lo, mid), jnp.where(crossed, mid, hi), jnp.where(crossed[:, None], changed, hit)
    _, hi, hit = lax.fori_loop(0, 40, bisect, (jnp.zeros(N), jnp.ones(N), g0 * g1 <= 0))
    accepted_end = (code == 1) | (code == 4)
    te = jnp.where(code == 2, t0 + hi * h, jnp.where(accepted_end, t1, t0))
    ye = jnp.where(accepted_end[:, None], y_1, jnp.where((code == 2)[:, None], dense(te), y_0))
    saved = jax.vmap(lambda t, y, h, ks: jax.vmap(lambda tn: _dense(y, h, ks, (tn - t) / h))(times))(t0, y_0, h, ks)
    ys = jnp.where(((times > t0[:, None]) & (times <= te[:, None]))[..., None], saved, ys)
    failed = code >= 3
    # The criteria are not evaluated again at the end: one there is zero to rounding, which can leave it on its old side.
    return ys, te, ye, hit & (code == 2)[:, None], failed, failed & bad


def trace(rhs, y0, times, dt0, rtol, atol, values, max_steps=1_000_000, mesh=None, slots=16384, block=4096, *, tmax,
          args=(), serial=False):
    """Trajectories at ``times``, end times and states, criterion hits, failures and non-finite failures of every row of ``y0``.

    ``rhs(t, y, *args)`` is the vector field of one orbit, ``values(t, y, *args)`` the real criteria whose sign change ends
    an orbit. An orbit starts at ``times[0] = 0`` with step ``dt0`` and ends at ``tmax``, at the first
    time a criterion changes sign (``hit``), or when its step can no longer advance time or it takes ``max_steps``
    trials (``failed``). A failed orbit ends at its last accepted state; the last output marks those whose last trial had
    a non-finite state, error or criterion. Samples after the end are infinite. With a ``mesh`` each device runs its own pool, over
    orbits dealt round-robin so that all get the same mix; ``args`` reach every device whole. ``serial`` steps the
    orbits of a pool one at a time instead of in vmapped blocks: on CPU devices it is faster, and results differ only by
    the rounding of the vector lanes.
    """
    def run(y, times, args):
        f, g = (lambda t, x: rhs(t, x, *args)), (lambda t, x: values(t, x, *args))
        return _pool(f, y, times, tmax, dt0, rtol, atol, g, max_steps, slots, block, serial)
    N = len(y0)
    if mesh is None or mesh.size == 1:
        return run(y0, times, args)
    deal = np.arange(-(-N // mesh.size) * mesh.size).reshape(-1, mesh.size).T.reshape(-1)  # device d: d, d + size, ...
    spec = P(mesh.axis_names[0])
    # times and args are arguments: inside shard_map a gather from a closed-over array fails on its outer mesh
    out = jax.shard_map(run, mesh=mesh, in_specs=(spec, P(), P()), out_specs=(spec,) * 6, check_vma=False)(
        y0[np.minimum(deal, N - 1)], times, args)
    return jax.tree.map(lambda a: a[np.argsort(deal)[:N]], out)
