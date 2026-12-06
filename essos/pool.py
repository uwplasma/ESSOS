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
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import PartitionSpec as P
from solvax.ode import DOPRI8_7, PIController, erk_dense, erk_step, error_norm, step_factor

_CONTROL = PIController(k_i=0.7, k_p=0.4, fac_max=10.0)  # the gains of Diffrax's PIDController(pcoeff=0.4, icoeff=0.3)


def _dense(y, h, ks, s):
    """The state at the fraction ``s`` of a DOPRI8 step of size ``h`` from ``y`` with stages ``ks``."""
    return erk_dense(DOPRI8_7, y, h, ks, s)


def _pool(rhs, y0, times, dt0, rtol, atol, values, max_steps, slots, block):
    N, n = y0.shape
    T, tmax, eps = len(times), times[-1], jnp.finfo(y0.dtype).eps
    B = min(block, 1 << (N - 1).bit_length())  # a power of two, so that the smaller blocks of a sweep divide it
    S = -(-min(slots, N) // B) * B
    k0_all, g0_all = jax.vmap(lambda y: rhs(0.0, y))(y0), jax.vmap(lambda y: values(0.0, y))(y0)

    def trial(t, y, h, k, ep, g0):
        last = h >= tmax - t
        h = jnp.where(last, tmax - t, h)
        y1, err, ks = erk_step(rhs, t, y, h, DOPRI8_7, k1=k, stages=True)
        e = error_norm(err, y, y1, rtol, atol)
        ok = jnp.isfinite(y1).all() & jnp.isfinite(e)
        g1 = values(t + h, y1)
        m = jnp.minimum(jnp.abs(g0), jnp.abs(g1))  # a shallow crossing inside the step, see the docstring
        coarse = jnp.any((g0 * g1 > 0) & (m > 1e-10) & (jnp.abs(g1 - g0) > 0.5 * m))
        accept = ok & (e <= 1) & ~coarse
        e = jnp.where(ok, e, 1e10)
        fac = step_factor(_CONTROL, e, ep, 7)
        h1 = h * jnp.where(accept, fac, jnp.minimum(fac, jnp.where(coarse, 0.5, 0.9)))
        outside = accept & jnp.any(g0 * g1 <= 0)
        stalled = ~(h1 > 8 * eps * jnp.abs(t))  # as dynamics._EventSteps: a step that cannot advance time
        code = jnp.where(outside, 2, jnp.where(accept & last, 1, jnp.where(stalled, 3, 0)))
        return (jnp.where(accept, jnp.where(last, tmax, t + h), t), jnp.where(accept, y1, y), h1,
                jnp.where(accept, ks[-1], k), jnp.where(accept, e, ep), jnp.where(accept, g1, g0),
                code.astype(jnp.int32), ks)

    def sweep(c, n_active):
        def blocks(w):  # the active slots in blocks of w
            def run(c):
                def one_block(i, c):
                    cut = lambda a: lax.dynamic_slice_in_dim(a, i * w, w)
                    out = jax.vmap(trial)(*[cut(a) for a in c[:6]])
                    return tuple(lax.dynamic_update_slice_in_dim(a, o, i * w, 0) for a, o in zip(c, out))
                return lax.fori_loop(0, (n_active + w - 1) // w, one_block, c)
            return run
        small = max(B // 16, 1)  # one block as wide as the few active slots need
        return lax.cond(n_active > small, blocks(B), blocks(small), c)

    def body(c):
        t, y, h, k, ep, g, pid, trials, ns, nxt, ys, fin = c
        active = pid >= 0
        t1, y1, h1, k1, ep1, g1, code, ks = sweep(
            (t, y, h, k, ep, g, jnp.zeros(S, jnp.int32), jnp.zeros((S, 14, n), y.dtype)), jnp.sum(active))
        trials = trials + 1
        code = jnp.where(active, jnp.where((code == 0) & (trials >= max_steps), 3, code), 0)
        # saves inside the steps that continue; the last step of an orbit is dealt with after the sweeps
        def due(ns):
            return active & (code == 0) & (ns < T) & (times[jnp.minimum(ns, T - 1)] <= t1)

        def save(c):
            ys, ns = c
            tn = times[jnp.minimum(ns, T - 1)]
            val = jax.vmap(_dense)(y, t1 - t, ks, (tn - t) / (t1 - t))
            return ys.at[jnp.where(due(ns), pid, N), ns].set(val, mode="drop"), ns + due(ns).astype(jnp.int32)
        ys, ns = lax.while_loop(lambda c: due(c[1]).any(), save, (ys, ns))
        done = active & (code > 0)
        row = jnp.concatenate([t[:, None], t1[:, None], code[:, None].astype(y.dtype), y, y1, ks.reshape(S, -1)], 1)
        fin = fin.at[jnp.where(done, pid, N)].set(row, mode="drop")
        take = nxt + jnp.cumsum(done) - 1
        pid = jnp.where(done, jnp.where(take < N, take, -1), pid).astype(jnp.int32)
        fresh, j = done & (pid >= 0), jnp.maximum(pid, 0)
        t1, h1, ep1, trials, ns = [jnp.where(fresh, v, a) for v, a in ((0.0, t1), (dt0, h1), (1.0, ep1), (0, trials), (1, ns))]
        y1, k1, g1 = [jnp.where(fresh[:, None], a[j], b) for a, b in ((y0, y1), (k0_all, k1), (g0_all, g1))]
        live = pid >= 0  # active slots to the front
        dest = jnp.where(live, jnp.cumsum(live) - 1, jnp.sum(live) + jnp.cumsum(~live) - 1)
        mv = lambda a: jnp.zeros_like(a).at[dest].set(a)
        return (mv(t1), mv(y1), mv(h1), mv(k1), mv(ep1), mv(g1), mv(pid), mv(trials), mv(ns), nxt + jnp.sum(done, dtype=nxt.dtype), ys, fin)

    pid = jnp.where(jnp.arange(S) < N, jnp.arange(S), -1).astype(jnp.int32)
    j = jnp.maximum(pid, 0)
    c = (jnp.zeros(S), y0[j], jnp.full(S, dt0), k0_all[j], jnp.ones(S), g0_all[j], pid, jnp.zeros(S, jnp.int32), jnp.ones(S, jnp.int32),
         jnp.sum(pid >= 0, dtype=jnp.int32), jnp.full((N, T, n), jnp.inf, y0.dtype).at[:, 0].set(y0), jnp.zeros((N, 3 + 2 * n + 14 * n), y0.dtype))
    c = lax.while_loop(lambda c: jnp.any(c[6] >= 0), body, c)
    ys, fin = c[-2:]
    t0, t1, code, y_0, y_1, ks = fin[:, 0], fin[:, 1], fin[:, 2], fin[:, 3:3 + n], fin[:, 3 + n:3 + 2 * n], fin[:, 3 + 2 * n:]
    ks, h = ks.reshape(N, 14, n), t1 - t0
    dense = lambda t: jax.vmap(_dense)(y_0, h, ks, (t - t0) / h)

    g_start = jax.vmap(values)(t0, y_0)

    def bisect(_, lohi):  # the first time in the last step at which a criterion has changed sign
        lo, hi = lohi
        mid = (lo + hi) / 2
        out = jax.vmap(lambda t, y, g: jnp.any(values(t, y) * g <= 0))(t0 + mid * h, dense(t0 + mid * h), g_start)
        return jnp.where(out, lo, mid), jnp.where(out, mid, hi)
    _, hi = lax.fori_loop(0, 40, bisect, (jnp.zeros(N), jnp.ones(N)))
    te = jnp.where(code == 2, t0 + hi * h, jnp.where(code == 1, t1, t0))
    ye = jnp.where((code > 1)[:, None], jnp.where((code == 2)[:, None], dense(te), y_0), y_1)
    saved = jax.vmap(lambda t, y, h, ks: jax.vmap(lambda tn: _dense(y, h, ks, (tn - t) / h))(times))(t0, y_0, h, ks)
    ys = jnp.where(((times > t0[:, None]) & (times <= te[:, None]))[..., None], saved, ys)
    hit = (jax.vmap(values)(te, ye) * g_start <= 0) & (code == 2)[:, None]
    return ys, te, ye, hit, code == 3


def trace(rhs, y0, times, dt0, rtol, atol, values, max_steps=1_000_000, mesh=None, slots=16384, block=4096):
    """Trajectories at ``times``, end times and states, criterion hits and failures of every row of ``y0``.

    ``rhs(t, y)`` is the vector field of one orbit, ``values(t, y)`` the real criteria whose sign change ends
    an orbit. An orbit starts at ``times[0] = 0`` with step ``dt0`` and ends at ``times[-1]``, at the first
    time a criterion changes sign (``hit``), or when its step can no longer advance time or it takes ``max_steps``
    trials (``failed``). Samples after the end are infinite. With a ``mesh`` each device runs its own pool, over
    orbits dealt round-robin so that all get the same mix.
    """
    N, run = len(y0), lambda y, times: _pool(rhs, y, times, dt0, rtol, atol, values, max_steps, slots, block)
    if mesh is None or mesh.size == 1:
        return run(y0, times)
    deal = np.arange(-(-N // mesh.size) * mesh.size).reshape(-1, mesh.size).T.reshape(-1)  # device d: d, d + size, ...
    spec = P(mesh.axis_names[0])
    out = jax.shard_map(run, mesh=mesh, in_specs=(spec, P()), out_specs=(spec,) * 5, check_vma=False)(
        y0[np.minimum(deal, N - 1)], times)  # times is an argument: an array closed over carries the mesh of its sharding
    return jax.tree.map(lambda a: a[np.argsort(deal)[:N]], out)
