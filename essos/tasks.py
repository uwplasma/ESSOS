"""Tasks of one launch (``srun``, ``mpirun``): who they are, which cores and GPUs each takes, and how ``Tracing`` shares work.

Every task is a separate JAX process on its own devices; ESSOS never starts ``jax.distributed``. When all tasks make the
same ``Tracing`` call, each traces an equal slice of the particles and the slices are exchanged through files, so every
task holds the result of one process. The tasks first compare a digest of everything the call depends on. If they
differ (a scan where each task traces its own particles), a peer does not turn up in ``ESSOS_TASK_TIMEOUT`` seconds
(default 120) or has exited, the tasks stop coordinating and each runs its own call whole, as without a launcher.
The files go to ``ESSOS_TASK_DIR``, else the temporary directory when all tasks share a node, else ``$SCRATCH`` or the
current directory; the directory must be shared by the nodes. ``ESSOS_TASKS=1`` turns it all off.
"""
import atexit
import functools
import hashlib
import os
import re
import tempfile
import time
import types
import warnings

_state = {"call": 0, "alone": False}


def layout(environ=os.environ):
    """(rank, size, local rank, tasks on this node, launch key) of this task, or (0, 1, 0, 1, None) outside a launch."""
    e = environ
    single = (0, 1, 0, 1, None)
    if e.get("ESSOS_TASKS") == "1":
        return single
    key = e.get("PMIX_NAMESPACE") or e.get("OMPI_MCA_ess_base_jobid")  # names the launch: without it no files are shared
    if int(e.get("OMPI_COMM_WORLD_SIZE", 1)) > 1 and key:  # before Slurm: mpirun inside an allocation sets both
        return (int(e["OMPI_COMM_WORLD_RANK"]), int(e["OMPI_COMM_WORLD_SIZE"]), int(e["OMPI_COMM_WORLD_LOCAL_RANK"]),
                int(e["OMPI_COMM_WORLD_LOCAL_SIZE"]), key)
    if int(e.get("SLURM_STEP_NUM_TASKS", 1)) > 1:  # a step, not the batch shell, which only has SLURM_NTASKS
        per_node = [n for m, r in re.findall(r"(\d+)(?:\(x(\d+)\))?", e.get("SLURM_STEP_TASKS_PER_NODE", ""))
                    for n in [int(m)] * int(r or 1)]
        local = per_node[int(e.get("SLURM_NODEID", 0))] if per_node else 1
        return (int(e["SLURM_PROCID"]), int(e["SLURM_STEP_NUM_TASKS"]), int(e.get("SLURM_LOCALID", 0)), local,
                f"{e.get('SLURM_JOB_ID')}.{e.get('SLURM_STEP_ID')}")
    return single


def rank():
    return layout()[0]


def _sibling(cpu):
    """The lowest logical CPU that shares a core with ``cpu`` (itself without topology information)."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            return int(re.split(r"[,-]", f.read())[0])
    except (OSError, ValueError):
        return cpu


def share_cores(local, per_node):
    """Restrict this task to its own block of the node's cores when the launcher did not bind it.

    Unbound tasks all see every core and their threads wander over each other's; the block keeps the hyperthreads
    of a core together. A task that is already bound (fewer cores than the allocation has) is left as it is.
    """
    if not hasattr(os, "sched_setaffinity") or len(os.sched_getaffinity(0)) < int(
            os.environ.get("SLURM_CPUS_ON_NODE") or os.cpu_count() or 1):
        return
    cpus = sorted(os.sched_getaffinity(0), key=lambda c: (_sibling(c), c))
    block = cpus[local * len(cpus) // per_node:(local + 1) * len(cpus) // per_node]
    if block:
        os.sched_setaffinity(0, block)


def _folder(create=True):
    _, size, _, local, key = layout()
    base = os.environ.get("ESSOS_TASK_DIR") or (tempfile.gettempdir() if local == size
                                                else os.environ.get("SCRATCH") or os.getcwd())
    folder = os.path.join(base, f"essos-tasks-{key}")
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def _put(path, write):
    """Create ``path`` atomically with ``write(file)``: other tasks see it whole or not at all."""
    temporary = f"{path}.{os.getpid()}"
    with open(temporary, "wb") as f:
        write(f)
    os.replace(temporary, path)


def _until(done, limit=None):
    start, pause = time.monotonic(), 0.005
    while not (result := done()):
        if limit is not None and time.monotonic() - start > limit:
            return result
        time.sleep(pause)
        pause = min(0.1, 2 * pause)
    return result


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode()
    except FileNotFoundError:
        return None


def digest(*objects):
    """A hash of the arrays, numbers, strings and functions in ``objects``; equal in every task of a launch only if
    the objects are equal. Functions count by code, defaults, closure and the data globals they name."""
    import jax
    import numpy as np
    h, seen = hashlib.blake2b(digest_size=16), {}  # id -> object, kept alive so that no id is reused

    def add(x):
        if isinstance(x, jax.Array) and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x = jax.random.key_data(x)
        if isinstance(x, (jax.Array, np.ndarray)):
            x = np.ascontiguousarray(x)
            h.update(f"{x.dtype}{x.shape}".encode() + x.tobytes())
        elif x is None or isinstance(x, (str, bytes, int, float, complex, np.generic)):
            h.update(repr(x).encode())
        elif id(x) not in seen:
            seen[id(x)] = x
            h.update(type(x).__qualname__.encode())
            if isinstance(x, (list, tuple, set, frozenset)):
                for y in (sorted(x, key=repr) if isinstance(x, (set, frozenset)) else x):
                    add(y)
            elif isinstance(x, dict):
                for k in sorted(x, key=repr):
                    add(k), add(x[k])
            elif hasattr(x, "__wrapped__"):  # jit and other wrappers: what they wrap
                add(x.__wrapped__)
            elif isinstance(x, functools.partial):
                add((x.func, x.args, x.keywords))
            elif hasattr(x, "__code__"):
                code = x.__code__
                names = [x.__globals__[n] for n in code.co_names if n in x.__globals__
                         and not callable(x.__globals__[n]) and not isinstance(x.__globals__[n], types.ModuleType)]
                for y in (code.co_code, code.co_consts, code.co_names, x.__defaults__, x.__kwdefaults__, names,
                          [c.cell_contents for c in x.__closure__ or ()]):
                    add(y)
            elif hasattr(x, "__dict__"):
                add(vars(x))
            else:
                h.update(repr(x).encode())  # an address in it makes tasks differ, which only costs speed

    for obj in objects:
        add(obj)
    return h.hexdigest()


def meet(fingerprint):
    """True when every task of the launch makes this call, with this ``fingerprint()``, and traces its share of it.

    Tasks that differ, or a peer that has exited or does not come, end the coordination for good (``False``).
    """
    import jax
    import jax.numpy as jnp
    me, size, _, _, _ = layout()
    if size == 1 or _state["alone"] or isinstance(jnp.zeros(()) + 0, jax.core.Tracer):  # not inside jit or grad
        return False
    try:
        folder = _folder()
    except OSError as error:
        _state["alone"] = True
        warnings.warn(f"essos: task {me} of {size} cannot exchange files ({error}); tracing alone (ESSOS_TASK_DIR)")
        return False
    k, fingerprint = _state["call"], fingerprint()
    _state["call"] += 1
    path = lambda name, call=k: os.path.join(folder, f"{call}.{name}")  # noqa: E731
    if not k:
        atexit.register(_leave, folder, me, size)

    def arrived():
        found = [_read(path(f"{q}.hello")) for q in range(size)]
        gone = any(os.path.exists(os.path.join(folder, f"done.{q}")) for q in range(size))
        return None not in found and found or os.path.exists(path("decision")) or gone

    _put(path(f"{me}.hello"), lambda f: f.write(fingerprint.encode()))
    seen = _until(arrived, float(os.environ.get("ESSOS_TASK_TIMEOUT", 120)))
    if isinstance(seen, list):  # every peer is at call k, so none still needs what call k - 1 left
        for name in (f"{me}.hello", f"{me}.npz") + ((f"decision",) if not me else ()):
            _remove(path(name, k - 1))
    verdict = "split" if isinstance(seen, list) and set(seen) == {fingerprint} else "local"
    try:  # the first to decide wins; every task then reads that verdict
        _put(path(f"{me}.vote"), lambda f: f.write(verdict.encode()))
        os.link(path(f"{me}.vote"), path("decision"))
    except FileExistsError:
        pass
    _remove(path(f"{me}.vote"))
    verdict = _read(path("decision"))
    if verdict != "split":
        _state["alone"] = True
        if not isinstance(seen, list):
            warnings.warn(f"essos: task {me} of {size} found no peer making the same call within the timeout or one "
                          f"that had exited; tracing alone (is {folder} shared by the nodes?)")
    return verdict == "split"


def gather(tree, n):
    """Concatenate ``tree`` (arrays whose first axis holds this task's slice) over the tasks, cut to ``n`` rows.

    None when a peer exits without sending its slice; the caller then runs the call whole.
    """
    import jax
    import numpy as np
    me, size, _, _, _ = layout()
    folder, k = _folder(), _state["call"] - 1
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    _put(os.path.join(folder, f"{k}.{me}.npz"), lambda f: np.savez(f, *map(np.asarray, leaves)))
    parts = {}

    def received():
        for q in range(size):
            if q not in parts and os.path.exists(os.path.join(folder, f"{k}.{q}.npz")):
                with np.load(os.path.join(folder, f"{k}.{q}.npz")) as f:
                    parts[q] = [f[f"arr_{i}"] for i in range(len(leaves))]
            elif q not in parts and os.path.exists(os.path.join(folder, f"done.{q}")):
                return "gone"
        return len(parts) == size or None
    if _until(received) == "gone":
        _state["alone"] = True
        return None
    return treedef.unflatten([np.concatenate([parts[q][i] for q in range(size)])[:n] for i in range(len(leaves))])


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _leave(folder, me, size):
    """At exit: tell the peers; the first task tidies the directory if every task has left."""
    _put(os.path.join(folder, f"done.{me}"), lambda f: None)
    everyone = lambda: all(os.path.exists(os.path.join(folder, f"done.{q}")) for q in range(size))  # noqa: E731
    if not me and _until(everyone, 30):
        for name in os.listdir(folder):
            _remove(os.path.join(folder, name))
        try:
            os.rmdir(folder)
        except OSError:
            pass
