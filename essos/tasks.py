"""Tasks of one launch (``srun``, ``mpirun``): who they are, which cores and GPUs each takes, and how ``Tracing`` splits
its particles between tasks that make the same call. Tasks are separate JAX processes that exchange files
(``ESSOS_TASK_DIR``); see "Several nodes" in the documentation."""
import atexit
import functools
import hashlib
import os
import re
import sys
import tempfile
import threading
import time
import warnings

_state = {"call": 0, "alone": False, "tag": None, "t0": None}
BEAT = 2  # seconds between the heartbeats of a task; a peer silent for 6 beats has died
GRACE = 5  # seconds after its own start that a task waits for a peer that has not written a heartbeat yet


def layout(environ=os.environ):
    """(rank, size, local rank, tasks on this node, launch key) of this task, or (0, 1, 0, 1, None) outside a launch."""
    e = environ
    if e.get("ESSOS_TASKS") == "1":
        return 0, 1, 0, 1, None
    key = e.get("PMIX_NAMESPACE") or e.get("OMPI_MCA_ess_base_jobid")  # names the launch: without it no files are shared
    if int(e.get("OMPI_COMM_WORLD_SIZE", 1)) > 1 and key:  # before Slurm: mpirun inside an allocation sets both
        return (int(e["OMPI_COMM_WORLD_RANK"]), int(e["OMPI_COMM_WORLD_SIZE"]), int(e["OMPI_COMM_WORLD_LOCAL_RANK"]),
                int(e["OMPI_COMM_WORLD_LOCAL_SIZE"]), key)
    if int(e.get("SLURM_STEP_NUM_TASKS", 1)) > 1:  # a step, not the batch shell, which only has SLURM_NTASKS
        per_node = [int(m) for m, r in re.findall(r"(\d+)(?:\(x(\d+)\))?", e.get("SLURM_STEP_TASKS_PER_NODE", ""))
                    for _ in range(int(r or 1))]
        return (int(e["SLURM_PROCID"]), int(e["SLURM_STEP_NUM_TASKS"]), int(e.get("SLURM_LOCALID", 0)),
                per_node[int(e.get("SLURM_NODEID", 0))] if per_node else 1, f"{e['SLURM_JOB_ID']}.{e['SLURM_STEP_ID']}")
    return 0, 1, 0, 1, None


def rank():
    """Index of this task among the tasks of the launcher (MPI or Slurm), 0 for a single process."""
    return layout()[0]


def share_node(local, per_node):
    """Take this task's share of the node's cores (hyperthreads of a core together) and GPUs (in turn, without
    reserving most of one, when there are fewer GPUs than tasks) when the launcher gave every task all of them."""
    if hasattr(os, "sched_setaffinity"):
        cpus = os.sched_getaffinity(0)
        if len(cpus) >= int(os.environ.get("SLURM_CPUS_ON_NODE") or os.cpu_count() or 1):
            cpus = sorted(cpus, key=lambda c: (_sibling(c), c))
            block = cpus[local * len(cpus) // per_node:(local + 1) * len(cpus) // per_node]
            if block:
                os.sched_setaffinity(0, block)
        elif len(cpus) == 1 < (os.cpu_count() or 1) // per_node:
            warnings.warn("essos: this task may use one core; with mpirun pass --bind-to none or --map-by slot:PE=<n>")
    if os.environ.get("JAX_PLATFORMS", "").split(",")[0] == "cpu":
        return
    gpus = (os.environ["CUDA_VISIBLE_DEVICES"].split(",") if "CUDA_VISIBLE_DEVICES" in os.environ else
            [str(i) for i in range(len(os.listdir("/proc/driver/nvidia/gpus")))]
            if os.path.isdir("/proc/driver/nvidia/gpus") else [])
    if len(gpus) > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus[local * len(gpus) // per_node:(local + 1) * len(gpus) // per_node]
                                                      if len(gpus) >= per_node else [gpus[local % len(gpus)]])
    if 0 < len(gpus) < per_node and gpus != [""]:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _sibling(cpu):
    """The lowest logical CPU that shares a core with ``cpu`` (itself without topology information)."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            return int(re.split(r"[,-]", f.read())[0])
    except (OSError, ValueError):
        return cpu


def digest(*objects):
    """A hash of ``objects``, equal in two tasks only if they are equal. Functions count by code, defaults, closure,
    bound object and the non-callable globals they name."""
    import jax
    import numpy as np
    h, seen = hashlib.blake2b(digest_size=16), {}  # id -> (index, object), kept alive so that no id is reused

    def add(x):
        if isinstance(x, jax.Array) and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x = jax.random.key_data(x)
        if isinstance(x, (jax.Array, np.ndarray)):
            x = np.ascontiguousarray(x)
            h.update(f"{x.dtype}{x.shape}".encode() + x.tobytes())
        elif x is None or isinstance(x, (str, bytes, int, float, complex, np.generic)):
            h.update(repr(x).encode() + b"\0")
        elif id(x) in seen:
            h.update(f"@{seen[id(x)][0]}\0".encode())  # [a, a] is not [a]
        else:
            seen[id(x)] = len(seen), x
            h.update(type(x).__qualname__.encode() + b"\0")
            if isinstance(x, (list, tuple, set, frozenset, dict)):
                items = sorted(x, key=repr) if isinstance(x, (set, frozenset, dict)) else x
                add(len(items))
                for y in items:
                    add((y, x[y]) if isinstance(x, dict) else y)
            elif hasattr(x, "co_code"):
                add((x.co_code, x.co_consts, x.co_names))
            elif hasattr(x, "__code__"):  # functions, and methods with their object
                g = getattr(x, "__globals__", {})
                add((x.__code__, x.__defaults__, x.__kwdefaults__, getattr(x, "__self__", None),
                     [g[n] for n in x.__code__.co_names if n in g and not callable(g[n]) and type(g[n]) is not type(os)],
                     [c.cell_contents for c in getattr(x, "__closure__", None) or ()]))
            elif isinstance(x, functools.partial):
                add((x.func, x.args, x.keywords))
            elif hasattr(x, "__wrapped__"):  # jit and other wrappers: what they wrap
                add(x.__wrapped__)
            elif hasattr(x, "__dict__"):
                add(vars(x))
            else:
                h.update(repr(x).encode() + b"\0")  # an address in it makes equal calls differ, which only costs speed

    for obj in objects:
        add(obj)
    return h.hexdigest()


def _folder():
    _, size, _, local, key = layout()
    base = os.environ.get("ESSOS_TASK_DIR") or (tempfile.gettempdir() if local == size
                                                else os.environ.get("SCRATCH") or os.getcwd())
    return os.path.join(base, f"essos-tasks-{key}")


def _put(path, data=b""):
    """Create ``path`` atomically: other tasks see it whole or not at all."""
    with open(f"{path}.{os.getpid()}", "wb") as f:
        f.write(data)
    os.replace(f"{path}.{os.getpid()}", path)


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def _until(done, limit=float("inf")):
    start, pause = time.monotonic(), 0.005
    while not (result := done()) and time.monotonic() - start < limit:
        time.sleep(pause)
        pause = min(0.1, 2 * pause)
    return result


def _beat(folder, me):
    """Touch ``alive.<me>`` every BEAT seconds until this task leaves."""
    while not os.path.exists(os.path.join(folder, f"done.{me}")):
        try:
            _put(os.path.join(folder, f"alive.{me}"))
        except OSError:
            return
        time.sleep(BEAT)


def _gone(folder, q, me):
    """Peer ``q`` has left, or its heartbeat is 6 beats older than ours (file times, so clocks need not agree)."""
    try:
        return (os.path.exists(os.path.join(folder, f"done.{q}")) or
                os.stat(os.path.join(folder, f"alive.{me}")).st_mtime - os.stat(os.path.join(folder, f"alive.{q}")).st_mtime
                > 6 * BEAT)
    except FileNotFoundError:
        return False


def start():
    """Announce this task to its peers (a heartbeat file) and start the heartbeat; ``import essos`` does it, so that a
    peer learns within seconds whether the other tasks run ESSOS at all. Once; a failure is left to ``meet``."""
    me, size, _, _, _ = layout()
    if size == 1 or _state["t0"] is not None:
        return
    folder = _folder()
    try:
        os.makedirs(folder, exist_ok=True)
        _put(os.path.join(folder, f"alive.{me}"))
    except OSError:
        return
    _state["t0"] = time.monotonic()
    threading.Thread(target=_beat, args=(folder, me), daemon=True).start()
    atexit.register(_leave, folder, me, size)


def _absent(folder, q, me):
    """Peer ``q`` shows no sign of running ESSOS: no heartbeat after the grace, or one that stopped (or it has left)."""
    return _gone(folder, q, me) or (not os.path.exists(os.path.join(folder, f"alive.{q}"))
                                    and time.monotonic() - _state["t0"] > GRACE)


def meet(fingerprint):
    """True when every task of the launch makes this call with this ``fingerprint()`` and traces its share of it.

    Tasks that differ, or a peer that has left or does not come, end the coordination for good (``False``).
    """
    import jax
    import jax.numpy as jnp
    me, size, _, _, _ = layout()
    if size == 1 or _state["alone"] or isinstance(jnp.zeros(()) + 0, jax.core.Tracer):  # not inside jit or grad
        return False
    folder, k, last = _folder(), _state["call"], _state["tag"]
    path = lambda name: os.path.join(folder, name)  # noqa: E731
    try:
        if _state["t0"] is None:
            os.makedirs(folder, exist_ok=True)
            start()
            if _state["t0"] is None:
                raise OSError("no heartbeat file")
        fingerprint = fingerprint().encode()
        _put(path(f"{k}.{me}.hello"), fingerprint)
    except OSError as error:
        _state["alone"] = True
        warnings.warn(f"essos: task {me} of {size} cannot exchange files ({error}); tracing alone (ESSOS_TASK_DIR)")
        return False
    # Files that results depend on are named by the call's hash: stale ones (a crashed run) can only be equal.
    tag = _state["tag"] = f"{k}.{fingerprint.decode()}"
    _state["call"] = k + 1

    def arrived():
        found = [_read(path(f"{k}.{q}.hello")) for q in range(size)]
        if None not in found:
            return found
        if any(f not in (None, fingerprint) for f in found):
            return "differ"  # a peer made another call: no need to wait for the rest
        # Wait for a peer that has not come only while it runs ESSOS (it may be compiling).
        return (os.path.exists(path(f"{tag}.decision"))
                or any(f is None and _absent(folder, q, me) for q, f in enumerate(found)))

    seen = _until(arrived, float(os.environ.get("ESSOS_TASK_TIMEOUT", 20)))
    if isinstance(seen, list):  # every peer is at call k, so none still needs what call k - 1 left
        for name in (f"{k - 1}.{me}.hello", f"{last}.{me}.npz") + ((f"{last}.decision",) if not me else ()):
            _remove(path(name))
    try:  # the first verdict wins; every task then reads it
        _put(path(f"{tag}.{me}.vote"), b"split" if isinstance(seen, list) and set(seen) == {fingerprint} else b"local")
        os.link(path(f"{tag}.{me}.vote"), path(f"{tag}.decision"))
    except FileExistsError:
        pass
    _remove(path(f"{tag}.{me}.vote"))
    if _read(path(f"{tag}.decision")) == b"split":
        return True
    _state["alone"] = True
    if not isinstance(seen, list) and seen != "differ":
        warnings.warn(f"essos: task {me} of {size} found no peer making the same call, or one had left or died; "
                      f"tracing alone (is {folder} shared by the nodes?)")
    return False


def gather(tree, n):
    """Concatenate ``tree`` (arrays whose first axis holds this task's slice) over the tasks, cut to ``n`` rows.

    None when a peer leaves or dies without sending its slice; the caller then runs the call whole.
    """
    import io
    import jax
    import numpy as np
    me, size, _, _, _ = layout()
    folder, k = _folder(), _state["tag"]
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    data = io.BytesIO()
    np.savez(data, *map(np.asarray, leaves))
    _put(os.path.join(folder, f"{k}.{me}.npz"), data.getvalue())
    parts = {}

    def received():
        for q in set(range(size)) - set(parts):
            if os.path.exists(os.path.join(folder, f"{k}.{q}.npz")):
                with np.load(os.path.join(folder, f"{k}.{q}.npz")) as f:
                    parts[q] = [f[f"arr_{i}"] for i in range(len(leaves))]
            elif _gone(folder, q, me):
                return "gone"
        return len(parts) == size
    if _until(received) == "gone":
        _state["alone"] = True
        warnings.warn(f"essos: a peer of task {me} left or died before sending its particles; tracing alone")
        return None
    return treedef.unflatten([np.concatenate([parts[q][i] for q in range(size)])[:n] for i in range(len(leaves))])


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _leave(folder, me, size):
    """At exit: tell the peers; the first task tidies the directory once every peer has left, died or never came."""
    _put(os.path.join(folder, f"done.{me}"))
    if not me and _until(lambda: all(q == me or _absent(folder, q, me) for q in range(size)), 30):
        for name in os.listdir(folder):
            _remove(os.path.join(folder, name))
        try:
            os.rmdir(folder)
        except OSError:
            pass


# Report long waits on the terminal independently of the peer liveness signal.
_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"  # JAX 0.6.2 to 0.12, recorded after each compilation
_active = []  # running heartbeats, innermost last; a compilation is reported by the innermost
_listening = False
_lock = threading.Lock()  # guards _active, _listening and the counters; compilations may end on other threads


def _on_duration(event, duration, *args, **kwargs):
    if event == _COMPILE_EVENT:
        with _lock:
            beat = _active[-1] if _active else None
            if beat is not None:
                beat.compile_s += duration
                beat.compiles += 1
        if beat is not None and duration >= beat.min_compile_s:
            beat.say(f"compiled in {duration:.1f} s, ending {clock(beat.elapsed)} into the wait")


def clock(seconds):
    """``seconds`` as ``42 s``, ``3 min 05 s`` or ``1 h 02 min``."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds // 60 % 60:02d} min"


class Heartbeat:
    """``with Heartbeat("tracing"):`` writes ``tracing: 1 min 20 s elapsed`` every ``every`` seconds of the wait, with
    the compilation time so far, and ``tracing: compiled in 41.2 s, ending 47 s into the wait`` when an XLA
    compilation of at least ``min_compile_s`` ends inside it. JAX reports a compilation only when it ends, after the
    tracing and lowering that precede it, so the line follows any beat that fell during the compilation. A wait shorter than ``every`` without such a compilation prints nothing.
    ``elapsed``, ``compile_s`` and ``compiles`` are kept after the block."""

    def __init__(self, label, every=20.0, min_compile_s=1.0, stream=None):
        self.label, self.every, self.min_compile_s, self.stream = label, every, min_compile_s, stream
        self.compile_s, self.compiles, self._start, self._end = 0.0, 0, None, None

    @property
    def elapsed(self):
        return (self._end or time.perf_counter()) - self._start

    def __enter__(self):
        global _listening
        with _lock:
            if not _listening:
                import jax.monitoring
                jax.monitoring.register_event_duration_secs_listener(_on_duration)
                _listening = True
        self._start, self._end = time.perf_counter(), None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, name=f"essos heartbeat: {self.label}", daemon=True)
        self._thread.start()
        with _lock:
            _active.append(self)
        return self

    def __exit__(self, *exc):
        self._end = time.perf_counter()
        self._stop.set()
        self._thread.join()
        with _lock:
            _active.remove(self)
        return False

    def _beat(self):
        while not self._stop.wait(self.every):
            compiling = f", {clock(self.compile_s)} of it compiling" if self.compile_s >= 1 else ""
            self.say(f"{clock(self.elapsed)} elapsed{compiling}")

    def say(self, text):
        print(f"{self.label}: {text}", file=self.stream or sys.stderr)
