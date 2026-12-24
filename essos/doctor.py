"""``python -m essos.doctor``: the machine, the stack, what ESSOS will use on it, and a short self-test.

The output is meant to be pasted into a support request. It reads the environment and runs two small
computations on every device; it changes nothing. The home directory, the user name and the host name are
printed as ``~``, ``<user>`` and ``<host>``. The exit status is 1 only when the self-test fails.

The self-test is anchored in the on-axis field of a circular loop of radius r carrying the current I,
B_z(z) = mu0 I r^2 / (2 (r^2 + z^2)^(3/2)) (Jackson, Classical Electrodynamics, 3rd ed., Sec. 5.5), which the
Biot-Savart quadrature reproduces to round-off because the integrand is constant along the loop.
"""

import getpass
import os
import platform
import re
import socket
import subprocess
import sys
import time
from importlib import metadata
from types import SimpleNamespace

PACKAGES = ("essos", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin", "numpy", "scipy", "solvax",
            "equinox", "diffrax", "optimistix", "lineax", "optax", "jaxkd", "booz_xform_jax", "vmex")
ENVIRONMENT = re.compile(r"(XLA|JAX|ESSOS)_\w+|CUDA_VISIBLE_DEVICES|(OMP|MKL|OPENBLAS)_NUM_THREADS|VECLIB_MAXIMUM_THREADS"
                         r"|SLURM_(NNODES|NTASKS|NTASKS_PER_NODE|CPUS_PER_TASK|CPUS_ON_NODE|GPUS_PER_TASK|GPUS_PER_NODE|GPUS_ON_NODE"
                         r"|GPU_BIND|CPU_BIND|LOCALID|PROCID|STEP_NUM_TASKS)|OMPI_COMM_WORLD_(SIZE|RANK|LOCAL_SIZE|LOCAL_RANK)")


def _scrub(text):
    home = os.path.expanduser("~").rstrip("/")
    text = str(text).replace(home, "~") if home else str(text)
    for name, label in ((_safe(getpass.getuser), "<user>"), (_safe(socket.gethostname), "<host>")):
        for word in sorted({name, name.split(".")[0]}, key=len, reverse=True):
            text = re.sub(rf"(?<![\w-]){re.escape(word)}(?![\w-])", label, text) if len(word) > 2 else text
    return text


def _safe(fn, default=""):
    try:
        return fn()
    except Exception:
        return default


def _run(*command):
    return _safe(lambda: subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip())


def _read(path):
    return _safe(lambda: open(path).read(), "")


def _version(name):
    return _safe(lambda: metadata.version(name), "not installed")


def _install_kind():
    import essos
    url = _safe(lambda: metadata.distribution("essos").read_text("direct_url.json"), None) or ""
    kind = "editable install" if '"editable": true' in url else "not installed" if _version("essos") == "not installed" else "installed"
    return f"{kind}, imported from {'site-packages' if 'site-packages' in essos.__file__ else 'a source tree'}"


def _cpu():
    logical = os.cpu_count() or 1
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else logical
    if sys.platform == "darwin":
        model, physical = _run("sysctl", "-n", "machdep.cpu.brand_string"), _run("sysctl", "-n", "hw.physicalcpu")
    else:
        info = _read("/proc/cpuinfo")
        model = next(iter(re.findall(r"model name\s*:\s*(.+)", info)), "")
        physical = len(set(re.findall(r"physical id\s*:\s*(\d+)[\s\S]*?core id\s*:\s*(\d+)", info))) or ""
    quota = _read("/sys/fs/cgroup/cpu.max").split()
    limit = f", cgroup limit {int(quota[0]) / int(quota[1]):g}" if len(quota) == 2 and quota[0].isdigit() else ""
    return model or platform.machine(), physical or "?", logical, usable, limit


def _memory_gib():
    total = _safe(lambda: os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"), 0)
    meminfo = re.search(r"MemAvailable:\s*(\d+) kB", _read("/proc/meminfo"))
    if meminfo:
        available = int(meminfo.group(1)) * 1024
    else:  # macOS: free, inactive and speculative pages can be handed out without swapping
        vm = _run("vm_stat")
        page = int((re.findall(r"page size of (\d+)", vm) or [4096])[0])
        available = page * sum(int(n) for n in re.findall(r"Pages (?:free|inactive|speculative):\s*(\d+)", vm))
    cgroup = _read("/sys/fs/cgroup/memory.max").strip()
    if cgroup.isdigit():
        total = min(total, int(cgroup))
    return total / 2**30, (available / 2**30 if available else None)


def _devices(jax):
    rows = []
    for d in jax.devices():
        stats = _safe(d.memory_stats, None) or {}
        rows.append((f"{d.platform}:{d.id}", d.device_kind + (f", {stats['bytes_in_use'] / 2**30:.2f} of "
                     f"{stats['bytes_limit'] / 2**30:.1f} GiB in use" if "bytes_limit" in stats else "")))
    if len(rows) > 2 and len({kind for _, kind in rows}) == 1:  # e.g. one CPU device per core
        return [f"  - {rows[0][0]} to {rows[-1][0]}: {len(rows)} x {rows[0][1]}"]
    return [f"  - {name} {kind}" for name, kind in rows]


def _cache_line(jax):
    directory = jax.config.jax_compilation_cache_dir
    if not directory:
        return f"Compile cache: disabled ({_cache_off()})"
    size = sum(_safe(lambda: os.path.getsize(os.path.join(root, f)), 0) for root, _, files in os.walk(directory) for f in files)
    writable = "NOT writable" if "not writable" in _rerun_note(directory) else "writable"
    return f"Compile cache: {_scrub(directory)}, {size / 2**20:.0f} MiB, {writable}"


def _cache_off():
    if os.environ.get("ESSOS_XLA_CACHE") == "":
        return "ESSOS_XLA_CACHE is empty"
    import essos.dynamics
    if essos.dynamics._jaxlib_reloads_cache():
        return "no writable user cache directory; ESSOS_XLA_CACHE=<directory> names one"
    return "jaxlib < 0.10; ESSOS_XLA_CACHE=<directory> turns it on"


def _rerun_note(directory):
    if not directory:
        return f"reruns compile again ({_cache_off()})"
    parent = directory if os.path.isdir(directory) else os.path.dirname(directory.rstrip("/"))
    return "reruns read the compile cache" if os.access(parent, os.W_OK) else "reruns compile again (cache not writable)"


def _tasks_line():
    from essos import tasks
    rank, size, _, per_node, _ = tasks.layout()
    if size == 1:
        return "one (not started by srun or mpirun, or ESSOS_TASKS=1)"
    return (f"task {rank} of {size}, {per_node} on this node; a Tracing call that all tasks make alike splits its particles "
            f"between them, exchanged through files in {tasks._folder()} (ESSOS_TASK_DIR)")


def self_test(device):
    """Field and gradient of a circular loop on its axis, and three field lines along the axis, on ``device``."""
    import jax
    import jax.numpy as jnp
    from essos.coils import Coils, Curves
    from essos.dynamics import Tracing
    from essos.fields import BiotSavart

    radius, current, z = 0.5, 1.0e6, 0.3
    started = time.perf_counter()
    with jax.default_device(device):
        dofs = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(radius).at[0, 1, 1].set(radius)  # x = r cos, y = r sin
        field = BiotSavart(Coils(Curves(dofs, n_segments=16, stellsym=False), jnp.array([current])))
        value, slope = jax.value_and_grad(lambda h: field.B(jnp.array([0.0, 0.0, 1.0]) * h)[2])(z)
        start = jnp.array([[0.0, 0.0, -0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.2]])
        lines = Tracing(field=field, model="FieldLine", initial_conditions=start, maxtime=1e-2, timestep=1e-3,
                        times_to_trace=4, devices=[device], progress=False).trajectories
    exact = 2e-7 * jnp.pi * current * radius**2 / (radius**2 + z**2) ** 1.5
    errors = (abs(value / exact - 1), abs(slope / (-3 * z * exact / (radius**2 + z**2)) - 1),
              float(jnp.max(jnp.abs(lines[:, :, :2]))) / radius)
    ok = max(errors) < 1e-10 and bool(jnp.all(lines[:, -1, 2] > start[:, 2]))
    return ok, (f"{'passed' if ok else 'FAILED'} on {device.platform}:{device.id} in {time.perf_counter() - started:.2f} s "
                f"(loop field {errors[0]:.0e}, gradient {errors[1]:.0e}, field lines off axis {errors[2]:.0e})")


def _checked(device):
    try:
        return self_test(device)
    except Exception as error:
        return False, f"FAILED on {device.platform}:{device.id}: {type(error).__name__}: {str(error).splitlines()[0][:200]}"


def report():
    """The report text and whether every self-test passed."""
    import essos  # sets the CPU device count before JAX starts its backends
    import jax
    import essos.dynamics  # noqa: F401  enables float64 and the compile cache, as any ESSOS run does
    import numpy as np
    from essos.surfaces import _points_per_chunk

    from essos import tasks
    tasks_size = tasks.layout()[1]
    model, physical, logical, usable, limit = _cpu()
    total, available = _memory_gib()
    backend = jax.default_backend()
    accelerators = [d for d in jax.devices() if d.platform != "cpu"]
    cpu_devices = _safe(lambda: jax.devices("cpu"), [])  # none with JAX_PLATFORMS=cuda
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK", "")
    reason = ("XLA_FLAGS" if "xla_force_host_platform_device_count" in os.environ.get("XLA_FLAGS", "")
              else "ESSOS_CPU_DEVICES" if os.environ.get("ESSOS_CPU_DEVICES", "").strip().isdigit()
              else "SLURM_CPUS_PER_TASK" if slurm_cpus.isdigit() else "one per usable core")
    tracing = len(jax.devices())
    lines = [
        "essos doctor",
        "------------",
        f"ESSOS:       {_version('essos').replace('not installed', 'no version')} ({_install_kind()})",
        f"Python:      {sys.version.split()[0]} ({platform.python_implementation()})",
        f"Platform:    {platform.system()} {platform.release()} {platform.machine()}",
        f"CPU:         {model}; {physical} physical / {logical} logical cores, {usable} usable{limit}",
        f"Memory:      {total:.1f} GiB total, " + (f"{available:.1f} GiB available" if available else "available unknown"),
        "",
        "Packages:",
        *(f"  {name:<18} {_version(name)}" for name in PACKAGES),
        "",
        f"JAX backend: {backend}; float64 {'on' if jax.config.jax_enable_x64 else 'off'}",
        "JAX devices:",
        *_devices(jax),
        "Environment:",
        *(f"  {k}={_scrub(v)}" for k, v in sorted(os.environ.items()) if ENVIRONMENT.fullmatch(k)),
        _cache_line(jax),
        "",
        "ESSOS will use:",
        f"  CPU devices:   {len(cpu_devices)} ({reason}; ESSOS_CPU_DEVICES=1 for one)" if cpu_devices else
        f"  CPU devices:   none (JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS', '')})",
        f"  Tracing:       particles split evenly over the {tracing} {backend} device(s); Tracing(devices=...) to choose",
        f"  Tasks:         {_tasks_line()}",
        f"  Surface field: B_on_surface on {f'the {tracing} {backend} devices' if tracing > 1 else 'one device'}; "
        f"{_points_per_chunk(SimpleNamespace(coils=SimpleNamespace(gamma=np.zeros((64, 200, 3)))), 10**6):,} points per "
        "chunk for 64 coils of 200 segments (ESSOS_SURFACE_CHUNK)",
        *(["  First GPU run: each new trace shape compiles once, about 20 s, so a first run on a cold node can take "
           "minutes; " + _rerun_note(jax.config.jax_compilation_cache_dir)] if accelerators else []),
        "",
        "Self-test (loop field and gradient against the closed form, three field lines):",
    ]
    results = [_checked(d) for d in [*cpu_devices[:1], *accelerators]]
    lines += [f"  {text}" for _, text in results]

    warnings = []
    gpu_hardware = os.path.isdir("/proc/driver/nvidia/gpus") and os.listdir("/proc/driver/nvidia/gpus")
    if gpu_hardware and not accelerators:
        warnings.append("An NVIDIA GPU is present but JAX runs on the CPU: install the CUDA build "
                        "(pip install -U 'jax[cuda13]') or check JAX_PLATFORMS and CUDA_VISIBLE_DEVICES.")
    node_gpus = len(os.listdir("/proc/driver/nvidia/gpus")) if gpu_hardware else 0
    if 0 < len(accelerators) < node_gpus and tasks_size == 1 and ("SLURM_GPUS_PER_TASK" in os.environ
                                                                  or "CUDA_VISIBLE_DEVICES" in os.environ):
        warnings.append(f"This process sees {len(accelerators)} of the node's {node_gpus} GPUs (--gpus-per-task or "
                        "CUDA_VISIBLE_DEVICES) and is the only task: the other GPUs stay idle.")
    jax_version = tuple(int(p) for p in re.findall(r"\d+", jax.__version__)[:3])
    if (0, 5, 0) <= jax_version < (0, 8, 2):
        warnings.append(f"JAX {jax.__version__} can constant-fold a gather on a jit-captured array to wrong values "
                        "on CPU (jax-ml/jax#33479, fixed in 0.8.2).")
    jaxlib_version = tuple(int(p) for p in re.findall(r"\d+", _version("jaxlib"))[:2])
    if jaxlib_version and jaxlib_version < (0, 10) and jax.config.jax_compilation_cache_dir:
        warnings.append("jaxlib < 0.10 can crash when it reloads a large cached executable: set ESSOS_XLA_CACHE= "
                        "(empty) if a warm rerun dies.")
    if accelerators and os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "").lower() not in ("false", "0"):
        warnings.append("JAX reserves 75% of each GPU at start; set XLA_PYTHON_CLIENT_PREALLOCATE=false when "
                        "several processes share a GPU.")
    threads = {k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
               if os.environ.get(k, "").isdigit() and int(os.environ[k]) > usable}
    if len(cpu_devices) > usable or threads:
        warnings.append(f"More CPU devices or threads than the {usable} usable cores ({len(cpu_devices)} devices"
                        + "".join(f", {k}={v}" for k, v in threads.items()) + "): they compete for the same cores.")
    if available is not None and available < 2:
        warnings.append(f"Only {available:.1f} GiB of memory is available.")
    lines += ["", *(["Warnings:", *(f"  - {w}" for w in warnings)] if warnings else ["Status: no known problems found."])]
    return "\n".join(_scrub(line) for line in lines), all(ok for ok, _ in results)


if __name__ == "__main__":
    text, ok = report()
    print(text)
    sys.exit(not ok)
