import os as _os
from essos import tasks as _tasks

# Both choices below only work before JAX initializes its backends, i.e. when essos is imported before any JAX computation.
#
# A vmapped trace on one CPU device runs its many small kernels on about one core, so Tracing shards particles over one
# JAX device per core. Unless XLA_FLAGS or jax_num_cpu_devices already chose a count, ESSOS asks for one CPU device per
# core this process may use (affinity and SLURM_CPUS_PER_TASK); ESSOS_CPU_DEVICES overrides it (1 restores a single
# device). Tasks of one node that all see the whole node (no core binding) first take an equal block of its cores each.
_rank, _size, _local, _per_node, _key = _tasks.layout()
if _per_node > 1:
    _tasks.share_cores(_local, _per_node)
if "xla_force_host_platform_device_count" not in _os.environ.get("XLA_FLAGS", ""):
    import jax as _jax
    try:
        if _jax.config.jax_num_cpu_devices < 0:
            _requested = _os.environ.get("ESSOS_CPU_DEVICES", "")
            _count = len(_os.sched_getaffinity(0)) if hasattr(_os, "sched_getaffinity") else (_os.cpu_count() or 1)
            _slurm = _os.environ.get("SLURM_CPUS_PER_TASK", "")
            _count = int(_requested) if _requested.strip().isdigit() else min(_count, int(_slurm) if _slurm.isdigit() else _count)
            _jax.config.update("jax_num_cpu_devices", max(1, _count))
    except RuntimeError:  # backends already initialized: keep their device count
        pass

# Tasks of one node that all see its GPUs take an equal share each (the GPUs in turn when there are fewer than tasks).
# Tasks that may share a GPU must not each reserve most of its memory.
if _per_node > 1 and _os.environ.get("JAX_PLATFORMS", "").split(",")[0] != "cpu":
    _gpus = (_os.environ["CUDA_VISIBLE_DEVICES"].split(",") if "CUDA_VISIBLE_DEVICES" in _os.environ else
             [str(i) for i in range(len(_os.listdir("/proc/driver/nvidia/gpus")))]
             if _os.path.isdir("/proc/driver/nvidia/gpus") else [])
    if _gpus and _gpus != [""]:
        if len(_gpus) > 1:
            _os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
                _gpus[_local * len(_gpus) // _per_node:(_local + 1) * len(_gpus) // _per_node]
                if len(_gpus) >= _per_node else [_gpus[_local % len(_gpus)]])
        if len(_gpus) < _per_node:
            _os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
