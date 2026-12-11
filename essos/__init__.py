import os as _os
from essos import tasks as _tasks

# Both choices below only work before JAX initializes its backends, i.e. when essos is imported before any JAX computation.
#
# A vmapped trace on one CPU device runs its many small kernels on about one core, so Tracing shards particles over one
# JAX device per core. Unless XLA_FLAGS or jax_num_cpu_devices already chose a count, ESSOS asks for one CPU device per
# core this process may use (affinity and SLURM_CPUS_PER_TASK); ESSOS_CPU_DEVICES overrides it (1 restores a single
# device). Tasks of one node that all see the whole node first take an equal share of its cores and GPUs.
_, _, _local, _per_node, _ = _tasks.layout()
if _per_node > 1:
    _tasks.share_node(_local, _per_node)
_tasks.start()
if "xla_force_host_platform_device_count" not in _os.environ.get("XLA_FLAGS", ""):
    import jax as _jax
    from jax._src import xla_bridge as _xla_bridge
    if _jax.config.jax_num_cpu_devices < 0:
        _requested = _os.environ.get("ESSOS_CPU_DEVICES", "")
        _count = len(_os.sched_getaffinity(0)) if hasattr(_os, "sched_getaffinity") else (_os.cpu_count() or 1)
        _slurm = _os.environ.get("SLURM_CPUS_PER_TASK", "")
        _count = max(1, int(_requested) if _requested.strip().isdigit() else min(_count, int(_slurm) if _slurm.isdigit() else _count))
        if not _xla_bridge.backends_are_initialized():
            _jax.config.update("jax_num_cpu_devices", _count)
        else:  # something already ran JAX: its device count stays, so say so once instead of dropping the request
            try:
                _in_use = len(_jax.devices("cpu"))
            except RuntimeError:  # no CPU backend (JAX_PLATFORMS without cpu)
                _in_use = _count
            if _in_use != _count:
                import sys as _sys
                print(f"ESSOS: JAX was started before essos was imported, so {_in_use} CPU device(s) are in use "
                      f"instead of {_count}; import essos first, or set ESSOS_CPU_DEVICES or "
                      "XLA_FLAGS=--xla_force_host_platform_device_count=N before starting Python.", file=_sys.stderr)
