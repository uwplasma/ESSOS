# Run on GPUs and clusters

ESSOS runs on the default JAX backend. With a CUDA `jaxlib` installed
(`pip install -U "jax[cuda12]"`), that is the GPU; `JAX_PLATFORMS=cpu` forces
the CPU. `python -m essos.doctor` shows what ESSOS will use on the machine and
runs a self-test on every device.

## One process, several devices

`Tracing` shards the particles over every JAX device of the process: every
GPU, or on a CPU one device per core, which ESSOS requests when it is imported
before any JAX computation. `devices=` picks a subset. The normal-field losses
(`B_on_surface` and everything built on it) split the surface points over the
same devices, in chunks sized to the free memory. Results do not depend on the
number of devices: births, pitches and collision noise are drawn per particle.

The defaults and when to change them are in the table of
{doc}`../getting_started`.

## Adaptive tracing

`Tracing` selects a slot pool, built on SOLVAX dense output and rolled
Runge–Kutta stages, for adaptive deterministic guiding-centre, full-orbit, and
field-line models. The pool gives each orbit independent steps. The existing
solver path handles traces when JAX is tracing solve inputs or the boundary, a
solver is supplied, the model uses fixed steps or collisions, custom stop
criteria are supplied, VMEC has an exterior field or wall, or states or time
inputs use a nondefault dtype. Tracing progress goes to stderr, starting with
the selected backend. Set `progress=False` or
`ESSOS_PROGRESS=0` to suppress it.

On CPU devices the pool steps the orbits of a coil-field trace one at a time; on a
GPU, and for VMEC traces, it steps them in vmapped blocks. The two widths give the
same orbits up to the rounding of the vector lanes, which a long, phase-sensitive
orbit can amplify: see the tolerance note of `trace_alphas_vmec.toml` on the
command-line page.

On a GPU, the slot pool estimates a working batch size from device memory and
the state, save grid, and coil quadrature sizes. It accounts for other CUDA
clients when `nvidia-smi` is available. `particle_batch_size` overrides the
estimate for an eager trace. Batching bounds the solver's working set. The
complete trajectories still need to fit after the batches are joined.

## Several nodes under Slurm

Each Slurm task traces its own share of the particles on the devices it sees;
the tasks do not communicate, so the run scales to any number of nodes:

```{literalinclude} ../../examples/particle_tracing/trace_particles_many_devices.sbatch
:language: bash
```

The Python side,
`examples/particle_tracing/trace_particles_many_devices.py`, reads
`SLURM_PROCID` and `SLURM_NTASKS` and slices the particles. Keep the compile
cache (`ESSOS_XLA_CACHE`) on a scratch file system, and set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` when processes share a GPU.

## When the GPU does not pay

Compilation takes about 4 s on a CPU and 20 s on a GPU for each new trace
shape, and is cached on disk for reruns. Short traces of few particles are
dominated by it and run faster on the CPU.
