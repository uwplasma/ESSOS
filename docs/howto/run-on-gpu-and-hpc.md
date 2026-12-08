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

![Strong and weak scaling of tracing and of the coil objective on A100 GPUs](../readme_scaling.png)

The figure comes from Perlmutter, 4 A100 GPUs per node and one task per node; the tracing times are in the table of
{doc}`../getting_started`. The normal-field loss and its gradient on 65536 surface points per node take 0.071 s on one
GPU and 0.021 s on four, and 0.021 s with one coil set per node on up to 16 GPUs. `SCALING_WORKLOAD=trace SCALING_SIZE=N python docs/scaling.py`
(or `coil`) measures one point and appends it to `docs/scaling.jsonl`; `python docs/scaling.py` redraws the figure from the
records. The points are from commit 0846c2e, before the tasks began to exchange trajectories through files, which these
runs avoid by giving each task its own input.

## When the GPU does not pay

Compilation takes about 4 s on a CPU and 20 s on a GPU for each new trace
shape, and is cached on disk for reruns. Short traces of few particles are
dominated by it and run faster on the CPU.
