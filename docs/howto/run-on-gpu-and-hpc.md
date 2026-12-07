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

Each Slurm task in this example traces its assigned particles on the devices
it sees.

```{literalinclude} ../../examples/particle_tracing/trace_particles_many_devices.sbatch
:language: bash
```

The Python side,
`examples/particle_tracing/trace_particles_many_devices.py`, reads
`SLURM_PROCID` and `SLURM_NTASKS` and slices the particles. Keep the compile
cache (`ESSOS_XLA_CACHE`) on a scratch file system, and set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` when processes share a GPU.
