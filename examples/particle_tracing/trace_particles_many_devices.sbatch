#!/bin/bash
# Trace 1024 guiding centres per GPU on 2 nodes of 4 GPUs: one task per node, each sees all GPUs of its node; the tasks
# split the particles between them. One task per GPU also works: --ntasks-per-node=4 --gpu-bind=none.
# Submit from an ESSOS checkout on a scratch file system (the job log is written there):
#   sbatch -A <account> examples/particle_tracing/trace_particles_many_devices.sbatch
#SBATCH -C gpu -q debug -N 2 --ntasks-per-node=1 --gpus-per-node=4 -t 00:10:00 -J essos-trace
export XLA_PYTHON_CLIENT_PREALLOCATE=false ESSOS_XLA_CACHE=${SCRATCH:-$PWD}/.cache/essos/xla  # compile cache off $HOME
srun python examples/particle_tracing/trace_particles_many_devices.py
