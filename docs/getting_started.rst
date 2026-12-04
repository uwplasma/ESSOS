Getting started
=====

.. _installation:

Installation
------------

To use ESSOS, there is no need to install it.
You can simply clone the repository and install it using the following command:

.. code-block:: console

    $ git clone https://github.com/uwplasma/ESSOS.git
    $ cd ESSOS
    $ pip install .

Run an example
--------------

To run the one of the examples, use the following command:

.. code-block:: console

    python examples/trace_fieldlines_coils.py

More examples are in the `examples` folder.

CPU, GPU and multi-device defaults
----------------------------------

ESSOS requests one JAX CPU device per core it may use, shards particles over all devices of the default backend, and enables float64 when a submodule such as ``essos.fields`` is imported. Compiled traces are cached in ``~/.cache/essos/xla``.

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Change it when
   * - ``devices=``
     - all JAX devices
     - Sharing a node, or some devices are busy
   * - ``ESSOS_CPU_DEVICES``
     - one per usable core (affinity, ``SLURM_CPUS_PER_TASK``)
     - Sharing a node; ``1`` gives a single device. Use ``1`` on CPU for a coil loss that adds separation,
       coil-surface distance, linking-number or force penalties to BdotN: the surface points are sharded,
       so every device repeats those penalties, which makes the gradient 3-13x slower and larger on 8-64 cores.
       Tracing and BdotN with length and curvature terms are faster with the default.
   * - ``JAX_PLATFORMS=cpu``
     - GPU when a CUDA ``jaxlib`` is installed
     - The GPU is busy, or a small trace runs faster on CPU
   * - ``XLA_PYTHON_CLIENT_PREALLOCATE=false``
     - JAX preallocates most GPU memory
     - Several processes share one GPU
   * - ``ESSOS_XLA_CACHE``
     - ``~/.cache/essos/xla``
     - The filesystem is slow or small; empty disables it

Several nodes
-------------

Tracing splits its particles over the tasks of one ``srun`` step when the script joins them first:

.. code-block:: python

   import jax
   jax.distributed.initialize()  # first: before importing essos and before any JAX computation
   import numpy as np
   from essos.dynamics import Tracing
   ...
   tracing = Tracing(...)
   if jax.process_index() == 0:  # every task holds every result; write files once
       np.save("trajectories.npy", tracing.trajectories)

Every task must run the same script with the same particles and fields. Each task traces an equal slice of the
particles on its own devices, and every task receives all trajectories and loss fractions in particle order;
collisions draw the same random numbers per particle as one process. Without ``jax.distributed.initialize()``
the tasks of a step stay independent processes. Gradients, coil losses and Boozer tracing are not split: every
task computes them in full, and on GPUs a gradient can differ between tasks in its last digits. Trajectories and
loss fractions are the same in every task and agree with one process to the integration tolerance, bit for bit in
most cases. No MPI library is needed.

On GPU nodes, use one task per GPU and let every task see all GPUs of its node: JAX gives task ``SLURM_LOCALID``
that GPU, so ``--gpus-per-task=1`` fails. Measured on Perlmutter (4 A100 per node):

.. code-block:: bash

   export XLA_PYTHON_CLIENT_PREALLOCATE=false
   srun -N 4 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none python trace.py

On CPU cores, use several tasks per node of at most 32 cores each: one task of 128 JAX CPU devices runs twice as
slow once ``jax.distributed`` is initialized, even alone on one node, since its devices synchronize at every step.
Measured on the CPU cores of Perlmutter GPU nodes (128 logical CPUs each):

.. code-block:: bash

   export JAX_PLATFORMS=cpu
   srun -N 2 --ntasks-per-node=4 -c 32 --cpu-bind=cores python trace.py

On Perlmutter, 16384 alpha guiding centres traced to 10 ms took 411 s on one A100, 138 s on one node, 101 s on two
and 95 s on four, while four nodes traced four times as many particles in 141 s: more nodes pay off for more
particles, since each device runs until the slowest orbit of its share ends and a 1024-particle share already takes
most of that time.

Optimization geometry
---------------------

``coils.dof_names`` labels the flattened Fourier and current variables in the
same order as ``coils.dofs``; ``coils.with_dofs(x)`` returns a differentiable
updated copy without mutating an optimization template. A live VMEC boundary can be converted without
copying mode-ordering code into a driver:

.. code-block:: python

    from essos.surfaces import surfacerzfourier_from_boundary

    surface = surfacerzfourier_from_boundary(rbc, zbs, nfp, nphi=32, ntheta=32)

Existing SIMSOPT coil files can be loaded directly:

.. code-block:: python

    from essos.coils import Coils

    coils = Coils.from_simsopt("coils.json", nfp=2, stellsym=True)

The JAX-native ``loss_coil_separation`` and ``loss_coil_surface_distance``
functions in ``essos.objective_functions`` provide blockwise, differentiable
coil-clearance penalties; ``block_size`` bounds their temporary memory.

Tracing many VMEC orbits
------------------------

``Tracing`` converts each saved VMEC state to Cartesian one point at a time, so the memory of a trace grows slowly with
``times_to_trace``. Peak memory for 500 guiding centres on one CPU device, with the old vectorized conversion for
comparison:

.. image:: _static/vmec_tracing_memory.png
   :alt: Peak resident memory against saved points per orbit, before and after.
