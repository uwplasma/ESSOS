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
   * - ``ESSOS_DISTRIBUTED=0``
     - several tasks of one ``srun``/``mpirun`` step trace together
     - Each task should run its own independent trace

Several nodes
-------------

Tracing is split over nodes by launching the same script as several tasks of one ``srun`` (or ``mpirun``) step.
When the step has more than one task (``SLURM_STEP_NUM_TASKS`` or ``OMPI_COMM_WORLD_SIZE``), ``import essos``
calls ``jax.distributed.initialize()``, ``Tracing`` gives each task an equal slice of the particles to trace on its
own devices, and every task receives all trajectories and loss fractions in the order of the particles. The results
are bit for bit those of one process when every device traces as many particles as there; a different number of
particles per device changes the orbits at the level of the integration tolerance, as it does on one node.
Write outputs from one task only (``if jax.process_index() == 0``). Gradients and coil losses are not split: every
task computes them in full. Import ``essos`` before any JAX computation, or call ``jax.distributed.initialize()``
first yourself. No MPI library is needed. The devices of a task step together until their slowest orbit ends, so
more nodes pay off best for more particles; a fixed number of particles speeds up less than the node count.

On GPUs, use one task per GPU and let every task see all GPUs of its node; JAX gives task ``SLURM_LOCALID`` its
GPU, so one task per node would use one GPU only. On Perlmutter GPU nodes (4 A100 each), with the Python
environment that has ESSOS activated in the batch script:

.. code-block:: bash

   #SBATCH -N 4 -C gpu --gpus-per-node=4
   export XLA_PYTHON_CLIENT_PREALLOCATE=false
   srun -N 4 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none python trace.py

On CPU nodes, use one task per node; each task makes one JAX device per core it is given. On Perlmutter CPU
nodes (128 cores each):

.. code-block:: bash

   #SBATCH -N 4 -C cpu
   srun -N 4 --ntasks-per-node=1 -c 256 --cpu-bind=cores python trace.py

On another SLURM cluster, the same pattern with its cores and GPUs per node:

.. code-block:: bash

   srun -N <nodes> --ntasks-per-node=<gpus per node> --gpus-per-node=<gpus per node> --gpu-bind=none python trace.py
   srun -N <nodes> --ntasks-per-node=1 -c <logical cpus per node> python trace.py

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
