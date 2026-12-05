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

ESSOS requests one JAX CPU device per core it may use, shards particles over all devices of the default backend, splits the points of ``B_on_surface`` (and so of every normal-field loss) over the devices in memory-bounded chunks, and enables float64 when a submodule such as ``essos.fields`` is imported. Compiled traces are cached in ``~/.cache/essos/xla``.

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
   * - ``ESSOS_SURFACE_CHUNK`` or ``B_on_surface(..., chunk_size=)``
     - points per chunk from the free device memory (at most 1 GiB, 200 bytes per point and coil node)
     - A smaller chunk to fit a large surface; ``0`` for all points at once
   * - ``ESSOS_XLA_CACHE``
     - ``~/.cache/essos/xla``
     - The filesystem is slow or small; empty disables it

Several nodes
-------------

Start the script, or ``essos case.toml``, under ``srun`` or ``mpirun`` as it is; ESSOS uses what each task is given and
splits the particles between the tasks. Nothing in the script changes, and ``python -m essos.doctor`` run the same
way shows what each task took:

.. code-block:: bash

   srun -N 4 --gpus-per-node=4 python trace.py                                      # one task per node, its 4 GPUs
   srun -N 4 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none python trace.py  # one task per GPU
   srun -N 2 --ntasks-per-node=4 --cpu-bind=cores python trace.py                   # CPU: 4 tasks per node
   mpirun --bind-to none -n 4 python trace.py

* Every task is its own JAX process on its own devices. ESSOS does not start ``jax.distributed``: it makes the CPU
  devices of a process about 1.8 times slower, and it would join tasks that were meant to be independent.
* A task uses every GPU it sees, or one CPU device per core it may use. Tasks of a node that all see the node's GPUs
  (``--gpu-bind=none``, ``--gpus-per-node``) take an equal share of them, in turn when there are more tasks than GPUs.
  Tasks that all see every core of the node take an equal block of cores each (``--cpu-bind=none`` and Open MPI's
  ``--bind-to none``); a task the launcher already bound keeps its cores. Open MPI binds each rank to one core by
  default, which is what ESSOS then uses: pass ``--bind-to none`` or ``--map-by slot:PE=<cores>``.
* When every task makes the same ``Tracing`` call, each traces an equal slice of the particles and every task receives
  all trajectories, in particle order, equal to a single process (bit for bit with the same number of devices per
  slice, else to the integration tolerance). The tasks first compare a hash of everything the call depends on and
  exchange the slices through files in ``ESSOS_TASK_DIR`` (default: the temporary directory of a one-node launch,
  else ``$SCRATCH``, else the current directory, which must be shared by the nodes).
* Tasks that make different calls, such as a scan in which each task traces its own particles, or a task that is alone
  or has exited, simply run their own call whole from then on, as without a launcher. A peer that does not turn up
  within ``ESSOS_TASK_TIMEOUT`` seconds (default 120) is treated the same way, with a warning.
  ``ESSOS_TASKS=1`` turns the sharing off.
* Everything else (gradients, coil losses, ``B_on_surface``) runs in full in every task on its own devices. Write files
  once: ``if essos.tasks.rank() == 0:``.

Measured on Perlmutter (GPU nodes: 4 A100, 128 hardware threads each). Guiding centres of 4 keV protons in the QA
coils, 1000 steps of 1e-8 s, run time without compilation (3 to 5 s more), one task per node:

.. list-table::
   :header-rows: 1

   * - GPUs (nodes)
     - 1 (1/4)
     - 4 (1)
     - 8 (2)
     - 16 (4)
   * - 16384 particles in all (s)
     - 43.4
     - 12.1
     - 7.0
     - 5.3
   * - 4096 particles per GPU (s)
     - 12.0
     - 12.2
     - 12.3
     - 12.4

Four tasks per node, one per GPU, take the same time to within 1 %. Past one node the time is that of the slowest
share, so strong scaling flattens once a device's share already takes most of the run. On the CPU cores of the same nodes
(100 steps) 4096 particles took 18.2, 5.4 and 1.8 s on 1, 2 and 4 nodes, and 1024 particles per node 1.7, 1.8 and 1.8 s.
An adaptive VMEC trace of 4096 alphas takes 9.4 s as one task of 128 CPU devices and 5.9 s as four tasks of 32,
because the devices of a process wait for the slowest orbit among all of them. ``--cpu-bind=cores`` (or the default of
``srun`` where it binds) matters: four unbound tasks that each used 32 devices needed 15 s before ESSOS took
its block of cores itself.

``python -m essos.doctor`` prints the CPU, memory, package versions, JAX devices, the relevant environment
variables and the compile cache, then what ESSOS will use on this machine and a self-test on every device (the
on-axis field of a circular loop and its gradient against the closed form, and three field lines). It exits with
status 1 only when the self-test fails, and prints no user, host or home-directory names, so its output can be
pasted into a bug report as is.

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
