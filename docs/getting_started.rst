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

Each default has one override: an argument where the call takes one (``devices=``, ``chunk_size=``) and an
environment variable for the whole process. Set the variable before Python starts, or before the first
``import essos``.

Several nodes: start one Slurm task per node, each seeing all GPUs of its node
(``srun --ntasks-per-node=1 --gpus-per-node=4``), and give each task its share of the particles or its own coil set
from ``SLURM_PROCID`` and ``SLURM_NTASKS``; the tasks do not communicate.
``examples/particle_tracing/trace_particles_many_devices.sbatch`` is a complete launch. With
``--gpus-per-task=1`` each task sees one GPU only, which the doctor reports. ``docs/scaling.py`` measures one
point of the README scaling figure per call and redraws the figure from the recorded points in
``docs/scaling.jsonl``.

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
