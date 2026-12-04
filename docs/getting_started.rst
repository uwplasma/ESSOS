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
     - Sharing a node; ``1`` gives a single device
   * - ``JAX_PLATFORMS=cpu``
     - GPU when a CUDA ``jaxlib`` is installed
     - The GPU is busy, or a small trace runs faster on CPU
   * - ``XLA_PYTHON_CLIENT_PREALLOCATE=false``
     - JAX preallocates most GPU memory
     - Several processes share one GPU
   * - ``ESSOS_XLA_CACHE``
     - ``~/.cache/essos/xla``
     - The filesystem is slow or small; empty disables it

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

Neutral collisions, electric potentials and time-modulated fields
-----------------------------------------------------------------

``BackgroundSpecies`` accepts neutral gases wherever ``charge_array == 0`` via
``cross_sections`` (``"Ar"``, ``"H"``, ``"H2"``, ``"He"``, a constant cross
section in ``m^2``, or ``(energy_eV, sigma_m2)`` tables splined with SOLVAX).
``essos.electric_field.ElectricField`` builds differentiable Cartesian or
coordinate electric fields from either ``potential`` or ``field``, and
``essos.fields.TimeDependentField`` evaluates ``sum_k w_k(t) B_k(x)`` with
optional Faraday induction ``inductive=True`` across guiding-centre and
full-orbit models.

Electrons in a neutral gas are not usable in ``FullOrbitCollisions``: the
explicit stochastic step heats them at about 0.8 nu^2 ``timestep`` per unit
time, while they exchange only 2 m_e/M of their energy per collision. At
0.0259 eV in Ar their mean energy grows 1.30 times in 20 collision times at
``timestep = 0.02/nu``; at 1 eV, where nu rises with energy, it grows without
bound (150 times at ``0.01/nu``). The step also heats a collisionless gyration
by 0.8% per period at 20 steps per period. ``Tracing`` warns when the
timestep is too large for either. Ar+ ions are not affected: their mobility
is the same at ``timestep = 0.05/nu`` and ``0.2/nu``.
