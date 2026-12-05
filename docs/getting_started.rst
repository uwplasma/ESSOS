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

Neutral collisions, electric potentials and time-modulated fields
-----------------------------------------------------------------

``BackgroundSpecies`` accepts neutral gases wherever ``charge_array == 0`` via
``cross_sections`` (``"Ar"``, a constant cross section in ``m^2``, or
``(energy_eV, sigma_m2)`` tables splined with SOLVAX; the ``"H"``, ``"H2"`` and
``"He"`` tables are unverified estimates).
``essos.electric_field.ElectricField`` builds differentiable Cartesian or
coordinate electric fields from either ``potential`` or ``field`` (traces
differentiate in reverse mode, ``jax.grad``; ``jax.jacfwd`` needs
``adjoint=diffrax.ForwardMode()``), and
``essos.fields.TimeDependentField`` evaluates ``sum_k w_k(t) B_k(x)`` and adds
the induced field ``-sum_k dw_k/dt A_k(x)`` by default. Only the field's own
vector potential (``BiotSavart.A``, from the source currents) fixes the induced
field; a field without one needs ``gauge="poincare"``, which is right only for
a field symmetric about the origin, or ``inductive=False``. ``gauge`` is only checked at construction
and is not carried through pytree flattening. The guiding-centre models use
the drift ordering and omit the polarisation drift, and every model is
non-relativistic (``Tracing`` warns when gamma - 1 exceeds 2%, 10 keV for
electrons). ``GuidingCenterCollisionsMu*`` models reject neutral species.

``FullOrbitCollisions`` alternates Boris pushes with two collision half steps
(Strang splitting). A half step rotates the velocity by a random angle whose
mean cosine is exp(-(nu_D - nu_par) dt) (Nanbu 1997), which keeps ``|v|``, and
applies an Ornstein-Uhlenbeck step for drag and energy diffusion, which keeps
a Maxwellian at the background temperature. A gyration therefore keeps its
energy to round-off, electrons in Ar hold their energy over 100 collision
times at ``timestep = 0.1/nu``, and the Ar+ mobility is the same at
``timestep = 0.05/nu`` and ``0.2/nu``. ``Tracing`` warns when the
momentum-transfer rate times the timestep exceeds 0.5 or omega_c times the
timestep exceeds 0.35, where drift velocities or the gyration frequency err by
more than 1%. Only elastic collisions are modelled: electron excitation and
ionisation are not included, so electrons above a few eV are not physical.

The neutral operator is a Fokker-Planck model that matches the momentum-transfer
rate, so low-field ion mobilities come out within a few percent (Ar+ in Ar at
15 Td: 1.573 +- 0.008 cm^2/(V s), 3.5% above Ellis et al. 1976). Resonant charge
exchange is a large-angle process: at high E/N drift velocities can be off by
10-30%, and distribution shapes and diffusion coefficients are not reliable.
The Ar electron table is checked from 0.01 to 12 eV, within 6% of Biagi's set
(Magboltz) and 20% at the 0.2-0.3 eV Ramsauer minimum; above 100 eV it is 1.35-4.5
times larger, as integral elastic data would be, and ``Tracing`` warns when the
mean electron energy is outside 0.01-12 eV. The ``(v, xi)`` guiding centre
heats a Maxwellian by about 5% at nu_m dt = 0.05 and warns above 0.03.
``Particles`` builds full-orbit starts from v_par and the gyration only: with an
electric field, including the induced one, add the E x B drift, or the full
orbit starts with a different magnetic moment than the guiding centre.
