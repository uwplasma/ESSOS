Getting started
===============

.. _installation:

Installation
------------

Clone the repository, which also holds the examples and their input files, and install it:

.. code-block:: console

    $ git clone https://github.com/uwplasma/ESSOS.git
    $ cd ESSOS
    $ pip install .
    $ python -m essos.doctor

Run an example
--------------

.. code-block:: console

    $ cd examples/input_files
    $ essos trace_alphas_vmec.toml
    $ python ../fieldline_tracing/trace_fieldlines_coils.py

CPU, GPU and multi-device defaults
----------------------------------

ESSOS requests one JAX CPU device per core it may use, shards particles over all devices of the default backend, splits the points of ``B_on_surface`` (and so of every normal-field loss) over the devices in memory-bounded chunks, and enables float64 when a submodule such as ``essos.fields`` is imported. Compiled traces are cached in ``essos/xla/cpus-<n>`` of the user cache directory (``$XDG_CACHE_HOME`` or ``~/.cache`` on Linux, ``~/Library/Caches`` on macOS), one directory per number ``n`` of usable CPUs, when it can be written; otherwise they compile every run.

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
     - Sharing a node; ``1`` gives a single device. A coil loss splits its surface points over the devices, and the
       coils or coil pairs of its separation, coil-surface distance, linking-number and force terms. For a small loss
       with these terms, ``1`` can still be slightly faster.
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
     - ``essos/xla/cpus-<n>`` in the user cache directory, with jaxlib 0.10 or later; off with older jaxlib or no writable cache directory.
       With either directory, importing ESSOS removes JAX's minimum compile time for caching (1 s), for the whole process;
       ``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1`` keeps it
     - The filesystem is slow or small; empty disables it
   * - ``progress=False`` or ``ESSOS_PROGRESS=0``
     - progress lines, and a bar when the particles run in several batches
     - Batch runs

Several nodes
-------------

Start the script, or ``essos case.toml``, under ``srun`` or ``mpirun`` as it is; ``python -m essos.doctor`` started the
same way shows what each task took:

.. code-block:: bash

   srun -N 4 --gpus-per-node=4 python trace.py                                      # one task per node, its 4 GPUs
   srun -N 4 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none python trace.py  # one task per GPU
   srun -N 2 --ntasks-per-node=4 --cpu-bind=cores python trace.py                   # CPU: 4 tasks per node
   mpirun --bind-to none -n 4 python trace.py

* Every task is its own JAX process (ESSOS does not start ``jax.distributed``, which makes CPU devices about 1.8
  times slower). It uses every GPU it sees, or one CPU device per core it may use. Tasks of a node that all see the
  whole node take an equal share of its GPUs and an equal block of its cores; a task the launcher bound keeps its
  cores. Open MPI binds each rank to one core by default, and ESSOS warns: pass ``--bind-to none``.
* When every task makes the same ``Tracing`` call (equal hashes of its inputs), each traces an equal slice of the
  particles and every task receives all trajectories, in particle order, as from one process. The slices go through
  files in ``ESSOS_TASK_DIR`` (default: the temporary directory of a one-node launch, else ``$SCRATCH``, else the
  current directory, which the nodes must share).
* Every task announces itself with a heartbeat file when ``essos`` is imported. A task that reaches a ``Tracing`` call
  waits for its peers only while they run ESSOS: a peer with no heartbeat 5 s after start (say, only task 0 runs
  Python), one that has exited or stopped beating for 12 s, or one that made a different call ends the wait. A peer
  that beats but makes no call is waited for at most ``ESSOS_TASK_TIMEOUT`` seconds (default 20). Tasks whose calls
  differ (a scan) or that lose a peer run their calls whole from then on, as without a launcher. ``ESSOS_TASKS=1``
  turns the sharing off.
* Everything else (gradients, coil losses, ``B_on_surface``) runs in full in every task. Write files once:
  ``if essos.tasks.rank() == 0:``.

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

Four tasks per node, one per GPU, take the same time to within 1 %. On the CPU cores of the same nodes
(100 steps) 4096 particles took 18.2, 5.4 and 1.8 s on 1, 2 and 4 nodes, and 1024 particles per node 1.7, 1.8 and 1.8 s.
An adaptive VMEC trace of 4096 alphas takes 9.4 s as one task of 128 CPU devices and 5.9 s as four tasks of 32,
because the devices of a process wait for the slowest orbit among all of them.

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
``times_to_trace``.

Neutral collisions, electric potentials and time-modulated fields
-----------------------------------------------------------------

``BackgroundSpecies`` accepts neutral gases wherever ``charge_array == 0`` via
``cross_sections`` (``"Ar"`` for the electron table
and CRC static-polarizability Langevin ion scattering, with the Phelps 1991
``Ar+-Ar`` table used for ``Ar+`` in ``"Ar"``; a constant cross section in
``m^2``; or ``(energy_eV, sigma_m2)`` tables splined with SOLVAX).
``essos.electric_field.ElectricField`` builds differentiable Cartesian or
coordinate electric fields from either ``potential`` or ``field`` (traces
differentiate in reverse mode, ``jax.grad``; ``jax.jacfwd`` needs
``adjoint=diffrax.ForwardMode()``), and
``essos.fields.TimeDependentField`` evaluates ``sum_k w_k(t) B_k(x)`` and adds
the induced field ``-sum_k dw_k/dt A_k(x)`` by default. Only the field's own
vector potential (``BiotSavart.A``, from the source currents) fixes the induced
field; a field without one needs ``gauge="poincare"``, which is right only for
a field symmetric about the origin, or ``inductive=False`` (in which case
calling ``.A()`` without ``gauge="poincare"`` raises ``ValueError``). The guiding-centre models use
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
more than 1%. With ``"Ar"``, a constant or a table only elastic collisions are
modelled, so electrons above a few eV are not physical.

For electrons with excitation and ionisation, give the gas the channels of an
LXCat text file::

    from essos.background_species import BackgroundSpecies, read_lxcat
    gas = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.]), jnp.array([1e22]),
                            jnp.array([0.026]), cross_sections=[read_lxcat("argon.txt")])

ESSOS ships no such file: download one gas from www.lxcat.net under its terms, with
its elastic or effective, excitation and ionisation cross sections. Cite the
database as its header asks, with its author, the version and the retrieval date.
``electron_collisions`` builds the same object from arrays. Cite their source in
the same way. ``FullOrbitCollisions`` then samples single collisions with
the null-collision method (Vahedi & Surendra 1995). Scattering is isotropic in
the centre of mass, so the elastic entry must be the momentum-transfer cross
section. Ionisation shares the energy above the threshold equally between two
electrons and follows one of them; the other is neither traced nor counted, so
averages over the traced electrons are not those of the whole swarm once ionisation
matters. The largest collision rate is ``nu_max = n * table.max_rate() / sqrt(m)``,
with the electron mass ``m`` and ``table`` the result of ``read_lxcat``. In a gas
with a constant cross section the mean energy is 1.2 % too high at
``timestep = 0.8 / nu_max`` and 3.1 % at ``1.6 / nu_max``; ``Tracing`` rejects a
``timestep`` above ``2 / nu_max``. Without a ``timestep`` it takes 1e-8 s or
``0.15 / nu_max``, whichever is smaller. In argon at 113 Td, measured at 1e22 m^-3,
the drift is about 2 % too high at ``0.6 / nu_max``, about 0.6 % at ``0.3 / nu_max``
and about 0.2 % at ``0.15 / nu_max``. The fitted order for the flux drift was
1.89 +- 0.20. Collisions are discrete events, so gradients through a trace
(reverse mode only) miss the change of the collision probabilities.

The neutral operator is a Fokker-Planck model that matches the momentum-transfer
rate, so low-field ion mobilities come out within a few percent (Ar+ in Ar at
15 Td: 1.573 +- 0.008 cm^2/(V s), 3.5% above Ellis et al. 1976). Resonant charge
exchange is a large-angle process: at high E/N drift velocities can be off by
10-30%, and distribution shapes and diffusion coefficients are not reliable.
The Ar electron table is checked from 0.01 to 12 eV, within 6% of Biagi's set
(Magboltz) and 20% at the 0.2-0.3 eV Ramsauer minimum; above 100 eV it is 1.35-4.5
times larger, as integral elastic data would be, and ``Tracing`` warns when the
mean electron energy is outside 0.01-12 eV. Ions and electrons relax to the gas
temperature at the rate ``2 m M / (m + M)^2 nu``. The ``(v, xi)`` guiding centre
heats a Maxwellian by about 5% at nu_m dt = 0.05 and warns above 0.03.
``Particles`` builds full-orbit starts from v_par and the gyration only: with an
electric field, including the induced one, add the E x B drift, or the full
orbit starts with a different magnetic moment than the guiding centre.
