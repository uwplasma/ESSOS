Command line
============

``essos case.toml`` runs a case file: an optimization of coils or dipoles for the boundary of a VMEC equilibrium, a trace of
particles or field lines, or an optimization followed by a trace in the optimized coils. ``essos --help`` prints the
tables and keys below.

.. code-block:: toml

    [field]
    wout = "wout.nc"

    [trace]
    s = 0.25            # start surface: normalized toroidal flux, 0 the axis, 1 the boundary
    particles = 500
    time_s = 1e-2

traces 500 alphas of 3.52 MeV for 10 ms in the VMEC field; an orbit that crosses the boundary is lost. They are born
on the surface ``s = 0.25``, at random angles weighted by the volume element ``sqrt(g)`` of the surface, with a random
pitch. A list such as ``s = [0.3, 0.6]`` gives particle ``i`` the surface ``s[i mod 2]``, so
``particles`` is the total over the surfaces. ``s = 0`` starts on the axis; ``s = 1`` starts on the boundary, where every
orbit counts as lost at once. The same ``[field]`` table with an empty ``[optimize]`` table optimizes coils for
that boundary instead.

Run ``essos examples/input_files/optimize_dipoles.toml`` to fit permanent magnets to the QA boundary.
The example generates the sites, fits signed moments along the boundary normals and traces four field lines
in the combined field. The summary checks the fit on a finer grid. Inspect the before and after maps in
``*_dipoles_bn.png`` and load ``positions_m`` and ``moments_A_m2`` from ``*_dipoles.npz`` to reuse the array.
The continuous moments model an idealized array. A discrete magnet design needs further constraints.

For your own geometry, change ``wout`` and set ``scale_to_aries_cs = false``. Add ``coils`` in ``[field]``
to correct a coil field instead of supplying all the shaping with the magnets. The Python driver
``examples/coil_optimization/optimize_dipoles.py`` reads the same settings.

``scale_to_aries_cs`` in ``[field]`` is true by default for a wout without coils. Scaling sets the volume-rms ``|B|``
of the wout (its ``volavgB``) to 5.8646 T and its minor radius ``Aminor_p`` to 1.7044 m. The equilibrium is the similar
configuration with every length times ``a_target / Aminor_p`` and the field times ``5.8646 T / volavgB``, so ``s``,
the rotational transform and beta do not change. Coils have a size of their own: with ``coils`` the default is false, and an explicit ``true`` is rejected.
``scale_to_aries_cs = false`` keeps the wout as it is. With ``[optimize]`` the coils are optimized for the scaled boundary and their
currents give its on-axis field; an ``electric_field`` file keeps its units, ``Er`` in V/m of the scaled device. The
factors and the sizes before scaling are in ``aries_cs_scaling`` of the summary. A wout that already has ARIES-CS size,
like the reactor-scale files of the examples, has factors of 1.

For collisional guiding centres in a coil field, add ``spatial_diffusion = true`` in ``[trace]``
to include the local cross-field displacement from Coulomb collisions. The default updates velocity
only. The spatial step uses divergence-form diffusion at fixed speed and pitch.
For position noise matrix S, its Itô drift is the divergence of :math:`D = SS^T/2`.
This requires differentiable field and background profiles and preserves the
perpendicular energy during the displacement. With an ``electric_field`` the displacement assumes a background
that moves with the E x B velocity: collisional drag on the E x B drift is not included. For a background at rest the missing
drift is of the order of :math:`D q E / T`.
Use ``[[species]]`` to supply the background plasma. Compare ensemble statistics across runs,
because the displacement changes the number of random increments per step.

Results do not depend on how the particles are batched or split over devices: births and pitches are drawn in one
sequence from ``seed``, and each particle has its own collision noise. A run on 1 and on 3 CPU devices agrees to rounding,
3.5e-9 in the relative energy, without and with collisions.

For adaptive guiding centres in a static Cartesian field with Coulomb collisions and no
stopping event, set ``collision_solver = "native"`` in ``[trace]`` to use SOLVAX for the orbit step.
A case with both ``coils`` and a ``wout`` stops its orbits at the boundary, so it always uses ``"diffrax"``.
Tracing also falls back to ``"diffrax"`` for non-Cartesian fields, stopping events,
differentiated traces, or state and time arrays outside the default JAX precision. The two
solvers use different random paths for a given seed. Compare statistics over many particles.

Cyclotron resonance layers
--------------------------

Run ``essos examples/particle_tracing/cyclotron_layers.toml`` to plot where
electron and ion cyclotron resonances fall in two sections of a QH equilibrium.
The companion Python driver reads the same input. For a different device, set
``wout``, keep ``scale_to_aries_cs = false`` to retain its physical field, and
change the toroidal angles and the frequencies in Hz.

Each ``[[cyclotron.resonances]]`` entry specifies a species, frequency and
positive harmonic. In the cold, zero parallel Doppler shift limit the target
field in tesla is :math:`2 \pi m f / (n |q|)`. The electron example uses
the second harmonic and the proton example uses the fundamental. Compare
the sampled field range with the target before interpreting a missing line.
The ``cyclotron_layers.npz`` archive records the grid, field strength and
target fields. The PNG shows the resonance contours on the flux surfaces.

These contours locate candidate ECRH and ICRH layers. They cannot establish
wave accessibility, polarization, absorption or heating. See the
`HSX electron cyclotron design <https://wippl.wisc.edu/wp-content/uploads/2025/12/Geiger_HSXPlansFor70GHzECRH.pdf>`_
and `Kazakov et al. on ion cyclotron resonance <https://juser.fz-juelich.de/record/283655/files/Kazakov_HC-1.pdf>`_.
The example frequencies suit the supplied QH field.

Case file checks
----------------

Units are in the key names (``time_s``, ``energy_eV``, ``density_m3``). Relative input paths are read from the folder of
the case file.

``essos`` takes one argument, the case file. Any other form (no argument, two arguments, or an option other than
``-h`` and ``--help``) prints a usage line and exits with code 2. An unknown table or key, a value of the wrong type,
a combination that the rules below reject, a failed optimization and an orbit that fails end the run with exit code 1
and a one-line message. A successful run exits with 0.

Before anything runs, the case file is checked, and a violation names the table and key. The rules are

- the file needs a ``[field]`` table with ``wout`` and/or ``coils``, and an ``[optimize]``, ``[qfm]``, ``[dipoles]``, ``[cyclotron]`` or ``[trace]``
  table;
- ``[optimize]`` needs ``wout`` and no ``coils``: it optimizes coils for the wout boundary;
- ``[qfm]`` needs ``wout``, for the start surface, and coils from ``[field] coils`` or ``[optimize]``, and ``s`` at
  most 1;
- ``scale_to_aries_cs = true`` and ``electric_field`` need ``wout`` and no ``coils``; ``electric_field`` also does not
  go with ``[optimize]``;
- ``[[species]]`` needs a ``[trace]`` table, and every species with an ``s`` grid uses the same grid; a list-valued
  ``density_m3`` or ``temperature_eV`` needs one value per grid point;
- with ``model = "field_line"``, the keys ``s``, ``birth``, ``birth_density_exponent``, ``birth_temperature_keV``,
  ``time_s``, ``energy_eV``, ``mass_amu``, ``charge_e``, ``pitch`` and ``timestep_s`` are rejected, and so are
  ``[[species]]`` and ``electric_field``; ``toroidal_turns`` is rejected for the other models;
- ``model = "full_orbit"`` needs coils, either ``[field] coils`` or an ``[optimize]`` table;
- ``birth = "volume"`` takes no ``s``;
- ``positions`` sets the starts, so ``particles``, ``s`` and ``birth`` are left out; without ``positions`` the field
  needs a ``wout`` to give birth surfaces;
- a list ``pitch`` has one value per particle (or per position);
- ``model = "boozer"`` needs ``wout`` and no coils, ``[optimize]`` or ``[dipoles]``, takes the surface births of ``s`` and no
  ``positions``, ``[[species]]`` or ``electric_field``, and needs ``booz_xform_jax``; ``boozer_modes`` is rejected for
  the other models;
- ``[perturbation]`` needs a ``[trace]`` with ``model = "guiding_center"`` or ``"boozer"``, ``wout`` without coils,
  ``[optimize]`` or ``[dipoles]``, and no ``[[species]]``; ``m``, ``n``, ``omega_rad_s`` and ``amplitude_V`` are required.

``examples/winding_surface_opt.toml`` is not a case file. It is an input of the script next to it, and ``essos`` does
not read it.

Outputs
-------

Outputs go to ``[output] directory``, the current folder by default, and start with ``prefix``, the name of the case
file without its extension by default (``optimize_coils_2_distances.toml`` writes ``optimize_coils_2_distances_*``). A
run writes the summary, and the other files that its tables ask for:

``case_summary.json``
    Always. The layout is below.
``case_coils.json``
    Only with ``[optimize]``: the optimized coils, read back with ``Coils.from_json``. The keys are on the
    :doc:`reference/file-formats` page.
``case_trace.npz``
    Only with ``[trace]``: compressed NumPy arrays, listed below.
``case_qfm_surface.json``
    Only with ``[qfm]``: the quadratic-flux-minimizing surface, ``nfp``, ``mpol``, ``ntor``, the mode numbers ``xm``
    and ``xn`` and the coefficients ``rc`` and ``zs`` in m, as in a wout, ``rs`` and ``zc`` for a surface without
    stellarator symmetry, and ``volume_m3``.
``case_qfm_input.vmec``
    Only with ``[qfm]``: the same surface as the boundary of a vacuum VMEC input (``SurfaceRZFourier.to_vmec``).

A trace in which some orbits fail still writes the summary, ``trace.npz`` and the figures, and then ends with exit
code 1 and a message that names the failed particles.

``summary.json`` is nested. Its top-level keys are

``files``
    Every file written, with its size in bytes.
``versions``
    ``essos``, ``jax`` and ``python``.
``device``
    The first JAX device and the device count, for example ``cpu x14``.
``wall_time_s``
    ``optimize``, ``qfm`` and ``trace``, for the tables that ran.
``aries_cs_scaling``
    Only when the wout was scaled: ``volavgB_T`` and ``minor_radius_m`` before scaling, and the factors ``b_scale`` and
    ``r_scale``.
``optimize``
    Only with ``[optimize]``: ``inputs`` (every key resolved), ``evaluations``, ``iterations``, ``loss_initial``,
    ``loss_final``, ``loss_terms_final`` (each weighted term by name), ``mean_abs_B_dot_n_over_B``,
    ``max_abs_B_dot_n_over_B``, ``on_axis_B_T``, per-coil lists ``lengths_m``, ``max_curvatures_per_m``,
    ``currents_A``, ``max_forces_per_m``, ``net_forces_N`` and ``net_torques_N_m``, the smallest distances
    ``min_coil_coil_distance_m`` and ``min_coil_boundary_distance_m``, and ``linking_number``.
``qfm``
    Only with ``[qfm]``: ``s``, ``volume_m3``, ``quadratic_flux_initial`` and ``quadratic_flux_final`` (half the area
    mean of ``(B.n/|B|)^2``) on the search grid, ``quadratic_flux_fine_grid``, ``mean_abs_B_dot_n_over_B`` and
    ``max_abs_B_dot_n_over_B`` of the QFM surface on the finer ``fine_grid`` (poloidal and toroidal points),
    ``volume_error``, ``steps``, ``message`` and ``success``, which describe the search only. The finer grid has 96
    poloidal and ``48 nfp`` toroidal points, or twice the search grid in each direction where that is more; the maximum
    is over its points, and a value that is not finite is written as ``null``. A warning is printed when the flux on the
    finer grid is more than 10 times the larger of the search flux and ``tolerance``: the search then needs more points.
``trace``
    Only with ``[trace]``: ``inputs`` (every key resolved, with ``library_model`` and ``maxtime``), ``launched``,
    ``unresolved`` (the step budget ran out) and ``failed`` (a non-finite state or criterion); for orbits with a boundary ``lost`` and ``loss_fraction``; for particles ``mean_final_energy_eV``
    and ``max_relative_energy_change``.

The arrays of ``trace.npz``, with ``n`` the number of particles or lines and ``m`` the number of saved times:

=================  ==============  =======  ====================================================================
array              shape           dtype    meaning
=================  ==============  =======  ====================================================================
times              (m,)            float64  saved times in s; for field lines the parameter of the line
trajectories       (n, m, k)       float32  states at the saved times, in the columns below
start              (n, 3)          float64  start points, as ``(s, theta, phi)`` in a wout field, else x, y, z in m
end_state          (n, k)          float64  the last finite state of each orbit
end_time           (n,)            float64  the time of that state
failed             (n,)            bool     the orbit hit a non-finite state or ``max_steps``
pitch              (n,)            float64  particles: ``v_parallel / v`` at the start
energy_eV          (n, m)          float64  particles: kinetic energy at the saved times
loss_fractions     (m,)            float64  with a boundary: fraction of resolved orbits lost by each saved time
lost_times         (n,)            float64  with a boundary: loss time in s, -1 confined, NaN failed before a loss
lost_energies_eV   (n,)            float64  with collisions: energy at the loss, 0 if not lost
poincare_R         (p,)            float32  field lines: R of each crossing, in m
poincare_Z         (p,)            float32  field lines: Z of each crossing, in m
poincare_phi       (p,)            float64  field lines: the section angle, in rad
poincare_line      (p,)            int64    field lines: the index of the line
=================  ==============  =======  ====================================================================

The ``k`` columns of ``trajectories`` are, for guiding centres, ``(s, theta, phi, v_parallel)`` in a wout field and
``(x, y, z, v_parallel)`` in coils, with ``v_parallel`` in m/s, plus the magnetic moment ``mu`` in J/T as a fifth with an
``electric_field`` file; for ``full_orbit``, ``(x, y, z, vx, vy, vz)``; for field lines, three numbers, ``(s, theta,
phi)`` in a wout field and ``(x, y, z)`` in coils. Positions in x, y and z are in m. ``p`` is the number of crossings of
the three sections at 0, a quarter and a half of a field period.

``trajectories`` and the Poincare points are stored in single precision, a relative resolution of 6e-8: 0.6 um at a
radius of 10 m, finer than anything a figure or a loss count resolves. End states, times, loss times and energies are
in double precision, so the energy error, often 1e-8 or less, is not rounded away. The size of ``trajectories`` is
particles x ``saved_times`` x 4 to 6 numbers: 32 alphas with 100 saved times take 61 kB, of which 25 kB are the double-precision energies; the Poincare
example, 4 lines of 10000 saved points, takes 0.5 MB.

``figures = true`` (the default) adds PNG figures at 160 dpi. With ``[optimize]``: ``coils`` (the coils over the
boundary coloured by ``B.n/|B|``) and ``optimization`` (each weighted loss term against the L-BFGS-B iteration). With
``[qfm]``: ``qfm_sections`` (the start and QFM surfaces at three toroidal angles in a field period) and
``qfm_convergence`` (the quadratic flux against the step). With
``[trace]`` for particles: ``orbits`` (radial position against time and a top view, lost orbits in red), ``losses``
(lost percentage against log time, only with a boundary) and ``energy`` (the energy against time with collisions,
otherwise ``|E/E_0 - 1|``). With field lines: ``poincare`` (sections at three toroidal angles in a field period, with
the wout boundary when there is one).

``vtk = true`` adds files for ParaView, written with ``pyevtk``: ``coils.vtu`` (polylines with ``current_A``),
``boundary.vts`` (the wout boundary with ``B_VMEC`` and, for coils, ``B_dot_n_over_B`` and ``B_BiotSavart``) and
``orbits.vtu`` or ``lines.vtu`` (polylines of ``vtk_particles`` evenly picked particles in single precision with
``time``, ``energy_eV``, ``lost`` and ``index``). They are off by default because they repeat what ``trace.npz`` holds
in a form only a 3D viewer needs. The largest, ``lines.vtu`` of the Poincare example, is 0.8 MB; the boundary
is 0.15 to 0.22 MB.

Examples
--------

The case files are in ``examples/input_files``.

``trace_alphas_vmec.toml``
    Alphas in a VMEC field, lost at its boundary. At its default ``tolerance`` (rtol = atol = 1e-8), the end of
    orbit 51 after 1 ms, traced on CPU devices, lies 0.27 minor radii from its end at ``tolerance = 1e-12`` when the
    pool steps one orbit at a time, as it does on CPU devices, and 0.48 when the same CPU run steps vmapped blocks;
    the set of lost alphas is the same. Refine ``tolerance`` when individual end positions or phases matter.
``trace_alphas_aries_cs.toml``
    The same for a wout that is first scaled to ARIES-CS size.
``trace_alphas_desc.toml``
    The same in a DESC equilibrium file (``wout`` also takes a DESC ``.h5`` output or a GVEC ``*_State_*.dat`` file).
``trace_alphas_volume_births.toml``
    Alphas born over the volume with the D-T fusion source instead of on one surface.
``trace_alphas_coils_vmec_boundary.toml``
    Alphas in the field of the QH coils, born on the VMEC surface at ``s = 0.5`` and lost at the outer VMEC boundary.
``trace_alphas_electric_field.toml``
    Alphas in a VMEC field with a radial electric field ``Er(rho)`` read from an HDF5 file.
``trace_alphas_gvec.toml``
    Alphas in a GVEC state of the Landreman-Paul QA equilibrium, scaled to ARIES-CS size.
``optimize_coils_1_normal_field.toml`` to ``optimize_coils_4_net_loads.toml``
    The coil-optimization ladder of ``examples/coil_optimization/optimize_coils_[1-4]_*.py``, with the same physics:
    the normal field and length; then curvature, coil-coil and coil-boundary distance; then arclength variation and
    force per unit length; then the net force and torque on each coil.
``optimize_coils_fourier_order.toml``
    Coils of 12 Fourier modes, optimized from order 4 in steps of two orders.
``poincare_coils.toml``
    Field lines of a coil set and their Poincare section.
``optimize_coils_and_trace_alphas.toml``
    An optimization with explicit length, curvature and distance limits, then alphas traced in the optimized coils.
``slowing_down_alphas.toml``
    Alphas slowing down on electrons, deuterium and tritium with radial profiles.
``full_orbit_protons.toml``
    Protons with their gyration in a coil field; ``model = "guiding_center"`` gives the comparison.
``qfm_surface_coils.toml``
    The quadratic-flux-minimizing surface of the QH coils, started on the ``s = 0.9`` surface of their equilibrium.

The two decks of a prescribed shear-Alfven wave are in ``examples/particle_tracing``, next to the scripts; they read the
reactor-scale QA wout of ``examples/input_files``.

``alfven_perturbation_vmec.toml``
    Alphas in the VMEC field with the wave of ``[perturbation]`` in the VMEC angles, traced by the slot pool.
``alfven_perturbation_boozer.toml``
    The same alphas and wave with ``model = "boozer"``: guiding centers in the Boozer field of the wout.

Defaults
--------

The alpha mass, charge and energy, the tolerance, the first step and the step limit are those of ``Particles`` and
``Tracing``; the coil keys are the keywords of ``essos.objective_functions.optimize_coils_for_wout``, which the case
file calls. The trace defaults are 500 particles, 10 ms and the start surface ``s = 0.25``. The coil defaults use the
major radius ``R`` of the boundary in the wout: coils of minor radius
``R / 2``, curvature below ``5 / R``, coil-coil distance above ``R / 10`` and coil-boundary distance above
``3 R / 10``. Coils are penalized above 1.5 times the length of the initial circles: on the reactor-scale QA case
the mean ``|B.n|/|B|`` with the other defaults is 1.4e-2 with the length of the circles as the limit, 1.07e-3 with 1.5
times it and 6.9e-5 without a limit, where the coils grow to 68-73 m and the run ends at the evaluation limit. These suit an aspect ratio of about 6; for
compact (aspect ratio below 4) or very elongated configurations set the radii and distances explicitly. After the
optimization the currents are scaled so that the mean ``|B|`` on the magnetic axis is that of the wout.

Each penalty is dimensionless and zero when its limit is met: the mean of ``(L / max_length_m - 1)^2`` over the coils
above the limit, and the curvature and distance shortfalls divided by their limits, squared and averaged along the
coils. The objective adds them, with their weights, to the mean ``|B.n|/|B|`` on the boundary.

``[perturbation]`` adds a shear-Alfven wave, ``Phi = amplitude_V s^(m/2) f(s) sin(m theta - n phi + omega t +
phase)`` with the vector potential of ``E_parallel = 0``, to the guiding centers (see :doc:`explanation/alfven-perturbations`).
``n`` includes the factor ``nfp``. ``f`` is a Gaussian ``exp(-((s - radial_center) / radial_width)^2)`` when
``radial_width`` is given, else 1. With the wave the magnetic moment is carried in the state, the energy of
``trace.npz`` and the energy figure are the kinetic energy, and ``max_relative_energy_change`` is the work of the wave.
``model = "boozer"`` builds the Boozer field of the wout with ``booz_xform_jax`` (``boozer_modes`` harmonics in each
angle), scaled like the wout, and traces with ``essos.boozer.trace_boozer`` with the adaptive Dormand-Prince 8(7) pair at
``tolerance``. Its births are on ``s`` at random Boozer angles weighted by ``1 / |B|^2``, the Boozer volume element, and
its states are ``(s, theta, zeta, v_parallel, v)`` in Boozer angles; ``trajectories`` has these five columns, and the
figures show ``s`` (``orbits``), the lost percentage (``losses``) and the kinetic energy (``energy``) against time. The positions in x, y and z, and
the VTK files, are not written for this model.

Births are weighted by the volume element ``sqrt(g)`` of the surface, as a uniform source is, sampled on a 128 x 128
grid of cells of one field period, and the pitch ``v_parallel / v`` is uniform in [-1, 1). Field lines start at ``theta = phi = 0`` on equally spaced surfaces; in a coil field the turns are converted
to an arclength with the mean radius of the starts, so a line with a large poloidal pitch makes slightly fewer turns.

Reference
---------

``[field]``

=================  ======================  ====  =====================================================================================================
key                default                 unit  meaning
=================  ======================  ====  =====================================================================================================
wout               none                          VMEC wout, DESC output (.h5) or GVEC state (*_State_*.dat) file; orbits leaving its boundary are lost
coils              none                          coils saved by Coils.to_json, traced in instead of the wout field
electric_field     none                    V/m   HDF5 file of Er(rho), datasets rho and Er; needs wout, no coils
scale_to_aries_cs  true; false with coils        scale the wout to ARIES-CS size (<B> 5.8646 T, a 1.7044 m); true with coils is an error
=================  ======================  ====  =====================================================================================================

``[optimize]``

=======================  =======================  ====  =========================================================================================================================================================
key                      default                  unit  meaning
=======================  =======================  ====  =========================================================================================================================================================
coils_per_half_period    4                              coils optimized for the wout boundary, per half field period
order                    5                              Fourier modes of each coil coordinate
segments                 100                            points along each coil
major_radius_m           R                        m     major radius of the initial circular coils
minor_radius_m           R / 2                    m     minor radius of the initial circular coils
max_length_m             3 pi minor_radius_m      m     coil length above which it is penalized
max_curvature_per_m      5 / R                    1/m   curvature above which it is penalized
min_coil_distance_m      R / 10                   m     coil-coil distance below which it is penalized
min_surface_distance_m   3 R / 10                 m     coil-boundary distance below which it is penalized
max_force_per_m          P R, P = B^2 / (2 mu_0)  N/m   force per unit length above which it is penalized; B the mean on-axis field
max_net_force_N          P R^2                    N     net force on a coil above which it is penalized
max_net_torque_N_m       P R^3 / 10               N m   net torque on a coil, about its centroid, above which it is penalized
conductor_radius_m       R / 20                   m     radius of the circular conductor, for the self force
length_weight            1                              weight of the length penalty; 0 turns it off
curvature_weight         1                              weight of the curvature penalty
coil_distance_weight     1                              weight of the coil-coil distance penalty
surface_distance_weight  1                              weight of the coil-boundary distance penalty
arclength_weight         0                              weight of the variance of the arclength element along each coil
force_weight             0                              weight of the force per unit length penalty
net_force_weight         0                              weight of the net force penalty
net_torque_weight        0                              weight of the net torque penalty
max_evaluations          2000                           L-BFGS-B evaluations of the objective and its gradient at each order. A line search can end slightly past it. Lower it for a quick run
start_order              4                              optimize at this order first, then raise it by two up to order, each from the coils of the order below. A value of order or more starts at order directly
=======================  =======================  ====  =========================================================================================================================================================

``[trace]``

======================  ====================================  ====  ==============================================================================================================================================================================
key                     default                               unit  meaning
======================  ====================================  ====  ==============================================================================================================================================================================
s                       0.25                                        start surface s = psi / psi_edge: 0 axis, 1 boundary; a list is dealt to the particles in turn (needs wout)
birth                   "surface"                                   surface: on s, with density sqrt(g); volume: the D-T alpha source n^2 <sigma v>(T) sqrt(g) over 0 < s < 1, n = 1 - s^birth_density_exponent, T = birth_temperature_keV (1 - s)
birth_density_exponent  5                                           volume births: D and T densities ~ 1 - s^k
birth_temperature_keV   11.5                                  keV   volume births: on-axis ion temperature
model                   "guiding_center"                            guiding_center, boozer (guiding centers in Boozer coordinates, from the wout), full_orbit (needs coils) or field_line
boozer_modes            16                                          model boozer: poloidal and toroidal harmonics of the Boozer transform
particles               500                                         particles (field lines) launched
time_s                  0.01                                  s     time traced
toroidal_turns          50                                          field lines: toroidal turns traced
energy_eV               3.52e+06                              eV    kinetic energy
mass_amu                4.00151                               amu   mass
charge_e                2                                     e     charge
positions               none                                  m     start points instead: x, y, z, or s, theta, phi in a wout field
pitch                   random in [-1, 1)                           v_parallel / v, one value or one per particle
seed                    42                                          seed of the random births, pitches and collisions
tolerance               1e-08                                       relative error per step
timestep_s              1e-08                                 s     first trial step; the smallest step with collisions (Tracing in Python: at most 0.15 / nu_max with single collisions in a gas)
saved_times             100, or 100 per turn for field lines        equally spaced times at which the states are saved
max_steps               1000000                                     steps after which an orbit has failed
collision_solver        "diffrax"                                   native for Cartesian guiding centres with Coulomb collisions, diffrax otherwise
spatial_diffusion       false                                       collisions: the cross-field step of the guiding centre (requires coils and species)
======================  ====================================  ====  ==============================================================================================================================================================================

``[perturbation]``

=============  ========  =====  =====================================================================================================================================
key            default   unit   meaning
=============  ========  =====  =====================================================================================================================================
m              required         poloidal mode number of the wave
n              required         toroidal mode number, including the field-period factor: the phase is m theta - n phi + omega t
omega_rad_s    required  rad/s  angular frequency
amplitude_V    required  V      coefficient of the electrostatic potential Phi = amplitude s^(m/2) sin(phase); the vector potential alpha follows from E_parallel = 0
phase_rad      0         rad    phase at t = 0
radial_center  0.5              center in s of the Gaussian envelope
radial_width   none             width in s of the Gaussian envelope; without it the wave has none
=============  ========  =====  =====================================================================================================================================

``[cyclotron]``

===================  ===========  ====  ==============================================================
key                  default      unit  meaning
===================  ===========  ====  ==============================================================
toroidal_angles_deg  [0.0, 45.0]  deg   toroidal sections of the equilibrium
radial_points        65                 radial samples per section
poloidal_points      193                poloidal samples per surface
resonances           required           tables with species, frequency_hz, harmonic and optional label
===================  ===========  ====  ==============================================================

``[qfm]``

==============  =========================  ====  =================================================================================================
key             default                    unit  meaning
==============  =========================  ====  =================================================================================================
s               1                                flux surface of the wout where the search starts, 0 < s <= 1; it also sets the Fourier resolution
volume_m3       that of the start surface  m^3   volume enclosed by the QFM surface
ntheta          40                               poloidal grid points of the quadratic flux
nphi            20 nfp                           toroidal grid points over the torus
max_iterations  50                               Levenberg-Marquardt steps
tolerance       1e-20                            quadratic flux, half the area mean of ``(B.n/|B|)^2``, at which the search stops
==============  =========================  ====  =================================================================================================

``[dipoles]``

================  ===================  =====  ===========================================================================================
key               default              unit   meaning
================  ===================  =====  ===========================================================================================
max_moment_A_m2   required             A m^2  largest magnitude of each dipole moment
offset_m          a, the minor radius  m      distance of the dipole surface outside the wout boundary
ntheta            16                          dipoles poloidally
nphi              32 nfp                      dipoles toroidally over the torus
toroidal_field_T  <B> of the wout      T      background B0 R0 / R at the major radius, without coils; with coils they are the background
plasma_ntheta     32                          poloidal points of the normal field on the boundary
plasma_nphi       32 nfp                      toroidal points of the normal field on the boundary
max_iterations    500                         L-BFGS-B iterations
================  ===================  =====  ===========================================================================================

``[[species]]``

==============  ========  ====  =====================================================
key             default   unit  meaning
==============  ========  ====  =====================================================
name            ""              label
charge_e        required  e     charge
mass_amu        required  amu   mass
density_m3      required  m^-3  density, or its values on s
temperature_eV  required  eV    temperature, or its values on s
s               none            radial grid of list-valued densities and temperatures
==============  ========  ====  =====================================================

``[output]``

=============  =====================  ====  ================================================================================
key            default                unit  meaning
=============  =====================  ====  ================================================================================
directory      "."                          folder of the outputs, created if missing
prefix         name of the case file        start of every output file name
figures        true                         PNG figures of the coils, optimization, orbits, losses, energy or Poincare
vtk            false                        VTK files for ParaView: coils, boundary with ``|B|``, ``B.n/|B|``, orbits, lines
vtk_particles  100                          orbits or field lines written to VTK, evenly picked
=============  =====================  ====  ================================================================================
