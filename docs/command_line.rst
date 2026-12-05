Command line
============

``essos case.toml`` runs a case file: a fit of coils to the boundary of a VMEC equilibrium, a trace of particles or
field lines, or a fit followed by a trace in the fitted coils. ``essos --help`` prints the tables and keys below.

.. code-block:: toml

    [field]
    wout = "wout.nc"

    [trace]
    particles = 32
    time_s = 1e-4

traces 32 alphas of 3.52 MeV, born at random angles on the surface ``s = 0.5`` with a random pitch, for 0.1 ms in the
VMEC field; an orbit that crosses the boundary is lost. The same ``[field]`` table with an empty ``[optimize]`` table
fits coils to that boundary instead.

Units are in the key names (``time_s``, ``energy_eV``, ``density_m3``). Relative input paths are read from the folder of
the case file. An unknown table or key, a value of the wrong type and a failed fit or orbit end the run with exit code 1
and a one-line message.

Outputs
-------

Outputs go to ``[output] directory``, the current folder by default, and start with ``prefix``, the name of the case
file by default. Every run writes

``case_summary.json``
    The inputs with every default resolved, the ESSOS, JAX and Python versions, the device, wall times, the final loss
    terms, coil lengths, curvatures, currents and smallest coil-coil and coil-boundary distances, the on-axis ``|B|``,
    the number of particles lost and unresolved, the loss fraction and the largest relative energy change; and the
    size of every file written.
``case_coils.json``
    Fitted coils, read back with ``Coils.from_json``.
``case_trace.npz``
    Compressed NumPy arrays: ``times``, ``trajectories``, ``start``, ``end_state``, ``end_time``, ``failed``, and for
    particles ``pitch`` and ``energy_eV``; with a boundary ``loss_fractions`` and ``lost_times`` (-1 confined, NaN for an
    orbit that failed before it was lost); with collisions ``lost_energies_eV``; for field lines the Poincare points
    ``poincare_R``, ``poincare_Z``, ``poincare_phi`` and ``poincare_line``.

``trajectories`` and the Poincare points are stored in single precision, a relative resolution of 6e-8: 0.6 um at a
radius of 10 m, finer than anything a figure or a loss count resolves. End states, times, loss times and energies are
in double precision, so the energy error, often 1e-8 or less, is not rounded away. The size of ``trajectories`` is
particles x ``saved_times`` x 4 to 6 numbers: 32 alphas with 100 saved times take 61 kB, of which 25 kB are the double-precision energies; the Poincare
example, 4 lines of 10000 saved points, takes 0.5 MB.

``figures = true`` (the default) adds PNG figures at 160 dpi: ``coils`` (the coils over the boundary coloured by
``B.n/|B|``), ``optimization`` (each weighted loss term against the L-BFGS-B iteration), ``orbits`` (saved positions
in R-Z and from above, lost orbits in red), ``losses`` (lost percentage against log time), ``energy`` (the energy
against time with collisions, otherwise ``|E/E_0 - 1|``) and ``poincare`` (sections at three toroidal angles in a field
period, with the wout boundary when there is one).

``vtk = true`` adds files for ParaView, written with ``pyevtk``: ``coils.vtu`` (polylines with ``current_A``),
``boundary.vts`` (the wout boundary with ``B_VMEC`` and, for coils, ``B_dot_n_over_B`` and ``B_BiotSavart``) and
``orbits.vtu`` or ``lines.vtu`` (polylines of ``vtk_particles`` evenly picked particles in single precision with
``time``, ``energy_eV``, ``lost`` and ``index``). They are off by default because they repeat what ``trace.npz`` holds
in a form only a 3D viewer needs. The largest, ``lines.vtu`` of the Poincare example, is 0.8 MB; the boundary
is 0.15 to 0.22 MB.

Examples
--------

The case files in ``examples/input_files`` each run in about a minute or less on a laptop CPU.

``trace_alphas_vmec.toml``
    Alphas in a VMEC field, lost at its boundary.
``fit_coils.toml``
    Coils fitted to a VMEC boundary with the default sizes and penalty thresholds.
``poincare_coils.toml``
    Field lines of a coil set and their Poincare section.
``fit_coils_and_trace_alphas.toml``
    A fit with explicit length, curvature and distance limits, then alphas traced in the fitted coils.
``slowing_down_alphas.toml``
    Alphas slowing down on electrons, deuterium and tritium with radial profiles; collisions need diffrax 0.7.1 or
    later, so Python 3.11 or later.
``full_orbit_protons.toml``
    Protons with their gyration in a coil field; ``model = "guiding_center"`` gives the comparison.

Defaults
--------

The alpha mass, charge and energy, the tolerance, the first step and the step limit are those of ``Particles`` and
``Tracing``. ``birth_s = 0.5`` is the default start surface of SIMPLE. The coil defaults scale the thresholds of the
SIMSOPT stage-two example, which fits four coils per half period of order five to the Landreman-Paul QA boundary
(major radius 1 m), by the major radius ``R`` of the boundary in the wout: coils of minor radius
``R / 2``, curvature below ``5 / R``, coil-coil distance above ``R / 10`` and coil-boundary distance above
``3 R / 10``. Coils are penalized above 1.5 times the length of the initial circles: on the reactor-scale QA case
the mean ``|B.n|/|B|`` after 200 evaluations is 1.0e-2 with the length of the circles as the limit, 7.5e-4 with 1.5
times it and 3.2e-4 without a limit, where the coils grow to 53-59 m. These suit an aspect ratio of about 6; for
compact (aspect ratio below 4) or very elongated configurations set the radii and distances explicitly. After the fit
the currents are scaled so that the mean ``|B|`` on the magnetic axis is that of the wout.

Each penalty is dimensionless and zero when its limit is met: the mean of ``(L / max_length_m - 1)^2`` over the coils
above the limit, and the curvature and distance shortfalls divided by their limits, squared and averaged along the
coils. The objective adds them, with their weights, to the mean ``|B.n|/|B|`` on the boundary.

Births are uniform in the VMEC angles, not weighted by area or volume, and the pitch ``v_parallel / v`` is uniform in
[-1, 1]. Field lines start at ``theta = phi = 0`` on equally spaced surfaces; in a coil field the turns are converted
to an arclength with the mean radius of the starts, so a line with a large poloidal pitch makes slightly fewer turns.

Reference
---------

``[field]``

==============  =======  ====  =================================================================
key             default  unit  meaning
==============  =======  ====  =================================================================
wout            none           VMEC wout file; orbits leaving its boundary are lost
coils           none           coils saved by Coils.to_json, traced in instead of the wout field
electric_field  none     V/m   HDF5 file of Er(rho), datasets rho and Er; needs wout, no coils
==============  =======  ====  =================================================================

``[optimize]``

=======================  ===================  ====  ========================================================
key                      default              unit  meaning
=======================  ===================  ====  ========================================================
coils_per_half_period    4                          coils fitted to the wout boundary, per half field period
order                    5                          Fourier modes of each coil coordinate
segments                 100                        points along each coil
major_radius_m           R                    m     major radius of the initial circular coils
minor_radius_m           R / 2                m     minor radius of the initial circular coils
max_length_m             3 pi minor_radius_m  m     coil length above which it is penalized
max_curvature_per_m      5 / R                1/m   curvature above which it is penalized
min_coil_distance_m      R / 10               m     coil-coil distance below which it is penalized
min_surface_distance_m   3 R / 10             m     coil-boundary distance below which it is penalized
length_weight            1                          weight of the length penalty; 0 turns it off
curvature_weight         1                          weight of the curvature penalty
coil_distance_weight     1                          weight of the coil-coil distance penalty
surface_distance_weight  1                          weight of the coil-boundary distance penalty
max_evaluations          200                        L-BFGS-B evaluations of the objective and its gradient
=======================  ===================  ====  ========================================================

``[trace]``

==============  ====================================  ====  ================================================================
key             default                               unit  meaning
==============  ====================================  ====  ================================================================
model           "guiding_center"                            guiding_center, full_orbit (needs coils) or field_line
particles       32                                          particles (field lines) launched
time_s          0.0001                                s     time traced
toroidal_turns  50                                          field lines: toroidal turns traced
energy_eV       3.52e+06                              eV    kinetic energy
mass_amu        4.00151                               amu   mass
charge_e        2                                     e     charge
birth_s         0.5                                         flux surface of the births, at random theta and phi (needs wout)
positions       none                                  m     start points instead: x, y, z, or s, theta, phi in a wout field
pitch           random in [-1, 1]                           v_parallel / v, one value or one per particle
seed            42                                          seed of the random births, pitches and collisions
tolerance       1e-08                                       relative error per step
timestep_s      1e-08                                 s     first trial step; the smallest step with collisions
saved_times     100, or 100 per turn for field lines        equally spaced times at which the states are saved
max_steps       1000000                                     steps after which an orbit has failed
==============  ====================================  ====  ================================================================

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

=============  =====================  ====  =============================================================================
key            default                unit  meaning
=============  =====================  ====  =============================================================================
directory      "."                          folder of the outputs, created if missing
prefix         name of the case file        start of every output file name
figures        true                         PNG figures of the coils, fit, orbits, losses, energy or Poincare sections
vtk            false                        VTK files for ParaView: coils, boundary with |B| and B.n/|B|, orbits or lines
vtk_particles  100                          orbits or field lines written to VTK, evenly picked
=============  =====================  ====  =============================================================================
