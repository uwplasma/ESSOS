# ESSOS

<p>
    <img src="https://img.shields.io/github/license/uwplasma/ESSOS?style=default&color=0080ff" alt="license">
    <img src="https://github.com/uwplasma/ESSOS/actions/workflows/build_test.yml/badge.svg" alt="Build Status">
    <img src="https://codecov.io/gh/uwplasma/ESSOS/branch/main/graph/badge.svg" alt="Coverage">
    <img src="https://readthedocs.org/projects/essos/badge/?version=latest" alt="Documentation">
</p>

ESSOS optimizes stellarator coils and traces charged particles and field lines
in their fields, in JAX. It computes Biot-Savart fields from coils, reads VMEC
equilibria and Boozer spectra, traces guiding centres, full orbits and field
lines with Monte Carlo collisions, and counts alpha-particle losses. Coil
objectives and adaptive tracing support `jax.grad`, and the same code runs on a
laptop CPU, a GPU or several nodes. Documentation:
[essos.readthedocs.io](https://essos.readthedocs.io).

![Coils for the Landreman-Paul QA boundary, which is coloured by the normal field B.n/|B|](docs/gallery/coils.webp)

Coils for a quasi-axisymmetric (QA) boundary from
`essos optimize_coils_2_distances.toml`, 33 s on a laptop CPU. The boundary is
coloured by the remaining normal field, on a scale of ±1% of B: 0.12% on
average, 0.88% at most.
The picture is the ParaView files the run writes, read with pyvista
([ParaView files](#paraview-files)).

## Install

```sh
pip install essos          # the latest release
```

Or from a clone, which also holds the examples and their input files:

```sh
git clone https://github.com/uwplasma/ESSOS.git && cd ESSOS
pip install .
python -m essos.doctor     # machine, installed stack, devices and a short self-test
```

Some features need an extra:

```sh
pip install '.[booz]'            # BOOZ_XFORM transform for essos.boozer
pip install '.[efield]'          # radial electric field from HDF5 (h5py)
pip install '.[m3dc1]'           # M3D-C1 fields (h5py)
pip install '.[multiobjective]'  # MultiObjectiveOptimizer (optuna, plotly)
pip install '.[nearax]'          # https://github.com/uwplasma/NEARAX, for NearAxisField and near-axis coil examples
pip install '.[vmex]'            # examples that build VMEX equilibria
```

## Command line

`essos case.toml` runs a case file: a trace of particles or field lines, a coil
optimization, or both. Units are in the key names, every key has a default, and
`essos --help` lists them all.

**Alpha particles in a VMEC equilibrium.** 64 alphas of 3.52 MeV born at random
on the surface `s = 0.25` and traced for 1 ms; an orbit that crosses the
boundary is lost. Save as `alphas.toml` next to
[`wout_LandremanPaul2021_QA_reactorScale_lowres.nc`](examples/input_files/wout_LandremanPaul2021_QA_reactorScale_lowres.nc)
and run `essos alphas.toml`:

```toml
[field]
wout = "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
scale_to_aries_cs = true   # the default with a wout; this one is of ARIES-CS size already

[trace]
s = 0.25          # start surface: normalized toroidal flux, 0 the axis, 1 the boundary
particles = 64
time_s = 1e-3
```

The run writes `alphas_trace.npz`. With `s = 0.5`, `particles = 192` and
`time_s = 1e-2` (about 4 min on an idle laptop CPU) it gives the loss fraction in
time with its binomial standard error, where the lost alphas leave the
boundary, the birth pitch of lost and confined alphas, sample orbits, the loss
times and the largest and median energy error. 15 of the 192 alphas are lost.
All of them are born with `0 < v_par/v < 0.4`: for this sign of `v_par` the
banana orbits of trapped and barely passing alphas sit outside the birth
surface, and for the other sign inside it:

![Alpha losses from a command-line run: loss fraction, loss locations, birth pitch, orbits, loss times and energy error](docs/gallery/command_line_trace.webp)

**Coils for that boundary.** An empty `[optimize]` table optimizes coils for the
wout boundary, with coil sizes and penalty thresholds derived from its major
radius. From [`examples/input_files`](examples/input_files):

```sh
cd examples/input_files
essos optimize_coils_2_distances.toml
```

```toml
[field]
wout = "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
scale_to_aries_cs = true

[optimize]
max_evaluations = 50
```

The image at the top of this page is this case file, run with
`[output] vtk = true`.

Each run writes `<case>_summary.json` (inputs with defaults resolved, versions,
timings, loss fractions or coil properties), `<case>_trace.npz` or
`<case>_coils.json`, PNG figures, and ParaView files with `[output] vtk = true`.
With both `[optimize]` and `[trace]`, particles are traced in the optimized
coils. `scale_to_aries_cs` in `[field]` scales a wout to
ARIES-CS size first, as `vmex --scale` does; it is on by default and off with coils. The other case files cover alpha
losses at reactor size, a Poincare section, slowing down on a deuterium-tritium
plasma, and full orbits; the
[command-line page](docs/command_line.rst) documents every key.

## Python quick start

The same trace from Python, with the start points given explicitly:

```python
import jax.numpy as jnp
from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, FUSION_ALPHA_PARTICLE_ENERGY
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec

vmec = Vmec("wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
n = 8
start = jnp.array([jnp.full(n, 0.25), jnp.linspace(0, 2 * jnp.pi, n), jnp.zeros(n)]).T  # s, theta, phi
particles = Particles(initial_xyz=start, mass=ALPHA_PARTICLE_MASS, charge=ALPHA_PARTICLE_CHARGE,
                      energy=FUSION_ALPHA_PARTICLE_ENERGY, field=vmec)
tracing = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles,
                  maxtime=1e-4, times_to_trace=100)
print(tracing.loss_fractions[-1])
```

The Python examples are in [`examples`](examples), grouped by task, and run
with `python examples/<folder>/<file>.py`; a few need an
extra or another code, which they name.

## What ESSOS does

### Coil optimization

Coils are Fourier curves with currents, repeated by the field periods and
stellarator symmetry. Losses compose with `+`; `L.grad` is the exact gradient
and `L.value_and_grad` returns both from one pass. Below, coils for a VMEC
boundary trading the normal field against length and curvature. The movie is
this script: each frame is an L-BFGS-B iterate, with the boundary coloured by
B.n/|B| on a scale of ±10% (the top image uses ±1%) and the loss (the sum
of the three terms) on the right. The loss falls
from 204 to 17.4 in 341 iterations and leaves at most 4.5% of B normal to the
boundary; the case file behind the top image, with four coils per half period
and distance terms, reaches 0.88%.

![Coil optimization movie: coils, the boundary coloured by B.n/|B|, and the loss at each iteration](docs/gallery/coil_optimization.webp)

```python
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.losses import custom_loss
from essos.surfaces import BdotN_over_B, SurfaceRZFourier
from scipy.optimize import minimize

surface = SurfaceRZFourier.from_wout_file("wout_LandremanPaul2021_QA_reactorScale_lowres.nc", s=1,
                                          ntheta=30, nphi=30, range_torus="half period")
coils = Coils(curves=CreateEquallySpacedCurves(3, 3, 10.0, 5.6, n_segments=45, nfp=2, stellsym=True),
              currents=[1.0] * 3)

L = (custom_loss(lambda field, surface: abs(BdotN_over_B(surface, field)).sum(), "field", surface=surface)
     + custom_loss(lambda field: (field.coils.length - 32.0).clip(0).mean(), "field")
     + custom_loss(lambda field: (field.coils.curvature - 0.4).clip(0).mean(), "field"))
L.dependencies = {"field": BiotSavart(coils)}

result = minimize(L.value_and_grad, L.starting_dofs, jac=True, method="L-BFGS-B", options={"maxfun": 400})
optimized = L.dofs_to_pytree(result.x)["field"].coils
```

Engineering terms are in `essos.objective_functions`: coil-coil and coil-plasma
distance, arclength variation, the Gauss linking number, the force per unit length
with the regularized self force, and the net force and torque on each coil. Four
numbered examples, `optimize_coils_1_normal_field.py` to
`optimize_coils_4_net_loads.py` in [`examples/coil_optimization`](examples/coil_optimization),
add them one group at a time, each with a case file of the same name.
Other targets are a near-axis field, particle confinement, a finite-beta
boundary through VMEX or [virtual_casing_jax](https://github.com/uwplasma/virtual_casing_jax),
an augmented Lagrangian, stochastic optimization over Gaussian coil
perturbations, and multi-objective (Pareto) search; see
[`examples/coil_optimization`](examples/coil_optimization).

### Particle and field-line tracing

`Tracing` integrates guiding centres (`GuidingCenterAdaptative`), full orbits
(`FullOrbit`, `FullOrbit_Boris`) and field lines (`FieldLineAdaptative`,
`FieldLineArclength`, `FieldLineToroidal`) in any ESSOS field.
Particles are lost at the boundary of a VMEC equilibrium, at a surface, or at a
wall outside the plasma; failed orbits are counted apart
([loss semantics](docs/explanation/losses.md)).

By default, adaptive collisionless tracing runs on a SOLVAX DOPRI8(7) slot pool,
in which each orbit takes independent steps. See
[solver selection and GPU batch sizing](docs/howto/run-on-gpu-and-hpc.md#adaptive-tracing).

![Poincare sections at the start and the middle of a field period of the QA coils](docs/gallery/poincare.webp)

Field lines of the QA coils, 8 km each from 14 starting points, at two toroidal
angles. The snippet below is the same calculation with 8 starting points and
one section.

```python
import jax.numpy as jnp
from essos.coils import Coils
from essos.dynamics import Tracing
from essos.fields import BiotSavart

field = BiotSavart(Coils.from_json("ESSOS_biot_savart_LandremanPaulQA.json"))
R0 = jnp.linspace(1.21, 1.40, 8)
seeds = jnp.array([R0, jnp.zeros_like(R0), jnp.zeros_like(R0)]).T   # x, y, z in m

tracing = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=seeds,
                  maxtime=8000, times_to_trace=40000, atol=1e-8, rtol=1e-8)
tracing.poincare_plot(shifts=[0.0])
```

```python
from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, ONE_EV
from essos.dynamics import Particles, Tracing

particles = Particles(initial_xyz=seeds, mass=ALPHA_PARTICLE_MASS,     # start points of the field lines above
                      charge=ALPHA_PARTICLE_CHARGE, energy=4000 * ONE_EV)
tracing = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles,
                  maxtime=1e-4, times_to_trace=800, atol=1e-7, rtol=1e-7)
tracing.plot()
print(abs(tracing.energy()[:, -1] / particles.energy - 1).max())   # relative energy error
```

In a VMEC equilibrium the start points are `(s, theta, phi)`. A passing and a
trapped 3.52 MeV alpha from `s = 0.3` of the QA equilibrium at reactor size:
the trapped one makes a banana and its parallel velocity changes sign. Its two
legs sit at different `s`, so `v_par` peaks at different values on them. The
middle panel overlays R and Z from all toroidal angles, so it spans the
rotating cross-section.

![A passing and a trapped alpha: orbit in VMEC coordinates, in R and Z, and parallel velocity in time](docs/gallery/orbits.webp)

Thirty-two 3.52 MeV alphas from `s = 0.5` with random pitch, traced for 0.1 ms;
the three that leave the boundary turn vermilion.

![Movie of 32 alpha guiding centres in the QA equilibrium](docs/gallery/particle_movie.webp)

Guiding centres in a VMEC field cross the LCFS and continue in a field you
supply for the outside (coils, an mgrid, or a VMEX `VmecExtender`) until they
strike a wall or come back
([`trace_particles_vmec_to_wall.py`](examples/particle_tracing/trace_particles_vmec_to_wall.py)).

Below, 128 protons of 3 keV from `s = 0.5` to `0.95` in a VMEX free-boundary
equilibrium of the QA coils, traced for 40 µs: 33 stay inside, 14 cross the
LCFS and come back, 78 strike a wall 3 cm outside it, mostly below the
midplane, and 3 are outside the LCFS at the end. The VMEX solve and the trace
take one to two minutes on a laptop CPU.

![Proton orbits near phi = 0 and the toroidal and poloidal angles of the wall strikes](docs/gallery/wall.webp)

`essos.boozer.trace_boozer` traces guiding centres in Boozer coordinates from a
`booz_xform` spectrum, with fixed-step or adaptive Dormand-Prince stepping and
optional collisions
([Boozer tracing](docs/howto/trace-alphas.md#boozer-coordinates)).

### Prescribed shear-Alfven waves

An analytical wave `delta A = alpha B0` with a potential `Phi` can be added to the guiding-centre
equations, in VMEC angles (`Tracing(..., perturbation=wave)`) or in Boozer coordinates
(`trace_boozer(..., perturbation=wave)`). The magnetic moment is constant and the kinetic energy changes
by the work of the wave ([equations and tests](docs/explanation/alfven-perturbations.md)). From the command line,
a `[perturbation]` table adds the wave to a `guiding_center` trace or to `model = "boozer"`:

```console
cd examples/particle_tracing
essos alfven_perturbation_vmec.toml
essos alfven_perturbation_boozer.toml
```

### Thermal-helium residence

`essos.ash` solves the radial transport of helium ash,
`Gamma = -D*dn/dr + V*n`, from supplied transport, geometry, source and
boundary data, and gives the source-weighted mean core residence time from a
forward and an adjoint solve. Enable JAX float64.
The [example](examples/particle_tracing/helium_ash_removal.py) runs a manufactured cylinder.
Set `COEFFICIENTS` and `WOUT` at its top for your own response bundle ([deck](examples/particle_tracing/helium_ash_removal.toml)).
Inputs, units, boundary conditions, checks and the fits from traced markers are on the
[helium residence page](docs/explanation/helium-residence.md).

### Collisions

Monte Carlo pitch-angle scattering and slowing down on Maxwellian background
species with density and temperature profiles, with the NRL Coulomb logarithm
per species pair, for guiding centres, full orbits and Boozer tracing. The
`slowing_down_alphas.toml` case file traces alphas slowing down on electrons,
deuterium and tritium; the
[collision operator](docs/explanation/collisions.md) page gives the equations,
and [`examples/particle_tracing_collisions`](examples/particle_tracing_collisions)
the Python examples.

`essos.heating.fast_ion_power` gives the power that traced fast ions pass to
each background species and lose by charge exchange
([source](essos/heating.py)).

### Partially ionized plasmas and Cartesian electric fields

Species with `charge_array == 0` are neutral gases. Their `cross_sections` entry
is `"Ar"`, a constant in m², or an `(energy_eV, sigma_m2)` table.
`FullOrbitCollisions` alternates Boris pushes with collision steps.
`ElectricField` takes a potential `Φ(x)` or a field `E(x, t)`.
`TimeDependentField` modulates fields in time, with the induced electric field.
The [models and checks](docs/getting_started.rst#neutral-collisions-electric-potentials-and-time-modulated-fields)
are in the documentation.

![Electron collision rate in neutral Argon and Ar+ mobility saturation](docs/readme_neutral_collisions.png)

```python
import jax
import jax.numpy as jnp
from essos.background_species import BackgroundSpecies
from essos.coils import Coils
from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS
from essos.dynamics import Particles, Tracing
from essos.electric_field import ElectricField
from essos.fields import BiotSavart, TimeDependentField

coils = BiotSavart(Coils.from_json("ESSOS_biot_savart_LandremanPaulQA.json"))
field = TimeDependentField([coils], lambda t: jnp.array([1.0 + 0.2 * jnp.sin(2 * jnp.pi * 2e6 * t)]))
efield = ElectricField(potential=lambda x, ez: -ez * x[2], params=4000.0)   # 4 kV/m along z
species = BackgroundSpecies(                                                # electrons, Ar+ and Ar
    3, jnp.array([ELECTRON_MASS / PROTON_MASS, 39.948, 39.948]),
    jnp.array([-1.0, 1.0, 0.0]), jnp.array([2e18, 2e18, 4e22]),
    jnp.array([2.0, 0.5, 0.1]), cross_sections=[None, None, "Ar"])

start = jnp.tile(jnp.array([1.3, 0.0, 0.0]), (8, 1))
velocity = 1.5e3 * jax.random.normal(jax.random.key(0), (8, 3))             # m/s
particles = Particles(initial_xyz=start, initial_xyz_fullorbit=start, initial_vxvyvz=velocity,
                      mass=39.948 * PROTON_MASS, charge=ELEMENTARY_CHARGE)
tracing = Tracing(field=field, electric_field=efield, particles=particles,
                  species=species, model="FullOrbitCollisions", maxtime=4e-7, timestep=4e-9)
print(tracing.trajectories.shape)
```

[`trace_particles_neutral_argon_efield.py`](examples/particle_tracing_collisions/trace_particles_neutral_argon_efield.py)
makes the figure from its
[TOML deck](examples/particle_tracing_collisions/trace_particles_neutral_argon_efield.toml).

`essos.collisions.maxwellian_cartesian_coefficients` gives the Maxwellian
test-particle Ito drift, diffusion and noise in Cartesian velocity, for your
own integrator: `dV = coeff.ito_drift*dt + coeff.noise@dW`
([units and conventions](docs/explanation/collisions.md#maxwellian-coefficients-in-cartesian-velocity)).

### Equilibria and fields

- **VMEC** `wout` files (`Vmec`): stellarator-symmetric or not, with analytic
  derivatives and optional `mode_tolerance` truncation.
- **DESC** outputs and **GVEC** states: the `wout` key and `Vmec` read them too
  ([DESC case](examples/input_files/trace_alphas_desc.toml),
  [GVEC case](examples/input_files/trace_alphas_gvec.toml)).
- **M3D-C1** outputs (`essos.m3dc1`,
  [guide](docs/howto/m3dc1.md),
  [example](examples/particle_tracing/trace_particles_m3dc1.py)).
- **Boozer** spectra (`BoozerField.from_booz_xform`), with the radial covariant
  component `K` at finite beta.
- **Coils** (`BiotSavart`), MGRID files (export and load), near-axis
  expansions, and `CombinedField` to trace a sum of fields as one.
- **Point dipoles** (`PointDipoleField`): Cartesian fields with differentiable
  vector moments. The [field-line example](examples/fieldline_tracing/trace_fieldlines_point_dipoles.py)
  combines two dipoles with the Landreman-Paul QA coils.
- **Tabulated fields** (`InterpolatedField`): any Cartesian field on a
  cylindrical grid with a tricubic spline, under `jit` and `grad`; faster than
  Biot-Savart for long traces on a CPU
  ([`trace_particles_interpolated_dipoles.py`](examples/particle_tracing/trace_particles_interpolated_dipoles.py)).
- **Winding surfaces** (`essos.current_potential`): the REGCOIL problem,
  minimizing `f_B + lambda f_K` for a single-valued current potential. On the QA
  reactor-scale case it agrees with QUADCOIL to 1e-6 in `f_B` and 1e-8 in
  `f_K`, and with REGCOIL to 6e-3 in `f_B` and 8e-5 in `f_K` at 32 x 32 points
  per field period (7e-4 and 6e-6 at 48 x 48). The
  [comparison](examples/comparisons_regcoil_quadcoil/current_potential.py) runs
  all three codes, and
  [`winding_surface_opt.py`](examples/winding_surface_opt.py) optimizes the
  winding surface with a singular-value proxy of the dipole-to-plasma operator.
- **QFM surfaces** (`qfm_surface`): the surface of least normal field at fixed
  volume ([method](docs/explanation/coil-objectives.md#quadratic-flux-minimizing-surfaces),
  [case](examples/input_files/qfm_surface_coils.toml)).
- **Cyclotron layers** (`[cyclotron]`): where cold electron and ion resonances
  fall in an equilibrium ([guide](docs/command_line.rst#cyclotron-resonance-layers)).
- **MRX** (`MRXField`): field lines and guiding centres in a vacuum or relaxed
  [MRX](https://github.com/ToBlick/mrx) spline field, differentiable in the
  spline coefficients: `python examples/fieldline_tracing/trace_fieldlines_mrx.py`
  with its [TOML case](examples/fieldline_tracing/trace_fieldlines_mrx.toml)
  ([install and details](docs/explanation/fields.md#mrx)).

Two point dipoles next to the QA coils, from the field-line example above
(moments of 3.0 and 1.6 kA m² at R = 1.58 and 1.75 m), break up the
outer flux surfaces; the scattered points are field lines that no longer stay
on a surface:

![Poincare sections of the QA coils alone and with two point dipoles](docs/gallery/dipoles.webp)

`essos.fields.section_flux(field, vertices, phi, order=4)` integrates the
toroidal flux through a polygon on a toroidal section, differentiable in the
field and the vertices
([conventions and checks](docs/explanation/fields.md#flux-through-a-section)).

### VMEC MGRID fields

Run [`examples/simple_examples/mgrid_from_coils.py`](examples/simple_examples/mgrid_from_coils.py)
to export the included Landreman-Paul QA coils, load the file as a magnetic
field, and compare its interpolated field with direct Biot-Savart. It prints
the differences and saves a plot; the maximum difference at its four sample
points is about 0.2%. Accuracy depends on grid resolution and distance from
the coils, so compare in your region of interest before using a grid.

The cylindrical grid covers one field period in phi. The field repeats across
periods, and R and Z queries are clamped to the grid bounds, so set the bounds
to cover the region you intend to evaluate.

### Alpha-particle confinement

ESSOS is fast and agrees with SIMPLE, FIRM3D and SIMSOPT on the collisionless
alpha losses of the QA, ARIES-CS and W7-X equilibria. The
[validation page](docs/reference/validation.md) has the comparison, and
[`examples/cross_code_benchmark`](examples/cross_code_benchmark) runs it.
For 256 collisionless 3.5 MeV alphas from `s = 0.5` of the QA equilibrium, traced
for 10 ms, the lost share is 7.0% in ESSOS, 7.0% in SIMPLE, 7.4% in FIRM3D and
7.8% in SIMSOPT, each with a standard error of 1.6 to 1.7%. The SIMSOPT value is
from version 1.11.1 with a corrected edge-flux sign; the released version gives
8.6%. The validation page has both.

[`examples/comparisons_simsopt`](examples/comparisons_simsopt) compares coils,
surfaces, VMEC import, field lines, guiding-centre and full-orbit tracing, and
losses with SIMSOPT on the same inputs.

### ParaView files

`essos case.toml` writes ParaView files with `[output] vtk = true`. From Python:

```python
coils.to_vtk("coils")                                  # coils.vtu
surface.to_vtk("surface", field=BiotSavart(coils))     # surface.vts, with B_dot_n_over_B
tracing.to_vtk("orbits")                               # orbits.vtu
```

The picture at the top is the coils and boundary files of a command-line run,
read with pyvista ([`make_gallery.py`](docs/gallery/make_gallery.py), panel
`coils`).

### Differentiability

Fields, coil objectives and traces are JAX functions of their inputs, so
`jax.grad` gives exact derivatives with respect to coil degrees of freedom,
currents and initial conditions:

```python
import jax
import jax.numpy as jnp
from essos.coils import Coils
from essos.fields import BiotSavart

coils = Coils.from_json("ESSOS_biot_savart_LandremanPaulQA.json")

def B_on_axis(dofs):
    return jnp.linalg.norm(BiotSavart(coils.with_dofs(dofs)).B(jnp.array([1.0, 0.0, 0.0])))

print(B_on_axis(coils.dofs), jax.grad(B_on_axis)(coils.dofs).shape)
```

### Boundary optimization against alpha losses

`objective_functions.loss_particle_frozen_drift` is a differentiable proxy for
the loss of fusion alphas in a VMEC field. Guiding centres are traced for
5e-5 s without a gradient; the outward drift ds/dt is re-evaluated at the saved
states with the live field, so the gradient reaches the tables of
`Vmec.from_arrays` and, through them, the boundary of a
[VMEX](https://github.com/uwplasma/vmex) equilibrium. It is the gradient of the
drift at frozen orbits, not the derivative of the retraced loss.
[`optimize_alpha_loss_boundary.py`](examples/particle_tracing/optimize_alpha_loss_boundary.py)
uses it in a staged recipe at aspect ratio 6 and min iota >= 0.42, with no
quasisymmetry term: minimise the log of the effective ripple eps_eff^(3/2) at
s = 0.25, 0.5, 0.75, then the frozen-orbit drift on fresh alphas at every
iteration, then keep the iterate with the lowest loss on an independent alpha
sample. On six two- to four-period starts (2000 alphas born at s = 0.5, 3.5 MeV,
ARIES-CS size, two independent samples) the loss within 1e-3 s drops from
25-39 % to 5.5-13.9 %; each stage alone gives 12-25 %.

The gain is smaller at 1e-2 s (10-22 % lost), because orbits that leave late
fall outside a 5e-5 s window. Without the selection step one start ends at
20-22 % instead of 6.6-8.2 %, and three of the six final shapes have an
elongation of 5.7-6.5. The checks use one guiding-centre tracer, vacuum fields
and one birth surface. The example needs `pip install vmex neo-jax`
(neo-jax >= 1.2.0) and runs in minutes on a laptop CPU at its default sizes.

### CPUs, GPUs and several nodes

ESSOS asks JAX for one device per CPU core and shards particles over every CPU
core or GPU, and connection-length seeds over every GPU; normal-field losses split
the surface points over the devices in memory-bounded chunks.
`particle_batch_size` (`Tracing`, `trace_field_lines`) and `chunk_size`
(`connection_length`, `evaluate`, `PointDipoleField`) bound the memory of many
particles, seeds, points or dipoles. Under Slurm, each task traces its own share of the
particles
([`trace_particles_many_devices.sbatch`](examples/particle_tracing/trace_particles_many_devices.sbatch)).
Compiled traces are cached on disk. `python -m essos.doctor` prints the
machine, the installed stack, what ESSOS will use on it and a short self-test;
paste its output into a bug report.

The [GPU and HPC guide](docs/howto/run-on-gpu-and-hpc.md) covers runs on
several nodes.

## Performance and platforms

The defaults are meant to be the fast choice on each device; change them only
in these cases ([details](docs/getting_started.rst#cpu-gpu-and-multi-device-defaults)):

| Setting | Change it when |
|---|---|
| `ESSOS_CPU_DEVICES=1` | Sharing a node, or a small CPU coil loss with separation, distance, linking or force terms (one device can be slightly faster) |
| `JAX_PLATFORMS=cpu` | The GPU is busy, or a short trace (compilation dominates) |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | Several processes share one GPU |
| `ESSOS_SURFACE_CHUNK` | A large surface does not fit in memory |
| `ESSOS_XLA_CACHE=` | The filesystem is slow or small (empty disables the compile cache) |
| `progress=False` or `ESSOS_PROGRESS=0` | Batch runs |

### Fields on many points

`field.evaluate(points, chunk_size=1024)` maps `"B"`, `"AbsB"`, `"dB_by_dX"`
or another single-point method over a `(..., 3)` array of points, a chunk at a
time, so memory follows the chunk and not the number of points, also under
`grad`. For 48 coils of 256 segments the gradient needs about 1 GB with
`chunk_size=1024`; without chunks, 16,384 points need about 15 GB on an A100
([example and memory model](docs/explanation/biot-savart.md#fields-on-many-points)).

## Gallery

Every image and movie above comes from
[`docs/gallery/make_gallery.py`](docs/gallery/make_gallery.py), which reruns
each calculation: under two minutes per panel on a laptop CPU, about four for
the command-line trace. The wall panel needs VMEX and the coils panel pyvista. The
script imports the essos of its own tree.

```sh
python docs/gallery/make_gallery.py                           # every panel
GALLERY_PANEL=poincare python docs/gallery/make_gallery.py    # one panel
```

## Validation

Each row is a test in [`tests`](tests) against a closed form, a published
number or another code; the [validation page](docs/reference/validation.md)
lists them all.

| Quantity | Reference | Test |
|---|---|---|
| Biot-Savart field of a circular loop, and its derivatives | Elliptic-integral closed form | `test_fields.py` |
| Squared flux and its coil derivatives | SIMSOPT | `test_surface_integrals.py` |
| Coil force per unit length | Hoop force of a ring of finite conductor radius | `test_objective_functions.py` |
| Linking number | Integer Gauss linking number | `test_objective_functions.py` |
| Guiding-centre drift in a vacuum toroidal field | Analytic drift speed | `test_dynamics.py` |
| Boozer guiding-centre orbits at finite beta | SIMSOPT 1.10 `gc` and `gc_noK` | `test_boozer.py` |
| Bounce period of a trapped orbit | Pendulum period | `test_boozer.py` |
| Alpha slowing down on electrons | Spitzer time (Stix 1972) | `test_boozer.py` |
| Deflection rate and Coulomb logarithm | Rutherford pitch decay; NRL Formulary | `test_background_species.py` |
| Collisional drift and diffusion in (v_par, mu) | Divergence of the velocity-space tensor; zero flux for a Maxwellian | `test_collision_mu_drifts.py` |

## Citing

If ESSOS helps your work, cite the repository,
`https://github.com/uwplasma/ESSOS`, with the version you used
(`pip show essos`).

## Contributing

Issues and pull requests are welcome. Run the tests with `pytest` (add
`-m "not slow"` for the fast subset), build the documentation with
`sphinx-build -W docs docs/_build/html`, and include `python -m essos.doctor`
output in bug reports. MIT license, see [LICENSE](LICENSE).

Developed by the [UWPlasma](https://rogerio.physics.wisc.edu/) group at the
University of Wisconsin-Madison, with support from Simons Foundation grant
560651.
