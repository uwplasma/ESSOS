# ESSOS

<p>
    <img src="https://img.shields.io/github/license/uwplasma/ESSOS?style=default&color=0080ff" alt="license">
    <img src="https://github.com/uwplasma/ESSOS/actions/workflows/build_test.yml/badge.svg" alt="Build Status">
    <img src="https://codecov.io/gh/uwplasma/ESSOS/branch/main/graph/badge.svg" alt="Coverage">
    <img src="https://readthedocs.org/projects/essos/badge/?version=latest" alt="Documentation">
</p>

Stellarator coil optimization and particle tracing in JAX, on CPU or GPU.
Coil objectives and adaptive tracing support automatic differentiation.

```sh
pip install essos
```

## What it does

- **Automatic differentiation.** `jax.grad` works through coil geometry,
  Biot-Savart fields and adaptive tracing.
- **Coil optimization.** Fit coils to a plasma boundary under length, curvature,
  separation, coil-surface-distance and force constraints, with L-BFGS-B,
  an augmented Lagrangian, multi-objective (Pareto) search, or stochastic
  optimization over Gaussian coil perturbations. Coils can also target a
  near-axis field, particle confinement, or a finite-beta boundary (VMEX, or
  the plasma field from [virtual_casing_jax](https://github.com/uwplasma/virtual_casing_jax)
  in [`optimize_coils_virtual_casing.py`](examples/coil_optimization/optimize_coils_virtual_casing.py)).
- **Particle tracing.** Guiding-centre and full-orbit (Boris and adaptive) models,
  with Monte Carlo collisions on charged (NRL Coulomb logarithm per species pair)
  and neutral (`"Ar"`, constant, or tabulated cross sections
  splined via [SOLVAX](https://github.com/uwplasma/SOLVAX)) background species,
  `ElectricField` potentials or vectors differentiable in reverse mode, and alpha-loss diagnostics.
- **Boozer-coordinate tracing.** Guiding-centre diagnostics from the Boozer
  `|B|` spectrum and flux functions `iota`, `G` and `I`, with fixed-step
  (RK4, Dopri5, Dopri8) or adaptive Dormand-Prince stepping and optional collisions.
- **Field-line tracing.** Adaptive, arclength and toroidal-angle models, with
  Poincare sections.
- **Fields.** Biot-Savart from coils, VMEC equilibria (stellarator-symmetric or
  not, analytic derivatives, optional `mode_tolerance` truncation), near-axis
  expansions, `CombinedField`, and `TimeDependentField` (waveform-modulated fields
  with optional Faraday induction `-dA/dt`).
- **Interpolated fields.** `InterpolatedField(source, R=..., Z=..., nr, nz, nphi, nfp)`
  tabulates any Cartesian field (coils, dipoles, MGRID, combined) on a
  cylindrical grid and evaluates `B`, `dB/dX` and guiding-centre terms from a
  tricubic spline; it saves to `.npz` or MGRID and works under `jit` and
  `grad`. Coils built with `stellsym=True` are tabulated on half a period;
  other sources only with an explicit `stellsym=True`. See [`trace_particles_interpolated_dipoles.py`](examples/particle_tracing/trace_particles_interpolated_dipoles.py).
  On a CPU, use it for long traces from coils: for 3.5 MeV alphas in a reactor-size QA
  (16 coils of 75 segments) a 32^3 table takes about 2 CPU-s to build and tracing
  on one CPU device costs about 180 ms per particle against 450 ms with Biot-Savart. The energy error
  stays near 1e-7 to 1e-6 on every grid and does not measure the interpolation
  error; trace again on a 1.5x finer grid and compare orbits instead (end
  points of order 1e-2, 1e-3 and 1e-4 m from Biot-Savart at 24^3, 32^3, 48^3).
  Stop lost orbits with `stopping_criteria=LevelsetStoppingCriterion(...)`;
  `boundary=` applies to Biot-Savart fields only. On a GPU (A4000) direct
  Biot-Savart was faster: 3.2 s against 5.7 s for 32 alphas. See
  [`trace_particles_coils_guidingcenter.py`](examples/particle_tracing/trace_particles_coils_guidingcenter.py).
- **VMEC MGRID.** Export coil fields and load MGRID files as JAX-compatible
  three-dimensional magnetic fields.
- **Surfaces.** Fourier-represented toroidal surfaces, from a VMEC `wout` or
  built directly.
- **Parallel by default.** ESSOS asks JAX for one device per CPU core and
  shards particles over every CPU core or GPU (`ESSOS_CPU_DEVICES` overrides
  the count; `devices=` picks). Normal-field losses evaluate the surface in
  memory-bounded chunks split over the devices (`ESSOS_SURFACE_CHUNK`). Compiled traces are cached on disk
  (`ESSOS_XLA_CACHE`, default `~/.cache/essos/xla`).
  `python -m essos.doctor` prints the machine, the installed stack, what ESSOS
  will use on it and a short self-test; paste its output into a bug report.
- **Checked against SIMSOPT.** [`examples/comparisons_simsopt`](examples/comparisons_simsopt)
  compares coils, surfaces, VMEC import, field lines, guiding-centre and
  full-orbit tracing, and losses with SIMSOPT on the same inputs. Alpha
  losses are also compared with SIMSOPT, FIRM3D and SIMPLE
  ([below](#comparison-with-other-codes)).

## Coil optimization

Fit coils to a VMEC boundary, trading normal-field error against coil length and
curvature. Losses compose with `+`; `L.grad` is the exact gradient and
`L.value_and_grad` returns both from one pass.

![Coils fitted to a QA boundary](docs/readme_coil_optimization.png)

```python
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.losses import custom_loss
from essos.surfaces import BdotN_over_B, SurfaceRZFourier
from scipy.optimize import minimize

surface = SurfaceRZFourier.from_wout_file("wout.nc", s=1, ntheta=30, nphi=30,
                                          range_torus="half period")
coils = Coils(curves=CreateEquallySpacedCurves(3, 3, 10.0, 5.6, n_segments=45,
                                               nfp=2, stellsym=True),
              currents=[1.0] * 3)

L = (custom_loss(lambda field, surface: abs(BdotN_over_B(surface, field)).sum(),
                 "field", surface=surface)
     + custom_loss(lambda field: (field.coils.length - 32.0).clip(0).mean(), "field")
     + custom_loss(lambda field: (field.coils.curvature - 0.1).clip(0).mean(), "field"))
L.dependencies = {"field": BiotSavart(coils)}

result = minimize(L.value_and_grad, L.starting_dofs, jac=True, method="L-BFGS-B", options={"maxfun": 400})
optimized = L.dofs_to_pytree(result.x)["field"].coils
```

More in [`examples/coil_optimization`](examples/coil_optimization).

## Field-line tracing

![Poincare section of a coil field](docs/readme_fieldlines.png)

```python
import jax.numpy as jnp
from essos.coils import Coils
from essos.dynamics import Tracing
from essos.fields import BiotSavart

field = BiotSavart(Coils.from_json("coils.json"))
R0 = jnp.linspace(1.21, 1.40, 8)
seeds = jnp.array([R0, jnp.zeros_like(R0), jnp.zeros_like(R0)]).T

tracing = Tracing(field=field, model="FieldLineAdaptative", initial_conditions=seeds,
                  maxtime=8000, times_to_trace=40000, atol=1e-8, rtol=1e-8)
tracing.poincare_plot(shifts=[0.0])
```

More in [`examples/fieldline_tracing`](examples/fieldline_tracing).

## VMEC MGRID fields

Run [`examples/simple_examples/mgrid_from_coils.py`](examples/simple_examples/mgrid_from_coils.py)
to export the included Landreman-Paul QA coils, load the file as a magnetic
field, and compare its interpolated field with direct Biot-Savart. It prints
the differences and saves a plot; the maximum difference at its four sample
points is about 0.2%. Accuracy depends on grid resolution and distance from
the coils, so compare in your region of interest before using a grid.

The cylindrical grid covers one field period in phi. The field repeats across
periods, and R and Z queries are clamped to the grid bounds, so set the bounds
to cover the region you intend to evaluate.

## Particle tracing

![Guiding-centre alpha orbits](docs/readme_particles.png)

```python
from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, ONE_EV
from essos.dynamics import Particles, Tracing

particles = Particles(initial_xyz=seeds, mass=ALPHA_PARTICLE_MASS,
                      charge=ALPHA_PARTICLE_CHARGE, energy=4000 * ONE_EV)
tracing = Tracing(field=field, model="GuidingCenterAdaptative", particles=particles,
                  maxtime=1e-4, times_to_trace=800, atol=1e-7, rtol=1e-7)
tracing.plot()
print(tracing.loss_fractions)
```

More in [`examples/particle_tracing`](examples/particle_tracing), including
full-orbit, collisional and electric-field variants.

### Lost, stopped and failed particles

A particle is lost when it reaches the boundary: signed distance `<= 0`, or
`s >= 1`. Its loss time (`lost_times`, `loss_times` in `trace_boozer`) is the
crossing time: the root-found event time when the orbit stops there, otherwise
a linear interpolation between the states on either side (saved states, or the
integration step in `trace_boozer`). It is `-1` for particles that were not
lost, including those stopped by another of the `stopping_criteria`
(`stopped` and `event_mask` tell them apart). An orbit with a non-finite state
or a solver failure is `failed`, with its time in `failure_times` (`inf`
otherwise; `failed_times` in `trace_boozer`, `-1` otherwise) and a loss time of
`NaN`. It is neither lost nor confined: as in SIMPLE, the loss fraction at each
time is taken over the orbits resolved at that time, and
`total_particles_unresolved` counts the failed orbits. An orbit that crossed the
boundary before failing is lost, at the crossing time, and not `failed`.

## Partially ionized plasmas and Cartesian electric fields

Species with `charge_array == 0` model neutral gases, alongside charged-species
Coulomb scattering: `"Ar"` for tabulated elastic momentum-transfer cross sections
(electrons: a table of unverified provenance checked against Biagi's set, Ar+ in Ar from Phelps 1991, other
ions on the Langevin polarization cross section), a constant cross section in
$\text{m}^2$, or an `(energy_eV, sigma_m2)` table interpolated with
`solvax.cubic_spline`. The `"H"`, `"H2"` and `"He"` tables are unverified
estimates. `FullOrbitCollisions` alternates Boris pushes with collision half
steps that rotate the velocity exactly for pitch-angle scattering and apply
an Ornstein-Uhlenbeck step for drag and energy diffusion, so a gyration keeps
its energy to round-off and electrons in Ar hold 3/2 T over 100 collision
times at `timestep = 0.1/nu`. Ions and electrons relax to the gas temperature
at the rate 2 m M/(m+M)^2 nu, and the Ar+ reduced mobility at 15 Td is
1.573 +- 0.008 cm^2/(V s), 3.5% above Ellis et al. (1976). The gas enters as a
Fokker-Planck operator that matches the momentum-transfer rate: low-field
mobilities are good to a few percent, but resonant charge exchange is a
large-angle process, so at high E/N drift velocities can be off by 10-30% and
distribution shapes and diffusion coefficients are not reliable. The Ar electron
table is checked from 0.01 to 12 eV (within 6% of Biagi's set, 20% at the
0.2-0.3 eV Ramsauer minimum; `Tracing` warns outside that range), and only
elastic collisions are modelled, so electrons above a few eV are not physical. `ElectricField` accepts a differentiable potential `Phi(x)` or vector
`E(x, t)` in the guiding-centre, adaptive full-orbit, Boris and collisional
full-orbit models; traces differentiate in reverse mode (`jax.grad`), and in forward
mode only with `adjoint=diffrax.ForwardMode()`. The guiding-centre models use the drift ordering
(E x B / B^2 of order the thermal speed times rho/L): they have no polarisation
drift (m/qB^2) dE_perp/dt, which a full orbit shows when E changes on the
gyro-period scale. `TimeDependentField` modulates one or more fields in time and
adds the induced field `-dA/dt` of Faraday's law by default (the `gauge` argument is
checked at construction and not stored, so it is not carried through pytree flattening). Every model is
non-relativistic: gamma - 1 is 2e-3 for a 1 keV electron, 2% at 10 keV and
9.4e-4 for a 3.5 MeV alpha, and `Tracing` warns above 2%.

![Neutral Argon cross section and ion mobility saturation](docs/readme_neutral_collisions.png)

```python
from essos.background_species import BackgroundSpecies
from essos.electric_field import ElectricField
from essos.fields import TimeDependentField

species = BackgroundSpecies(
    3, jnp.array([ELECTRON_MASS / PROTON_MASS, 39.948, 39.948]),
    jnp.array([-1.0, 1.0, 0.0]), jnp.array([2e18, 2e18, 4e22]),
    jnp.array([2.0, 0.5, 0.1]), cross_sections=[None, None, "Ar"],
)
field = TimeDependentField([base_field], lambda t: jnp.array([1.0 + 0.2 * jnp.sin(2 * jnp.pi * 2e6 * t)]))
efield = ElectricField(potential=lambda x, ez: -ez * x[2], params=4000.0)
tracing = Tracing(field=field, electric_field=efield, particles=particles,
                  species=species, model="FullOrbitCollisions", maxtime=4e-7, timestep=4e-9)
```

See [`trace_particles_neutral_argon_efield.py`](examples/particle_tracing_collisions/trace_particles_neutral_argon_efield.py)
and regenerate the figure with `python docs/make_readme_figures.py neutral`.

## Tracing to the wall

Inside the last closed flux surface (LCFS), guiding centres move in VMEC
coordinates. An orbit that crosses the LCFS continues in Cartesian coordinates
in a field you supply for the outside (coils, an mgrid, or a VMEX
`VmecExtender`) until it strikes the wall or comes back in. Below, 3 keV
protons in a VMEX free-boundary equilibrium of the Landreman-Paul QA coils,
with a wall 3 cm outside the LCFS.

![Guiding centres traced through the LCFS to a wall](docs/readme_wall.png)

```python
vmec = vmex.essos_vmec_field(wout)                     # or Vmec("wout_*.nc")
outside = vmex.VmecExtender.from_wout(wout, external_field=coil_grid)
tracing = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles,
                  maxtime=4e-5, exterior_field=outside, wall=0.03)  # gap [m] or a surface
print(tracing.wall_hits.mean(), tracing.wall_positions[tracing.wall_hits])
```

The full script is
[`trace_particles_vmec_to_wall.py`](examples/particle_tracing/trace_particles_vmec_to_wall.py);
the figure comes from `python docs/make_readme_figures.py wall`.

## Boozer-coordinate tracing

Transform a VMEC equilibrium with [booz_xform_jax](https://github.com/uwplasma/booz_xform_jax),
then trace guiding centres in an axis-regular chart with optional Monte Carlo
collisions. `method="dopri8"` (default), `"dopri5"` or `"rk4"` take fixed
steps; `"adaptive"` (Dopri5) and `"adaptive8"` (Dopri8) control each
particle's step to `tolerance`. For an energy error near 1e-6, `"dopri5"`
costs 0.4-0.5x the CPU time of `"dopri8"` in QA and ARIES-CS. In W7-X
`"dopri8"` at the default step and `"dopri5"` at half of it cost the same and
both leave about 3e-4; use `"adaptive"` there.
This tracer provides forward diagnostics.

Install the transform extra with `pip install 'essos[booz]'`.

```python
import numpy as np
from netCDF4 import Dataset
from booz_xform_jax import Booz_xform
from essos.boozer import BoozerField, trace_boozer
from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, ONE_EV

booz = Booz_xform(verbose=0, mboz=32, nboz=32)
booz.read_wout("wout.nc", flux=False)
with Dataset("wout.nc") as wout:
    phi_edge = float(wout.variables["phi"][-1])  # boundary toroidal flux
field = BoozerField.from_booz_xform(booz, dpsi_ds=phi_edge / (2 * np.pi))

n = 1000
speed = np.sqrt(2 * 3.5e6 * ONE_EV / ALPHA_PARTICLE_MASS)
result = trace_boozer(field, s=np.full(n, 0.25), theta=np.random.uniform(0, 2*np.pi, n),
                      zeta=np.random.uniform(0, 2*np.pi, n), pitch=np.random.uniform(-1, 1, n),
                      speed=speed, mass=ALPHA_PARTICLE_MASS, charge=ALPHA_PARTICLE_CHARGE,
                      tmax=1e-2)      # species=BackgroundSpecies(...) adds collisions
print(result.lost.mean(), result.loss_fractions())
```

`BoozerField.from_booz_xform` runs the transform on all surfaces in one jitted pass; a `booz.run()` beforehand (the NumPy loop over surfaces) is accepted and takes about twice as long for the 100-surface ARIES-CS `wout`.

`dpsi_ds` is VMEC's signed boundary toroidal flux over `2 pi`; with `signgs=-1` (the default, VMEC's left-handed coordinates) the tracer uses `psi0 = -dpsi_ds`. A particle
is lost at `s = 1`; `result.loss_times` and `result.states` hold when and where.

Boozer tracing evaluates `|B| = sum [bc_mn(s) cos(m theta - n zeta) + bs_mn(s) sin(m theta - n zeta)]`
and its derivatives, together with the flux functions `G`, `I` and `iota`.
`from_booz_xform(..., with_K=True)` adds the radial covariant component `K` of
`B = G grad(zeta) + I grad(theta) + K grad(psi)` (White & Zakharov 2003), zero in vacuum and
0.5-2% of `G + iota I` at 4-5% beta. Over 80 microseconds, 3.5 MeV alphas in W7-X at 4.5% beta
stay within `s` of `2e-3` of the VMEC-coordinate tracer with `K` and `1.3e-2` without (medians).

## Comparison with other codes

256 collisionless 3.5 MeV alphas per equilibrium, started at `s = 0.5` with
uniform Boozer angles and pitch, traced for 10 ms and lost at `s = 1`, in the
Landreman-Paul QA reactor-scale `wout`, the ARIES-CS `n3are` `wout`, and the
W7-X standard configuration scaled to the same minor radius (1.70 m) and
volume-averaged `|B|` (5.86 T). Apple M4 (load about 3 from other processes), 8 CPU
cores per code; compilation and field set-up excluded. DESC traces the first 32
alphas only, on `VMECIO.load(wout, L=24, M=8, N=8)` with the half-mesh lambda fix of
PlasmaControl/DESC#2352, and its times were taken with other DESC runs sharing the
machine. Run with
[`examples/cross_code_benchmark/benchmark.py`](examples/cross_code_benchmark/benchmark.py).

![Alpha losses against time in three equilibria](docs/cross_code_losses.png)

![Run time, energy error and fate agreement per code](docs/cross_code_bars.png)

| Equilibrium | Code | Method | Run time | Lost | Same fate as SIMPLE and FIRM3D | max \|E/E0 - 1\| |
|---|---|---|---|---|---|---|
| QA | ESSOS `trace_boozer` | Dopri8, `dt = 2.1e-07 s` (default) | 19 s | 7.0 ± 1.6% | 100.0% | 1e-05 |
|  | SIMPLE | symplectic, defaults | 17 s | 7.0 ± 1.6% | - | not reported |
|  | FIRM3D | RK45, tol 1e-9, `gc_noK` | 48 s | 7.4 ± 1.6% | - | 4e-05 |
|  | SIMSOPT | RK45, tol 1e-9, `gc_noK` | 17 s | 8.2 ± 1.7% | 85.4% | 5e-05 |
|  | DESC | Tsit5, tol 1e-7, `L = 24, M = N = 8` | 3859 s | 6.2 ± 4.3% (32) | 100.0% | 2e-05 |
| ARIES-CS | ESSOS `trace_boozer` | Dopri8, `dt = 1.1e-07 s` (default) | 36 s | 22.7 ± 2.6% | 98.3% | 1e-05 |
|  | SIMPLE | symplectic, defaults | 24 s | 23.4 ± 2.6% | - | not reported |
|  | FIRM3D | RK45, tol 1e-9, `gc_noK` | 146 s | 21.5 ± 2.6% | - | 5e-03 |
|  | SIMSOPT | RK45, tol 1e-9, `gc_noK` | 64 s | 23.8 ± 2.7% | 93.7% | 1e-04 |
|  | DESC | Tsit5, tol 1e-7, `L = 24, M = N = 8` | 23150 s | 34.4 ± 8.4% (32) | 90.3% | 7e-05 |
| W7-X | ESSOS `trace_boozer` | Dopri8, `dt = 1.4e-07 s` (default) | 26 s | 25.8 ± 2.7% | 97.1% | 7e-04 |
|  | SIMPLE | symplectic, defaults | 191 s | 27.3 ± 2.8% | - | not reported |
|  | FIRM3D | RK45, tol 1e-9, `gc_noK` | 191 s | 27.0 ± 2.8% | - | 3e-03 |
|  | SIMSOPT | RK45, tol 1e-9, `gc_noK` | 111 s | 28.9 ± 2.8% | 99.6% | 1e-03 |
|  | DESC | Tsit5, tol 1e-7, `L = 24, M = N = 8` | 21807 s | 40.6 ± 8.7% (32) | 89.7% | 2e-04 |

The fate agreement is the share of particles lost or confined as in SIMPLE and
FIRM3D, over the particles on which those two agree. The bar plot scales DESC's
time from 32 to 256 particles. ESSOS, SIMSOPT and FIRM3D use the same 32x32
`booz_xform` spectrum (ESSOS keeps modes above its default `1e-6` of `B00` and,
above 48 modes, evaluates them from a table in the Boozer angles); SIMPLE reads
the `wout` directly and DESC fits it. ± is the binomial standard error.

## Tracing notes

- **VMEC magnetic axis.** VMEC guiding centres are integrated in
  `sqrt(s) (cos theta, sin theta)`, which is regular on the axis, so orbits
  cross it; trajectories are returned in `(s, theta, phi, ...)` with `theta`
  in `[0, 2 pi)`.
- **LCFS and wall.** A VMEC guiding-centre trace stops at the exact LCFS
  crossing (`tracing.lcfs_times`, `lcfs_positions`, `lcfs_energies`), found by
  root finding. Pass `exterior_field=` (ESSOS coils, a VMEX `VmecExtender` or
  `MgridField`, or any batched `xyz -> B`) and `wall=` (a `SurfaceClassifier`
  or a signed-distance callable, positive inside) to follow the orbit outside
  in Cartesian coordinates until it strikes the wall (`wall_times`,
  `wall_positions`, `wall_energies`) or comes back inside, where it returns to
  flux coordinates (`returns`). `tracing.status` gives each outcome
  (`essos.dynamics.VMEC_STATUS`); `trajectories_xyz` and `region` hold the
  whole orbit. A non-finite step ends that orbit as `failed`, with its time.
  Loss fractions use the exact wall, or LCFS, times. Collisions are switched
  off outside the LCFS. Supplying `condition` replaces these events; it is
  evaluated on `(s, theta, phi, ...)`. See
  [`examples/particle_tracing/trace_particles_vmec_to_wall.py`](examples/particle_tracing/trace_particles_vmec_to_wall.py).
- **Stopping coil-field traces.** Pass `stopping_criteria=LevelsetStoppingCriterion(...)`
  to end Cartesian traces once they leave a prescribed distance from a surface,
  and read the per-line mask from `tracing.boundary_hits`.
- **Step budget and tolerances.** `max_steps` (default `1_000_000`) bounds every Diffrax solve,
  so a trace that cannot finish returns instead of running unbounded; an adaptive orbit that reaches it is `failed`.
  Adaptive models default to `rtol=1e-8` and `atol=rtol`, each a scalar or one value per state component (scalars for VMEC guiding centres); fixed-step models to `timestep=1e-8`.
- **Progress bars** are on by default; pass `progress=False` (or set `ESSOS_PROGRESS=0`) for batch runs.
  With `particle_batch_size=n` particles are traced `n` at a time and the bar
  counts completed particles (batches are bypassed under `jax.jit`/`grad`).
- **Model choice.** `FieldLineArclength` traces a fixed physical length so
  rescaling `B` does not change the run; `FieldLineToroidal` sets coverage
  directly in toroidal angle for flux-coordinate fields.

## Optional extras

`pip install essos` installs the core. Three features need an extra:

```sh
pip install 'essos[booz]'            # BOOZ_XFORM transform for essos.boozer
pip install 'essos[multiobjective]'  # MultiObjectiveOptimizer (optuna, plotly)
pip install 'essos[vmex]'            # examples that build VMEX equilibria
```

Importing `essos.multiobjectiveoptimizer` without its extra raises an
`ImportError` with this command.

## Optional: near-axis fields

Near-axis expansions need [pyQSC_JAX](https://github.com/uwplasma/pyQSC_JAX),
which is not on PyPI and therefore cannot be a declared dependency:

```sh
pip install git+https://github.com/uwplasma/pyQSC_JAX.git
```

Everything else works without it; the near-axis entry points raise with this
command if it is missing.

## Examples

| Folder | Contents |
|---|---|
| [`coil_optimization`](examples/coil_optimization) | VMEC and near-axis targets, augmented Lagrangian, stochastic, multi-objective, particle confinement, finite beta |
| [`fieldline_tracing`](examples/fieldline_tracing) | Coil and VMEC field lines, Poincare sections, connection length |
| [`particle_tracing`](examples/particle_tracing) | Guiding-centre and full-orbit tracing, classifiers, electric fields, Boozer vs VMEC |
| [`particle_tracing_collisions`](examples/particle_tracing_collisions) | Collisional tracing and velocity-distribution statistics |
| [`comparisons_simsopt`](examples/comparisons_simsopt) | Side-by-side runs with SIMSOPT |
| [`cross_code_benchmark`](examples/cross_code_benchmark) | Alpha losses against SIMSOPT, FIRM3D and SIMPLE |
| [`simple_examples`](examples/simple_examples) | Coils from near-axis or BOOZ_XFORM, perturbed coils, combined fields, MGRID |
| [`paper`](examples/paper) | Integrator, gradient and Poincare figures |

## Testing

```sh
pytest
```

## License

MIT, see [LICENSE](LICENSE).

## Acknowledgments

Developed by the [UWPlasma](https://rogerio.physics.wisc.edu/) group at the
University of Wisconsin-Madison, with support from Simons Foundation grant
560651.
