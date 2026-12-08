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

## Install

```sh
git clone https://github.com/uwplasma/ESSOS.git && cd ESSOS
pip install .
python -m essos.doctor     # machine, installed stack, devices and a short self-test
```

The clone also holds the examples and their input files. Python 3.10 or later;
the full-orbit collision model needs 3.11. Four features need an extra:

```sh
pip install '.[booz]'            # BOOZ_XFORM transform for essos.boozer
pip install '.[multiobjective]'  # MultiObjectiveOptimizer (optuna, plotly)
pip install '.[vmex]'            # examples that build VMEX equilibria
pip install '.[ash]'             # SOLVAX, for essos.ash helium residence
```

Near-axis fields need [pyQSC_JAX](https://github.com/uwplasma/pyQSC_JAX), which
is not on PyPI: `pip install git+https://github.com/uwplasma/pyQSC_JAX.git`. The
near-axis entry points raise with this command if it is missing.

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

![Radial position and top view of the alpha orbits written by essos alphas.toml](docs/readme_cli_alphas.webp)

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

![Optimized coils over the boundary coloured by B.n/|B|](docs/readme_cli_coils.webp)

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
boundary trading the normal field against length and curvature:

![Coils optimized for a QA boundary](docs/readme_coil_optimization.png)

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
`FieldLineArclength`, `FieldLineToroidal`) in any ESSOS field, with Diffrax.
Particles are lost at the boundary of a VMEC equilibrium, at a surface, or at a
wall outside the plasma; failed orbits are counted apart
([loss semantics](docs/explanation/losses.md)).

![Poincare section of a coil field](docs/readme_fieldlines.png)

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

![Guiding-centre alpha orbits](docs/readme_particles.png)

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

Guiding centres in a VMEC field cross the LCFS and continue in a field you
supply for the outside (coils, an mgrid, or a VMEX `VmecExtender`) until they
strike a wall or come back
([`trace_particles_vmec_to_wall.py`](examples/particle_tracing/trace_particles_vmec_to_wall.py)):

![Guiding centres traced through the LCFS to a wall](docs/readme_wall.png)

`essos.boozer.trace_boozer` traces guiding centres in Boozer coordinates from a
`booz_xform` spectrum, with fixed-step or adaptive Dormand-Prince stepping and
optional collisions
([Boozer tracing](docs/howto/trace-alphas.md#boozer-coordinates)).

### Thermal-helium residence

Install `pip install 'essos[ash]'` and enable JAX float64. `essos.ash` solves
`Gamma=-D*dn/dr+V*n` with supplied transport, geometry, source and boundary data.
The forward/backward equations are `K n = M S` and `K.T T = M c`;
`(M c).T n / sum(M S) = (M S).T T / sum(M S)` gives source-weighted occupation.
Cost `c=1` gives mean core residence; recycling and pumping need separate models.

Face arrays D [m²/s], V [m/s] and W=dV/dr [m²] have n+1 entries; cell volumes
[m³], source [m⁻³/s] and dimensionless cost have n entries. Use consistent
physical radial coordinates, positive D and a reflecting axis at r=0.
Positive finite `boundary_kappa_m_s` imposes `Gamma=kappa*n`, including half-cell
resistance; +infinity absorbs. Shape errors raise `ValueError`; invalid values
or failed discrete checks give `valid=False` and NaN outputs.
`check_helium_residence` raises outside JIT. These checks do not establish mesh
convergence or kinetic validity; gradients include only supplied dependencies.

Run the [example](examples/particle_tracing/helium_ash_removal.py) as is for the
manufactured cylinder, or set `COEFFICIENTS` and `WOUT` at its top to a response
bundle and its wout file ([deck](examples/particle_tracing/helium_ash_removal.toml)).
Its loader documents the required coefficient/provenance bundle and checks the
WOUT hash and modeled radius; the provider must qualify volumes and transport.

`trace_response` fits matched gradient/flux probes; `convection_from_marker_drift`
converts marker drift away from the axis. `restricted_residence` estimates
`E[min(T,H)]`, using +infinity for survivors and rejecting numerical failures.
Its uncertainty assumes independent markers with fixed weights; it omits the
unobserved tail and correlated-marker uncertainty.

### Collisions

Monte Carlo pitch-angle scattering and slowing down on Maxwellian background
species with density and temperature profiles, with the NRL Coulomb logarithm
per species pair, for guiding centres, full orbits and Boozer tracing. The
`slowing_down_alphas.toml` case file traces alphas slowing down on electrons,
deuterium and tritium; the
[collision operator](docs/explanation/collisions.md) page gives the equations,
and [`examples/particle_tracing_collisions`](examples/particle_tracing_collisions)
the Python examples.

`essos.collisions.maxwellian_cartesian_coefficients` returns Maxwellian
test-particle Ito drift, diffusion and symmetric noise. Use SI units, eV
temperatures and positive pair Coulomb logs (values or differentiable functions
of speed squared). See its docstring for shapes, units and conventions.

For returned `coeff`, use `dV = coeff.ito_drift*dt + coeff.noise@dW`, where
`coeff.noise @ coeff.noise.T == 2*coeff.diffusion`, with a general-noise Ito
integrator. Add the Lorentz force separately. The prescribed bath excludes
field-particle response and the guiding-center coordinate transformation.

### Equilibria and fields

- **VMEC** `wout` files (`Vmec`): stellarator-symmetric or not, with analytic
  derivatives and optional `mode_tolerance` truncation.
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
- **MRX** (`MRXField`): trace field lines and guiding centers in a vacuum or
  relaxed spline field. JAX can differentiate evaluations with respect to the
  spline coefficients. Install [MRX](https://github.com/ToBlick/mrx) with
  `pip install git+https://github.com/ToBlick/mrx.git`, then run
  `python examples/fieldline_tracing/trace_fieldlines_mrx.py`. Edit the [paired
  TOML case](examples/fieldline_tracing/trace_fieldlines_mrx.toml) to change
  the mesh or load a checkpoint with its original geometry.

For a resolved polygon on a fixed toroidal section,
`essos.fields.section_flux(field, vertices, phi, order=4)` integrates the
physical measure `B_phi dR dZ` using Cartesian `field.B`, without an extra
radius factor. Its derivatives include the field and polygon vertices.
`BiotSavart.A(xyz)` supplies the filament vector potential for independent
closed-loop Stokes checks. Counterclockwise vertices give positive planar
flux; the corresponding action for the `+e_phi` normal follows the clockwise
boundary in `(R,Z)`. These primitives require separate boundary, quadrature,
branch and transversality checks before use as a turnstile objective.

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

ESSOS, FIRM3D, SIMPLE, SIMSOPT and DESC trace the same 256 collisionless 3.5 MeV
alpha births per equilibrium, near `s = 0.5` with uniform Boozer angles and
pitch. Each run follows the particles for up to 10 ms and counts losses at
`s = 1`. The measurements use one A100 and 32 CPU cores per job and include
field setup and diagnostics. Each code uses its own integrator, field
representation and diagnostic sampling. SIMSOPT uses the corrected Boozer
flux sign, and SIMPLE uses its canonical-flux field (type 0) for the tokamak.

![Wall times for five codes on a circular tokamak and a QA stellarator. Timings are from repeat calls except for the first DESC tokamak call.](docs/readme_matched_benchmark.webp)

All five codes agree on all 256 circular-tokamak fates, including the same 13
losses. ESSOS takes 13.5 s on repeat. DESC takes 1,011 s on its first call and
its repeat times out. In the Landreman-Paul quasi-axisymmetric (QA) stellarator,
ESSOS takes 24.3 s on repeat, matches 252 of the 253 fates shared by SIMPLE and
FIRM3D, and reports a maximum relative energy error of 6.4 × 10⁻⁷.

Use the [matched benchmark driver](examples/cross_code_benchmark/matched.py)
to repeat the comparison and
[`docs/plot_matched_benchmark.py`](docs/plot_matched_benchmark.py) to redraw
the figure from the measurements recorded in it.
The [validation page](docs/reference/validation.md) also reports a CPU
comparison of alpha losses over time.

[`examples/comparisons_simsopt`](examples/comparisons_simsopt) compares coils,
surfaces, VMEC import, field lines, guiding-centre and full-orbit tracing, and
losses with SIMSOPT on the same inputs.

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

![Strong and weak scaling of tracing and of the coil objective on A100 GPUs](docs/readme_scaling.png)

On Perlmutter (4 A100 GPUs per node, one task per node) 16384 guiding centres trace 8.6 times faster on 16 GPUs than
on one, and the time stays flat to 2% from 1 to 16 GPUs at 4096 particles per GPU. Each point is a call of
[`docs/scaling.py`](docs/scaling.py), recorded in [`docs/scaling.jsonl`](docs/scaling.jsonl) with its commit.

## Performance and platforms

The defaults are meant to be the fast choice on each device; change them only
in these cases ([details](docs/getting_started.rst#cpu-gpu-and-multi-device-defaults)):

| Setting | Change it when |
|---|---|
| `ESSOS_CPU_DEVICES=1` | Sharing a node, or a CPU coil loss with separation, distance, linking or force terms (they repeat on every device) |
| `JAX_PLATFORMS=cpu` | The GPU is busy, or a short trace (compilation dominates) |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | Several processes share one GPU |
| `ESSOS_SURFACE_CHUNK` | A large surface does not fit in memory |
| `ESSOS_XLA_CACHE=` | The filesystem is slow or small (empty disables the compile cache) |
| `progress=False` or `ESSOS_PROGRESS=0` | Batch runs |

### Fields on many points

`field.evaluate(points)` maps a single-point method (`"B"`, `"AbsB"`,
`"dB_by_dX"`, ...) over a `(..., 3)` array of points. With `chunk_size` the
points are evaluated that many at a time and recomputed in reverse mode, so
memory follows the chunk instead of the number of points, also under `grad`:

```python
import jax, jax.numpy as jnp
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart

coils = Coils(CreateEquallySpacedCurves(n_curves=4, order=3, R=1.0, r=0.4, n_segments=128, nfp=3, stellsym=True),
              jnp.full(4, 1e5))
points = jax.random.uniform(jax.random.PRNGKey(0), (100_000, 3), minval=-0.2, maxval=0.2) + jnp.array([1.0, 0.0, 0.0])
loss = lambda dofs: jnp.sum(BiotSavart(coils.with_dofs(dofs)).evaluate(points, chunk_size=1024) ** 2)
value, gradient = jax.jit(jax.value_and_grad(loss))(coils.dofs)
```

The default, `chunk_size=None`, evaluates all points at once. The Biot-Savart
temporaries grow as chunk x coils x segments: the gradient takes up to about
90 bytes per point and coil quadrature point, so 48 coils of 256 segments
need about 1 GB with `chunk_size=1024` and 4 GB with 4096, at any number of
points. Without a chunk the same gradient at 16,384 points needs about 15 GB
on an A100 GPU and 9 to 11.5 GB on CPU host cores. On a GPU, chunks of 1024
to 4096 points cost up to about 12% more time than one batch.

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
