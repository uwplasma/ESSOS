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

The clone also holds the examples and their input files. Python 3.10 or later.
Three features need an extra:

```sh
pip install '.[booz]'            # BOOZ_XFORM transform for essos.boozer
pip install '.[multiobjective]'  # MultiObjectiveOptimizer (optuna, plotly)
pip install '.[vmex]'            # examples that build VMEX equilibria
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
optional collisions; the alpha-loss comparison below uses it
([Boozer tracing](docs/howto/trace-alphas.md#boozer-coordinates)).

### Collisions

Monte Carlo pitch-angle scattering and slowing down on Maxwellian background
species with density and temperature profiles, with the NRL Coulomb logarithm
per species pair, for guiding centres, full orbits and Boozer tracing. The
`slowing_down_alphas.toml` case file traces alphas slowing down on electrons,
deuterium and tritium; the
[collision operator](docs/explanation/collisions.md) page gives the equations,
and [`examples/particle_tracing_collisions`](examples/particle_tracing_collisions)
the Python examples.

### Partially ionized plasmas and Cartesian electric fields

Species with `charge_array == 0` model neutral gases alongside charged-species
Coulomb scattering: `"Ar"` for tabulated elastic momentum-transfer cross sections
(electrons checked against Biagi's Magboltz set, $\mathrm{Ar^+}$ in Ar from Phelps 1991,
other ions on the $|Z|$-scaled Langevin polarization cross section), a constant cross
section in $\text{m}^2$, or an `(energy_eV, sigma_m2)` table interpolated with
`solvax.cubic_spline`. The `"H"`, `"H2"` and `"He"` tables are unverified
estimates. `FullOrbitCollisions` alternates Boris pushes with collision half
steps that rotate the velocity exactly for pitch-angle scattering (Nanbu 1997) and apply
an Ornstein-Uhlenbeck step for drag and energy diffusion, so a gyration keeps
its energy to round-off and electrons in Ar hold $\frac{3}{2} T$ over 100 collision
times at `timestep = 0.1/nu`. Ions and electrons relax to the gas temperature
at the rate $2 m M/(m+M)^2 \nu$, and the $\mathrm{Ar^+}$ reduced mobility at 15 Td is
$1.573 \pm 0.008~\mathrm{cm^2/(V\,s)}$, 3.5% above Ellis et al. (1976). Low-field
mobilities are good to a few percent, whereas at high $E/N$ resonant charge exchange
is a large-angle process whose drift velocities and distribution shapes are only
approximated by the Fokker-Planck operator. Only elastic collisions are modelled
(`Tracing` warns above 12 eV for Ar electrons). `ElectricField` accepts a differentiable
potential $\Phi(\mathbf{x})$ or vector $\mathbf{E}(\mathbf{x}, t)$ across guiding-centre
and full-orbit models (guiding centres follow the drift ordering without polarisation
drift), and `TimeDependentField` modulates fields in time with Faraday induction
$-\partial \mathbf{A}/\partial t$ on by default. Every model is non-relativistic and
warns above $\gamma - 1 = 0.02$.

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

### Equilibria and fields

<!-- Equilibria: DESC, GVEC and M3D-C1 readers are being added; this section lists them when they merge. -->

- **VMEC** `wout` files (`Vmec`): stellarator-symmetric or not, with analytic
  derivatives and optional `mode_tolerance` truncation.
- **Boozer** spectra (`BoozerField.from_booz_xform`), with the radial covariant
  component `K` at finite beta.
- **Coils** (`BiotSavart`), MGRID files (export and load), near-axis
  expansions, and `CombinedField` to trace a sum of fields as one.
- **Tabulated fields** (`InterpolatedField`): any Cartesian field on a
  cylindrical grid with a tricubic spline, under `jit` and `grad`; faster than
  Biot-Savart for long traces on a CPU
  ([`trace_particles_interpolated_dipoles.py`](examples/particle_tracing/trace_particles_interpolated_dipoles.py)).

### Alpha-particle confinement

<!-- Alpha-particle confinement: fusion-weighted births and an updated cross-code table are being added. -->

256 collisionless 3.5 MeV alphas per equilibrium, started at `s = 0.5` with
uniform Boozer angles and pitch, traced for 10 ms and lost at `s = 1`, in the
Landreman-Paul QA reactor-scale `wout`, the ARIES-CS `n3are` `wout`, and W7-X
scaled to the same minor radius (1.70 m) and volume-averaged `|B|` (5.86 T).
Apple M4, 8 CPU cores per code, compilation and set-up excluded; ± is the
binomial standard error. Run with
[`examples/cross_code_benchmark/benchmark.py`](examples/cross_code_benchmark/benchmark.py);
the [validation page](docs/reference/validation.md) has the full table with
DESC, the energy errors and the settings.

![Alpha losses against time in three equilibria](docs/cross_code_losses.png)

| Equilibrium | ESSOS `trace_boozer` | SIMPLE | FIRM3D | SIMSOPT |
|---|---|---|---|---|
| QA | 7.0 ± 1.6% in 19 s | 7.0 ± 1.6% in 17 s | 7.4 ± 1.6% in 48 s | 8.2 ± 1.7% in 17 s |
| ARIES-CS | 22.7 ± 2.6% in 36 s | 23.4 ± 2.6% in 24 s | 21.5 ± 2.6% in 146 s | 23.8 ± 2.7% in 64 s |
| W7-X | 25.8 ± 2.7% in 26 s | 27.3 ± 2.8% in 191 s | 27.0 ± 2.8% in 191 s | 28.9 ± 2.8% in 111 s |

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
core or GPU; normal-field losses split the surface points over the devices in
memory-bounded chunks. Under Slurm, each task traces its own share of the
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
