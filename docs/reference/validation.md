# Validation

Each test below compares ESSOS with a closed form, a published number or
another code on the same inputs. They run in the test suite (`pytest`; those
marked `slow` in the nightly job).

## Tests against references

| Quantity | Reference | Test |
|---|---|---|
| Biot-Savart field of a circular loop on and off the axis, its derivatives and sensitivities | Elliptic-integral closed form | `test_fields.py`, `test_gpu.py` |
| Length, curvature and axis field of a sampled circle | Exact central differences | `test_fields.py` |
| Squared flux and its coil derivatives | SIMSOPT, three definitions | `test_surface_integrals.py` |
| MGRID written from coils | SIMSOPT, when installed | `test_mgrid.py` |
| Coil force per unit length | Hoop force of a ring of finite conductor radius | `test_objective_functions.py` |
| Linking number | Integer Gauss linking number, also for coils closer than the quadrature spacing | `test_objective_functions.py` |
| Guiding-centre drift in a vacuum toroidal field | $v_d = m(v_\parallel^2 + v_\perp^2/2)/(qBR)$ | `test_dynamics.py` |
| Guiding-centre energy with an electric potential | $m v_\parallel^2/2 + \mu B + q\Phi$ conserved | `test_dynamics.py` |
| Loss fraction of gyro-orbits about a sphere | Geometric crossing condition | `test_dynamics.py` |
| Boozer guiding-centre orbits at finite beta, with and without $K$ | SIMSOPT 1.10 `gc` and `gc_noK` | `test_boozer.py` |
| Energy and toroidal canonical momentum in axisymmetry | Exact invariants | `test_boozer.py` |
| Bounce period of a trapped orbit | Pendulum period | `test_boozer.py` |
| Alpha slowing down on electrons | Spitzer time (Stix 1972) | `test_boozer.py` |
| Deflection rate | Rutherford pitch decay; decay of a Maxwellian flow | `test_background_species.py` |
| Coulomb logarithm | NRL Plasma Formulary (2019), per species pair | `test_background_species.py` |
| Collisional drift and diffusion in $(v_\parallel, \mu)$ | Velocity-space tensor and its divergence; zero flux for a Maxwellian | `test_collision_mu_drifts.py` |

The scripts in `examples/comparisons_simsopt` compare coils, surfaces, VMEC
import, field lines, guiding-centre and full-orbit tracing, and losses with
SIMSOPT; they are not run in the test suite.

## Alpha losses against other codes

256 collisionless 3.5 MeV alphas per equilibrium, started at `s = 0.5` with
uniform Boozer angles and pitch, traced for 10 ms and lost at `s = 1`, in the
Landreman-Paul QA reactor-scale `wout`, the ARIES-CS `n3are` `wout`, and the
W7-X standard configuration scaled to the same minor radius (1.70 m) and
volume-averaged `|B|` (5.86 T). Apple M4 (load about 3 from other processes), 8 CPU
cores per code; compilation and field set-up excluded. DESC traces the first 32
alphas only, on `VMECIO.load(wout, L=24, M=8, N=8)` with the half-mesh lambda fix of
PlasmaControl/DESC#2352, and its times were taken with other DESC runs sharing the
machine. Run with
`examples/cross_code_benchmark/benchmark.py` ({doc}`../howto/compare-with-other-codes`).

![Alpha losses against time in three equilibria](../cross_code_losses.png)

![Run time, energy error and fate agreement per code](../cross_code_bars.png)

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

