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
| Fast-ion power to electrons and ions | Critical-energy split (Stix 1972); zero exchange for a Maxwellian; closed balance in watts | `test_heating.py` |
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
volume-averaged `|B|` (5.86 T). Run with
`examples/cross_code_benchmark/benchmark.py` ({doc}`../howto/compare-with-other-codes`).

| Equilibrium | Code | Method | Lost | Same fate as SIMPLE and FIRM3D | max \|E/E0 - 1\| |
|---|---|---|---|---|---|
| QA | ESSOS `trace_boozer` | Dopri8, `dt = 2.1e-07 s` (default) | 7.0 ± 1.6% | 99.6% | 6e-07 |
|  | SIMPLE | symplectic, defaults | 7.0 ± 1.6% | - | not reported |
|  | FIRM3D | RK45, tol 1e-9, `gc_noK` | 7.4 ± 1.6% | - | 4e-05 |
|  | SIMSOPT 1.11.1 | RK45, tol 1e-9, `gc_noK` | 8.6 ± 1.8% | 85.4% | 4e-05 |
|  | SIMSOPT 1.11.1, VMEC flux sign | RK45, tol 1e-9, `gc_noK` | 7.8 ± 1.7% | 99.6% | 3e-05 |
| ARIES-CS | ESSOS `trace_boozer` | Dopri8, `dt = 1.0e-07 s` (default) | 23.0 ± 2.6% | 99.6% | 4e-06 |
|  | SIMPLE | symplectic, defaults | 23.4 ± 2.6% | - | not reported |
|  | FIRM3D | RK45, tol 1e-9, `gc_noK` | 21.5 ± 2.6% | - | 5e-03 |
|  | SIMSOPT 1.11.1 | RK45, tol 1e-9, `gc_noK` | 23.4 ± 2.6% | 92.5% | 2e-03 |
|  | SIMSOPT 1.11.1, VMEC flux sign | RK45, tol 1e-9, `gc_noK` | 22.3 ± 2.6% | 99.2% | 1e-04 |
| W7-X | ESSOS `trace_boozer` | Dopri8, `dt = 1.4e-07 s` (default) | 26.2 ± 2.7% | 96.7% | 7e-04 |
|  | SIMPLE | symplectic, defaults | 27.3 ± 2.8% | - | not reported |
|  | FIRM3D | RK45, tol 1e-9, `gc_noK` | 27.0 ± 2.8% | - | 3e-03 |
|  | SIMSOPT 1.11.1 | RK45, tol 1e-9, `gc_noK` | 28.5 ± 2.8% (one unfinished) | 98.8% | 1e-03 |
|  | SIMSOPT 1.11.1, VMEC flux sign | RK45, tol 1e-9, `gc_noK` | 27.7 ± 2.8% | 98.0% | 4e-04 |

The fate agreement is the share of particles lost or confined as in SIMPLE and
FIRM3D, over the particles on which those two agree. ESSOS, SIMSOPT and FIRM3D use the same 32x32
`booz_xform` spectrum (ESSOS keeps modes above its default `1e-6` of `B00` and,
above 48 modes, evaluates them from a table in the Boozer angles); SIMPLE reads
the `wout` directly. ± is the binomial standard error.

The ESSOS and SIMSOPT rows were run on 2026-12-26 and the SIMPLE and FIRM3D rows
on 2026-10-11, with the same births.

**Flux sign of the SIMSOPT rows.** For a `wout` with `signgs = -1`, as in all three
files, SIMSOPT 1.11.1 takes the edge flux with the opposite sign to VMEC, which
reverses the drifts. "VMEC flux sign" is the same version with that one line changed
as in SIMSOPT commit `8c11949a`. SIMSOPT commit `05258a65`, which contains the
change, gives the same 256 loss times in the QA equilibrium.

The lost share hardly depends on this sign, but the loss times do. The next table
compares each run with SIMPLE: births with the same fate, and births that SIMPLE
loses before 0.3 ms and the other code loses within 10% of SIMPLE's time.

| Equilibrium | Code | Same fate, of 256 | Early losses at the same time |
|---|---|---|---|
| QA | FIRM3D | 253 | 16 of 16 |
|  | ESSOS | 254 | 16 of 16 |
|  | SIMSOPT 1.11.1 | 218 | 0 of 16 |
|  | SIMSOPT 1.11.1, VMEC flux sign | 252 (at least 250) | 16 (at least 14) |
| ARIES-CS | FIRM3D | 239 | 10 of 15 |
|  | ESSOS | 247 | 11 of 15 |
|  | SIMSOPT 1.11.1 | 228 | 1 of 15 |
|  | SIMSOPT 1.11.1, VMEC flux sign | 247 (at least 236) | 11 (at least 8) |
| W7-X | FIRM3D | 245 | 14 of 29 |
|  | ESSOS | 241 | 22 of 29 |
|  | SIMSOPT 1.11.1 | 249 or 250 | 0 of 29 |
|  | SIMSOPT 1.11.1, VMEC flux sign | 243 (at least 242) | 22 (at least 12) |

The limits in brackets were set before the runs, at FIRM3D's counts minus 3 and
minus 2. In W7-X the fate count passes by one birth, and the released version has
more equal fates than the corrected one, so there only the loss times show the
sign. One W7-X birth did not finish with SIMSOPT 1.11.1. It counts as not lost in
the first table; the range in the second covers both outcomes.

