# Prescribed shear-Alfven waves

ESSOS follows collisionless guiding centres in a static equilibrium with imposed, time-dependent shear-Alfven
potentials, in Boozer coordinates (`trace_boozer`) or in the native coordinates of a field such as VMEC (`Tracing`).
The wave is prescribed: it has no growth, saturation or response to the particles. The model is the reduced one of
Paul, Mynick and Bhattacharjee, J. Plasma Phys. 89, 905890515 (2023).

## Equations

The wave is $\delta\mathbf A=\alpha\mathbf B_0$ and a potential $\Phi$, so
$\delta\mathbf B=\nabla\times(\alpha\mathbf B_0)$ and
$\delta\mathbf E=-\nabla\Phi-\partial_t\alpha\,\mathbf B_0$, with $\alpha$ in m, $\Phi$ in V and frequencies in rad/s.
The Hamiltonian keeps the equilibrium magnitude,

$$
H=\tfrac12 Mv_\parallel^2+\mu B_0+q\Phi,\qquad \dot\mu=0,
$$

and with $\mathbf B^*=\mathbf B_0+\tfrac{Mv_\parallel}{q}\nabla\times\mathbf b_0+\delta\mathbf B$ and
$\mathbf E^*=\mathbf E_0+\delta\mathbf E-\tfrac{\mu}{q}\nabla B_0$,

$$
\dot{\mathbf R}=\frac{v_\parallel\mathbf B^*+\mathbf E^*\times\mathbf b_0}{\mathbf b_0\cdot\mathbf B^*},\qquad
\dot v_\parallel=\frac{q}{M}\frac{\mathbf B^*\cdot\mathbf E^*}{\mathbf b_0\cdot\mathbf B^*}.
$$

The corrections to the guiding-centre drift are magnetic flutter, inductive acceleration and the parallel force that
cancels the extra contraction of the curvature with $\delta\mathbf B$. Every Runge-Kutta stage uses its own time.
The kinetic energy changes by the work of the wave while $\mu$ stays constant, so a perturbed `Tracing` carries
$\mu$ in its state, as it does with an electric field. The native equations keep all covariant components of
$\mathbf B_0$, including the radial one of VMEC. The Boozer model has $\mathbf B_{\rm cov}=I\,d\theta+G\,d\zeta$
($K=0$) and refuses a field with $K$.

## Modes

`essos.perturbations.AnalyticalAlfvenMode` is

$$
\Phi=\hat\Phi f(s)\sin(m\theta_B-n\zeta_B+\omega t+\varphi),\qquad
\alpha=\frac{n-m\iota}{\omega(G+\iota I)}\Phi,
$$

which gives $\mathbf B_0\cdot\delta\mathbf E=0$; $n$ includes the field-period factor. By default $f=s^{m/2}$, smooth on
the axis, or a Gaussian in $s$ with `radial_center` and `radial_width`. `AlfvenSpectrum` adds modes.
`essos.perturbations.AnalyticalVmecAlfvenMode` is the same harmonic in VMEC angles, and
`MappedBoozerPerturbation` with `VmecBoozerMap` (built from `booz_xform_jax`, stellarator symmetry) evaluates a Boozer
wave in a VMEC trace with the chain rule of the map. Any other mode only implements `potentials(field, point, t)`.

`essos.perturbations.ComputedAlfvenMode` is a sum of harmonics with tabulated complex radial profiles, all with one
frequency, and $\alpha$ follows from the same relation for each harmonic. It reads a travelling eigenmode that
[ALFVEX](https://github.com/uwplasma/ALFVEX) wrote with `mode_record`:

```python
from essos.perturbations import ComputedAlfvenMode

wave = ComputedAlfvenMode.from_mode_record("modes.npz", amplitude=1e3, index=0)
```

For a nonaxisymmetric, stellarator-symmetric equilibrium with two field periods, both toroidal mode families are
self-conjugate. ALFVEX solves them as standing waves, which `mode_record` currently cannot export.

The amplitude is the peak of the largest harmonic of $\Phi$ on the tabulated surfaces, in volts. ALFVEX writes the phase $m\theta_B-n\zeta_B-\omega t$; the
reader takes harmonic $(-m,-n)$ with the conjugate profile, which is the same wave. Each profile divided by
its axis power of $\sqrt s$ is a cubic spline in $s$, zero at $s=1$; between surfaces it can exceed the tabulated peak. The file holds no equilibrium, so the traced field must be the one of the mode.

The radially uniform harmonic of the paper (`regularize_axis=False`) is singular on the axis for $m>0$. A trace stops
there at `axis_stop_s` (default $10^{-8}$) and reports the stop apart from LCFS exits and failures:
`axis_stop_times` in `BoozerTrace` and `Tracing`, with status 6. `loss_fractions(include_axis=True)` of a
`BoozerTrace` counts both, as the paper does. With a singular mode the Boozer trace and the slot pool end the orbit at the
first sign change of the cutoff criterion; a Diffrax trace root-finds it as an event. The stop also holds beside a
`condition` or `stopping_criteria` of `Tracing`; `stopped` then marks only the orbits that reached the user's criterion.

## Tracing with a wave

```python
from essos.perturbations import AnalyticalVmecAlfvenMode

wave = AnalyticalVmecAlfvenMode(3, 2, 9e5, 2e4, radial_center=0.4, radial_width=0.5)
tracing = Tracing(field=vmec, particles=particles, model="GuidingCenterAdaptative", perturbation=wave)
```

traces the guiding centres through the slot pool like any other VMEC trace. `energy()` is the kinetic energy.
`trace_boozer(..., perturbation=wave)` takes a `BoozerPerturbation`; its `energy_error` is `None` and
`kinetic_energy_change` is the diagnostic. `speed` may have one value per particle. A perturbation is differentiable
with respect to its amplitude and other array parameters.

From the command line, a `[perturbation]` table in a case file adds the wave to a `guiding_center` trace (VMEC angles)
or to `model = "boozer"` (Boozer angles); see {doc}`../command_line`. The decks
`examples/particle_tracing/alfven_perturbation_vmec.toml` and `alfven_perturbation_boozer.toml` run it.

## Verification

`tests/test_perturbations.py` and `tests/test_native_gc_perturbations.py` check the model against independent laws, on
analytic fields: $E_\parallel=0$; the rotating-frame invariant $H-(\omega/n)P_\zeta$ for one and two coupled
harmonics, with a control that shows it detects a missing inductive term; Liouville's theorem for the time-dependent
phase-space density; the exact trajectory in a uniform inductive field; the energy gain of a Landau-resonant particle
equal to the work of the parallel field; the work identity $dH/dt=q\,\mathbf v\cdot\mathbf E$ in a sheared nonorthogonal
chart; covariance under a change of coordinates; the map from VMEC to Boozer angles against `booz_xform_jax`; and
gradients with respect to the amplitude against finite differences. A wave of zero amplitude gives the unperturbed
trace.

## Alpha losses of Paul et al. (2023)

`examples/particle_tracing/paul_alfven_benchmark.py` sets up Table 2 of the paper: vacuum QA, $m=15$, $n=7$,
399000 rad/s, edge $m\hat\alpha/a=10^{-3}$, 3.52 MeV, 1 ms, in a Boozer background without QS-breaking harmonics and in
the full VMEC equilibrium (scaled to $a=1.7$ m, $B_{00}=5.86$ T), with markers weighted to uniform physical volume
and the stops at the cutoff counted as losses. It prints the loss fractions with their sampling intervals next to the
paper's. The paper used 5000 markers. The example uses the bundled QA equilibrium. Its sampling intervals
do not account for differences in the equilibrium or the orbit model. It needs `pip install "essos[booz]"`.
