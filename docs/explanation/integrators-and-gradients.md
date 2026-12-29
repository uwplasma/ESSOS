# Integrators, tolerances and gradients

This page lists what `Tracing`, `trace_field_lines`, `connection_length` and
`trace_boozer` do by default, and how reverse- and forward-mode derivatives
pass through them. The source is `essos/dynamics.py` and `essos/boozer.py`.
All solvers come from Diffrax (Kidger 2021) except the Boozer tracer, which
uses the explicit Runge-Kutta steps of SOLVAX, and `FullOrbit_Boris`, which is
its own scan with checks at the saved times and no Diffrax step budget, failure
flag or events.

## Defaults of `Tracing`

| Quantity | Default | Notes |
|---|---|---|
| `rtol` | `1e-8` | scalar, or one entry per state component |
| `atol` | `rtol` | same units as the state component |
| `timestep` | `1e-8` | in the units of `maxtime` (s, or m/T, m or rad for field lines); first trial step of adaptive models, step of fixed-step models. With single collisions in a gas (`read_lxcat`, `electron_collisions`) the default is at most 0.15 / nu_max, with nu_max an estimate of the largest collision rate |
| `maxtime` | `1e-7` | |
| `max_steps` | `1_000_000` | adaptive solves that reach it are `failed` |
| `solver` | `diffrax.Dopri8()` | used by every non-stochastic model, fixed or adaptive |
| `adjoint` | `diffrax.RecursiveCheckpointAdjoint()` | see below |
| `times_to_trace` | 100 | equally spaced saves, `t = 0` included |

An error is accepted when the Diffrax norm (the root mean square over the
state components, including the failure flag below) of
$e_i/(\mathrm{atol}_i + \mathrm{rtol}_i\max(|y_i|, |y_i^{\rm new}|))$ is below
one (strictly). The tolerance arrays must be scalars or have one entry per
state component; VMEC guiding centres take scalars only, because their chart
mixes $s$ and $\theta$.

**Step control by model.**

| Model | Solver | Step |
|---|---|---|
| `GuidingCenter`, `FullOrbit`, `FieldLine` | Dopri8 | constant, `timestep` |
| `FullOrbit_Boris` | Boris push | constant, at most `timestep`, shortened so a whole number of steps fits between saves |
| `GuidingCenterAdaptative`, `FullOrbitAdaptative`, `FieldLineAdaptative`, `FieldLineArclength`, `FieldLineToroidal` | Dopri8 | PID controller, $p = 0.4$, $i = 0.3$, $d = 0$ |
| `FullOrbitCollisions` | SPaRK | same PID controller, minimum step `timestep` |
| `GuidingCenterCollisionsMuAdaptative` | Dopri5 and collision kick | PID controller, $p = 0.4$, $i = 0.3$, $d = 0$, steps between `timestep` and $0.02/\nu$, clipped to land on the save times |

The other PID settings are Diffrax's (safety 0.9, step factor between 0.2 and
10). A step at the minimum is accepted whatever its error (`force_dtmin`), and
an orbit whose step falls below 8 machine epsilons of $t$ stops as a failure
instead of running to `max_steps`; this is what happens near a coil filament.
`GuidingCenter`, `FullOrbit` and `FieldLine`, away from the segmented VMEC path,
raise when they reach `max_steps`; the segmented VMEC path and the other models
report a failure instead. The stall test applies to every adaptive Diffrax
model and checks the next proposed step.

**Periodic angles.** For the toroidal and poloidal angles of flux-coordinate
states (the VMEC guiding-centre chart, `FieldLineToroidal`, VMEC field lines)
the relative tolerance is dropped and the absolute one becomes
$\mathrm{atol} + \mathrm{rtol}\cdot 1\,\mathrm{rad}$, so an angle that has wound
many times is not held to a tolerance that grows with the winding.

**Failure flag.** Each solve carries one extra state component. If the
right-hand side is not finite, it returns zero for the physical components and
rate one for the flag. The step is then accepted and the flag stops the solve.
Without this an adaptive controller rejects every non-finite step until
`max_steps`.

## Events and the step-halving test

Boundary crossings, walls and failures are Diffrax events. Their times are
refined by Newton's method (Optimistix) to

$$
|\delta t| < 10^{-8}\,t + 10^{-11},
$$

(`rtol = 1e-8`, `atol = 1e-11`, in the units of $t$: s, m or rad). These are
tolerances on the Newton iterate and residual, not a bound on the error of the
crossing time. Diffrax detects a crossing as a sign change
between two steps, so a shallow excursion through zero inside one step would be
missed. The adaptive controller therefore rejects and halves a step over which
an event function $g$ keeps its sign at both ends but changes by more than half
the smaller end value, $|g_1 - g_0| > \tfrac12\min(|g_0|, |g_1|)$. The test is
off once $\min(|g_0|, |g_1|) \le 10^{-10}$, in the units of $g$, which bounds
the halvings of an approach to a surface to about $\log_2(g/10^{-10})$.
VMEC guiding centres use $g = 1 - s$ as the surface function, so the test acts
in the units of the normalized flux. The test is wired only to the segmented VMEC
events (the LCFS and the exterior wall and re-entry depth), not to generic
adaptive events, and `GuidingCenterCollisionsMuAdaptative` omits the LCFS event
from its clipped controller. It compares end values, so an excursion with nearly
equal end values can still be missed.

## Field lines

`Tracing` with the field-line models uses the defaults above. `trace_field_lines`
sets, for an extent $E$ (toroidal turns times $2\pi$, or the arclength) and
`samples` points (default 1000):

- the model `FieldLineToroidal` (turns) or `FieldLineArclength` (length),
- `rtol = atol = tolerance`, default `1e-7`,
- `timestep = E / (samples - 1)`, the first trial step.

`connection_length` follows $\mathbf b$ forward and backward in arclength with
Dopri8 and a Diffrax `PIDController` at its default coefficients, with
`rtol = atol = tolerance` (default `1e-8`), a first step of `max_length / 1000`,
`max_steps = 100000` per direction, and a Newton root finder for the wall
crossing at the same tolerance. A line that exhausts the steps returns a `NaN`
length and `hit = False`.

## Boozer tracer

`trace_boozer` advances $(\sqrt s\cos\theta, \sqrt s\sin\theta, \zeta, v_\parallel)$
at fixed $\mu$, with the SOLVAX explicit Runge-Kutta pairs.

| `method` | Scheme | Step |
|---|---|---|
| `"dopri8"` (default) | Dormand-Prince order 8 | fixed |
| `"dopri5"` | Dormand-Prince order 5 | fixed |
| `"rk4"` | classical Runge-Kutta | fixed |
| `"adaptive"` | Dormand-Prince 5(4) | per particle, to `tolerance` |
| `"adaptive8"` | Dormand-Prince 8(7) | per particle, to `tolerance` |

The default `timestep` is $R_0/(2\,n_{fp}\,v)$ with $R_0 = |G|/|B|$ on the axis
and $v$ the speed, about 12 steps per field period at full speed. The step is
shortened so that a whole number of steps fits between the `n_save` saved times
(default 100, `t = 0` included).

The adaptive methods accept a step when
$\sqrt{\langle (e_i/(\mathrm{tol}\,w_i))^2\rangle} \le 1$ with `tolerance`
default `1e-8`, $w = (1, 1, 1, v_0)$ in the units of $\sqrt s$, $\zeta$ and
$v_\parallel$, and $v_0 = \sqrt{2e_0}$ the reference speed, updated after each
collision kick, and scale the next step by
$\mathrm{clip}(0.9\,\mathrm{err}^{-1/q}, 0.1, 5)$ with $q = 5$ or $8$. A
particle that rejects steps until its step falls below $10^{-12}$ of the
absolute time of the save it is approaching, or that exceeds $10^6$ attempts
before arriving, is `failed`.

With collisions the noise is a Brownian path on a fixed clock $t_j = j\,dt$,
where $dt$ is the fixed step, and each increment $j$ is drawn from
`fold_in(fold_in(PRNGKey(seed), marker_id), j)`. A marker's orbit does not
depend on the other markers or on batching, for a fixed ensemble and marker ids;
results on different devices can differ in the last bits. An adaptive step that crosses ticks ends on the
last one and takes one collision kick for them, from the summed
increments; a step shorter than one tick takes no kick. The step is also limited so that $\nu h \le 0.02$, with $\nu$ the
largest collision rate at the step start, so the cap is $\max(dt, 0.02/\nu)$ and
one tick can exceed it; this is
`MAX_COLLISIONAL_STEP`, because the weak error of the kick is of order
$\nu h$. A particle whose kinetic energy falls below `thermal_cutoff`
(default 1.5) times the temperature of background species 0 is thermalized
and stops. A particle is lost at $s \ge 1$ and the loss time is linear in $s$
over the crossing step.

## Stochastic models

| Model | Solver | Step | Noise dimension |
|---|---|---|---|
| `GuidingCenterCollisions` | collision split step | constant | 5 |
| `GuidingCenterCollisionsMuFixed` | collision split step | constant | 5 |
| `GuidingCenterCollisionsMuAdaptative` | collision split step, Dopri5 | adaptive, see above | 5 |
| `FullOrbitCollisions` | `SPaRK` | adaptive, see above | 6 |

The collision split step of the constant-step models is a Heun step of
the collisionless guiding-centre equations followed by a collision kick of the
speed and of the direction of the velocity (see [](collisions.md)). It keeps
$\mu \ge 0$, $|\xi| \le 1$ and $v \ge 0$ and stays finite near rest, and it has weak
order 1 and strong order 1/2. `GuidingCenterCollisionsMuIto` is another name for
`GuidingCenterCollisionsMuFixed`. The kick uses all five
components of the Brownian path. The position carries no noise of its own.
The adaptive guiding-centre model takes the same kick after an embedded Dopri5
step, which sets the step size (see [](collisions.md)).

With the speed and pitch noise $X_1 = g\,\partial_v$ and $X_2 = h\,\partial_\xi$, where
$g = v\sqrt{\nu_\parallel}$ and $h = \sqrt{(1 - \xi^2)\nu_D}$, the Lie bracket is
$[X_1, X_2] = g\,(\partial_v h)\,\partial_\xi$, which is nonzero. No other two-column factor of
the same diffusion tensor commutes either, in any coordinates. Two commuting columns
would make the metric $(\sigma\sigma^T)^{-1}$, in which they are orthonormal, flat.
In $(v, \xi)$ its Gaussian curvature is $K = g h\,\partial_v(g\,\partial_v h/h^2)$. $K$
does not depend on $\xi$ and is nonzero; it tends to $3\nu_\parallel/2$ for
$v \gg v_t$ and changes sign well below thermal speed
(`test_collision_noise_does_not_commute_in_any_two_column_factorization`). The curvature is
a property of the tensor, so the same holds for the $(v_\parallel, \mu)$ models.

For strong order 1 a Milstein step would need the extra term $[X_1, X_2]\,A_{12}$, with
$A_{12}$ the Levy area of the two Brownian motions over the step (Kloeden and
Platen 1992, sec. 10.3). None of the solvers here simulates it: the split step of
the constant-step models uses only the increments, and Diffrax's solvers leave it
out. The Brownian
tree below carries space-time and space-time-time Levy areas, which are
integrals of each component against time, not $A_{12}$. Schemes that use only the
Brownian increments are in general limited to strong order 1/2 for such noise
(Clark and Cameron 1980). This is why the split step and `SPaRK` both have
strong order 1/2, and switching solver does not help. Ensemble quantities (distributions, loss fractions and
gradients of means) need only the weak order. Pathwise quantities (one
marker's orbit for a fixed seed, or the gradient of a single orbit) converge
as $\Delta t^{1/2}$; check them by halving `timestep`.

The solver of each stochastic model is set
by the model; `solver=` does not apply to them, except that
`GuidingCenterCollisionsMuAdaptative` given `solver=diffrax.SPaRK()` (or another
Diffrax SDE solver) integrates the Stratonovich equations with it, with the
noise-induced drift in the drift term. The noise is a Diffrax
`VirtualBrownianTree` on $[0, t_{\max}]$ with tolerance $\tfrac12$`timestep`
and space-time-time Levy area, built from one key per particle
(`particles.random_keys`). Results therefore do not depend on batching or on
the number of devices. The Diffrax floor is 0.7.0, for the library and the
case-file command line alike.

## Gradients

`Tracing` is differentiable with respect to the launch states and the
parameters of the fields.

- **Reverse mode** (`jax.grad`) is the default, through Diffrax's
  `RecursiveCheckpointAdjoint`, which recomputes the forward solve in
  checkpointed segments instead of storing every step.
- **Forward mode** (`jax.jvp`, `jax.jacfwd`) needs `adjoint=diffrax.ForwardMode()`,
  because the checkpointed adjoint does not support it.
- **Event times** differentiate by the implicit function theorem. The
  derivative is that of the orbit's own sequence of segments: where a
  small change adds or removes a crossing or a re-entry, the result jumps.
- **Non-finite cotangents** are set to zero. In reverse mode the exterior
  guiding-centre field of an orbit traced outside the LCFS is wrapped so that
  where its value is not finite the cotangent is masked to zero, and any
  non-finite component of the pulled-back cotangent is replaced by zero. A
  failed orbit then contributes exactly zero instead of `NaN`. In forward mode
  there is no such wrapper. This wrapper is local to the exterior field, so a
  loss that uses a save from before a failure is not forced to zero gradient.
- The reverse-mode and forward-mode statements above apply to the Diffrax
  paths. Boris differentiates through its scans, and the event derivative
  assumes a simple smooth root on a fixed branch of the segment logic.
- `alpha_loss_objective` is differentiable in the loss times, and the event
  times of `Tracing.lost_times` and `lcfs_times` carry gradients with respect to
  the field. The gradient is sparse and piecewise (only lost particles
  contribute) and jumps where the set of losses changes. `trace_boozer` returns
  NumPy loss times, which carry no gradient.

## References

- P. Kidger, On Neural Differential Equations, PhD thesis, University of Oxford (2021). Diffrax: https://github.com/patrick-kidger/diffrax.
- J. M. C. Clark and R. J. Cameron, The maximum rate of convergence of discrete approximations for stochastic differential equations, in Stochastic Differential Systems Filtering and Control, Lecture Notes in Control and Information Sciences 25, 162-171 (Springer, 1980). https://doi.org/10.1007/BFb0004007
- P. E. Kloeden and E. Platen, Numerical Solution of Stochastic Differential Equations (Springer, 1992).
