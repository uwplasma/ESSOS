# Orbit and field-line models

Every model is a right-hand side for Diffrax, selected by `Tracing(model=...)`,
except Boris (a fixed-step push) and the Boozer tracer (`essos.boozer`, its own
Runge-Kutta steppers). The source is `essos/dynamics.py` and `essos/boozer.py`.

## Guiding centre in Cartesian or VMEC coordinates

With $\mathbf b = \mathbf B/B$, curvature $\boldsymbol\kappa = \mathbf b\cdot\nabla\mathbf b$
and magnetic moment $\mu = m v_\perp^2/(2B)$, ESSOS integrates

$$
\mathbf B^* = \mathbf B + \frac{m v_\parallel}{q}\nabla\times\mathbf b, \qquad
\mathbf F = \mu\nabla B + m v_\parallel^2\boldsymbol\kappa - q\mathbf E,
$$

$$
\dot{\mathbf X} = v_\parallel\mathbf b + \frac{\mathbf B\times\mathbf F}{q\,\mathbf B\cdot\mathbf B^*}, \qquad
m\dot v_\parallel = -\frac{B\,\mathbf B^*\cdot\mathbf F}{\mathbf B\cdot\mathbf B^*}.
$$

The drifts are grad-B, curvature and E x B. These are the equations of Cary
and Brizard (2009) with the parallel streaming written as $v_\parallel\mathbf b$
instead of $v_\parallel\mathbf B^*/B^*_\parallel$ and the curvature drift
carried by $\mathbf F$; they agree to first order in the gyroradius, and
$\mathbf B\cdot\mathbf B^* = B B^*_\parallel$. The phase-space Jacobian is
$B^*_\parallel$, times the spatial Jacobian in a curvilinear chart. In a VMEC field the same equations are written
with covariant and contravariant components and the Jacobian $\sqrt g$ of
$(s, \theta, \phi)$.

Two state vectors are used:

- `GuidingCenter`, `GuidingCenterAdaptative`: $(\mathbf X, v_\parallel)$ at fixed
  kinetic energy $E$, with $\mu = (E - m v_\parallel^2/2)/B$. Valid without an
  electric field.
- `GuidingCenterMu` (chosen automatically with an electric field):
  $(\mathbf X, v_\parallel, \mu)$ with $\mu$ constant, which conserves
  $m v_\parallel^2/2 + \mu B + q\Phi$.

In a VMEC field the radial and poloidal coordinates are integrated as
$\sqrt s(\cos\theta, \sin\theta)$, which is regular on the magnetic axis, so
orbits cross it. The guiding-centre test in a vacuum toroidal field checks the
drift speed $v_d = m(v_\parallel^2 + v_\perp^2/2)/(qBR)$ (Chen 2016, eqs. 2.24
and 2.52) to the integrator tolerance.

## Guiding centre in Boozer coordinates

`trace_boozer` uses Boozer angles $(\theta, \zeta)$, $\psi = \psi_0 s$, the
field strength $B(s, \theta, \zeta)$ from its Fourier spectrum, and the flux
functions $G(\psi)$, $I(\psi)$ and $\iota(\psi)$, with
$\mathbf B = G\nabla\zeta + I\nabla\theta + K\nabla\psi$ (White 2014;
White and Zakharov 2003 for $K$). With $f = m(v_\parallel^2/B + \mu)$ and
$\mu = v_\perp^2/(2B)$,

$$
C = -q\iota + \frac{m v_\parallel G'}{B}, \qquad
F = q + \frac{m v_\parallel I'}{B}, \qquad
D = FG - CI,
$$

$$
\dot\psi = \frac{f}{D}\left(I\partial_\zeta B - G\partial_\theta B\right), \qquad
\dot\theta = \frac{G f\,\partial_\psi B - C v_\parallel B}{D}, \qquad
\dot\zeta = \frac{F v_\parallel B - I f\,\partial_\psi B}{D},
$$

$$
\dot v_\parallel = \frac{\mu B}{D}\left(C\partial_\theta B - F\partial_\zeta B\right),
$$

where primes are $\psi$ derivatives. With `with_K=True`,
$C \to C - m v_\parallel\partial_\zeta K/B$, $F \to F - m v_\parallel\partial_\theta K/B$
and the $\theta$, $\zeta$ numerators gain $\mp K f\partial_{\zeta,\theta} B$; the
$\partial_\psi K$ terms cancel. As in the VMEC tracer, $(\sqrt s\cos\theta, \sqrt s\sin\theta)$
replaces $(s, \theta)$ so that the axis is regular. The tests check conservation
of energy and of the toroidal canonical momentum in axisymmetry, the bounce
period of a trapped orbit against the pendulum period.

## Full orbit

`FullOrbit` and `FullOrbitAdaptative` integrate the Lorentz force

$$
\dot{\mathbf x} = \mathbf v, \qquad m\dot{\mathbf v} = q\,\mathbf v\times\mathbf B(\mathbf x)
$$

with Diffrax at a fixed or an adaptive step. `FullOrbit_Boris` uses the Boris
(1970) rotation, which conserves the kinetic energy exactly in a static
magnetic field: with $\mathbf t = (q/m)\mathbf B\,\Delta t/2$ and
$\mathbf s = 2\mathbf t/(1 + t^2)$,

$$
\mathbf v' = \mathbf v + \mathbf v\times\mathbf t, \qquad
\mathbf v^+ = \mathbf v + \mathbf v'\times\mathbf s, \qquad
\mathbf x^+ = \mathbf x + \mathbf v^+\Delta t,
$$

with $\Delta t$ adjusted, never above `timestep`, so that the saves land on the
requested times. Particles given as guiding centres are placed on their gyro
orbit by `gc_to_fullorbit`, at the gyrophase `phase_angle_full_orbit`.

## Field lines

| Model | Equation | Parameter |
|---|---|---|
| `FieldLine`, `FieldLineAdaptative` | $d\mathbf x/dt = \mathbf B$ | $t$ in m/T |
| `FieldLineArclength` | $d\mathbf x/d\ell = \mathbf b$ | arclength in m for Cartesian fields; independent of the field scale |
| `FieldLineToroidal` | $d\mathbf x/d\phi = \mathbf B/B^\phi$ | toroidal angle, for flux-coordinate fields |

For a flux-coordinate field the model normalizes the contravariant components by their Euclidean norm, which is not the physical arclength, so use it with Cartesian fields. `trace_field_lines` picks the model from the extent you give, and
`connection_length` traces both ways to a wall.

## References

- J. P. Boris, Proc. Fourth Conf. Numerical Simulation of Plasmas (1970), 3-67.
- J. R. Cary and A. J. Brizard, Rev. Mod. Phys. 81, 693 (2009).
- F. F. Chen, Introduction to Plasma Physics and Controlled Fusion, 3rd ed. (Springer, 2016).
- R. B. White, The Theory of Toroidally Confined Plasmas, 3rd ed. (Imperial College Press, 2014).
- R. B. White and L. E. Zakharov, Phys. Plasmas 10, 573 (2003).
