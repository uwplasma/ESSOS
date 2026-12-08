# Coil objectives

Coils are closed curves $\boldsymbol\gamma_i(\theta)$, $\theta \in [0, 1)$, each
coordinate a Fourier series of order `order`, sampled at `n_segments` points,
with currents $I_i$. Base coils are repeated by the `nfp` rotations and, with
`stellsym=True`, the stellarator flip, so only base coils carry degrees of
freedom (`coils.dofs`, labelled by `coils.dof_names`). The terms below are in
`essos/surfaces.py` and `essos/objective_functions.py`; each is a JAX function
of the coils, so `jax.grad` differentiates any sum of them.

## Normal field

On a surface with unit normal $\mathbf n$, `BdotN_over_B` is
$\mathbf B\cdot\mathbf n/|\mathbf B|$ at every grid point. `loss_BdotN` sums its
absolute value over the grid, and `loss_BdotN_constraint` is
$\sqrt{\sum\max[(\mathbf B\cdot\mathbf n/|\mathbf B|)^2 - \epsilon,\,0]}$ with
$\epsilon = 10^{-6}$ by default, zero (with zero gradient) once every point meets it.

`SquaredFlux(surface, field, definition=...)` integrates over the whole torus,
with area element $dS$:

| `definition` | Value | Unit |
|---|---|---|
| `'quadratic flux'` | $\tfrac12\int(\mathbf B\cdot\mathbf n)^2\,dS$ | T$^2$ m$^2$ |
| `'local'` (default) | $\tfrac12\int(\mathbf B\cdot\mathbf n)^2/|\mathbf B|^2\,dS$ | m$^2$ |
| `'normalized'` | $\tfrac12\int(\mathbf B\cdot\mathbf n)^2\,dS \big/ \int|\mathbf B|^2\,dS$ | 1 |

The surface normal and area element are taken with respect to $\theta$ and
$\phi$ in radians, $dS = |\partial_\theta\mathbf x\times\partial_\phi\mathbf x|\,d\theta\,d\phi$.
An integral over the torus is then the mean of the integrand times the area
element over the grid, times $(2\pi)^2$. The `quadratic flux` and `local`
definitions carry that factor; in `normalized` it cancels in the ratio. A
duplicated closing column in $\theta$ is dropped. Over a full torus the same is
done in $\phi$. A half-period grid with `close=True` uses the trapezoid rule in
$\phi$, and one with `close=False` a midpoint rule; in both the field is assumed
stellarator symmetric, so the mean over a half period equals the mean over the
torus.

## Geometry

| Function | Penalty |
|---|---|
| `loss_coil_length(coils, L0)` | $\sum_i (L_i/L_0 - 1)^2$, off for $L_0 \le 0$ |
| `loss_coil_curvature(coils, k0)` | $\sum_i \langle\max(\kappa - k_0, 0)^2\,\lVert\boldsymbol\gamma_i'\rVert\rangle$ |
| `loss_coil_separation(coils, d)` | $\sum_{i<j}\langle\max(d - \lVert\boldsymbol\gamma_i - \boldsymbol\gamma_j\rVert, 0)^2\,\lVert\boldsymbol\gamma_i'\rVert\lVert\boldsymbol\gamma_j'\rVert\rangle$ over point pairs |
| `loss_coil_surface_distance(coils, surface, d)` | the same between base coils and surface points |
| `loss_linkingnumber(coils)` | $\sum_{i<j}\operatorname{round}\lvert\mathrm{Lk}_{ij}\rvert$, the Gauss linking number of each pair |

Angle brackets are means over the quadrature points. The base coils are the
only ones with degrees of freedom, and distances are preserved by the
symmetries, so the pair penalties are computed for pairs that contain a base
coil and weighted to give the sum over all pairs $i < j$. This is done in
`loss_coil_separation` and `loss_linkingnumber`; when $n_{fp}(1 + \text{stellsym}) \le 2$
every pair $i < j$ is used with weight 1. `loss_coil_surface_distance` has no such
weight: it sums over the base coils only, each against all points of the
surface it is given, so it is not the sum over all coils. The block arguments
bound memory for large coil sets.

Two further terms are `loss_arclength_variation`, the sum over coils of the
variance of $\lVert\boldsymbol\gamma'\rVert$ along the coil (m$^2$), and
`loss_mean_squared_curvature(coils, k0)`, $\tfrac12\sum_i\max(\langle\kappa^2\rangle_i - k_0,\,0)^2$ with
$\langle\kappa^2\rangle_i = \int\kappa^2d\ell/L_i$.

## Forces

`loss_lorentz_force_coils` integrates the penalty above a force threshold $F_0$.

$$
J = \frac1p\sum_i\frac{1}{L_i}\int\max\left(\left|\frac{d\mathbf F_i}{d\ell}\right| - F_0, 0\right)^p d\ell_i,
$$

independent of the quadrature resolution. The force per unit length includes
the self-force from the regularized self-field of a conductor of circular cross
section of radius $a$, with $\delta = a^2/\sqrt e$ (Hurwitz, Landreman and
Antonsen 2023), so `conductor_radius` is required; a rectangular cross section
has its own regularization. The tests check the hoop force of a ring.

## Particle objectives

`alpha_loss_objective(loss_times, tmax=0.1, tau=0.1, target=0.02, eps=1/25000)`
follows Landreman et al., Nucl. Fusion (2026), arXiv:2606.19523, Eqs. 8-9. A
particle lost at time $t_i \le t_{\max}$ removes the fraction $e^{-t_i/\tau}$ of its
birth energy, and

$$
L(t) = \frac1N\sum_{i:\,t_i\le t} e^{-t_i/\tau}.
$$

If $L$ reaches `target` at $t_M \le t_{\max}$ the value is $-\log_{10}t_M$.
Otherwise it is
$\log_{10}[L(t_{\max}) + \epsilon] - \log_{10}t_{\max} - \log_{10}(\text{target} + \epsilon)$,
which agrees with the first form at $L(t_{\max}) = \text{target}$. Confined
(`-1`) and failed (`NaN`) particles are not lost. A loss at $t = 0$ gives `inf`.
The loss times carry no gradient with respect to the field, so the objective is
for derivative-free optimization.

The `loss_particle_*` functions trace guiding centres (or full orbits, with
their guiding centres taken from the states) and penalize the drift off the
axis in the $(R, Z)$ plane. `_orbit` uses `GuidingCenterAdaptative`,
`timestep=1e-8`, `maxtime=1e-5`, 300 saved states and `trace_tolerance=1e-5`
unless you pass others. With $(\Delta R, \Delta Z)$ the offset of the orbit from
the axis, $r_\times = \sqrt{\Delta R^2 + \Delta Z^2}$, $\alpha = \operatorname{atan2}(\Delta Z, \Delta R)$,
and $\overline{\Delta f}$ the mean step of $f$ over the saved states:

| Function | Value |
|---|---|
| `loss_particle_radial_drift` | $\sum_i\overline{\Delta r_\times}^{\,2}$ over particles |
| `loss_particle_radial_drift_fullorbit` | the same, after converting the particles to full orbits |
| `loss_particle_alpha_drift` | $\sum_i\overline{\Delta\alpha}^{\,2}$ |
| `loss_particle_drift_angle` | $\max_i\frac{2}{\pi}\left|\operatorname{atan2}(\overline{\Delta r_\times}, \overline{\Delta\alpha})\right|$, 0 for a closed poloidal orbit and 1 for a purely radial drift |
| `loss_particle_rcross_final` | norm over particles of the time average of $r_\times$ |
| `loss_particle_Br` | $\sum|B_r|$ over states and particles, with $B_r$ the covariant $\mathbf B$ projected on the unit offset from the axis |
| `loss_particle_iota(target_iota=0.41)` | $\sum\max(\iota_{\rm target} - B_\theta/B_\phi,\,0)$ over states and particles |

## The case-file objective

`optimize_coils_for_wout` (and an `[optimize]` table) starts from
`coils_per_half_period` (default 4) circles of $n$ Fourier modes (`order`,
default 5) sampled at `segments` (default 100) points, with major radius
$R$ and minor radius $R/2$ unless set, repeated by the field periods and
stellarator symmetry. It runs L-BFGS-B for at most `max_evaluations` (default
200) evaluations of the objective and its gradient on

$$
J = \Big\langle\frac{|\mathbf B\cdot\mathbf n|}{|\mathbf B|}\Big\rangle + \sum_k w_k\,\mathcal P_k,
$$

where the mean is over a $30\times30$ grid on a half period of the boundary and
each $\mathcal P_k$ is dimensionless and zero once its limit is met. With $N$
coils, $\bar L$ the mean coil length and $F$, $T$ the net force and torque on
a base coil:

| Term | Weight (default) | Penalty |
|---|---|---|
| length | `length_weight` (1) | $\langle\max(L_i/L_0 - 1,\,0)^2\rangle_i$ |
| curvature | `curvature_weight` (1) | $\sum_i\langle\max(\kappa - k_0,\,0)^2\lVert\boldsymbol\gamma_i'\rVert\rangle\,/\,(k_0^2\,\bar L N)$ |
| coil-coil distance | `coil_distance_weight` (1) | `loss_coil_separation`$(d_c)\,/\,(d_c\bar L)^2$ |
| coil-boundary distance | `surface_distance_weight` (1) | `loss_coil_surface_distance`$(d_s)\,/\,(d_s^2\bar L)$, against a $30\times30n_{fp}$ full-torus boundary |
| arclength variation | `arclength_weight` (0) | `loss_arclength_variation` $/\,(\bar L^2N)$ |
| force | `force_weight` (0) | $\big\langle\langle\max(f - 1,\,0)^2\lVert\boldsymbol\gamma'\rVert\rangle/\langle\lVert\boldsymbol\gamma'\rVert\rangle\big\rangle$, $f = \lvert d\mathbf F/d\ell\rvert/f_0$ |
| net force | `net_force_weight` (0) | $\langle\max(\lvert F\rvert/F_0 - 1,\,0)^2\rangle$ |
| net torque | `net_torque_weight` (0) | $\langle\max(\lvert T\rvert/T_0 - 1,\,0)^2\rangle$ |

A term with weight 0 is not evaluated. The forces use the currents scaled to the
equilibrium (see below) and the self-force of a conductor of radius
`conductor_radius_m`.

**Margins.** A quadratic penalty leaves a small violation at its optimum, so
each acts 5% inside its limit: $L_0 = 0.95\,L_{\max}$, $k_0 = 0.95\,\kappa_{\max}$,
$f_0 = 0.95\,f_{\max}$, $F_0 = 0.95\,F_{\max}$, $T_0 = 0.95\,T_{\max}$, and
$d_c = 1.05\,d_{c,\min}$, $d_s = 1.05\,d_{s,\min}$.

**Default sizes.** Unset limits follow the major radius $R = R_{00}$ of the
boundary and the mean on-axis field $B$ of the equilibrium, with the magnetic
pressure $P = B^2/(2\mu_0)$:

| Quantity | Default |
|---|---|
| minor radius of the start circles | $R/2$ |
| maximum length `max_length_m` | $3\pi\times$ minor radius |
| maximum curvature `max_curvature_per_m` | $5/R$ |
| minimum coil-coil distance | $R/10$ |
| minimum coil-boundary distance | $3R/10$ |
| conductor radius | $R/20$ |
| maximum force per length `max_force_per_m` | $P R$ |
| maximum net force `max_net_force_N` | $P R^2$ |
| maximum net torque `max_net_torque_N_m` | $P R^3/10$ |

After L-BFGS-B, the currents are scaled so that the mean $|B|$ on the magnetic axis
is that of the equilibrium (`currents_for_wout`). The normal field does not
depend on this scale and the forces depend on it quadratically.

## References

- S. Hurwitz, M. Landreman and T. M. Antonsen, arXiv:2310.09313 (2023).
