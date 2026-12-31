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
$\mathbf B\cdot\mathbf n/\lvert\mathbf B\rvert$ at every grid point. `loss_BdotN` sums its
absolute value over the grid, and `loss_BdotN_constraint` is
$\sqrt{\sum\max[(\mathbf B\cdot\mathbf n/\lvert\mathbf B\rvert)^2 - \epsilon,\,0]}$ with
$\epsilon = 10^{-6}$ by default, zero (with zero gradient) once every point meets it.

`SquaredFlux(surface, field, definition=...)` integrates over the whole torus,
with area element $dS$:

| `definition` | Value | Unit |
|---|---|---|
| `'quadratic flux'` | $\tfrac12\int(\mathbf B\cdot\mathbf n)^2\,dS$ | T$^2$ m$^2$ |
| `'local'` (default) | $\tfrac12\int(\mathbf B\cdot\mathbf n)^2/\lvert\mathbf B\rvert^2\,dS$ | m$^2$ |
| `'normalized'` | $\tfrac12\int(\mathbf B\cdot\mathbf n)^2\,dS \big/ \int\lvert\mathbf B\rvert^2\,dS$ | 1 |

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

## Quadratic-flux-minimizing surfaces

`qfm_surface(field, surface, volume=None)` moves the Fourier coefficients of a copy of `surface`, at fixed
enclosed volume (default: that of `surface`), to minimize `SquaredFlux(surface, field, 'local')` divided by the
area, half the area average of $(\mathbf B\cdot\mathbf n)^2/\lvert\mathbf B\rvert^2$. Where the field has a
flux surface near `surface`, the result lies on it. The coefficients are scaled by $(V_\mathrm{target}/V)^{1/3}$, which
satisfies the volume constraint exactly, and the sum of squares of one residual per grid point is minimized by
Levenberg-Marquardt steps with the exact JAX Jacobian. It returns the surface and a `QfmResult` with the
final quadratic flux, the relative volume error and the iteration count. It needs float64. A change of the
poloidal angle leaves the surface where it is, but is represented only approximately by a finite `mpol`; with no
modes beyond those the surface needs, the steps can creep along such a change (a circle about a helical axis, nfp 1,
mpol 2: quadratic flux 3e-16 after 100 steps, the surface within 1.4e-7 m). One more poloidal mode avoids it.
`examples/simple_examples/qfm_surface.py` runs it on an axisymmetric field with circular flux surfaces.
From the command line, a `[qfm]` table runs it for a coil set; `examples/input_files/qfm_surface_coils.toml` does so
for the QH coils, and the keys and output files are on the command-line page.

## Geometry

| Function | Penalty |
|---|---|
| `loss_coil_length(coils, L0)` | $\sum_i (L_i/L_0 - 1)^2$, off for $L_0 \le 0$ |
| `loss_coil_curvature(coils, k0)`, $k_0$ in m$^{-1}$ | $\sum_i \langle\max(\kappa - k_0, 0)^2\,\lVert\boldsymbol\gamma_i'\rVert\rangle$ |
| `loss_coil_separation(coils, d)` | $\sum_{i<j}\langle\max(d - \lVert\boldsymbol\gamma_i - \boldsymbol\gamma_j\rVert, 0)^2\,\lVert\boldsymbol\gamma_i'\rVert\lVert\boldsymbol\gamma_j'\rVert\rangle$ over point pairs |
| `loss_coil_surface_distance(coils, surface, d)` | $\sum_{i\in\text{base}}\langle\max(d - \lVert\boldsymbol\gamma_i - \mathbf x_k\rVert, 0)^2\lVert\boldsymbol\gamma_i'\rVert\rangle$, the mean over the points of coil $i$ and the surface grid points $\mathbf x_k$ |
| `loss_linkingnumber(coils)` | $\sum_{i<j}\operatorname{round}\lvert\mathrm{Lk}_{ij}\rvert$, the Gauss linking number of each pair of closed polylines; its gradient is stopped, so it is zero |

Angle brackets are means over the quadrature points. The base coils are the
only ones with degrees of freedom, and distances are preserved by the
symmetries, so the pair penalties are computed for pairs that contain a base
coil and weighted to give the sum over all pairs $i < j$. This is done in
`loss_coil_separation` and `loss_linkingnumber`; when $n_{fp}(1 + \text{stellsym}) \le 2$
every pair $i < j$ is used with weight 1, and a supplied `candidates` set is used
as given. `loss_coil_surface_distance` sums over the base coils, each against the
whole torus. A half-period surface is repeated by its field periods and
stellarator symmetry, and its mean is over the points of the half period, so the
value is about $2n_{fp}$ times that of a full-torus surface.
The surface-distance and separation terms have units m$^3$ and m$^4$ before the
case-file normalization below. The block arguments bound memory for large coil
sets.

Two further terms are `loss_arclength_variation`, the sum over coils of the
variance of $\lVert\boldsymbol\gamma'\rVert$ along the coil (m$^2$), and
`loss_mean_squared_curvature(coils, k0)`, $\tfrac12\sum_i\max(\langle\kappa^2\rangle_i - k_0,\,0)^2$ with $k_0$ in m$^{-2}$ and
$\langle\kappa^2\rangle_i = \int\kappa^2d\ell/L_i$.

## Forces

`loss_lorentz_force_coils` integrates the penalty above a force threshold $F_0$.

$$
J = \frac1p\sum_i\frac{1}{L_i}\int\max\left(\left|\frac{d\mathbf F_i}{d\ell}\right| - F_0, 0\right)^p d\ell_i,
$$

the continuous target, whose discrete value depends on the coil quadrature. The
default is $p = 1$ and $F_0 = 0.5\times10^6$ N/m, and $J$ has units (N/m)$^p$.
The force per unit length includes
the self-force from the regularized self-field of a conductor of circular cross
section of radius $a$, with $\delta = a^2/\sqrt e$ (Hurwitz, Landreman and
Antonsen 2023), so `conductor_radius` is required and the circular section is the only one this
penalty supports; a rectangular cross section has its own regularization
elsewhere. The tests check the hoop force of a ring.

## Particle objectives

`alpha_loss_objective(loss_times, tmax=0.1, tau=0.1, target=0.02, eps=1/25000)`
follows Landreman et al., Nucl. Fusion 67, 026030 (2027),
doi:10.1088/1741-4326/aec575 (arXiv:2606.19523), Eqs. 8-9. A particle lost at
time $t_i$ with $0 \le t_i \le t_{\max}$ removes the fraction $e^{-t_i/\tau}$ of
its birth energy, and

$$
L(t) = \frac1N\sum_{i:\,0\le t_i\le t} e^{-t_i/\tau},
$$

where $N$ counts every launched particle, including confined and failed ones,
and $t$ is the numerical time in seconds. If $L(t_{\max})$ reaches `target`,
with $t_M$ the first time at which $L$ reaches it, the value is $-\log_{10}t_M$.
Otherwise it is
$\log_{10}[L(t_{\max}) + \epsilon] - \log_{10}t_{\max} - \log_{10}(\text{target} + \epsilon)$.
At $L(t_{\max}) = \text{target}$ the first form is used; the two forms agree there
only when $t_M = t_{\max}$. Confined (`-1`) and failed (`NaN`) particles are not
lost. A loss at $t = 0$ that makes $L$ reach the target gives `inf`.

The objective is a differentiable function of the loss times, and
`Tracing.lost_times` and `Tracing.lcfs_times` are differentiable with respect to
the field and the launch states. The gradient is sparse and piecewise: only
particles already lost contribute (on the first form, only the particle lost at
$t_M$), and it jumps where the set of lost particles or their order changes.
`trace_boozer` returns NumPy loss times, so there the objective needs a
derivative-free optimizer, as in the paper.

The `loss_particle_*` functions trace guiding centres (or full orbits, with
their guiding centres taken from the states) and penalize the drift off the
axis in the $(R, Z)$ plane about the fixed point (`field.r_axis`,
`field.z_axis`). For a `BiotSavart` field that point is the mean radius of the
coil centres, not the magnetic axis, and it does not follow the axis as the
toroidal angle changes. `_orbit` uses `GuidingCenterAdaptative`,
`timestep=1e-8`, `maxtime=1e-5`, 300 saved states and `trace_tolerance=1e-5`
unless you pass others. With $(\Delta R, \Delta Z)$ the offset of the orbit from
the axis, $r_\times = \sqrt{\Delta R^2 + \Delta Z^2}$, $\alpha = \operatorname{atan2}(\Delta Z, \Delta R)$
unwrapped along the orbit (so it needs less than half a turn between saved
states), and $\overline{\Delta f}$ the mean step of $f$ over the saved states:

| Function | Value |
|---|---|
| `loss_particle_radial_drift` | $\sum_i\overline{\Delta r_\times}^{\,2}$ over particles |
| `loss_particle_radial_drift_fullorbit` | the same, after converting the particles to full orbits |
| `loss_particle_alpha_drift` | $\sum_i\overline{\Delta\alpha}^{\,2}$ |
| `loss_particle_drift_angle` | $\max_i\frac{2}{\pi}\operatorname{atan2}(\lvert\overline{\Delta r_\times}\rvert, \lvert\overline{\bar r_\times\Delta\alpha}\rvert)$, in $[0, 1]$, with $\bar r_\times$ the mean of $r_\times$ over a step: 0 for a closed orbit turning either way, 1 for a purely radial drift |
| `loss_particle_rcross_final` | norm over particles of the time average of $r_\times$ |
| `loss_particle_Br` | $\sum\lvert B_r\rvert$ over states and particles, with $B_r$ the Cartesian $\mathbf B$ projected on the unit offset from the axis |
| `loss_particle_iota(target_iota=0.41)` | $\sum\max(\iota_{\rm target} - \mathbf B\cdot\nabla\alpha/\mathbf B\cdot\nabla\phi,\,0)$ over states and particles |

Here $\alpha$ is the angle atan2$(\Delta Z, \Delta R)$ about the fixed point
above. `loss_particle_iota` penalizes the local pitch
$d\alpha/d\phi = R B_\theta/(r_\times B_\phi)$ of the field at each saved
guiding-centre position, about that fixed circle. It is not the rotational
transform: it varies along a line and uses a fixed reference, so it needs a
nonzero toroidal field and a nearly circular geometry about the point to mean
anything like $\iota$. Use `essos.rotational_transform` for $\iota$. In
`loss_particle_drift_angle` the radial step and the poloidal arc
$\bar r_\times\Delta\alpha$ are both lengths, so its value is the angle between
the mean drift and the poloidal direction in any unit.
`loss_particle_radial_drift_fullorbit` converts the particles but uses the
guiding-centre model unless a full-orbit `model` is passed.

## The case-file objective

`optimize_coils_for_wout` (and an `[optimize]` table) starts from
`coils_per_half_period` (default 4) circles of $n$ Fourier modes (`order`,
default 5) sampled at `segments` (default 100) points, with major radius
$R$ and minor radius $R/2$ unless set, repeated by the field periods and
stellarator symmetry. It optimizes at `start_order` (default 4) first and
raises the order by two up to `order`, each time from the coils of the order
below. `start_order=order` optimizes the circles at `order` directly. At each order it runs L-BFGS-B until 50 steps together lower the
objective by less than 0.1%, or for `max_evaluations` (default 2000)
evaluations of the objective and its gradient. SciPy's own test on the
objective looks at one step only, so one short step ended a run early. The objective is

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

A term with weight 0 is not evaluated, except that net force and net torque are
computed together when either weight is positive. The forces use the currents scaled to the
equilibrium (see below) and the self-force of a conductor of radius
`conductor_radius_m`.

**Margins.** A quadratic penalty leaves a small violation at its optimum, so
each acts 5% inside its limit. These margins are heuristics: they do not
guarantee that the optimum meets a limit. The forces are in N/m, N and N m, and
`max_evaluations` is SciPy's `maxfun` for L-BFGS-B, with one extra initial
evaluation outside it: $L_0 = 0.95\,L_{\max}$, $k_0 = 0.95\,\kappa_{\max}$,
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
