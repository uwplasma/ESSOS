# Collision operator

Test particles of mass $m_a$ and charge $e_a$ collide with Maxwellian
background species $b$ of density $n_b$, temperature $T_b$ and thermal speed
$v_{tb} = \sqrt{2T_b/m_b}$, given by `BackgroundSpecies` (constants, or
profiles of $s$ interpolated linearly, for a guiding centre in a VMEC or MRX field) or
by `[[species]]` tables of a case file. The interface takes densities in
m$^{-3}$, temperatures in eV, masses in proton masses and charges in elementary
charges; the equations on this page are in SI units with $T$ in J. The source is
`essos/background_species.py`.

## Rates

With $x = v/v_{tb}$, the Chandrasekhar function
$G(x) = [\operatorname{erf}(x) - x\operatorname{erf}'(x)]/(2x^2)$ and

$$
\gamma_{ab} = \frac{e_a^2 e_b^2\ln\Lambda_{ab}}{4\pi\varepsilon_0^2 m_a^2},
$$

the deflection and parallel-diffusion rates are summed over the species
(Helander and Sigmar 2002, ch. 3):

$$
\nu_D = \sum_b \gamma_{ab} n_b\frac{\operatorname{erf}(x) - G(x)}{v^3}, \qquad
\nu_\parallel = \sum_b 2\gamma_{ab} n_b\frac{G(x)}{v^3}.
$$

The momentum-space diffusion coefficients are $D_\parallel = p^2\nu_\parallel/2$
and $D_\perp = p^2\nu_D/2$ with $p = m_a v$, in (kg m/s)$^2$/s. In the speed variable the
parallel one is $D = v^2\nu_\parallel/2 = \sum_b\gamma_{ab}n_b G(x)/v$.

**The friction coefficient $\nu_s$.** In the code `nu_s_ab` is

$$
\nu_s = \sum_b \gamma_{ab} n_b\frac{m_a G(x)}{T_b v} = \sum_b\frac{m_a}{T_b}\,D_b,
\qquad D_b = \gamma_{ab}n_b\frac{G(x)}{v},
$$

with $D = \sum_b D_b$ and $T_b = m_b v_{tb}^2/2$. Each term is the Einstein
relation between the friction and the speed diffusion of bath $b$. For one bath,
or several at a common temperature, it makes a Maxwellian of the test species at
that temperature stationary when the drift also contains the divergence of the
diffusion, as in the equations below. This $\nu_s$ is $m_a/(m_a + m_b)$ times the
slowing-down frequency $\nu_s$ of Helander and Sigmar (2002), which is the
coefficient that appears inside their test-particle operator. For $x \gg 1$,
where $G \to 1/(2x^2)$, it tends at fixed Coulomb logarithm to
$\sum_b (m_a/m_b)\gamma_{ab}n_b/v^3$, and the deflection rate $\nu_D$ supplies
the rest of the parallel-momentum loss rate
$(1 + m_a/m_b)\gamma_{ab}n_b/v^3$. The Cartesian coefficients below are the Ito
form, whose first moment carries the factor $(m_a + m_b)/T_b$; it is the same
operator written in another convention.

$\ln\Lambda_{ab}$ follows the NRL Plasma Formulary (2019, ed. A. S. Richardson,
p. 34) with these choices. Electron-electron uses the electron bath. Electron-ion
uses the two cases below and above $T_e = 10 Z^2$ eV. Ion-ion uses the thermal
form, eq. (c), below the rms speed of $b$, $v_{rms} = \sqrt{3T_b/m_b}$, and above it the
fast-ion form, eq. (d), less the mismatch $\Delta$ of the two forms at $v_{rms}$ times
$(v_{rms}/v)^2$, so that the logarithm is continuous and tends to eq. (d).
In the thermal form the test speed enters the relative energy through the test
temperature $T_a = m_a v^2/(3e)$ in eV, and the screening is by the bath
populations of $b$ and of the test species, each at its bath temperature, so the
logarithm stays finite and positive down to rest. As in the pair formula, no
other species screens, and a like pair counts its population once. The other ordering conditions of the
Formulary are not tested. Without an electron bath the electron density follows
from quasineutrality and the electron temperature is the test temperature;
for an electron test particle it is $m_a(v^2 + 3T_b/m_b)/3$, from its mean-square
speed relative to the bath ions $b$, which is $m_aT_b/m_b$ at rest, the lower limit
of eq. (b), so the logarithm stays finite and positive down to rest. The
logarithm depends on the speed, and its derivative enters the derivatives of the
rates, taken in each branch. The ion-ion logarithm is continuous at $v_{rms}$, with
a kink there. $G$ uses its series below $x = 0.25$, where the direct
form cancels.

## Monte Carlo steps

**Boozer tracer.** Between guiding-centre steps, one Ito step of the
pitch-angle and energy-scattering operator updates the speed and the pitch
$\lambda = v_\parallel/v$ (Boozer and Kuo-Petravic 1981). The speed obeys

$$
dv = \left(-\nu_s v + \frac{1}{v^2}\frac{d(v^2 D)}{dv}\right)dt + \sqrt{2D}\,dW,
\qquad D = \frac{v^2\nu_\parallel}{2},
$$

that is, by Ito's formula, for $u = v^2$,

$$
du = \left(-2\nu_s v^2 + 6D + 2vD'\right)dt + 2v\sqrt{2D}\,dW.
$$

The drift $2D/v$ of the first form diverges as $v \to 0$, while the
coefficients of the second are finite there. The kick moves the velocity by
$(-\nu_s v + D')\,dt$ along itself plus an isotropic Gaussian of variance
$2D\,dt$ per direction:

$$
u_{\rm new} = \left(v + (-\nu_s v + D')\,dt + \sqrt{2D\,dt}\,\xi_0\right)^2 + 2D\,dt\,(\xi_2^2 + \xi_3^2).
$$

Its mean and variance are those of the $u$ equation to first order in $dt$,
and $u_{\rm new}$ is never negative. The deflection rate $\nu_D$ does not enter
this step. In velocity space the perpendicular diffusion $D_\perp = v^2\nu_D/2$ adds $4D_\perp$ to $d\langle v^2\rangle/dt$,
and the divergence of the diffusion tensor removes the same $4D_\perp$ from the
drift, so the speed obeys the equation above alone and the pitch step below
carries the deflection.

The pitch follows the Lorentz operator
$(\nu_D/2)\,\partial_\lambda(1 - \lambda^2)\partial_\lambda$, diffusion of the
velocity direction on the unit sphere, whose eigenfunctions are the Legendre
polynomials with eigenvalues $-l(l+1)\nu_D/2$ (Helander and Sigmar 2002, ch. 3).
The kick turns the direction by an angle $\theta$ about a uniformly random
azimuth $\phi$:

$$
\lambda_{\rm new} = \lambda\cos\theta + \sqrt{(1 - \lambda^2)\sin^2\theta}\,\cos\phi,
$$

with $w = \cos\theta$ drawn from the von Mises-Fisher law $p(w) \propto e^{\kappa w}$
on $[-1, 1]$ by inverting its distribution, and $\kappa$ solved by Newton's
method so that $\langle w\rangle = \coth\kappa - 1/\kappa = e^{-\nu_D\,dt}$. The
mean pitch then decays as $e^{-\nu_D\,dt}$ for any step, the exact rate of the
$l = 1$ mode, and a uniform pitch stays uniform. For $\nu_D\,dt \ll 1$ the change
has mean $-\lambda\nu_D\,dt$ and variance $(1 - \lambda^2)\nu_D\,dt$, the moments of
$d\lambda = -\lambda\nu_D\,dt + \sqrt{(1 - \lambda^2)\nu_D}\,dW$; for
$\nu_D\,dt \gg 1$, as near rest, the new pitch is uniform. The kick uses five
independent standard normals: three for the speed, and two mapped to the
uniform variates of $w$ and $\phi$ by the normal distribution function.

The coefficients of the kick are written with the shapes $c = G(x)/x$ and
$e = \operatorname{erf}(x)/x$ of the Cartesian coefficients below:
$D = \sum_b\gamma_{ab}n_b\,c/v_{tb}$, $\nu_s = \sum_b\gamma_{ab}n_b m_a c/(T_b v_{tb})$
and $v^2\nu_D = \sum_b\gamma_{ab}n_b(e - c)/v_{tb}$, all finite at $v = 0$. A kick
from rest is therefore the isotropic Gaussian step with a uniform new direction;
without collisions (zero density) it keeps $v$ and $\lambda$; and where
$u_{\rm new} = 0$ the derivative of $v_{\rm new} = \sqrt{u_{\rm new}}$ is taken as
zero, as for $|x|$ at 0, so values and derivatives are finite in all three
cases.

Near rest $D$ tends to $D_0 = \sum_b\gamma_{ab}n_b\,G'(0)/v_{tb}$, with
$G'(0) = 2/(3\sqrt\pi)$ and $\gamma_{ab}$ at the rest value of the Coulomb
logarithm, and $\nu_D \to \nu_\parallel$: collisions are isotropic diffusion in
velocity, the speed step above becomes exact as $dt \to 0$, and the mean of $v^2$
grows by $6D_0\,dt$. At a finite step it is first order in $dt$: the friction
$-\nu_s v$ is linear with a finite rate $\nu_s(0) = m_aD_0/T_b$, so the process
from rest is Ornstein-Uhlenbeck, with variance $(T_b/m_a)(1 - e^{-2\nu_s(0)dt})
= 2D_0\,dt\,(1 - \nu_s(0)\,dt + \dots)$ per direction against the kick's
$2D_0\,dt$. The relative variance error is $\nu_s(0)\,dt$. The exception is an electron test particle without an
electron bath, whose electron-ion logarithm uses the test temperature as $T_e$
and tends to $-\infty$ at rest. With
`thermal_cutoff` lowered or set to zero, the kicks keep the Maxwell speed
distribution of the bath stationary to an error of order $\nu_s\,dt$, down to
the lowest speeds. The step is accurate where $\nu_\parallel(v)\,dt \ll 1$ and
near rest, where its relative variance error is $\nu_s(0)\,dt$; its error is largest at the intermediate speeds where
$\nu_\parallel(v)\,dt$ is of order one.

**Guiding centres in $(v, \xi)$** (`GuidingCenterCollisions`) carry the position
$\mathbf X$, the speed $v$ and the pitch $\xi = v_\parallel/v$ in the Stratonovich
form, with the collisionless rates of the guiding-centre model added to the
position, speed and pitch equations. With $D = v^2\nu_\parallel/2$ and a prime for
$d/dv$,

$$
dv = \left(\dot v_{\rm gc} - \nu_s v + \frac{2D}{v} + \frac{D'}{2}\right)dt + \sqrt{2D}\circ dW_1, \qquad
d\xi = \left(\dot\xi_{\rm gc} - \frac{\nu_D}{2}\xi\right)dt + \sqrt{(1 - \xi^2)\nu_D}\circ dW_2,
$$

where the position has no noise. The collisionless rates follow from the
guiding-centre equations at fixed $\mu$. Because $\mathbf b\cdot\boldsymbol\kappa = 0$ and
$\nabla\times\mathbf b = (\mathbf b\cdot\nabla\times\mathbf b)\,\mathbf b + \mathbf b\times\boldsymbol\kappa$,
they change the kinetic energy only by the work of the electric field, so

$$
\dot v_{\rm gc} = \frac{e_a\mathbf E\cdot\dot{\mathbf X}}{m_a v}, \qquad
\dot\xi_{\rm gc} = \frac{\dot v_{\parallel,\rm gc} - \xi\,\dot v_{\rm gc}}{v},
$$

with $\dot{\mathbf X}$ and $\dot v_{\parallel,\rm gc}$ the guiding-centre velocity and
parallel acceleration. In a uniform field with $\mathbf E \parallel \mathbf B$ this
gives $\dot v_{\rm gc} = e_aE\xi/m_a$ and $\dot\xi_{\rm gc} = e_aE(1 - \xi^2)/(m_a v)$,
which vanishes at $|\xi| = 1$.

In Ito form the collisional drifts are $-\nu_s v + 2D/v + D' = -\nu_s v + v^{-2}d(v^2D)/dv$
and $-\nu_D\xi$, the speed and pitch equations of the Boozer tracer above. The
code writes these in momentum $p = m_a v$ with $D_\parallel = p^2\nu_\parallel/2$ and divides by $m_a$.

**Guiding centres** (`GuidingCenterCollisionsMu*`) carry $(v_\parallel, \mu)$.
Their diffusion tensor is the velocity-space tensor of the same operator. Its
noise amplitude is the speed and pitch noise of the $(v, \xi)$ model mapped to
$(v_\parallel, \mu)$,

$$
\sigma = \frac{\partial(v_\parallel, \mu)}{\partial(v, \xi)}
\begin{pmatrix} v\sqrt{\nu_\parallel} & 0 \\ 0 & \sqrt{(1 - \xi^2)\nu_D}\end{pmatrix},
\qquad
\frac{\partial(v_\parallel, \mu)}{\partial(v, \xi)} =
\begin{pmatrix} \xi & v \\ m_a v(1 - \xi^2)/B & -m_a v^2\xi/B\end{pmatrix},
$$

which is continuous in the state, as the Stratonovich form of the adaptive model
needs. The Ito drift is the divergence of the tensor plus slowing
down. The Stratonovich drift subtracts the noise-induced drift
$\tfrac12\sum_k \sigma_{jk}\partial_j\sigma_{ik}$, which the code evaluates in
closed form; with $h = \sqrt{(1 - \xi^2)\nu_D}$ it contains
$h\,\partial_\xi h = -\xi\nu_D$ and stays finite at $|\xi| = 1$. The tests check
each of these against the analytic tensor and that a Maxwellian at the
background temperature has zero flux.

**Constant-step solution.** `GuidingCenterCollisions` and
`GuidingCenterCollisionsMuFixed` take each step
as a collisionless guiding-centre step (Heun) followed by a collision kick at
the new position. $\mu \ge 0$, $|\xi| \le 1$ and $v \ge 0$ are boundaries of these
coordinates, not of velocity space: $(v, \xi)$ and $(v_\parallel, \mu)$ are polar
coordinates of the gyro-averaged velocity. A step of the SDE in these coordinates
overshoots them, and near rest its rates grow as $1/v^2$. The kick steps the
speed and the direction of the velocity separately, from five Brownian
increments; the position has no noise.

The speed takes the step of the Boozer tracer above, in $u = v^2$,

$$
u \to \left(v + (-\nu_s v + D')\,\Delta t + \sqrt{2D}\,\Delta W_0\right)^2 + 2D\left(\Delta W_1^2 + \Delta W_2^2\right),
\qquad D = \frac{v^2\nu_\parallel}{2},
$$

a sum of squares that reproduces the first two moments of the speed equation
and is exact for the isotropic diffusion at rest. The coefficients are those of
the Boozer kick, written with the Maxwellian shapes so that they stay finite at
rest. The unit vector $\mathbf n$ of the velocity turns as in the Boozer kick:
by an angle $\theta$ about a uniform azimuth, with $\cos\theta$ from the von
Mises-Fisher law whose mean is $e^{-c}$, $c = \nu_D \Delta t$. Its transition
probability depends only on $\mathbf n\cdot\mathbf n'$, so it multiplies each
Legendre moment $\langle P_\ell(\xi)\rangle$ by a factor $\lambda_\ell(c)$:
$\lambda_1 = e^{-c}$ exactly, the Lorentz factor, at any step, and
$\lambda_2 = 1 - 3L(\kappa)/\kappa$ against the Lorentz $e^{-3c}$, a difference of
$10^{-6}$ at $c = 0.01$, $9\times10^{-4}$ at $c = 0.1$ and at most 0.040, near $c = 0.73$.
Slow markers, whose $\nu_D$ grows as $v^{-2}$ below thermal speed, take large
$c$ at any practical step; their mean pitch still decays at the Lorentz rate, and
an isotropic pitch distribution is stationary at any step. The map back to
$v = \sqrt u$, $\xi = \mathbf n'\cdot\mathbf b$,
$v_\parallel = v\xi$ and $\mu = m_a v^2(1 - \xi^2)/(2B)$ preserves their ranges.
At $|\xi| = 1$, and at $\mu = 0$ in $(v_\parallel, \mu)$, the true derivative of the kick
with respect to the pitch or $\mu$ is infinite, because the transverse speed is
$v\sqrt{1-\xi^2}$; the code returns a finite derivative there, without the
singular term. This set has measure zero, so gradients of means are not
affected. In $(v, \xi)$ the collisionless rates are $0/0$ at $v = 0$ even without an
electric field. As $v \to 0$ at fixed pitch, $dv/dt$ tends to $e_aE_\parallel\xi/m_a$,
while the pitch rate $e_aE_\parallel(1 - \xi^2)/(m_a v)$ diverges when $E_\parallel \ne 0$.
At $v = 0$ the code takes that limit for $dv/dt$ and a zero pitch rate, so a launch
at rest and its derivatives are finite. The $(v_\parallel, \mu)$ models have no
such term. The mean and covariance of the kick divided by
$\Delta t$ tend to the Ito drift and diffusion of the equations above, so the step
has weak order 1, and strong order 1/2. A Maxwellian at the bath temperature is
stationary up to the first-order bias of the step, of order $\nu_s\Delta t$; the
stationary-distribution test in `tests/test_collision_mu_drifts.py` checks
$\langle\xi^2\rangle = 1/3$, $\langle m_a v^2/2\rangle = 3T/2$ and the fraction of slow
markers. `GuidingCenterCollisionsMuIto` is another name for
`GuidingCenterCollisionsMuFixed`. The
Stratonovich and Ito drifts above remain the equations of
`GuidingCenterCollisionsMuAdaptative` and of the public drift and diffusion
functions.

**Adaptive steps.** `GuidingCenterCollisionsMuAdaptative` takes an embedded Dopri5
step of the collisionless part followed by the collision kick of
`GuidingCenterCollisionsMuFixed`; the Dopri5 error estimate sets the step under a PID controller
($p = 0.4$, $i = 0.3$) with `rtol` and `atol`. The step is also held to
$\nu h \le 0.02$, with $\nu$ the largest of $|\nu_D|$, $|\nu_s|$ and $|\nu_\parallel|$
at the state the step starts from, and is never shorter than `timestep`, the
resolution of the Brownian path. This is the limit `trace_boozer` uses for its
adaptive steps, and both take it from `_collisional_step_limit` in
`essos/boozer.py`. The weak error of the collision kick grows as $\nu h$. In
runs made outside the test suite, a Maxwellian in a bath at the same
temperature (1 keV electrons in electrons, 16000 markers, averaged from
$4/\nu_s$ to $8/\nu_s$) gave $\langle m v^2/2\rangle/T = 1.5012$, 1.5042,
1.5113, 1.5239 and 1.5588 ($\pm 0.006$) at a limit of 0.005, 0.02, 0.05, 0.1
and 0.2: a relative heating of about $0.2\,c$ for a limit $c$, so about 0.4%
at 0.02, one standard error of those runs. The test suite checks the limit of
0.02 only.
For a 1 keV electron on cold heavy ions over $\nu_D t = 0.5$ (64000
markers) the Lorentz moments $\langle P_1\rangle = 0.3650 \pm 0.0018$ and
$\langle P_2\rangle = 0.0104 \pm 0.0018$ match $0.3639$ and $0.0089$
(Helander and Sigmar 2002) at each of these limits, and the speed
stays fixed. One marker takes 27 steps there instead of 5000. The limit bounds
the collision error only; the orbit error is set by `rtol`. Passing
`solver=diffrax.SPaRK()` selects instead a solve of the Stratonovich
equations with SPaRK under a tolerance-only controller (steps between
`timestep` and $10^{-4}$), at whose default `rtol` every step sits at
`timestep`.

**Full orbits** (`FullOrbitCollisions`) advance each step by Strang splitting,
placing a Boris push in $(\mathbf E, \mathbf B)$ between two collision
half-steps. Each collision step rotates the velocity vector at fixed
speed for pitch-angle scattering at rate $\nu_D - \nu_\parallel$ with mean
cosine $\exp(-(\nu_D - \nu_\parallel)\Delta t/2)$ (Nanbu 1997) and applies an
Ornstein-Uhlenbeck step for slowing down $\nu_s$ and speed diffusion
$\nu_\parallel$, preserving energy to round-off in collisionless gyration and
holding a Maxwellian at $T_b$ stationary. Neutral species (`charge_array == 0`)
enter the same three rates through elastic momentum-transfer cross sections
$\sigma_{\rm mt}(E_{\rm cm})$ interpolated by `solvax.cubic_spline`; the tabulated gas is argon.
Electrons in a gas given by `read_lxcat` or `electron_collisions` instead undergo single elastic,
excitation and ionisation collisions by the null-collision method (Vahedi and Surendra 1995). Candidates
follow each other after exponential times of mean $1/\nu_{\max}$ inside each half step, and channel $k$ is
chosen with probability $n\sigma_k g/\nu_{\max}$ at the relative speed $g$ to an atom drawn from the gas
Maxwellian. With one such gas and no other species the collision half steps have no step error of their own, and
the splitting from the push is the only one, of second order. Further species act after the gas in both half steps,
which is a splitting of first order.
The case-file command line needs diffrax 0.7.1 or later for collisions, so Python
3.11 or later.

Each particle has its own noise key, so results do not depend on batching or on
the number of devices.

## Where collisions act

The background species are evaluated at `point[0]`, the first coordinate of the
traced point: $s$ for VMEC and Boozer fields, and $x$ in m for a Cartesian
field. Profiles are held at their end values beyond the radial grid, so a
profile given in $s$ must not be used with a Cartesian trace, where it would be
sampled in $x$. No code switches collisions off at a surface. In a VMEC field,
tracing with a guiding-centre collision model needs no user `condition`: the
orbit stops at the exact crossing of the last closed flux surface unless an
`exterior_field` is given. With one, the orbit continues outside as a
collisionless guiding centre in that field, without the species, and resumes its
collisions after returning to a depth `reentry_depth` inside the surface
(default $10^{-3}$ of the minor radius). After `max_returns` re-entries (default
16) the orbit ends with status 5. A Cartesian model with collisions has no such
cutoff at a surface. The Boozer tracer stops a particle at $s = 1$.

## Cartesian Landau coefficients

`essos.collisions.maxwellian_cartesian_coefficients` gives the Ito drift,
diffusion tensor and noise matrix of a test particle (mass $m$, charge $q$) of
velocity $\mathbf v$ in a prescribed isotropic, nonrelativistic Maxwellian bath
of species $b$, in SI units (kg, C, m$^{-3}$) with temperatures in eV, derived from Hirvijoki et
al. (2013, Eqs. 1-12), whose coefficients are written with Rosenbluth potentials
rather than these Maxwellian forms. With $s = |\mathbf v|^2$ (unrelated to the normalized flux), $t_b = s/v_{tb}^2$, $x = \sqrt{t_b}$ and

$$
P_b = \left[\frac{q}{m}\frac{q_b}{\sqrt{4\pi}\,\varepsilon_0}\right]^2\frac{n_b}{v_{tb}}, \quad
c(t) = \frac{\operatorname{erf}x - 2x e^{-t}/\sqrt\pi}{2x^3}, \quad
e(t) = \frac{\operatorname{erf}x}{x}, \quad
j(t) = \frac{3c - e}{t},
$$

the sums over species of the Coulomb-logarithm weighted terms are

$$
a = \sum_b \ln\Lambda_b P_b\,c, \qquad
b = \sum_b \ln\Lambda_b P_b\,\frac{e - c}{2}, \qquad
h = \sum_b \ln\Lambda_b P_b\,\frac{j}{2v_{tb}^2},
$$

and the diffusion tensor, in m$^2$/s$^3$, and drift, in m/s$^2$, are

$$
\mathsf D = b\,\mathsf I + h\,\mathbf v\mathbf v^T, \qquad
\mathbf A = \alpha\,\mathbf v, \qquad
\alpha = \sum_b\left[-\frac{m + m_b}{T_b}\ln\Lambda_b\,P_b c + 2\,\frac{d\ln\Lambda_b}{ds}\,P_b c\right],
$$

with $T_b$ in J. The eigenvalue of $\mathsf D$ along $\mathbf v$ is $a$ and
across it $b$. The noise matrix is the symmetric
$\sigma = r_b\mathsf I + [2h/(r_a + r_b)]\,\mathbf v\mathbf v^T$ with
$r_a = \sqrt{2a}$ and $r_b = \sqrt{2b}$ (a zero where its argument is not
positive), so that $\sigma\sigma^T = 2\mathsf D$. The Coulomb logarithm may be a
number, one per species, or a function of $s$ whose derivative adds the last term
of $\alpha$. Invalid inputs (nonpositive mass, temperature or logarithm) return
`NaN` (as are negative density and non-finite inputs); zero density or charge
gives zero collisions. Where both eigenvalues of $\mathsf D$ vanish, the noise
matrix is zero. Incompatible array shapes raise. Use it with a general-noise
Ito integrator. Series replace the direct forms of $c$, $e$ and $j$ below
$t_b = 1/16$.

## Maxwellian coefficients in Cartesian velocity

`essos.collisions.maxwellian_cartesian_coefficients` returns Maxwellian
test-particle Ito drift, diffusion and symmetric noise. Use SI units, eV
temperatures and positive pair Coulomb logs (values or differentiable functions
of speed squared). See its docstring for shapes, units and conventions.

For returned `coeff`, use `dV = coeff.ito_drift*dt + coeff.noise@dW`, where
`coeff.noise @ coeff.noise.T == 2*coeff.diffusion`, with a general-noise Ito
integrator. Add the Lorentz force separately. The prescribed bath excludes
field-particle response and the guiding-center coordinate transformation.

## Relativistic error of the rates

The rates above are non-relativistic in the test particle and in the bath. To bound the
error for electrons, `tests/relativistic_rates.py` integrates the relativistic
(Beliaev-Budker) test-particle diffusion tensor and the friction it implies over a
Maxwell-Juttner electron bath (Braams and Karney 1987, 1989), with the
same Coulomb logarithm on both sides. The relativistic $\nu_\parallel = 2D_{zz}/p^2$ and
$\nu_D = 2D_{xx}/p^2$ use $p = \gamma m v$, so $\nu_D$ is the pitch-angle diffusion rate;
$\nu_s = D_{zz}v/(Tp)$ is the Einstein friction term, which is what the ESSOS $\nu_s$
above is. ESSOS is evaluated at the speed $v$ of the particle. The table gives the ratio of the
relativistic to the ESSOS rate for an electron of the stated kinetic energy on an electron bath
of the stated temperature.

| $T_e$ (keV) | $E$ (keV) | $\nu_s$ | $\nu_D$ | $\nu_\parallel$ |
|---|---|---|---|---|
| 1 | 1 | 0.999 | 0.997 | 0.997 |
| 1 | 10 | 0.976 | 0.962 | 0.957 |
| 1 | 20 | 0.958 | 0.926 | 0.922 |
| 10 | 1 | 1.003 | 1.000 | 1.001 |
| 10 | 10 | 0.994 | 0.969 | 0.975 |
| 10 | 20 | 0.969 | 0.934 | 0.932 |
| 20 | 1 | 1.007 | 1.003 | 1.005 |
| 20 | 10 | 1.003 | 0.975 | 0.984 |
| 20 | 20 | 0.989 | 0.942 | 0.951 |

The gap is of order $T_e/mc^2$ and $E/mc^2$: below $10^{-3}$ for $T_e = E = 100$ eV and
ten times larger for each tenfold rise in $T_e$ at fixed $E/T_e$. On cold ions, $\nu_D$ is
smaller than the ESSOS value by exactly $1/\gamma^2$: 0.996, 0.962 and 0.926 at 1, 10 and 20
keV.
The non-relativistic rates are therefore adequate to better than 1% for electrons of 1 keV on
baths up to 20 keV, and to about 3 to 4% at 10 keV; at 20 keV the error reaches 7 to 8%. The
Coulomb logarithm is not part of this comparison.

## Checks

- Slowing down of a fast alpha on electrons follows the Spitzer time (Stix
  1972). At $x = 0.22$ the exact $G(x)$ is 2.9% below its small-$x$ leading
  term $2x/(3\sqrt\pi)$; this is an evaluation of the ESSOS formula.
- The deflection rate reproduces the Rutherford pitch decay and the decay of a
  Maxwellian flow.
- The Coulomb logarithm matches the branches described above, per pair.
- For charged baths, the full-orbit diffusion $D_\parallel = v^2\nu_\parallel/2$,
  $D_\perp = v^2\nu_D/2$ and the drift $-\nu_s \mathbf v + \nabla\cdot D$ equal the
  Cartesian Ito coefficients of `essos.collisions.maxwellian_cartesian_coefficients`
  to 1e-12 relative.

## References

- A. H. Boozer and G. Kuo-Petravic, Phys. Fluids 24, 851 (1981).
- B. J. Braams and C. F. F. Karney, Phys. Rev. Lett. 59, 1817 (1987); Phys. Fluids B 1, 1355 (1989).
- P. Helander and D. J. Sigmar, Collisional Transport in Magnetized Plasmas (Cambridge University Press, 2002).
- E. Hirvijoki, A. J. Brizard, A. Snicker and T. Kurki-Suonio, Phys. Plasmas 20, 092505 (2013).
- A. S. Richardson, NRL Plasma Formulary (Naval Research Laboratory, 2019).
- T. H. Stix, Plasma Phys. 14, 367 (1972).
- V. Vahedi and M. Surendra, Comput. Phys. Commun. 87, 179 (1995).
