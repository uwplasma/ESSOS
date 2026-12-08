# Collision operator

Test particles of mass $m_a$ and charge $e_a$ collide with Maxwellian
background species $b$ of density $n_b$, temperature $T_b$ and thermal speed
$v_{tb} = \sqrt{2T_b/m_b}$, given by `BackgroundSpecies` (constants, or
profiles in $s$ interpolated linearly) or by `[[species]]` tables of a case
file. The source is `essos/background_species.py`.

## Rates

With $x = v/v_{tb}$, the Chandrasekhar function
$G(x) = [\operatorname{erf}(x) - x\operatorname{erf}'(x)]/(2x^2)$ and

$$
\gamma_{ab} = \frac{e_a^2 e_b^2\ln\Lambda_{ab}}{4\pi\varepsilon_0^2 m_a^2},
$$

the deflection, parallel-diffusion and slowing-down rates are summed over the
species (Helander and Sigmar 2002, ch. 3):

$$
\nu_D = \sum_b \gamma_{ab} n_b\frac{\operatorname{erf}(x) - G(x)}{v^3}, \qquad
\nu_\parallel = \sum_b 2\gamma_{ab} n_b\frac{G(x)}{v^3}, \qquad
\nu_s = \sum_b \gamma_{ab} n_b\frac{m_a G(x)}{T_b v}.
$$

$\ln\Lambda_{ab}$ is that of the NRL Plasma Formulary (2019, p. 34) for each
pair: electron-electron, electron-ion, and ion-ion with the fast-ion form when
the test particle is faster than the rms speed of $b$. Its speed
dependence enters the derivatives of the rates. $G$ uses its series below
$x = 0.25$, where the direct form cancels.

## Monte Carlo steps

**Boozer tracer.** Between guiding-centre steps, an Ito Euler-Maruyama step of
the pitch-angle and energy-scattering operator updates the speed and the pitch
$\lambda = v_\parallel/v$ (Boozer and Kuo-Petravic 1981):

$$
dv = \left(-\nu_s v + \frac{1}{v^2}\frac{d(v^2 D)}{dv}\right)dt + \sqrt{2D\,dt}\,\xi_1,
\qquad D = \frac{v^2\nu_\parallel}{2},
$$

$$
d\lambda = -\lambda\nu_D\,dt + \sqrt{(1 - \lambda^2)\nu_D\,dt}\,\xi_2,
$$

with $\xi_{1,2}$ standard normal and $\lambda$ reflected back into $[-1, 1]$.

**Guiding centres** (`GuidingCenterCollisionsMu*`) carry $(v_\parallel, \mu)$.
Their diffusion tensor is the velocity-space tensor of the same operator,
factored with a rotation angle so that it stays finite at $\xi = 0$ and
$|\xi| = 1$; the Ito drift is its divergence plus slowing down, and the
Stratonovich form subtracts the noise-induced drift. The tests check each of
these against the analytic tensor and that a Maxwellian at the background
temperature has zero flux.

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

Each particle has its own noise key, so results do not depend on batching or on
the number of devices. Collisions are off outside the last closed flux surface.

## Checks

- Slowing down of a fast alpha on electrons follows the Spitzer time (Stix
  1972), with the exact $G(x)$ lowering the rate by 3% at $x = 0.22$.
- The deflection rate reproduces the Rutherford pitch decay and the decay of a
  Maxwellian flow.
- The Coulomb logarithm matches the Formulary formulas per pair.
- For charged baths, the full-orbit diffusion $D_\parallel = v^2\nu_\parallel/2$,
  $D_\perp = v^2\nu_D/2$ and the drift $-\nu_s \mathbf v + \nabla\cdot D$ equal the
  Cartesian Ito coefficients of `essos.collisions.maxwellian_cartesian_coefficients`
  to 1e-12 relative.

## References

- A. H. Boozer and G. Kuo-Petravic, Phys. Fluids 24, 851 (1981).
- P. Helander and D. J. Sigmar, Collisional Transport in Magnetized Plasmas (Cambridge University Press, 2002).
- J. D. Huba, NRL Plasma Formulary (Naval Research Laboratory, 2019).
- T. H. Stix, Plasma Phys. 14, 367 (1972).
