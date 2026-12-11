# Rotational transform of a coil field

`essos.rotational_transform` computes $\iota$ of the flux surfaces of a coil
field without a VMEC run. It is jit-able and differentiable with respect to the
coils. The source is `essos/rotational_transform.py`.

## Field lines in the toroidal angle

With cylindrical field components $B_R$, $B_\phi$, $B_Z$ (T) a field line
$(R(\phi), Z(\phi))$ obeys

$$
\frac{dR}{d\phi} = \frac{R\,B_R}{B_\phi}, \qquad
\frac{dZ}{d\phi} = \frac{R\,B_Z}{B_\phi},
$$

with $R$, $Z$ in m and $\phi$ in rad. The code integrates this with the fixed-step
classical Runge-Kutta method (RK4), `steps` steps per field period,
$h = 2\pi/(n_{fp}\,\mathrm{steps})$, so the error is of fourth order in
$1/\mathrm{steps}$. The equations need $B_\phi \ne 0$ along the line. The angle increment of a step
is valid when the offset from the axis stays nonzero and the increment is below
$\pi$ in magnitude.
`field_period_map(field, RZ, nfp, steps=64)` advances points $(R, Z)$ at $\phi_0$
by one field period, $2\pi/n_{fp}$.

## Magnetic axis

The axis is the fixed point of the field-period map $P$, $P(x) = x$, found by

1. `centroid_rounds` (default 4) replacements of the guess by the centroid of
   its 24 iterates under $P$, which is reliable far from the axis, where Newton's
   method on the strongly twisting map can diverge,
2. `newton_iterations` (default 8) Newton steps on $P(x) - x$, with the
   Jacobian from forward-mode differentiation.

The solve is wrapped in `solvax.root_solve`, so the derivative of the axis with
respect to the coils uses the implicit function theorem, and the refinement
iterations are never differentiated. `magnetic_axis` takes `steps=64` by
default; `rotational_transform` calls it with its own `steps` when `axis` is
not given, starting from $(R, Z) = (\mathrm{field.r\_axis}, 0)$.

## Weighted Birkhoff average

The poloidal angle $\theta$ of a line about the axis is the argument of
$(R - R_{\rm axis}) + i\,(Z - Z_{\rm axis})$ in the $(R, Z)$ plane at fixed
$\phi$, so its sign follows that orientation with $\phi$ increasing: $\theta$ increases
from the outboard side to the top, and $\phi$ is counter-clockwise seen from
above. This is the orientation of VMEC's $\theta$ for `signgs = -1`, so $\iota$
has the sign of the wout's `iotaf` for a normally wound nested surface (checked in
`tests/test_flux_conventions.py` and `tests/test_rotational_transform.py`).
VMEC's straightening angle differs from this geometric angle by a periodic
function, which does not change the asymptotic winding. Its
increment over each RK4 step is the argument of the ratio of consecutive
values, which is small and unambiguous. Summed over the steps of field period
$n$ it gives $\Delta\theta_n$. On a flux surface $\Delta\theta_n$ is a smooth
function sampled along an irrational rotation, and

$$
\iota = \frac{n_{fp}}{2\pi}\sum_{n=0}^{N-1} w_n\,\Delta\theta_n, \qquad
w_n = \frac{\hat w(t_n)}{\sum_k \hat w(t_k)}, \quad
\hat w(t) = \exp\!\left[-\frac{1}{t(1 - t)}\right], \quad t_n = \frac{n + 1/2}{N},
$$

with $N = $ `n_periods`. The factor $n_{fp}/2\pi$ turns the angle per field
period into poloidal turns per toroidal turn. The weights vanish with all
derivatives at both ends, so the error of the average decays faster than any
power of $N$ for a smooth function on a quasi-periodic orbit with a Diophantine
rotation (Das et al. 2017 for the method; Das and Yorke 2018 for the proof;
Ruth and Bindel 2024), where the plain average, `weighted=False`, with
$w_n = 1/N$ converges as $1/N$. The code uses the weight of the 2017 paper at
midpoints $t_n$. The fixed RK4 step, round-off and an inaccurate axis can limit
the observed convergence of either average.

## Defaults

| Argument | Default | Meaning |
|---|---|---|
| `n_periods` | 64 | field periods traced, $N$ |
| `steps` | 32 | RK4 steps per field period |
| `weighted` | `True` | Birkhoff weights, else plain average |
| `phi0` | 0 | toroidal angle of the starting section |
| `axis` | `None` | found with `magnetic_axis` |

`R0` and `Z0` may be arrays; each point is one field line, and the result has
their broadcast shape. The cost is `n_periods * steps` field evaluations per line,
times four for RK4, plus the axis. When `axis` is not given, the axis solve adds
`centroid_rounds` times 24 field-period maps and `newton_iterations` Newton steps,
each with a Jacobian. Its convergence is heuristic, and the implicit derivative
assumes a converged, nonsingular fixed point.

Points on or near an island or a chaotic region do not lie on a smooth
surface, and the average does not converge there.

## References

- S. Das, Y. Saiki, E. Sander and J. A. Yorke, Quantitative quasiperiodicity, Nonlinearity 30, 4111 (2017).
- S. Das and J. A. Yorke, Super convergence of ergodic averages for quasiperiodic orbits, Nonlinearity 31, 491 (2018).
- M. Ruth and D. Bindel, Finding Birkhoff averages via adaptive filtering, Chaos 34, 123109 (2024).
