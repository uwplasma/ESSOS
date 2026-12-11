# Helium ash residence

`essos.ash` solves a steady radial transport problem for thermal helium and
returns the density, the inventory and the residence time. The coefficients, the
volumes, the source and the boundary condition are inputs; no stellarator
transport is computed here. The core residence it reports excludes recycling and
pumping. Install the solver with

```console
pip install "essos[ash]"
```

The ESSOS core already requires `solvax>=0.38.0`. The source is `essos/ash.py`.

## Model

The flux density is $\Gamma = -D\,n' + V\,n$ in m$^{-2}$ s$^{-1}$, with $n(r)$ the
density (m$^{-3}$), $D(r)$ the diffusivity (m$^2$/s) and $V(r)$ the convection
velocity (m/s), and a prime is $d/dr$. With $W = dV_{\rm vol}/dr$ (m$^2$) the
derivative of the volume inside radius $r$, and a source $S$ (m$^{-3}$ s$^{-1}$),
the steady state is

$$
\frac{1}{W}\frac{d(W\Gamma)}{dr} = S, \qquad \Gamma(0) = 0, \qquad
\Gamma(a) = \kappa\,n(a).
$$

The axis is reflecting. At $r = a$ a positive finite $\kappa$ (m/s) gives a
partially absorbing edge, and $\kappa = \infty$ an absorbing one. $D$ and
$\kappa$ must be positive; no floors are applied.

## Finite-volume scheme

Cells $i = 1\ldots n$ have volumes $M_i$ (m$^3$), centres
$r_i = (e_i + e_{i-1})/2$ and faces at the edges $e_0, \ldots, e_n$, with $W$,
$D$ and $V$ given on the $n + 1$ edges. The matrix $M$ below is diagonal. The edges start at
$r = 0$ and there are at least two cells. Between neighbouring cell centres,
at distance $h$, the face flux uses the exponential-fit form, exact for constant
$\Gamma$, $D$ and $V$ between the centres:

$$
\Gamma = \frac{D}{h}\Big[\mathcal B(-\mathrm{Pe})\,n_L - \mathcal B(\mathrm{Pe})\,n_R\Big], \qquad
\mathrm{Pe} = \frac{V h}{D}, \qquad \mathcal B(x) = \frac{x}{e^x - 1}.
$$

Here $\mathcal B(0) = 1$. It reduces to central differences for $\mathrm{Pe} \to 0$ and to upwinding for
large $|\mathrm{Pe}|$. The function $\mathcal B$ is evaluated with a series for
$|x| < 10^{-4}$ and with stable forms for $|x| > 50$, so it has finite
derivatives. Define $g = W D/h$ at each interior face. The balance of cell $i$,

$$
(W\Gamma)_{i+1/2} - (W\Gamma)_{i-1/2} = M_i S_i,
$$

is a tridiagonal system $K\,\mathbf n = M\,\mathbf S$ with, on row $i$, the
coefficient $g\,\mathcal B(-\mathrm{Pe})$ of $n_i$ from its right face and
$-g\,\mathcal B(\mathrm{Pe})$ of $n_{i+1}$, and the mirror terms from its left
face. $K$ has units m$^3$/s.

**Boundary.** The last cell sees the edge across a half cell of width
$h_b = e_n - r_n$, with $g_b = W_n D_n/h_b$ and $\mathrm{Pe}_b = V_n h_b/D_n$.
Adding the series resistance $1/(\kappa W_n)$ of the edge condition, the escape
coefficient added to the last diagonal is

$$
\beta = \frac{g_b\,\mathcal B(-\mathrm{Pe}_b)}{1 + g_b\,\mathcal B(\mathrm{Pe}_b)/(\kappa W_n)},
$$

which is $g_b\mathcal B(-\mathrm{Pe}_b)$ for $\kappa = \infty$. The particle loss
rate through the edge is $\beta\,n_n$.

## Adjoint and outputs

With a dimensionless cost $c_i$ per cell (default 1) the code also solves the adjoint
system $K^{T}\mathbf T = M\,\mathbf c$ by a second tridiagonal solve. $T_i$
(`occupation_s`, in s) is the cost-weighted time a particle born in cell $i$
spends in the plasma before it leaves through the edge. The two solves give the
same cost two ways:

$$
\sum_i M_i c_i n_i \;=\; \sum_i M_i S_i T_i .
$$

| Output | Definition |
|---|---|
| `density_m3` | $\mathbf n$ |
| `source_rate_s` | $\sum_i M_i S_i$ (s$^{-1}$) |
| `inventory` | $\sum_i M_i n_i$ |
| `cost` | $\sum_i M_i c_i n_i$ |
| `mean_occupation_s` | cost over source rate |
| `mean_residence_s` | inventory over source rate |
| `boundary_particle_rate_s` | $\beta\,n_n$ |

With $c = 1$ the mean occupation equals the mean residence time.

## Validity checks

The result is `valid` only if all of the following hold, otherwise every
physical output is `NaN` and `valid` is false:

- all arrays are finite, the edges start at 0 and increase, $M > 0$, $D > 0$,
  $S \ge 0$, $c \ge 0$, $W_0 \ge 0$, $W > 0$ away from the axis, $\kappa > 0$
  (finite or $+\infty$, not NaN), the source rate is positive and the edge escape
  coefficient is positive and finite;
- both tridiagonal solves pass SOLVAX's checked solver, and $\mathbf n \ge 0$
  and $\mathbf T \ge 0$;
- the max-norm residuals of the forward and adjoint solves, relative to the
  largest right-hand side entry and absolute when it is zero, the
  relative difference of the two sides of the duality identity, and the
  relative difference between the edge loss rate and the source rate (the
  particle balance) are all at most $2\times10^{-8}$.

The result also returns these residuals, the smallest relative pivot, and the
largest absolute Peclet number, which includes the half cell at the edge. Arrays
of the wrong shape raise `ValueError`; invalid values give `valid` false. The
tolerance of $2\times10^{-8}$ is below float32 round-off, so a float32 solve can
be reported invalid: use JAX x64. The checks test the discrete solve, not
convergence in the grid or the kinetic closure. `check_helium_residence`
raises `ArithmeticError` when `valid` is false.

## Supporting functions

- `trace_response` fits $\Gamma/n = V - D\,d(\ln n)/dr$ to at least three probes
  with distinct log-gradients and returns $D$, $V$ and the largest departure from
  the affine response. It requires a negative slope.
- `convection_from_marker_drift` gives $V = A - D' - D\,d(\ln W)/dr$ from a marker
  drift $A$, away from the axis.
- `restricted_residence` estimates $E[\min(T, H)]$ from first-exit times of
  markers for a common horizon $H$, with a standard error for independent,
  fixed-weight markers.
- `load_response` reads a coefficient bundle and checks it against a wout file:
  hash of the equilibrium, nonempty required metadata and the supplied outer radius
  against $A_{\rm minor}(1 + 10^{-10})$. It records $r = A_{\rm minor}\sqrt s$ as a
  convention and does not rebuild the radial grid from the wout.
- `manufactured_response` gives a unit-cylinder test problem.
