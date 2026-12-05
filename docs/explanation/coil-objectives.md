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
$\mathbf B\cdot\mathbf n/|\mathbf B|$ at every grid point; `loss_BdotN` sums its
absolute value. `SquaredFlux(surface, field, definition=...)` has SIMSOPT's
`quadratic flux`, `local` and `normalized` definitions of the squared flux, and the
tests match its values and coil derivatives.

## Geometry

| Function | Penalty |
|---|---|
| `loss_coil_length(coils, L0)` | $\sum_i (L_i/L_0 - 1)^2$, two-sided as in SIMSOPT; off for $L_0 \le 0$ |
| `loss_coil_curvature(coils, k0)` | $\sum_i \langle\max(\kappa - k_0, 0)^2\,\lVert\boldsymbol\gamma_i'\rVert\rangle$ |
| `loss_coil_separation(coils, d)` | $\sum_{i<j}\langle\max(d - \lVert\boldsymbol\gamma_i - \boldsymbol\gamma_j\rVert, 0)^2\,\lVert\boldsymbol\gamma_i'\rVert\lVert\boldsymbol\gamma_j'\rVert\rangle$ over point pairs |
| `loss_coil_surface_distance(coils, surface, d)` | the same between base coils and surface points |
| `loss_linkingnumber(coils)` | $\sum_{i<j}\operatorname{round}\lvert\mathrm{Lk}_{ij}\rvert$, the Gauss linking number of each pair |

Angle brackets are means over the quadrature points. Pairs related by symmetry
are counted once and weighted. The block arguments bound memory for large coil
sets.

## Forces

`loss_lorentz_force_coils` follows SIMSOPT's `LpCurveForce`:

$$
J = \frac1p\sum_i\frac{1}{L_i}\int\max\left(\left|\frac{d\mathbf F_i}{d\ell}\right| - F_0, 0\right)^p d\ell_i,
$$

independent of the quadrature resolution. The force per unit length includes
the self-force from the regularized self-field of a conductor of circular cross
section of radius $a$, with $\delta = a^2/\sqrt e$ (Hurwitz, Landreman and
Antonsen 2023), so `conductor_radius` is required; a rectangular cross section
has its own regularization. The tests check the hoop force of a ring.

## The case-file objective

`optimize_coils_for_wout` (and an `[optimize]` table) minimizes the mean
$|\mathbf B\cdot\mathbf n|/|\mathbf B|$ on the boundary plus dimensionless
penalties, each zero once its limit is met: the mean of $(L/L_{\max} - 1)^2$
over the coils above the length limit, and the curvature and distance
shortfalls divided by their limits, squared and averaged along the coils. After
L-BFGS-B, the currents are scaled so that the mean $|B|$ on the magnetic axis
is that of the equilibrium.

## References

- S. Hurwitz, M. Landreman and T. M. Antonsen, arXiv:2310.09313 (2023).
- M. Landreman, B. Medasani, F. Wechsung et al., J. Open Source Softw. 6, 3525 (2021) (SIMSOPT).
