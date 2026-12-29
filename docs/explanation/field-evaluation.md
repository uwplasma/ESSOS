# Field evaluation

Every field except the reduced Boozer spectrum gives $\mathbf B$ and the guiding-centre quantities at a point:
$|B|$, $\nabla|B|$, $\nabla\times\mathbf b$ and $\boldsymbol\kappa$. Cartesian
fields get the last three from one forward-mode Jacobian of $\mathbf B$
(see [](biot-savart.md)). This page covers the fields that are not sums over
coils. The source is `essos/fields.py` and `essos/boozer.py`.

## VMEC fields

`Vmec` reads a `wout` file, a DESC output or a GVEC state (the last two are
sampled on `ns = 201` surfaces), or live arrays through `Vmec.from_arrays`.
The coordinates are $(s, \theta, \phi)$ of VMEC (Hirshman and Whitson 1983), with $s$ the normalized toroidal flux,
$\theta$ the VMEC poloidal angle and $\phi$ the toroidal angle.

**Grids.** The full grid is $s_j = j/(n_s - 1)$ with spacing $\Delta s$, and the
half grid is $s_{j-1/2} = (j - \tfrac12)\Delta s$ for $j \ge 1$ (VMEC's unused
first row is dropped). The geometry tables `rmnc` and `zmns` live on the full grid.
The Nyquist tables `bsupumnc`, `bsupvmnc` and `gmnc` (and `bmnc`) live on the
half grid, and `xm_nyq`, `xn_nyq` are their mode numbers; `xn` already contains the
field-period factor.

**Geometry.**

$$
R = \sum_{mn} R_{mn}(s)\cos(m\theta - n\phi), \qquad
Z = \sum_{mn} Z_{mn}(s)\sin(m\theta - n\phi), \qquad
\mathbf x = (R\cos\phi,\; R\sin\phi,\; Z),
$$

with $R$ in m. The sine and cosine partners of an asymmetric equilibrium are
added when the file has them.

**Field.** The contravariant components $B^\theta$ and $B^\phi$ (in T/m, since
$\mathbf B = B^\theta\mathbf e_\theta + B^\phi\mathbf e_\phi$) are the Nyquist
sums of `bsupumnc` and `bsupvmnc`, and $B^s = 0$. With the metric
$g_{ij} = \mathbf e_i\cdot\mathbf e_j$ from the $R$, $Z$ series,

$$
B_i = g_{ij}B^j, \qquad |B|^2 = B_iB^i, \qquad
\mathbf B = B^\theta\mathbf e_\theta + B^\phi\mathbf e_\phi,
$$

so $\mathbf B\cdot\nabla s = 0$ exactly and $|B|^2 = B_iB^i$ holds to rounding.
The wout's own `bmnc` and `bsub` tables are not summed: VMEC filters
$B_u$, $B_v$ to the geometry spectrum before writing them, and they differ from
`bsup` by up to $10^{-3}$. The Jacobian $\sqrt g$ is the signed `gmnc` series, which approximates the
coordinate determinant in m$^3$ for dimensionless $s$ and angles. The
analytic $s$, $\theta$, $\phi$ gradients and Hessians of the sums, with one set of
cosines and sines for all tables, give $\nabla|B|$, $\nabla\times\mathbf b$ and
$\boldsymbol\kappa$ without automatic differentiation. `mode_tolerance`
(default 0) drops a mode whose largest amplitude is below that fraction of its
table's largest; a mode is kept if it passes in any table of its group. Use
`mode_tolerance = 0` for particle losses: in nearly symmetric fields they come
mostly from the small symmetry-breaking modes, which a cut relative to the
largest mode changes.

**Radial interpolation near the axis.** A regular scalar has modes
$\propto s^{m/2}$ on the axis. Each mode is divided by $s^p$, with
$p = \min(m,\, 2 + m \bmod 2)/2$, interpolated, and multiplied back, so the
$m > 0$ terms stay finite there. For $m \le 3$, $p = m/2$ and the scaled form
gives the analytic leading power $s^{m/2}$. For $m \ge 4$, $p$ is 1 (even $m$)
or 3/2 (odd $m$), below $m/2$, and the spline of the scaled coefficient is not
forced to vanish on the axis. The reconstructed mode then keeps a leading power
$s^p$ with a coefficient of order $h^2$, with $h$ the radial grid spacing, which
falls about a hundredfold from $h = 1/5$ to $h = 1/50$. Regularity of these
modes on the axis holds only to interpolation accuracy, and the Cartesian field
is not claimed to be $C^1$ or $C^2$ there beyond the $m \le 3$ terms. This rule
applies to the VMEC radial tables, not to `NearAxisField`. The interpolant is a
$C^2$ cubic spline that passes through the grid values, linear in the first
interval and a parabola past the last grid point, so it stays $C^2$ in $s$ up to
the LCFS. For $m > 0$ the axis row of a full-grid table is replaced by the
extrapolation of the next two rows. With linear interpolation $\nabla|B|$ would
jump at each grid point and adaptive orbits would chatter across it.

**The $\sqrt s$ chart.** $(s, \theta)$ is singular on the axis. For VMEC guiding
centres `Tracing` integrates $(u, w) = \sqrt s\,(\cos a, \sin a)$ with
$\theta = a + \Theta$. A fraction $c = s/(s + 10^{-2})$ of the poloidal rotation
$\dot\theta$ goes to $\Theta$ and the rest rotates $(u, w)$:

$$
\dot u = \frac{u}{2s}\dot s - (1 - c)\,w\dot\theta, \qquad
\dot w = \frac{w}{2s}\dot s + (1 - c)\,u\dot\theta, \qquad
\dot\Theta = c\,\dot\theta,
$$

each regular on the axis, so orbits cross it. Away from the axis a fixed-step
solver advances $\theta$ as an angle. A seed at $s = 0$ starts at
$s = 10^{-12}$.

## Boozer spectrum

`BoozerField` holds the $|B|$ spectrum and the profiles $\iota$, $G$, $I$ in
Boozer angles $(\theta, \zeta)$ and $r = \sqrt s$:

$$
|B| = \sum_{mn}\left[b^c_{mn}(r)\cos(m\theta - n\zeta) + b^s_{mn}(r)\sin(m\theta - n\zeta)\right].
$$

`from_booz_xform` and `from_booz` build it from a transform of a wout;
`from_arrays` builds it from live arrays and is differentiable in every array.

**Radial tables.** Each $m \ge 1$ coefficient is divided by $r$ and splined in
$r$ with a cubic spline; $\iota$, $G$ and $I$ are splined in $s$ with an axis
row ($\iota$ and $G$ extrapolated linearly, $I(0) = 0$). Inside the first
surface $r_1$ each harmonic is two cubic pieces that join the spline at $r_1$
in value, slope and curvature and start on the axis as
$x^m(C_0 + C_1x^2 + C_2x^4)$ with $x = r/r_1$, the form of an analytic $|B|$
(Landreman and Sengupta 2019). The two cubic pieces join with $C^2$ continuity
and reproduce the analytic leading power $r^m$ for $m \le 3$; for $m \ge 4$ they
do not, and regularity on the axis holds only to interpolation accuracy.

**Mode selection.** `from_booz` drops modes whose amplitude never exceeds
`mode_tolerance` (default $10^{-6}$) times the largest. Use 0 for particle
losses, as for `Vmec`.

**Angle table.** With `angle_grid` (default 6 points per shortest wavelength,
or an `(ntheta, nzeta)` pair), the sum over modes is evaluated once on a
uniform grid in $\theta$ and one field period of $\zeta$, with, for a scalar `angle_grid`,
at least 16 points in each angle (an explicit pair is used as given), and then evaluated by periodic quintic B-splines in the
angles with the radial cubic pieces. A step then costs the same for any number
of modes. A scalar `angle_grid` is used only above `TABLE_MODES = 48` modes,
where the table is cheaper than the direct sum. With `angle_grid=None`, or a
toroidal mode number that is not a multiple of $n_{fp}$, the modes are summed at
every evaluation. `from_arrays` never builds the table, so it can be
differentiated through; `from_booz` and `from_booz_xform` build it and are for
tracing at fixed geometry.

**Flux sign.** The tracer's $\psi_0$ is $\mathrm{signgs}\cdot\mathrm{dpsi\_ds}$,
with `dpsi_ds` $= \Phi_{\rm edge}/2\pi$ in Wb/rad and `signgs = -1` for VMEC's
left-handed coordinates, so $\psi_0 = -\mathrm{dpsi\_ds}$ by default; $\psi_0$ is in Wb per toroidal radian. An
optional second spectrum `K` holds $K = \mathbf B\cdot\partial\mathbf r/\partial\psi$
for finite beta; it is built the same way.

## Point dipoles

`PointDipoleField(positions, moments)` takes $n$ dipoles at positions
$\mathbf p_k$ (m) with moments $\mathbf m_k$ (A m$^2$). At a point $\mathbf x$,
with $\mathbf r = \mathbf x - \mathbf p_k$,

$$
\mathbf B(\mathbf x) = \frac{\mu_0}{4\pi}\sum_k
\left[\frac{3(\mathbf m_k\cdot\mathbf r)\,\mathbf r}{|\mathbf r|^5} - \frac{\mathbf m_k}{|\mathbf r|^3}\right],
$$

in T, with $\mu_0$ the vacuum permeability. The field is linear in the moments,
which are the optimization degrees of freedom (`dofs`). It is singular at the
dipole positions, varying as $|\mathbf r|^{-3}$, and no softening is applied, so
a trajectory or a surface must stay away from them. Dipoles are summed all at
once up to 2048 on a CPU or 8192 on an accelerator; larger arrays are summed in
chunks of 1024 or 2048, each recomputed in reverse mode, so the memory per point
stays bounded. `chunk_size` overrides this.

## Interpolated fields

`InterpolatedField` tabulates any Cartesian field once, on `nphi` toroidal
planes of one field period, `nr` radii in `R` and `nz` heights in `Z` (default
$32^3$, `R=(1, 2)`, `Z=(-0.5, 0.5)` m), and stores $(B_R, B_\phi, B_Z)$. It
evaluates them by $C^2$ tricubic B-splines, periodic in $\phi$ and not-a-knot in
$R$ and $Z$, that are exact at the nodes. For a smooth source, away from guard
regions, $\mathbf B$ then converges as $h^4$ and $\nabla\mathbf B$ as $h^3$ in
the grid spacing $h$. $\mathbf B$, $\nabla\mathbf B$ and the
guiding-centre quantities come from one $4\times4\times4$ stencil. Points outside
the $(R, Z)$ box return `NaN`.

With stellarator symmetry only half a period is evaluated, using
$B_R(R, -\phi, -Z) = -B_R(R, \phi, Z)$ and even $B_\phi$, $B_Z$. It is chosen
automatically only when `nphi` is even, $Z$ is symmetric and the source declares
the symmetry (coils built with `stellsym=True`); it is never inferred from field
values, and passing `stellsym=True` for another source skips that check.
A source that jumps across a surface, such as the exterior field of a
free-boundary equilibrium, takes `exclude=surface`: nodes inside the surface are
not evaluated, and within `guard` cells (default 3) of them, a dilation of the
excluded nodes, $\mathbf B$ comes from the source itself. `InterpolatedField.around(field, surface)` tabulates
$48\times48\times96$ nodes in the box of the surface plus a margin of 0.05 m.

## MRX and near-axis fields

`MRXField` evaluates a spline 2-form given by a map $\Phi$ from logical
coordinates $(r, \theta_l, \zeta)$ of one field period to Cartesian space. The
traced coordinates are $s = r^2$, $\theta = 2\pi\theta_l$ and
$\phi = 2\pi\zeta/n_{fp}$. With $D = \partial\Phi/\partial x$, $J = \det D$ and
the 2-form coefficients $\hat B$, the Cartesian field is $D\hat B/J$, with $D$ the
derivative with respect to the logical coordinates and $J$ signed. Field periods
are related by a rigid rotation. The chart is
singular at $s = 0$, and full-orbit models do not accept this field.

`NearAxisField` wraps a first-order NEARAX equilibrium in Boozer coordinates
$(r, \theta, \varphi)$. The position follows from the Frenet frame of the axis,
and $\mathbf B$ is $\partial\mathbf x/\partial(r, \theta, \varphi)$ applied to the
contravariant components, with the Jacobian from forward-mode differentiation.
It needs the NEARAX package (`essos[nearax]`), and full-orbit models do not
accept it.

## References

- R. B. White, The Theory of Toroidally Confined Plasmas, 3rd ed. (Imperial College Press, 2014).
- M. Landreman and W. Sengupta, J. Plasma Phys. 85, 815850601 (2019).
- S. P. Hirshman and J. C. Whitson, Phys. Fluids 26, 3553 (1983).
