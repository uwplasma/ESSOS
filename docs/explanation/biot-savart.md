# Biot-Savart fields and memory

## The quadrature

For coils $\boldsymbol\gamma_c(\theta)$, $\theta\in[0, 1)$, sampled at $N$
equally spaced points, `BiotSavart` evaluates

$$
\mathbf B(\mathbf x) = \frac{\mu_0}{4\pi}\sum_c I_c\int_0^1
\frac{\boldsymbol\gamma_c'(\theta)\times(\mathbf x - \boldsymbol\gamma_c(\theta))}
{|\mathbf x - \boldsymbol\gamma_c(\theta)|^3}\,d\theta
\approx \frac{\mu_0}{4\pi N}\sum_c I_c\sum_{k=1}^{N}
\frac{\boldsymbol\gamma_c'(\theta_k)\times(\mathbf x - \boldsymbol\gamma_c(\theta_k))}
{|\mathbf x - \boldsymbol\gamma_c(\theta_k)|^3},
$$

the periodic trapezoidal rule, spectrally accurate for smooth curves away from
the coils. The tangents of Fourier coils are exact; `BiotSavart_from_gamma`
differentiates sampled curves with FFTs, and `DiscretizedCoils`, whose degrees
of freedom are the sampled points, with central differences. The
tests compare the on-axis field of a circular loop, its derivatives and its
off-axis field with the elliptic-integral closed form. $\nabla\mathbf B$ and
the guiding-centre quantities ($\nabla|B|$, $\nabla\times\mathbf b$,
$\boldsymbol\kappa$) of any Cartesian field come from one forward-mode
Jacobian of $\mathbf B$ per point.

## Chunking

The sum over coils is a `lax.scan` over chunks of coils: 8 per step on a CPU,
where small temporaries are faster, and all at once on a GPU. Each step is
checkpointed, so only chunk x quadrature temporaries are alive, also in reverse
mode.

`B_on_surface`, and every normal-field loss built on it, splits the surface
points over the local devices and evaluates them in chunks with SOLVAX's
`chunk_map`, each chunk recomputed in reverse mode. The chunk holds all points
unless that needs more than an eighth of the free device memory (at most
1 GiB) at the measured 200 bytes per point and coil quadrature node of the
reverse pass. `ESSOS_SURFACE_CHUNK` or `chunk_size=` override it; `0` means all
points at once.

## Tabulated fields

`InterpolatedField(source, R=..., Z=..., nr, nz, nphi, nfp)` tabulates any
Cartesian field on a cylindrical grid and evaluates $\mathbf B$,
$d\mathbf B/d\mathbf x$ and the guiding-centre terms from a tricubic B-spline,
under `jit` and `grad`; it saves to `.npz` or MGRID. Coils built with
`stellsym=True` are tabulated on half a period. On a CPU it is faster than
Biot-Savart for long traces: for 3.5 MeV alphas in a reactor-size QA (16 coils
of 75 segments) a 32^3 table took about 2 CPU-s to build and tracing on one CPU
device about 180 ms per particle against 450 ms with Biot-Savart. The energy
error does not measure the interpolation error; trace again on a 1.5 times
finer grid and compare orbits (end points differed from Biot-Savart by about
1e-2, 1e-3 and 1e-4 m at 24^3, 32^3 and 48^3). On an A4000 GPU direct
Biot-Savart was faster.
