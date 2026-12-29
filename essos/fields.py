from contextlib import contextmanager
import lzma
import os
from pathlib import Path
import sys
import tempfile
import jax
jax.config.update("jax_enable_x64", True)
from essos.coils import Curves
import jax.numpy as jnp
import numpy as np
from scipy import ndimage
from functools import partial
from jax import jit, jacfwd, grad, vmap, tree_util, lax
from jax.custom_batching import custom_vmap
from solvax import certified_root
from essos.constants import mu_0
from essos.surfaces import SurfaceRZFourier

def evaluate(field, points, quantity="B", chunk_size=None):
    """Evaluate a single-point field method on an array of points.

    ``points`` has shape ``(..., 3)`` in the field's own coordinates
    (Cartesian for coil fields, ``(s, theta, phi)`` for :class:`Vmec`), and
    ``quantity`` names any method that takes one point, such as ``"B"``,
    ``"AbsB"``, ``"dB_by_dX"`` or ``"B_contravariant"``. The method is mapped
    with ``jax.vmap`` over the flattened leading axes, so the result has shape
    ``points.shape[:-1] + single_point_result.shape``. It works with any field
    object, including :class:`Vmec`, and is differentiable and jittable.

    With ``chunk_size`` the points are mapped ``chunk_size`` at a time
    (``lax.map``) and each chunk is recomputed in reverse mode
    (``jax.checkpoint``), so the temporaries of a Biot-Savart sum, about
    chunk x coils x segments, are bounded by the chunk instead of the point
    count, also under ``grad``. ``None`` maps all points at once.
    """
    points = jnp.asarray(points)
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError(f"points must have shape (..., 3); got {points.shape}")
    if chunk_size is not None and (isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer))
                                   or chunk_size <= 0):
        raise ValueError(f"chunk_size must be None (all points at once) or a positive integer number of points, "
                         f"e.g. 1024; got {chunk_size!r}")
    method, flat = getattr(field, quantity), points.reshape((-1, 3))
    flat = vmap(method)(flat) if chunk_size is None else lax.map(
        jax.checkpoint(lambda x: method(x), prevent_cse=False), flat, batch_size=int(chunk_size))
    return flat.reshape(points.shape[:-1] + flat.shape[1:])


class MagneticField():
    """Base class of the magnetic fields. A subclass gives ``B(points)``, the Cartesian field in T at a point ``(x, y, z)``, and the rest (``AbsB``, ``dB_by_dX``, ``curl_B``, ``gc_quantities``, ``evaluate``, ...) follows from it."""
    coordinates = "cartesian"

    def __init__(self):
        pass

    @jit
    def sqrtg(self, points):
        raise NotImplementedError("sqrtg method not implemented")

    @jit
    def B(self, points):
        raise NotImplementedError("B method not implemented")

    @jit
    def B_covariant(self, points):
        return self.B(points)

    @jit
    def B_contravariant(self, points):
        return self.B(points)
    
    @jit
    def AbsB(self, points):
        return jnp.linalg.norm(self.B(points))
    
    @jit
    def dB_by_dX(self, points):
        return jacfwd(self.B)(points)
    
    @jit
    def dAbsB_by_dX(self, points):
        return grad(self.AbsB)(points)
    
    @jit
    def grad_B_covariant(self, points):
        return jacfwd(self.B_covariant)(points)
    
    @jit
    def curl_B(self, points):
        grad_B_cov=self.grad_B_covariant(points)
        return jnp.array([grad_B_cov[2][1] - grad_B_cov[1][2],
                          grad_B_cov[0][2] - grad_B_cov[2][0],
                          grad_B_cov[1][0] - grad_B_cov[0][1]])/self.sqrtg(points)

    @jit
    def curl_b(self, points):
        return self.curl_B(points) / self.AbsB(points) + jnp.cross(self.B_covariant(points), jnp.array(self.dAbsB_by_dX(points))) / self.AbsB(points)**2 / self.sqrtg(points)
    
    @jit
    def kappa(self, points):
        return -jnp.cross(self.B_contravariant(points), self.curl_b(points)) * self.sqrtg(points) / self.AbsB(points)
    
    @jit
    def gc_quantities(self, points):
        """Field quantities of the guiding-center equations at one point.

        Returns ``(B_covariant, B_contravariant, |B|, grad|B|, curl b, kappa,
        sqrtg)``. This generic version calls the individual methods; fields
        that can form all of them from one evaluation of B and its gradient
        (see :class:`BiotSavart`) override it.
        """
        return (
            self.B_covariant(points),
            self.B_contravariant(points),
            self.AbsB(points),
            self.dAbsB_by_dX(points),
            self.curl_b(points),
            self.kappa(points),
            self.sqrtg(points),
        )

    @jit
    def to_xyz(self, points):
        raise NotImplementedError("to_xyz method not implemented")

    def evaluate(self, points, quantity="B", chunk_size=None):
        """``quantity`` at every point of a ``(..., 3)`` array; see :func:`evaluate`."""
        return evaluate(self, points, quantity, chunk_size)


def _gc_from_jacobian(field, jacobian):
    """Guiding-center quantities from B and dB/dX in Cartesian coordinates (sqrtg = 1)."""
    magnitude = jnp.linalg.norm(field)
    grad_magnitude = jacobian.T @ (field / magnitude)
    curl_field = jnp.array([jacobian[2, 1] - jacobian[1, 2],
                            jacobian[0, 2] - jacobian[2, 0],
                            jacobian[1, 0] - jacobian[0, 1]])
    curl_unit = curl_field / magnitude + jnp.cross(field, grad_magnitude) / magnitude**2
    curvature = -jnp.cross(field, curl_unit) / magnitude
    return field, field, magnitude, grad_magnitude, curl_unit, curvature, 1.0


def _cartesian_gc_quantities(field, points):
    """``gc_quantities`` of a Cartesian field (sqrtg = 1) from one forward-mode Jacobian of ``field.B``."""
    jacobian, value = jacfwd(lambda x: (field.B(x),) * 2, has_aux=True)(jnp.asarray(points))
    return _gc_from_jacobian(value, jacobian)


def _biot_savart(points, gamma, gamma_dash, currents, chunk=None):
    """Biot-Savart field at one point, summed ``chunk`` coils at a time.

    Accelerators sum all coils in one step. CPU uses one step for up to 10 coils and groups of 8 above that.
    For 9 or 10 coils, pass ``chunk=8`` to limit the temporary coil dimension to 8.
    The current-weighted sum is a contraction on CPU, 2-3x faster there under jacfwd, and a broadcast product on GPU.
    Each scan step is checkpointed, so only chunk x quadrature temporaries are live, also in reverse mode.
    The last chunk is filled with zero-current copies of the last coil.
    """
    cpu = jax.default_backend() == "cpu"
    chunk = min(chunk or (8 if cpu and gamma.shape[0] > 10 else gamma.shape[0]), gamma.shape[0])
    pad = -gamma.shape[0] % chunk
    fill = lambda a, v: jnp.concatenate([a, jnp.repeat(v, pad, axis=0)]).reshape(-1, chunk, *a.shape[1:])
    xs = (fill(gamma, gamma[-1:]), fill(gamma_dash, gamma_dash[-1:]), fill(currents, jnp.zeros(1, currents.dtype)))
    x = jnp.asarray(points)

    def step(B, c):
        g, gd, i = c
        dif = (x - g).T
        dB = jnp.cross(gd.T, dif, axisa=0, axisb=0, axisc=0) / jnp.linalg.norm(dif, axis=0)**3
        return B + (jnp.einsum("i,bai->b", i, dB) if cpu else jnp.sum(dB * i, axis=(1, 2))), None

    # The carry starts from the first chunk, not from zeros: inside a user's shard_map a zero carry is
    # unvarying over the mesh axes while the chunk sum varies, and scan rejects the type change.
    B = step(0.0, [a[0] for a in xs])[0]
    B = lax.scan(jax.checkpoint(step), B, [a[1:] for a in xs])[0] if len(xs[0]) > 1 else B
    return 1e-7 * B / gamma.shape[1]


class BiotSavart(MagneticField):
    """Biot-Savart field of the filament coils ``coils`` (a :class:`essos.coils.Coils`), with ``B(points)`` and the vector potential ``A(points)`` in Cartesian coordinates. Its ``dofs`` are those of the coils."""
    def __init__(self, coils):
        self.coils = coils
        self._r_axis = None
        self._z_axis = None
    
    @property
    def dofs(self):
        return self.coils.dofs
    
    @dofs.setter
    def dofs(self, new_dofs):
        self.coils.dofs = new_dofs

    @jit
    def sqrtg(self, points):
        return 1.
    
    @jit
    def gc_quantities(self, points):
        """Guiding-center field quantities from one pass over the coils.

        The separate methods each rebuild B and its Jacobian (``kappa`` even
        recomputes ``curl_b``). Here a single forward-mode Jacobian yields B
        and dB/dX together, and in Cartesian coordinates (sqrtg = 1)
        ``grad|B|`` = (dB/dX)^T b, curl b = curl ``B/|B|`` + B x ``grad|B|/|B|^2`` and
        kappa = -B x curl b / ``|B|`` follow algebraically.
        """
        return _cartesian_gc_quantities(self, points)

    @jit
    def B(self, points):
        return _biot_savart(points, self.coils.gamma, self.coils.gamma_dash, self.coils.currents)

    @jit
    def A(self, points):
        """Cartesian filament vector potential [T m] at a point [m].

        Uses the same periodic coil quadrature and currents as :meth:`B`,
        so ``curl(A) = B``. Open-path integrals depend on this gauge. Refine both
        coil and path quadrature before using a flux derivative.
        """
        distance = jnp.linalg.norm(jnp.asarray(points) - self.coils.gamma, axis=-1)
        tangent_over_distance = self.coils.gamma_dash / distance[..., None]
        potential = jnp.einsum('i,ijk->jk', self.coils.currents * 1e-7,
                               tangent_over_distance)
        return jnp.mean(potential, axis=0)

    @jit
    def b_cyl(self, R, phi, Z):
        """Return ``(B_R, B_phi, B_Z)`` on broadcast cylindrical arrays.

        This field-provider interface lets VMEC/NESTOR evaluate ESSOS coils
        directly on a changing plasma boundary without writing an mgrid file.
        It uses the same traceable Biot--Savart graph as :meth:`B`, so coil
        shape and current derivatives are retained.
        """
        R, phi, Z = jnp.broadcast_arrays(R, phi, Z)
        xyz = jnp.stack((R * jnp.cos(phi), R * jnp.sin(phi), Z), axis=-1)
        B = evaluate(self, xyz)
        br = B[..., 0] * jnp.cos(phi) + B[..., 1] * jnp.sin(phi)
        bp = -B[..., 0] * jnp.sin(phi) + B[..., 1] * jnp.cos(phi)
        return br, bp, B[..., 2]

    @property
    def r_axis(self):
        if self._r_axis is None:
            self._r_axis = jnp.mean(jnp.sqrt(vmap(lambda dofs: dofs[0, 0]**2 + dofs[1, 0]**2)(self.coils.dofs_curves)))
        return self._r_axis

    @property
    def z_axis(self):
        if self._z_axis is None:
            self._z_axis = jnp.mean(vmap(lambda dofs: dofs[2, 0])(self.coils.dofs_curves))
        return self._z_axis    

    @jit
    def to_xyz(self, points):
        return points
    
    def _tree_flatten(self):
        children = (self.coils,)
        aux_data = {}
        return (children, aux_data)
    
    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)

tree_util.register_pytree_node(BiotSavart,
                               BiotSavart._tree_flatten,
                               BiotSavart._tree_unflatten)


def section_flux(field, vertices, phi=0.0, *, order=4):
    """Integrate physical ``B_phi dR dZ`` over a simple section polygon.

    ``field.B(xyz)`` must return Cartesian components in tesla; ``vertices``
    is an unclosed ``(n, 2)`` array of physical ``(R, Z)`` coordinates in
    metres. Counterclockwise vertex order gives the positive planar integral;
    reversing it changes the sign. For a +e_phi section normal, the equivalent
    vector-potential circulation follows the *clockwise* boundary in R,Z.
    There is no extra R in this surface integral.

    Signed fan triangles and a tensor Gauss rule on each Duffy-transformed
    triangle include both field and vertex derivatives. ``order`` is static.
    The polygon must be simple, and the field must be regular on its entire
    fan, including any signed triangles outside a concave polygon. Boundary
    resolution, self-intersections and lobe/branch identity are caller-owned
    gates; this quadrature does not locate or qualify a turnstile.
    """
    vertices = jnp.asarray(vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or vertices.shape[0] < 3:
        raise ValueError("vertices must have shape (n, 2), with n >= 3")
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = jnp.asarray((nodes + 1) / 2), jnp.asarray(weights / 2)
    center = jnp.mean(vertices, axis=0)
    first, second = vertices - center, jnp.roll(vertices, -1, axis=0) - center
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    points = center + nodes[None, :, None, None] * (
        first[:, None, None, :] + nodes[None, None, :, None] * (second - first)[:, None, None, :]
    )
    R, Z = points[..., 0], points[..., 1]
    xyz = jnp.stack((R * jnp.cos(phi), R * jnp.sin(phi), Z), axis=-1)
    magnetic = vmap(field.B)(xyz.reshape((-1, 3))).reshape(xyz.shape)
    toroidal = -magnetic[..., 0] * jnp.sin(phi) + magnetic[..., 1] * jnp.cos(phi)
    return jnp.einsum("e,euv,u,u,v->", cross, toroidal, nodes, weights, weights)
    
@jit
def d_dtheta_fft(f_theta):
    ntheta = f_theta.shape[-1]
    k = jnp.fft.fftfreq(ntheta, d=1.0/ntheta)     # integer modes
    Fk = jnp.fft.fft(f_theta, axis=-1)
    dF = (1j * k) * Fk
    return jnp.fft.ifft(dF, axis=-1).real * (2*jnp.pi)

@jit
def d2_dtheta2_fft(f_theta):
    ntheta = f_theta.shape[-1]
    k = jnp.fft.fftfreq(ntheta, d=1.0/ntheta)     # integer modes
    Fk = jnp.fft.fft(f_theta, axis=-1)
    d2F = -(k**2) * Fk
    return jnp.fft.ifft(d2F, axis=-1).real * (2*jnp.pi)**2

@jit
def gamma_dash_from_gamma(gamma):
    return jnp.stack([
        d_dtheta_fft(gamma[..., 0]),
        d_dtheta_fft(gamma[..., 1]),
        d_dtheta_fft(gamma[..., 2]),
    ], axis=-1)

@jit
def gamma_dashdash_from_gamma(gamma):
    return jnp.stack([
        d2_dtheta2_fft(gamma[..., 0]),
        d2_dtheta2_fft(gamma[..., 1]),
        d2_dtheta2_fft(gamma[..., 2]),
    ], axis=-1)

class BiotSavart_from_gamma(MagneticField):
    """Biot-Savart field of closed filaments given by their points ``gamma`` of shape ``(n_coils, n_points, 3)`` and ``currents``, with the derivatives of the curve taken by FFT when not given."""
    def __init__(self, gamma, gamma_dash=None, gamma_dashdash=None, currents=None):
        self.currents = currents
        self.gamma = gamma
        self._gamma_dash = gamma_dash
        self._gamma_dashdash = gamma_dashdash

        # Lazily computed caches behind the read-only properties below.
        self._coils_length = None
        self._coils_curvature = None
        self._r_axis = None
        self._z_axis = None

    def _tree_flatten(self):
        return (self.gamma, self._gamma_dash, self._gamma_dashdash, self.currents), None

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        return cls(*children)

    @property
    def gamma_dash(self):
        if self._gamma_dash is None:
            self._gamma_dash = gamma_dash_from_gamma(self.gamma)
        return self._gamma_dash

    @property
    def gamma_dashdash(self):
        if self._gamma_dashdash is None:
            self._gamma_dashdash = gamma_dashdash_from_gamma(self.gamma)
        return self._gamma_dashdash

    @property
    def coils_length(self):
        if self._coils_length is None:
            self._coils_length = jnp.array([jnp.mean(jnp.linalg.norm(d1gamma, axis=1)) for d1gamma in self.gamma_dash])
        return self._coils_length

    @property
    def coils_curvature(self):
        if self._coils_curvature is None:
            self._coils_curvature = vmap(Curves.compute_curvature)(self.gamma_dash, self.gamma_dashdash)
        return self._coils_curvature
    
    @property
    def r_axis(self):
        if self._r_axis is None:
            self._r_axis = jnp.average(jnp.linalg.norm(jnp.average(self.gamma, axis=1)[:, 0:2], axis=1))
        return self._r_axis
    
    @property
    def z_axis(self):
        if self._z_axis is None:
            self._z_axis = jnp.average(jnp.average(self.gamma, axis=1)[:, 2])
        return self._z_axis
    
    @partial(jit, static_argnames=['self'])
    def sqrtg(self, points):
        return 1.
    
    @partial(jit, static_argnames=['self'])
    def B(self, points):
        return _biot_savart(points, self.gamma, self.gamma_dash, self.currents)
    
    @partial(jit, static_argnames=['self'])
    def to_xyz(self, points):
        return points

def _radial_nodes(grid, table, xm, half_grid=False):
    """The scaled table and nodal slopes of the spline of :func:`_radial_interp` (a tridiagonal solve)."""
    m = np.asarray(xm).astype(int)
    k = np.minimum(m, 2 + m % 2)  # 2 p
    with jax.ensure_compile_time_eval():  # folded at trace time for a concrete table
        if half_grid:
            table = table[1:]
        scaled = table / jnp.where(grid > 0, grid, 1.0)[:, None]**(k / 2)
        if not half_grid:
            scaled = scaled.at[0].set(jnp.where(m > 0, 2 * scaled[1] - scaled[2], scaled[0]))
        # Nodal slopes (per grid interval) of the C2 cubic spline: the first interval keeps the linear form that the
        # axis rows above are extrapolated with, the last one is a parabola.
        n, step = len(grid), jnp.diff(scaled, axis=0)
        interior = np.r_[0, 0, np.ones(n - 3), 1.0]
        slope = lax.linalg.tridiagonal_solve(
            interior, np.r_[1, 1, 4 * np.ones(n - 3), 1], np.r_[interior[:-1], 0],
            jnp.concatenate([step[:1], step[:1], 3 * (scaled[3:] - scaled[1:-2]), 2 * step[-1:]]))
        return jnp.stack([scaled, slope])


def _radial_interp(s, grid, table, xm, half_grid=False, nodes=None):
    """Interpolate every Fourier mode of a wout table at ``s``, from its :func:`_radial_nodes` if given.

    ``table`` is on the full grid, or on the half grid with VMEC's unused
    first row (``half_grid=True``); both grids are uniform. Near the magnetic
    axis the modes of a regular scalar vanish as ``s**(m/2)``. Each mode is
    therefore divided by ``s**p``, interpolated and multiplied back,
    with ``p = min(m, 2 + m % 2) / 2``. For m > 0 the axis row of a
    full-grid table is replaced by the extrapolation of the next two rows.
    Interpolating the modes themselves leaves the m > 0 terms
    finite on the axis, where |B| then depends on theta.

    The interpolation is a cubic spline (linear in the first interval, a
    parabola in the last): it keeps the grid values and is C2 up to the LCFS
    (see below). With linear interpolation grad|B| jumps at every grid point, and a guiding center
    whose radial drift changes sign there chatters across it while the
    adaptive step shrinks to nothing; under vmap the whole batch then runs to
    max_steps.
    """
    m = np.asarray(xm).astype(int)
    k = np.minimum(m, 2 + m % 2)  # 2 p
    scaled, slope = _radial_nodes(grid, table, xm, half_grid) if nodes is None else nodes
    ds = grid[1] - grid[0]
    i = jnp.clip(jnp.floor((s - grid[0]) / ds).astype(int), 0, len(grid) - 2)
    u = (s - grid[i]) / ds
    t = jnp.minimum(u, 1.0)
    q = jnp.sqrt(jnp.maximum(s, jnp.finfo(jnp.result_type(s, float)).tiny))
    powers = jnp.stack([jnp.ones_like(q), q, q * q, q * q * q])  # q**(2 p) for 2 p = 0..3
    h = jnp.stack([(1 + 2 * t) * (1 - t)**2, t * (1 - t)**2, t * t * (3 - 2 * t), t * t * (t - 1)])
    # Past the last grid point (the half grid ends at s = 1 - ds/2) continue with a parabola that has the end
    # value, slope and curvature of the cubic, so the interpolant stays C2 up to the LCFS (a kink in the second
    # derivative gives the adaptive integrator an uncontrolled tangent error) instead of freezing there.
    over = jnp.maximum(u - 1.0, 0.0)
    beyond = over * slope[i + 1] + 0.5 * over**2 * (6 * (scaled[i] - scaled[i + 1]) + 2 * slope[i] + 4 * slope[i + 1])
    return (powers @ (k == np.arange(4)[:, None])) * (h[0] * scaled[i] + h[1] * slope[i]
                                                          + h[2] * scaled[i + 1] + h[3] * slope[i + 1] + beyond)

VMEC_WOUT_ARRAYS = ('bmnc', 'xm', 'xn', 'rmnc', 'zmns', 'bsubsmns', 'bsubumnc', 'bsubvmnc',
                    'bsupumnc', 'bsupvmnc', 'gmnc', 'xm_nyq', 'xn_nyq', 'Aminor_p')
# ARIES-CS reference of VMEC's volavgB [T] and Aminor_p [m]: the normalization of the reactor-scale wouts, as in VMEX.
ARIES_CS = (5.8646, 1.7044)
# Powers of (B scale, R scale) of the wout tables under the ideal-MHD similarity transform; partners scale alike.
VMEC_SCALING = {'bmnc': (1, 0), 'rmnc': (0, 1), 'zmns': (0, 1), 'gmnc': (0, 3), 'bsubsmns': (1, 1), 'bsubumnc': (1, 1),
                'bsubvmnc': (1, 1), 'bsupumnc': (1, -1), 'bsupvmnc': (1, -1), 'Aminor_p': (0, 1)}
VMEC_WOUT_PARTNERS = {'rmnc': 'rmns', 'zmns': 'zmnc', 'bmnc': 'bmns', 'gmnc': 'gmns',
                      'bsubsmns': 'bsubsmnc', 'bsubumnc': 'bsubumns', 'bsubvmnc': 'bsubvmns',
                      'bsupumnc': 'bsupumns', 'bsupvmnc': 'bsupvmns'}

def resolve_wout_path(path):
    """Return ``path`` or its ``.xz`` twin when ``path`` is missing."""
    resolved = Path(path)
    if not resolved.exists() and not str(resolved).endswith(".xz"):
        compressed = Path(f"{resolved}.xz")
        if compressed.is_file():
            return compressed
    return resolved


def open_wout_dataset(path):
    """Open a VMEC ``wout`` NetCDF file, transparently decompressing ``.nc.xz``."""
    from netCDF4 import Dataset

    resolved = resolve_wout_path(path)
    if str(resolved).endswith(".xz"):
        return Dataset(str(resolved), memory=lzma.decompress(resolved.read_bytes()))
    return Dataset(path if resolved == Path(path) else resolved)


@contextmanager
def wout_nc_path(path):
    """Yield a filesystem path to an uncompressed ``.nc`` file for external readers."""
    resolved = resolve_wout_path(path)
    if not str(resolved).endswith(".xz"):
        yield resolved
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        unpacked = Path(tmpdir) / resolved.name[:-3]
        unpacked.write_bytes(lzma.decompress(resolved.read_bytes()))
        yield unpacked


class Vmec():
    """VMEC equilibrium, including asymmetric Fourier partners, from a wout file, an
    in-memory wout object with the wout variable names (e.g. a VMEX ``WoutData``;
    no file is written and gradients flow) or live arrays (:meth:`from_arrays`).

    A DESC output (``.h5``) or a GVEC state (``*_State_*.dat``) is read without
    DESC or GVEC (:mod:`essos.equilibria`) and sampled on ``ns`` VMEC surfaces;
    with ``ns = 201`` ``|B|`` matches DESC's own to 1e-7 to 1e-6 of its peak, set by
    the radial spline near the axis and the edge (2e-8 between them in the
    precise QA and QH). Stellarator-symmetric equilibria only.

    The guiding-centre quantities come from one representation, the R, Z
    series and the B^contra (bsup) tables: B_cov = g_ij B^j with g_ij = e_i.e_j
    and ``|B|`` = sqrt(B_cov.B^contra), so that ``|B|^2`` = B_cov.B^contra holds to
    rounding and W = m v_par^2/2 + mu ``|B|`` is conserved by the equations of
    motion. The wout's bmnc and bsub tables are not used for that: VMEC2000
    low-pass filters B_u, B_v to the geometry spectrum before writing them
    (``jxbforce.f``), and they disagree with bsup by up to 1e-3. How far ``|B|``
    is from bmnc depends on the equilibrium: 4e-5 in the QA reactor file,
    2e-4 at the edge of ARIES-CS, 7e-4 at the edge of the 5% beta QH file.
    sqrt(g) is still the gmnc table, which differs from the determinant of
    d(xyz)/d(s, theta, phi) by 5e-4 (QA) to 1.5e-3 (QH, 5% beta) for
    s > 0.02 and by up to 1e-2 closer to the axis (ARIES-CS, s = 0.01).

    ``mode_tolerance`` drops a Fourier mode when, in every table of its set,
    its largest amplitude over the radial grid is below that fraction of the
    table's largest: R and Z for the geometry modes, and ``|B|``, sqrt(g) and the
    B components for the Nyquist modes. Evaluation cost scales with the
    number of modes kept. Use 0 for particle losses: in nearly symmetric fields
    they come mostly from the small symmetry-breaking modes, which a cut
    relative to the largest mode changes.
    """
    coordinates = "vmec"

    def __init__(self, wout_filename, ntheta=50, nphi=50, close=True, range_torus='full torus', mode_tolerance=0.0,
                 ns=201):
        if not isinstance(wout_filename, (str, os.PathLike)):  # an in-memory wout, e.g. a VMEX WoutData
            w, kwargs = wout_filename, dict(ntheta=ntheta, nphi=nphi, close=close, range_torus=range_torus,
                                            mode_tolerance=mode_tolerance)
            if bool(np.asarray(getattr(w, 'lasym', False))):
                kwargs.update({name: getattr(w, name) for name in VMEC_WOUT_PARTNERS.values()
                               if getattr(w, name, None) is not None})
            self.__dict__.update(Vmec.from_arrays(w.nfp, w.ns, *(getattr(w, name) for name in VMEC_WOUT_ARRAYS),
                                                  **kwargs).__dict__)
            return
        self.wout_filename = wout_filename
        self.nc = None if str(wout_filename).endswith('.dat') else open_wout_dataset(self.wout_filename)
        if self.nc is None or '__class__' in self.nc.variables:  # a GVEC state or a DESC output
            from essos import equilibria
            if self.nc is not None:
                self.nc.close()
            sample, *resolution = (equilibria.gvec if self.nc is None else equilibria.desc)(wout_filename)
            self.__dict__.update(Vmec.from_arrays(**equilibria.wout_arrays(sample, *resolution, ns=ns), ntheta=ntheta,
                                                  nphi=nphi, close=close, range_torus=range_torus,
                                                  mode_tolerance=mode_tolerance).__dict__)
            self.wout_filename = wout_filename
            return
        try:
            variables = self.nc.variables
            if 'rmnc' not in variables:
                raise ValueError(f"{wout_filename} is not a VMEC wout, a DESC output or a GVEC state")
            lasym = any(bool(np.asarray(variables[name][:]).item())
                        for name in ('lasym__logical__', 'lasym') if name in variables)
            if lasym and any(name not in variables for name in VMEC_WOUT_PARTNERS.values()):
                raise ValueError("Asymmetric wout is missing Fourier partner tables")
            partners = {name: jnp.array(variables[name][:]) for name in VMEC_WOUT_PARTNERS.values()
                        if name in variables and np.any(variables[name][:])}
            self._set_state(nfp=int(self.nc.variables["nfp"][0]), ns=int(self.nc.variables["ns"][0]),
                            ntheta=ntheta, nphi=nphi, close=close, range_torus=range_torus,
                            mode_tolerance=mode_tolerance,
                            **{name: jnp.array(self.nc.variables[name][:]) for name in VMEC_WOUT_ARRAYS}, **partners)
        except BaseException:
            self.nc.close()
            raise

    @classmethod
    def from_arrays(cls, nfp, ns, bmnc, xm, xn, rmnc, zmns, bsubsmns, bsubumnc, bsubvmnc,
                    bsupumnc, bsupvmnc, gmnc, xm_nyq, xn_nyq, Aminor_p,
                    ntheta=50, nphi=50, close=True, range_torus='full torus', mode_tolerance=0.0, **partners):
        """Build a differentiable VMEC field from in-memory wout arrays.

        Metadata and mode numbers must be concrete. Positive ``mode_tolerance``
        also requires concrete coefficient tables to select modes by amplitude.
        Optional sine/cosine partner tables use their wout names (e.g. ``bmns``).
        """
        self = cls.__new__(cls)
        self.wout_filename = None
        self.nc = None
        self._set_state(nfp=int(nfp), ns=int(ns), bmnc=bmnc, xm=xm, xn=xn, rmnc=rmnc, zmns=zmns,
                        bsubsmns=bsubsmns, bsubumnc=bsubumnc, bsubvmnc=bsubvmnc,
                        bsupumnc=bsupumnc, bsupvmnc=bsupvmnc, gmnc=gmnc, xm_nyq=xm_nyq,
                        xn_nyq=xn_nyq, Aminor_p=Aminor_p, ntheta=ntheta, nphi=nphi,
                        close=close, range_torus=range_torus, mode_tolerance=mode_tolerance, **partners)
        return self

    def _set_state(self, nfp, ns, bmnc, xm, xn, rmnc, zmns, bsubsmns, bsubumnc, bsubvmnc,
                   bsupumnc, bsupvmnc, gmnc, xm_nyq, xn_nyq, Aminor_p,
                   ntheta, nphi, close, range_torus, mode_tolerance=0.0, **partners):
        if ns < 3 or not 0 <= mode_tolerance < 1:
            raise ValueError("Require ns >= 3 and 0 <= mode_tolerance < 1")
        unknown = partners.keys() - VMEC_WOUT_PARTNERS.values()
        if unknown:
            raise TypeError(f"Unknown Fourier partner tables: {sorted(unknown)}")
        self.nfp = nfp
        self.bmnc = bmnc
        self.xm = xm
        self.xn = xn
        self.rmnc = rmnc
        self.zmns = zmns
        self.bsubsmns = bsubsmns
        self.bsubumnc = bsubumnc
        self.bsubvmnc = bsubvmnc
        self.bsupumnc = bsupumnc
        self.bsupvmnc = bsupvmnc
        self.gmnc = gmnc
        self.xm_nyq = xm_nyq
        self.xn_nyq = xn_nyq
        for name, partner in VMEC_WOUT_PARTNERS.items():
            table = partners.get(partner)
            if table is not None:
                table = jnp.asarray(table)
                if table.shape != getattr(self, name).shape:
                    raise ValueError(f"{partner} must match {name}.shape")
            setattr(self, partner, table)
        if mode_tolerance > 0:
            self._drop_small_modes(mode_tolerance)
        self.len_xm_nyq = len(self.xm_nyq)
        self.ns = ns
        self.s_full_grid = jnp.linspace(0, 1, self.ns)
        self.ds = self.s_full_grid[1] - self.s_full_grid[0]
        self.s_half_grid = self.s_full_grid[1:] - 0.5 * self.ds
        # Spline nodes of the summed tables, once per field: traced tables would repeat the solve in every evaluation.
        for tables, xm in ((self._GEOMETRY, self.xm), (self._NYQUIST, self.xm_nyq)):
            for name, (half_grid, _) in tables.items():
                for table in (name, VMEC_WOUT_PARTNERS[name]):
                    if getattr(self, table) is not None:
                        setattr(self, '_nodes_' + table, _radial_nodes(
                            self.s_half_grid if half_grid else self.s_full_grid, getattr(self, table), xm, half_grid))
        self.r_axis = self.rmnc[0, 0]
        self.z_axis = self.zmns[0, 0] if self.zmnc is None else self.zmnc[0, 0]
        with jax.ensure_compile_time_eval():
            self.mpol = int(jnp.max(self.xm))
            self.ntor = int(jnp.max(jnp.abs(self.xn)) / self.nfp)
        self.range_torus = range_torus
        self._surface = SurfaceRZFourier.from_vmec(self, ntheta=ntheta, nphi=nphi, close=close, range_torus=range_torus)
        self.Aminor_p = Aminor_p
        # The pytree children; the mode numbers stay static, as _radial_interp reads them as concrete values.
        self._arrays = tuple(k for k, v in vars(self).items() if isinstance(v, jax.Array)
                             and k not in ('xm', 'xn', 'xm_nyq', 'xn_nyq'))
        #self._classifier=SurfaceClassifier(self._surface,p=1,h=0.05)

    def _drop_small_modes(self, tolerance):
        for tables, numbers in ((('rmnc', 'zmns'), ('xm', 'xn')),
                                (('bmnc', 'gmnc', 'bsubsmns', 'bsubumnc', 'bsubvmnc', 'bsupumnc', 'bsupvmnc'),
                                 ('xm_nyq', 'xn_nyq'))):
            amplitude = [np.abs(np.asarray(getattr(self, name))) if getattr(self, VMEC_WOUT_PARTNERS[name]) is None
                         else np.hypot(np.asarray(getattr(self, name)), np.asarray(getattr(self, VMEC_WOUT_PARTNERS[name])))
                         for name in tables]
            amplitude = [a.max(axis=0) for a in amplitude]
            tables += tuple(VMEC_WOUT_PARTNERS[name] for name in tables
                            if getattr(self, VMEC_WOUT_PARTNERS[name]) is not None)
            keep = np.any([a > tolerance * a.max() for a in amplitude], axis=0)
            for name in tables + numbers:
                setattr(self, name, getattr(self, name)[..., keep])

    def scaled(self, b_scale=1.0, r_scale=1.0):
        """The similar equilibrium with every length times ``r_scale`` and ``|B|`` times ``b_scale`` (flux ``b_scale r_scale^2``),
        as VMEX ``scale_wout`` defines it: normalized flux, iota, beta and shapes do not change."""
        tables = {name: getattr(self, name) for name in (*VMEC_SCALING, *VMEC_WOUT_PARTNERS.values())
                  if name in VMEC_SCALING or getattr(self, name) is not None}
        for name, table in tables.items():
            p, q = VMEC_SCALING[name if name in VMEC_SCALING else next(k for k, v in VMEC_WOUT_PARTNERS.items() if v == name)]
            tables[name] = table * b_scale**p * r_scale**q
        surface = self._surface
        return Vmec.from_arrays(self.nfp, self.ns, xm=self.xm, xn=self.xn, xm_nyq=self.xm_nyq, xn_nyq=self.xn_nyq,
                                ntheta=surface.ntheta, nphi=surface.nphi, close=surface.close,
                                range_torus=self.range_torus, **tables)

    @property
    def volavgB(self):
        """Volume-rms ``|B|`` in T: the wout's ``volavgB``, or for a DESC or GVEC equilibrium the midpoint sum of
        ``B^2 |sqrt(g)|`` over ``|sqrt(g)|`` on 24 points per coordinate and one field period (1e-3 of the wout's)."""
        if self.nc is not None:
            return abs(float(self.nc.variables['volavgB'][()]))
        t = (np.arange(24) + 0.5) / 24
        s, theta, phi = np.meshgrid(t, 2 * np.pi * t, 2 * np.pi * t / self.nfp, indexing='ij')
        points = jnp.stack([s.ravel(), theta.ravel(), phi.ravel()], 1)
        B, g = jax.vmap(self.AbsB)(points), jnp.abs(jax.vmap(self.sqrtg)(points))
        return float(jnp.sqrt(jnp.sum(B**2 * g) / jnp.sum(g)))

    def scaled_to_aries_cs(self):
        """:meth:`scaled` to ARIES-CS size, as ``vmex --scale`` does by default: :attr:`volavgB` becomes
        ``ARIES_CS[0]`` = 5.8646 T and ``Aminor_p`` becomes ``ARIES_CS[1]`` = 1.7044 m."""
        return self.scaled(ARIES_CS[0] / self.volavgB, ARIES_CS[1] / float(self.Aminor_p))

    @property
    def surface(self):
        return self._surface

    # Nyquist tables: (on the half grid, cosine series).
    # The bsub tables are not summed: B_cov is built from the metric (see the class docstring).
    _NYQUIST = {'bmnc': (True, True), 'gmnc': (True, True), 'bsupumnc': (True, True), 'bsupvmnc': (True, True)}
    _GEOMETRY = {'rmnc': (False, True), 'zmns': (False, False)}

    @partial(jit, static_argnames=['self'])
    def _nyquist_series(self, points):
        """Each Nyquist table's Fourier sum at ``points`` and its (s, theta, phi) gradient.

        One set of angles, cosines, sines and radial weights serves every
        table and the gradients are analytic, so ``|B|``, sqrt(g), the B components
        and their derivatives cost one evaluation between them when traced
        together, and curl b and the curvature need no automatic differentiation.
        """
        return self._series(points, self._NYQUIST, self.xm_nyq, self.xn_nyq)

    def _series(self, points, tables, xm, xn):
        """Fourier sums of ``tables``, with their (s, theta, phi) gradient and Hessian (unused ones are not compiled)."""
        s, theta, phi = points
        angle = xm * theta - xn * phi
        cos, sin = jnp.cos(angle), jnp.sin(angle)
        mn = jnp.stack([xm, -xn])  # d/dtheta, d/dphi of the angle
        series = {}
        for name, (half_grid, is_cos) in tables.items():
            grid = self.s_half_grid if half_grid else self.s_full_grid
            total = None
            for partner, cosine in ((name, is_cos), (VMEC_WOUT_PARTNERS[name], not is_cos)):
                table = getattr(self, partner)
                if table is None:
                    continue
                nodes = getattr(self, '_nodes_' + partner)
                radial = lambda s: jax.jvp(lambda s: _radial_interp(s, grid, table, xm, nodes=nodes),
                                           (s,), (jnp.ones_like(s),))
                (f, df), (_, d2f) = jax.jvp(radial, (s,), (jnp.ones_like(s),))
                same, shifted = (cos, -sin) if cosine else (sin, cos)  # the term and its angular derivative
                mixed = (mn * df) @ shifted
                value = (f @ same, jnp.r_[df @ same, (mn * f) @ shifted],
                         jnp.vstack([jnp.r_[d2f @ same, mixed], jnp.c_[mixed, -(mn[:, None] * mn * f) @ same]]))
                total = value if total is None else tuple(a + b for a, b in zip(total, value))
            series[name] = total
        return series

    def _geometry_series(self, points):
        return self._series(points, self._GEOMETRY, self.xm, self.xn)

    def _basis(self, points):
        """Columns e_s, e_theta, e_phi of the Jacobian of :meth:`to_xyz`, and their derivatives d_k e_i at [:, i, k]."""
        geometry = self._geometry_series(points)
        R, dR, d2R = geometry['rmnc']
        _, dZ, d2Z = geometry['zmns']
        sin, cos = jnp.sin(points[2]), jnp.cos(points[2])
        radial, toroidal, z = jnp.array([cos, sin, 0.0]), jnp.array([-sin, cos, 0.0]), jnp.array([0.0, 0.0, 1.0])
        basis = jnp.outer(radial, dR) + jnp.outer(z, dZ) + jnp.outer(toroidal, R * z)
        rotation = jnp.outer(dR, z)  # d_i R delta_k,phi: the derivative of the toroidal unit vector
        hessian = (radial[:, None, None] * (d2R - R * jnp.outer(z, z)) + z[:, None, None] * d2Z
                   + toroidal[:, None, None] * (rotation + rotation.T))
        return basis, hessian

    @partial(jit, static_argnames=['self'])
    def _covariant(self, points):
        """B_cov = g B^contra, its gradient (component, derivative), |B|, grad |B|, B^contra and sqrt(g)."""
        series = self._nyquist_series(points)
        B_contra = jnp.array([0.0, series['bsupumnc'][0], series['bsupvmnc'][0]])
        grad_B_contra = jnp.stack([jnp.zeros(3), series['bsupumnc'][1], series['bsupvmnc'][1]])
        basis, d_basis = self._basis(points)
        metric, grad_metric = basis.T @ basis, jnp.einsum('aik,aj->ijk', d_basis, basis)
        grad_metric = grad_metric + grad_metric.transpose(1, 0, 2)  # d_k g_ij = d_k e_i.e_j + e_i.d_k e_j
        B_cov = metric @ B_contra
        grad_B_cov = jnp.einsum('ijk,j->ik', grad_metric, B_contra) + metric @ grad_B_contra
        AbsB = jnp.sqrt(B_cov @ B_contra)
        return (B_cov, grad_B_cov, AbsB, (grad_B_cov.T @ B_contra + grad_B_contra.T @ B_cov) / (2 * AbsB), B_contra,
                series['gmnc'][0])

    @partial(jit, static_argnames=['self'])
    def gc_quantities(self, points):
        """:meth:`MagneticField.gc_quantities` from one evaluation of the series, which each method repeats."""
        B_cov, grad_B_cov, AbsB, dAbsB, B_contra, sqrtg = self._covariant(points)
        curl_B = jnp.array([grad_B_cov[2][1] - grad_B_cov[1][2], grad_B_cov[0][2] - grad_B_cov[2][0],
                            grad_B_cov[1][0] - grad_B_cov[0][1]]) / sqrtg
        curl_b = curl_B / AbsB + jnp.cross(B_cov, dAbsB) / AbsB**2 / sqrtg
        return B_cov, B_contra, AbsB, dAbsB, curl_b, -jnp.cross(B_contra, curl_b) * sqrtg / AbsB, sqrtg

    @partial(jit, static_argnames=['self'])
    def B_covariant(self, points):
        return self._covariant(points)[0]

    @partial(jit, static_argnames=['self'])
    def B_contravariant(self, points):
        series = self._nyquist_series(points)
        B_sup_theta, B_sup_phi = series['bsupumnc'][0], series['bsupvmnc'][0]
        return jnp.array([0*B_sup_theta, B_sup_theta, B_sup_phi])

    @partial(jit, static_argnames=['self'])
    def sqrtg(self, points):
        return self._nyquist_series(points)['gmnc'][0]

    @partial(jit, static_argnames=['self'])
    def B(self, points):
        """Cartesian B = B^theta e_theta + B^phi e_phi, so that B.grad s = 0 exactly."""
        return self._basis(points)[0][:, 1:] @ self.B_contravariant(points)[1:]

    @partial(jit, static_argnames=['self'])
    def AbsB(self, points):
        return self._covariant(points)[2]
    
    @partial(jit, static_argnames=['self'])
    def dB_by_dX(self, points):
        return jacfwd(self.B)(points)


    
    @partial(jit, static_argnames=['self'])
    def dAbsB_by_dX(self, points):
        return self._covariant(points)[3]
    
    @partial(jit, static_argnames=['self'])
    def grad_B_covariant(self, points):
        return self._covariant(points)[1]
 
    @partial(jit, static_argnames=['self'])
    def curl_B(self, points):
        """curl B = (d_theta B_phi - d_phi B_theta, ...) / sqrt(g), with B_cov = g B^contra and sqrt(g) from gmnc.

        This is the curl of the metric-built field, not of VMEC's filtered bsub tables, so it does not hold
        J.grad s = 0 or a regular poloidal current on the axis to the level of those tables: sqrt(g) (curl B)^s is
        4.5e-2 at s = 0.5 in the QA reactor file (1.6e-6 from the tables), and sqrt(g) (curl B)^theta grows as about
        s^-0.6 towards the axis (14.9 at s = 1e-6). The guiding-centre equations see it only through
        B_cov.B* = ``|B|^2`` + (m v_par / q) B_cov.curl b, whose second term is below 5e-5 of ``|B|^2`` (QA) and 6e-3
        (ARIES-CS) for 3.5 MeV alphas, as with the tables.
        """
        grad_B_cov=self.grad_B_covariant(points)
        return jnp.array([grad_B_cov[2][1] -grad_B_cov[1][2],
                          grad_B_cov[0][2] -grad_B_cov[2][0],
                          grad_B_cov[1][0] -grad_B_cov[0][1]])/self.sqrtg(points)
    
    
    @partial(jit, static_argnames=['self'])
    def curl_b(self, points):
        return self.curl_B(points)/self.AbsB(points)+jnp.cross(self.B_covariant(points),jnp.array(self.dAbsB_by_dX(points)))/self.AbsB(points)**2/self.sqrtg(points)

    @partial(jit, static_argnames=['self'])
    def kappa(self, points):
        return -jnp.cross(self.B_contravariant(points),self.curl_b(points))*self.sqrtg(points)/self.AbsB(points)

    @partial(jit, static_argnames=['self'])
    def to_xyz(self, points):
        geometry = self._geometry_series(points)
        R, Z = geometry['rmnc'][0], geometry['zmns'][0]
        return jnp.array([R * jnp.cos(points[2]), R * jnp.sin(points[2]), Z])

    def _boundary_rz(self, theta, phi):
        """R, Z of the LCFS and their first two theta derivatives, on a theta array."""
        angle = self.xm * theta[..., None] - self.xn * phi
        cos, sin = jnp.cos(angle), jnp.sin(angle)
        m, zero = self.xm, jnp.zeros_like(self.xm, dtype=float)
        rc, zs = self.rmnc[-1], self.zmns[-1]
        rs = zero if self.rmns is None else self.rmns[-1]
        zc = zero if self.zmnc is None else self.zmnc[-1]

        def series(c, s):  # sum c cos + s sin, and its first two theta derivatives
            return cos @ c + sin @ s, cos @ (m * s) - sin @ (m * c), -(cos @ (m * m * c) + sin @ (m * m * s))

        (R, dR, d2R), (Z, dZ, d2Z) = series(rc, rs), series(zc, zs)
        return R, Z, dR, dZ, d2R, d2Z

    @partial(jit, static_argnames=['self'])
    def boundary_distance(self, xyz):
        """Signed distance [m] from a Cartesian point to the LCFS, in its phi = const plane.

        Positive inside. The nearest point of the LCFS cross-section is found
        on 64 poloidal nodes and refined by Newton iterations in theta, so the
        distance is smooth and exact to rounding near the surface: its zero
        is the LCFS of :meth:`to_xyz` at s = 1.
        """
        R, Z, phi = jnp.hypot(xyz[0], xyz[1]), xyz[2], jnp.arctan2(xyz[1], xyz[0])
        grid = jnp.linspace(0, 2 * jnp.pi, 64, endpoint=False)
        Rb, Zb = self._boundary_rz(grid, phi)[:2]
        theta = grid[jnp.argmin((R - Rb)**2 + (Z - Zb)**2)]

        def newton(theta, _):
            Rb, Zb, dR, dZ, d2R, d2Z = self._boundary_rz(theta, phi)
            slope = -(R - Rb) * dR - (Z - Zb) * dZ
            curvature = dR**2 + dZ**2 - (R - Rb) * d2R - (Z - Zb) * d2Z
            # Far from the LCFS a nearly flat distance minimum can send Newton
            # to the opposite side of the section. Limit each step to half a grid cell.
            step = slope / jnp.where(curvature > 0, curvature, dR**2 + dZ**2)
            limit = jnp.pi / grid.size
            return theta - jnp.clip(step, -limit, limit), None

        theta, _ = lax.scan(newton, theta, None, length=4)
        Rb, Zb, dR, dZ = self._boundary_rz(theta, phi)[:4]
        # VMEC's theta runs either way round; the sign of the enclosed area fixes the outward normal.
        with jax.ensure_compile_time_eval():
            Rc, _, _, dZc = self._boundary_rz(grid, 0.0)[:4]
            orientation = jnp.sign(jnp.sum(Rc * dZc))
        outward = orientation * ((R - Rb) * dZ - (Z - Zb) * dR)
        # At a simple crossing sign times distance loses the normal derivative.
        # Use the signed projection near the closest point and keep the inactive
        # norm away from (0, 0) even in reverse mode.
        tangent = jnp.hypot(dR, dZ)
        near = jnp.maximum(jnp.abs(R - Rb), jnp.abs(Z - Zb)) <= jnp.sqrt(jnp.finfo(R.dtype).eps) * tangent
        distance = jnp.hypot(jnp.where(near, 1., R - Rb), Z - Zb)
        return jnp.where(near, -outward / tangent, -jnp.sign(outward) * distance)

    @partial(jit, static_argnames=['self'])
    def flux_coordinates(self, xyz):
        """Invert :meth:`to_xyz`: a Cartesian point to (s, theta, phi), and the residual [m].

        Projected Newton iterations use (sqrt(s) cos theta, sqrt(s) sin theta)
        and start from the nearest of 12 x 32 cross-section nodes. Check the
        residual for clipped estimates, which have s <= 1 even outside the LCFS.
        The implicit derivative of (s, theta) requires an interior root with
        max R-Z error within 128 machine epsilons of the local half-width.
        Clipped or unresolved estimates and the axis (where theta is undefined)
        have zero (s, theta) derivatives. The residual is a diagnostic with
        zero derivative. Phi remains the Cartesian azimuth.
        """
        R, Z = jnp.hypot(xyz[0], xyz[1]), xyz[2]
        phi = jnp.mod(jnp.arctan2(xyz[1], xyz[0]), 2 * jnp.pi)
        target = jnp.array([R, Z])

        def rz(x, phi):
            p = self.to_xyz(jnp.array([x[0]**2 + x[1]**2, jnp.arctan2(x[1], x[0]), phi]))
            return jnp.array([jnp.hypot(p[0], p[1]), p[2]])

        def residual_at(x):
            return rz(x, phi) - target

        rho, theta = jnp.meshgrid(jnp.linspace(0.08, 1.0, 12), jnp.linspace(0, 2 * jnp.pi, 32, endpoint=False))
        seeds = jnp.stack([rho * jnp.cos(theta), rho * jnp.sin(theta)], -1).reshape(-1, 2)
        seed_rz = lax.stop_gradient(vmap(lambda x: rz(x, phi))(seeds))
        seed_errors = seed_rz - lax.stop_gradient(target)
        x = seeds[jnp.argmin(jnp.sum(seed_errors**2, axis=1))]

        def newton(x, _):
            error = residual_at(x)
            dx = jnp.linalg.solve(jacfwd(residual_at)(x), error)
            next_x = x - dx * jnp.minimum(1.0, 0.1 / (jnp.linalg.norm(dx) + 1e-300))
            # Stay in s <= 1: beyond it the extrapolated map can fold back over the plasma.
            projected = next_x / jnp.maximum(1.0, jnp.linalg.norm(next_x))
            return jnp.where(jnp.any(error), projected, x), None

        x, _ = lax.scan(newton, x, None, length=40)
        x = lax.stop_gradient(x)
        error = lax.stop_gradient(residual_at(x))
        half_width = jnp.max(jnp.ptp(seed_rz.reshape(32, 12, 2)[:, -1], axis=0)) / 2
        eps = jnp.finfo(x.dtype).eps
        tol = 128 * eps * half_width
        radius2 = x @ x
        interior = ((32 * eps)**2 < radius2) & (radius2 < 1 - 32 * eps) & (jnp.max(jnp.abs(error)) <= tol)

        # An inactive lane uses a constant identity equation so its transpose cannot send NaNs into a shared field.
        start = jnp.where(interior, x, jnp.array([0.5, 0.0]))

        def root_residual(u):
            return jnp.where(interior, residual_at(u), u - start)

        def polar(u):
            return jnp.array([u[0]**2 + u[1]**2, jnp.mod(jnp.arctan2(u[1], u[0]), 2 * jnp.pi)])

        root = certified_root(root_residual, start, solver=lambda _, u: u, tol=jnp.where(interior, tol, 0))
        s_theta = jnp.where(interior, polar(root.root), lax.stop_gradient(polar(x)))
        return jnp.append(s_theta, phi), jnp.linalg.norm(error)

@tree_util.register_static
class NearAxisField(MagneticField):
    """First-order pyQSC_JAX equilibrium in Boozer coordinates (r, theta, varphi).

    For a near_axis instance of pyqsc_jax or nearax, its new name, use the first-order
    magnitude at the helical angle and express both tensors in ordinary
    Boozer coordinates. Other providers, including subclasses, must supply
    ordinary Boozer components, magnitude and Jacobian themselves.

    Construct a new field for each equilibrium. Spatial derivatives use JAX.
    """
    coordinates = "near-axis"

    def __init__(self, qsc):
        self.qsc = qsc
        self.nfp = qsc.nfp
        # A pyQSC instance already has its defining module loaded. Avoid
        # importing an optional dependency for unrelated providers.
        modules = [sys.modules.get(f"{name}.near_axis") for name in ("nearax", "pyqsc_jax")]
        if type(qsc) not in [getattr(module, "near_axis", None) for module in modules]:
            self.B_covariant = qsc.B_covariant
            self.B_contravariant = qsc.B_contravariant
            self.AbsB = qsc.AbsB
            self.sqrtg = qsc.jacobian

    def AbsB(self, points):
        # The first-order magnitude uses the helical angle. Keep the
        # components in ordinary Boozer coordinates, as in to_xyz.
        r, theta, varphi = points
        q = self.qsc
        return q.B0 * (1 + r * q.etabar * jnp.cos(theta - (q.iota - q.iotaN) * varphi))

    def B_covariant(self, points):
        """Tangential first-order model retaining I = I2 r² and constant G."""
        return jnp.array([0., self.qsc.I2 * points[0]**2, self.qsc.G0])

    def _flux_factor(self, points):
        q = self.qsc
        return (q.G0 + q.iota * q.I2 * points[0]**2) / self.AbsB(points)**2

    def B_contravariant(self, points):
        return jnp.array([0., self.qsc.iota, 1.]) / self._flux_factor(points)

    def sqrtg(self, points):
        q = self.qsc
        return q.spsi * points[0] * q.B0 * self._flux_factor(points)

    def to_xyz(self, points):
        r, theta, varphi = points
        q = self.qsc
        # phi - varphi is periodic even when a field line makes several turns.
        period = 2 * jnp.pi / self.nfp
        phi = varphi + jnp.interp(varphi, q.varphi, q.phi - q.varphi, period=period)
        X = r * (q.X1c_untwisted * jnp.cos(theta) + q.X1s_untwisted * jnp.sin(theta))
        Y = r * (q.Y1c_untwisted * jnp.cos(theta) + q.Y1s_untwisted * jnp.sin(theta))
        R, Z, angle = q.Frenet_to_cylindrical_1_point(phi, X, Y)
        return jnp.array([R * jnp.cos(angle), R * jnp.sin(angle), Z])

    def B(self, points):
        return jacfwd(self.to_xyz)(points) @ self.B_contravariant(points)


tree_util.register_pytree_node(BiotSavart_from_gamma,
                               BiotSavart_from_gamma._tree_flatten,
                               BiotSavart_from_gamma._tree_unflatten)


class near_axis:
    def __init__(self, *args, **kwargs):
        raise ImportError(
            "The 'near_axis' class is in the NEARAX package. "
            "Please run 'pip install git+https://github.com/uwplasma/NEARAX.git' "
            "and import it via 'from nearax.near_axis import near_axis'."
        )


def _static_key(value):
    """A hashable stand-in for a static item: sequences and arrays (NumPy or JAX, which must be concrete) by shape and values."""
    if isinstance(value, (np.ndarray, jax.Array, list, tuple)):
        value = np.asarray(value)
        return value.shape, tuple(value.ravel().tolist())
    return value.item() if isinstance(value, np.generic) else value


class _VmecStatic:
    """Non-array state of a ``Vmec`` (mode counts, nfp, ...): equal when those are. The file handle and the
    boundary surface ride along but do not take part in the comparison."""
    __slots__ = ("items", "extra", "key")

    def __init__(self, items, extra):
        self.items, self.extra = items, extra
        self.key = tuple((k, _static_key(v)) for k, v in items)

    def __eq__(self, other):
        return isinstance(other, _VmecStatic) and self.key == other.key

    def __hash__(self):
        return hash(self.key)


_VMEC_UNCOMPARED = ("nc", "wout_filename", "_surface")


def _vmec_flatten(vmec):
    d = vars(vmec)
    names = d["_arrays"]
    items = tuple((k, v) for k, v in d.items() if k not in names and k not in _VMEC_UNCOMPARED)
    extra = tuple((k, d[k]) for k in _VMEC_UNCOMPARED if k in d)
    return tuple(d[k] for k in names), (names, _VmecStatic(items, extra))


def _vmec_unflatten(aux, children):
    names, static = aux
    vmec = object.__new__(Vmec)
    vmec.__dict__.update(static.items, **dict(static.extra), **dict(zip(names, children)))
    return vmec


# A pytree, so that Tracing's shared compilation takes the coefficient tables as arguments and is reused by every
# Vmec with the same shapes and mode counts.
tree_util.register_pytree_node(Vmec, _vmec_flatten, _vmec_unflatten)


@tree_util.register_pytree_node_class
class MRXField(MagneticField):
    """An MRX spline 2-form in coordinates ``(s, theta, phi)``.

    The map ``Phi`` takes logical coordinates ``(r, theta_l, zeta)`` in one
    field period to Cartesian space. The coordinates supplied to this field
    are ``s = r**2``, ``theta = 2*pi*theta_l`` and ``phi = 2*pi*zeta/nfp``.
    Here ``phi`` labels the map's toroidal sections. Its geometric azimuth
    can vary across a section. The chart is singular at ``s = 0``.

    ``basis.contract(raw, x)`` evaluates the logical 2-form coefficients
    ``Bhat`` at ``x``. With ``D = dPhi/dx`` and ``J = det(D)``, the Cartesian
    field is ``D @ Bhat / J``. The spline coefficients and the map are JAX
    pytree children so field evaluations can be differentiated through them.
    """

    coordinates = "mrx"

    def __init__(self, raw, basis, Phi, nfp):
        self.raw, self.basis, self.Phi, self.nfp = raw, basis, Phi, int(nfp)

    @classmethod
    def from_mrx(cls, geometry, checkpoint=None, resolution=(12, 16, 16), degree=3, *, zeta=None):
        """Load a checkpoint or compute the unit-L2 vacuum field on a VMEC or DESC domain.

        A checkpoint supplies the mesh. Pass its original geometry and toroidal
        coordinate convention (``zeta``) if it used a different MRX default.
        Install MRX with ``pip install git+https://github.com/ToBlick/mrx.git``.
        MRX defaults to float64 here unless ``MRX_DTYPE`` is already set.
        """
        os.environ.setdefault("MRX_DTYPE", "float64")
        from mrx.geometry import build_sequence

        if checkpoint is None:
            mesh = dict(ns=tuple(resolution), p=degree)
        else:
            from mrx.relaxation.loop import checkpoint_attrs
            mesh = dict(checkpoint_attrs(checkpoint))
            mesh.pop("step", None)
        if zeta is not None:
            mesh["zeta"] = zeta

        sequence = build_sequence(geometry, **mesh)
        # Older MRX versions returned the operators alongside the sequence.
        if isinstance(sequence, tuple):
            sequence, _ = sequence
        if checkpoint is None:
            from mrx.nullspace import compute_nullspaces
            compute_nullspaces(sequence)
        space = sequence.odd
        if checkpoint is None:
            dofs = space.nullspace(2)[0]
            dofs = dofs / space.l2_norm(dofs, 2)
        else:
            import h5py
            with h5py.File(checkpoint, "r") as state:
                dofs = jnp.asarray(state["B_n"][...])

        basis = space.basis_2
        raw = basis.raw_blocks(space.E(2).T @ dofs)
        return cls(raw, basis, sequence.map, sequence.nfp)

    def _logical(self, points):
        s, theta, phi = points
        r = jnp.sqrt(s)
        period_angle = 2 * jnp.pi / self.nfp
        zeta = phi / period_angle
        period = jnp.floor(zeta)
        cos = jnp.cos(period_angle * period)
        sin = jnp.sin(period_angle * period)
        rotation = jnp.array([[cos, -sin, 0.], [sin, cos, 0.], [0., 0., 1.]])
        logical = jnp.array([r, jnp.mod(theta / (2 * jnp.pi), 1.), zeta - period])
        scale = jnp.array([2 * r, 2 * jnp.pi, period_angle])
        return logical, rotation, scale

    def _frame(self, points):
        logical, rotation, scale = self._logical(points)
        derivative = jacfwd(self.Phi)(logical)
        return rotation @ derivative, jnp.linalg.det(derivative), self.basis.contract(self.raw, logical), scale

    @jit
    def to_xyz(self, points):
        logical, rotation, _ = self._logical(points)
        return rotation @ self.Phi(logical)

    @jit
    def B(self, points):
        derivative, jacobian, Bhat, _ = self._frame(points)
        return derivative @ Bhat / jacobian

    @jit
    def B_contravariant(self, points):
        _, jacobian, Bhat, scale = self._frame(points)
        return scale * Bhat / jacobian

    @jit
    def B_covariant(self, points):
        derivative, jacobian, Bhat, scale = self._frame(points)
        return derivative.T @ (derivative @ Bhat) / (jacobian * scale)

    @jit
    def sqrtg(self, points):
        logical, _, scale = self._logical(points)
        return jnp.linalg.det(jacfwd(self.Phi)(logical)) / jnp.prod(scale)

    def tree_flatten(self):
        return (self.raw, self.Phi), (self.basis, self.nfp)

    @classmethod
    def tree_unflatten(cls, aux, children):
        basis, nfp = aux
        raw, Phi = children
        return cls(raw, basis, Phi, nfp)


class ExternalField(MagneticField):
    """A Cartesian field from a batched source, traced one point at a time.

    ``source`` has ``b_cyl(R, phi, Z) -> (B_R, B_phi, B_Z)`` (a VMEX
    ``MgridField``), a batched ``B(points)`` for points of shape ``(n, 3)`` (a
    VMEX ``VmecExtender``), or is a callable ``xyz (n, 3) -> B (n, 3)``, in
    metres and tesla, traceable by JAX. The derivatives come from automatic
    differentiation (:class:`MagneticField`).

    With ``params`` (any pytree of numbers) the source is called with it as an
    extra last argument, ``source(xyz, params)`` or ``source.b_cyl(R, phi, Z, params)``.
    ``params`` are pytree children, so ``jax.grad`` differentiates with respect to
    them and instances with same-shaped params and the same source share one
    compilation. Without ``params`` the source is static metadata.
    """

    def __init__(self, source, params=None):
        self.source = source
        self.params = params

    @jit
    def sqrtg(self, points):
        return 1.

    @jit
    def to_xyz(self, points):
        return points

    @jit
    def B(self, points):
        extra = () if self.params is None else (self.params,)
        if hasattr(self.source, "b_cyl"):
            R, phi = jnp.hypot(points[0], points[1]), jnp.arctan2(points[1], points[0])
            BR, Bphi, BZ = (jnp.ravel(b)[0] for b in self.source.b_cyl(R[None], phi[None], points[2][None], *extra))
            return jnp.array([BR * jnp.cos(phi) - Bphi * jnp.sin(phi), BR * jnp.sin(phi) + Bphi * jnp.cos(phi), BZ])
        return getattr(self.source, "B", self.source)(points[None], *extra)[0]

    @jit
    def gc_quantities(self, points):
        """Guiding-center quantities from one forward-mode Jacobian of the source (Cartesian, sqrtg = 1)."""
        return _cartesian_gc_quantities(self, points)


tree_util.register_pytree_node(ExternalField,
                               lambda f: ((f.params,), f.source),
                               lambda source, children: ExternalField(source, children[0]))


def _coordinates(field):
    """The coordinates in which a field takes points and gives components: "vmec" (s, theta, phi) or "cartesian"."""
    return getattr(field, "coordinates", "cartesian")


def _point_dipoles(points, positions, moments, chunk=None):
    """Field of point dipoles at one point, summed in equal chunks of at most ``chunk`` dipoles.

    Each chunk is checkpointed, so only one chunk's temporaries are live, also in reverse mode. The last chunk is
    filled with zero-moment copies of the last dipole. The carry starts at zero times one dipole's field, so that
    inside a user's shard_map it varies over the same mesh axes as the chunk sums (see _biot_savart). Its gradient is
    stopped: otherwise reverse mode adds the start's moment cotangent, a second array of all moments, to the scan's.
    """
    n = positions.shape[0]
    if n == 0:
        return jnp.zeros(3, jnp.result_type(points, positions, moments))
    x = jnp.asarray(points)

    def dipole_sum(p, m):
        displacement = x - p
        distance_squared = jnp.sum(displacement**2, axis=1, keepdims=True)
        projection = jnp.sum(m * displacement, axis=1, keepdims=True)
        return jnp.sum((3 * projection * displacement - distance_squared * m) / distance_squared**2.5, axis=0)

    if chunk is None:  # on CPU smaller chunks are also faster; on GPU they only save memory
        cpu = jax.default_backend() == "cpu"
        chunk = n if n <= (2048 if cpu else 8192) else 1024 if cpu else 2048
    if chunk >= n:
        return (mu_0 / (4 * jnp.pi)) * dipole_sum(positions, moments)
    chunks = -(-n // chunk)
    chunk = -(-n // chunks)
    pad = chunks * chunk - n
    xs = (jnp.concatenate([positions, jnp.repeat(positions[-1:], pad, axis=0)]).reshape(chunks, chunk, 3),
          jnp.concatenate([moments, jnp.zeros((pad, 3), moments.dtype)]).reshape(chunks, chunk, 3))
    step = jax.checkpoint(lambda B, c: (B + dipole_sum(*c), None))
    B = lax.scan(step, lax.stop_gradient(0.0 * dipole_sum(positions[:1], moments[:1])), xs)[0]
    return (mu_0 / (4 * jnp.pi)) * B


@tree_util.register_pytree_node_class
class PointDipoleField(MagneticField):
    """Magnetic field of point dipoles in Cartesian coordinates.

    ``positions`` and ``moments`` have shape ``(n, 3)``, in metres and A m²
    respectively. The optimization degrees of freedom are the moments.
    At displacement ``r`` from a dipole of moment ``m``, its contribution is
    ``mu_0/(4*pi) * (3*(m . r)*r/|r|**5 - m/|r|**3)``. The field is singular
    at the dipole positions.

    With ``chunk_size``, dipoles are summed in equal chunks of at most that
    many, each chunk recomputed in reverse mode, so the temporaries per point
    stay bounded by the chunk for large permanent-magnet arrays, also under
    ``grad``. By default up to 2048 dipoles on CPU, or 8192 on accelerators,
    are summed at once and larger arrays in chunks of 1024 or 2048, chosen
    from ``jax.default_backend()`` rather than the device the field is on.
    """

    def __init__(self, positions, moments, chunk_size=None):
        self.positions = 1.0 * jnp.asarray(positions)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("Dipole positions must have shape (n, 3)")
        if chunk_size is not None and (isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer))
                                       or chunk_size <= 0):
            raise ValueError(f"chunk_size must be None or a positive integer; got {chunk_size!r}")
        self.chunk_size = None if chunk_size is None else int(chunk_size)
        self.dofs = moments

    @property
    def dofs(self):
        return self.moments

    @dofs.setter
    def dofs(self, moments):
        moments = 1.0 * jnp.asarray(moments)
        if moments.shape != self.positions.shape:
            raise ValueError("Dipole moments must have the same (n, 3) shape as positions")
        self.moments = moments

    @jit
    def B(self, points):
        return _point_dipoles(points, self.positions, self.moments, self.chunk_size)

    @jit
    def sqrtg(self, points):
        return 1.0

    @jit
    def to_xyz(self, points):
        return points

    @jit
    def gc_quantities(self, points):
        return _cartesian_gc_quantities(self, points)

    def tree_flatten(self):
        return (self.positions, self.moments), self.chunk_size

    @classmethod
    def tree_unflatten(cls, aux, children):
        field = cls.__new__(cls)
        field.positions, field.moments = children
        field.chunk_size = aux
        return field


class CombinedField(MagneticField):
    """Sum of several magnetic fields, traced as one.

    The usual case is a coil field plus a plasma contribution: ``B``,
    ``B_covariant`` and ``B_contravariant`` add over the fields, while the
    geometry helpers ``sqrtg`` and ``to_xyz`` come from the first field.
    Components add only in one basis, so every field must use the same
    coordinates: all Cartesian (coils, external, interpolated and mgrid fields)
    or all ``Vmec`` fields on one and the same coordinate map (identical
    R, Z(s, theta, phi), for example one equilibrium and a perturbation
    tabulated on its surfaces); ``sqrtg`` and ``to_xyz`` come from the first
    field. Two different equilibria are not checked and give meaningless sums.
    A Cartesian/VMEC mix raises ``ValueError``. The coordinates of a field are
    its ``coordinates`` attribute.
    """

    def __init__(self, *fields):
        if len(fields) < 1:
            raise ValueError("CombinedField needs at least one field")
        if len({_coordinates(field) for field in fields}) > 1:
            raise ValueError("CombinedField needs fields in the same coordinates: all Cartesian or all VMEC (s, theta, phi)")
        self.fields = fields
        self.coordinates = _coordinates(fields[0])

    @jit
    def B(self, points):
        return sum(field.B(points) for field in self.fields)

    @jit
    def B_covariant(self, points):
        return sum(field.B_covariant(points) for field in self.fields)

    @jit
    def B_contravariant(self, points):
        return sum(field.B_contravariant(points) for field in self.fields)

    @jit
    def gc_quantities(self, points):
        """Fused guiding-centre quantities when every member provides them, else the generic path.

        Fused members are Cartesian (sqrtg = 1), so B and dB/dX of the sum come
        from one forward-mode pass and the quantities follow algebraically.
        """
        if self.coordinates != "cartesian" or any(
                getattr(type(f), "gc_quantities", MagneticField.gc_quantities) is MagneticField.gc_quantities
                for f in self.fields):
            return MagneticField.gc_quantities(self, points)
        return _cartesian_gc_quantities(self, points)

    @jit
    def sqrtg(self, points):
        return self.fields[0].sqrtg(points)

    @jit
    def to_xyz(self, points):
        return self.fields[0].to_xyz(points)

    def _tree_flatten(self):
        return (self.fields,), {}

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        return cls(*children[0], **aux_data)


tree_util.register_pytree_node(CombinedField,
                               CombinedField._tree_flatten,
                               CombinedField._tree_unflatten)


_POINCARE_S, _POINCARE_W = np.polynomial.legendre.leggauss(16)
_POINCARE_S, _POINCARE_W = 0.5 * (_POINCARE_S + 1), 0.5 * _POINCARE_W


def _has_vector_potential(field):
    if isinstance(field, TimeDependentField):
        return field.gauge is not None or all(_has_vector_potential(f) for f in field.fields)
    return hasattr(field, "A")


def _vector_potential(field, points):
    """The field's vector potential, or the Poincare gauge int_0^1 s B(s x) ds x x of a Cartesian field
    (16-point Gauss-Legendre), whose curl is B where B is divergence free along the segment from the origin."""
    if _has_vector_potential(field):
        return field.A(points)
    return sum(w * s * jnp.cross(field.B(s * points), points) for s, w in zip(_POINCARE_S, _POINCARE_W))


class TimeDependentField(MagneticField):
    """Time-modulated linear combination ``B(x, t) = sum_k w_k(t) B_k(x)`` of magnetic fields.

    ``waveforms`` may be a single callable returning a ``(len(fields),)`` weight vector or one scalar
    callable per field, taking ``(t)`` or ``(t, params)`` when ``params`` is provided. Faraday's law is on by
    default: tracing adds ``E_inductive(x, t) = -sum_k dw_k/dt A_k(x)``, with ``A_k`` the field's own vector
    potential (:meth:`BiotSavart.A`, from the source currents, which fixes the induced field). A field without
    ``A`` needs ``gauge="poincare"``, the gauge ``A_k(x) = int_0^1 s B_k(s x) ds x x`` about the origin: B and its
    curl are right, but the induced field then depends on where the origin is (by an electrostatic gradient;
    for a current loop 0.5 m off the origin it differs from the loop's own by 227%), so it is right only when the
    field is symmetric about the origin, as a uniform field. ``inductive=False`` drops the induced field, which
    is then inconsistent with ``dB/dt``.
    """

    def __init__(self, fields, waveforms, params=None, *, inductive=True, gauge=None):
        fields = tuple(fields) if isinstance(fields, (list, tuple)) else (fields,)
        if len(fields) < 1:
            raise ValueError("TimeDependentField needs at least one field")
        for field in fields:
            if not hasattr(field, "B_contravariant"):
                raise TypeError(f"TimeDependentField needs magnetic fields with B_covariant and B_contravariant "
                                f"(MagneticField subclasses or Vmec), got {type(field).__name__}")
        if len({_coordinates(field) for field in fields}) > 1:
            raise ValueError("TimeDependentField needs fields in the same coordinates")
        if not callable(waveforms):
            waveforms = tuple(waveforms)
            if len(waveforms) != len(fields):
                raise ValueError(f"waveforms length {len(waveforms)} must match fields length {len(fields)}")
        self.fields = fields
        self.waveforms = waveforms
        self.params = params
        self.inductive = bool(inductive)
        self.coordinates = _coordinates(fields[0])
        self.gauge = gauge
        if gauge not in (None, "poincare") or (gauge is not None and self.coordinates != "cartesian"):
            raise ValueError("gauge must be None or 'poincare' (Cartesian fields only)")
        if self.inductive and self.coordinates != "cartesian":
            raise ValueError("Faraday's law needs a vector potential, which fields in VMEC coordinates do not "
                             "provide: pass inductive=False")
        if self.inductive and gauge is None and not all(_has_vector_potential(f) for f in fields):
            raise ValueError("Faraday's law needs a vector potential: pass fields with A (BiotSavart), "
                             "gauge='poincare' for a field symmetric about the origin, or inductive=False")

    def _eval_waveform(self, fn, t):
        t_val = jnp.asarray(t, dtype=float)
        return fn(t_val) if self.params is None else fn(t_val, self.params)

    def weights(self, t=0.0):
        if callable(self.waveforms):
            return jnp.reshape(jnp.asarray(self._eval_waveform(self.waveforms, t), dtype=float), (len(self.fields),))
        return jnp.stack([jnp.squeeze(jnp.asarray(self._eval_waveform(w, t), dtype=float)) for w in self.waveforms])

    def dweights_dt(self, t=0.0):
        return jacfwd(self.weights)(jnp.asarray(t, dtype=float))

    @jit
    def B(self, points, t=0.0):
        ws = self.weights(t)
        return sum(ws[k] * f.B(points) for k, f in enumerate(self.fields))

    @jit
    def B_covariant(self, points, t=0.0):
        ws = self.weights(t)
        return sum(ws[k] * f.B_covariant(points) for k, f in enumerate(self.fields))

    @jit
    def B_contravariant(self, points, t=0.0):
        ws = self.weights(t)
        return sum(ws[k] * f.B_contravariant(points) for k, f in enumerate(self.fields))

    @jit
    def AbsB(self, points, t=0.0):
        return jnp.sqrt(jnp.dot(self.B_covariant(points, t), self.B_contravariant(points, t)))

    @jit
    def A(self, points, t=0.0):
        if self.coordinates != "cartesian" or (self.gauge is None and not all(_has_vector_potential(f) for f in self.fields)):
            raise ValueError("Vector potential needs fields with A (BiotSavart) or gauge='poincare' (Cartesian fields only)")
        ws = self.weights(t)
        return sum(ws[k] * _vector_potential(f, points) for k, f in enumerate(self.fields))

    @jit
    def E_inductive(self, points, t=0.0):
        if not self.inductive:
            return jnp.zeros(3, dtype=jnp.asarray(points, dtype=float).dtype)
        dws = self.dweights_dt(t)
        return -sum(dws[k] * _vector_potential(f, points) for k, f in enumerate(self.fields))

    @jit
    def dAbsB_by_dX(self, points, t=0.0):
        return grad(lambda x: self.AbsB(x, t))(points)

    @jit
    def grad_B_covariant(self, points, t=0.0):
        return jacfwd(lambda x: self.B_covariant(x, t))(points)

    @jit
    def curl_B(self, points, t=0.0):
        g = self.grad_B_covariant(points, t)
        return jnp.array([g[2, 1] - g[1, 2], g[0, 2] - g[2, 0], g[1, 0] - g[0, 1]]) / self.sqrtg(points)

    @jit
    def curl_b(self, points, t=0.0):
        b_abs = self.AbsB(points, t)
        return self.curl_B(points, t) / b_abs + jnp.cross(
            self.B_covariant(points, t), self.dAbsB_by_dX(points, t)
        ) / (b_abs**2 * self.sqrtg(points))

    @jit
    def kappa(self, points, t=0.0):
        return -jnp.cross(self.B_contravariant(points, t), self.curl_b(points, t)) * self.sqrtg(points) / self.AbsB(points, t)

    @jit
    def gc_quantities(self, points, t=0.0):
        if self.coordinates == "cartesian":
            jacobian, value = jacfwd(lambda x: (self.B(x, t),) * 2, has_aux=True)(jnp.asarray(points))
            return _gc_from_jacobian(value, jacobian)
        return (
            self.B_covariant(points, t),
            self.B_contravariant(points, t),
            self.AbsB(points, t),
            self.dAbsB_by_dX(points, t),
            self.curl_b(points, t),
            self.kappa(points, t),
            self.sqrtg(points),
        )

    @jit
    def sqrtg(self, points):
        return self.fields[0].sqrtg(points)

    @jit
    def to_xyz(self, points):
        return self.fields[0].to_xyz(points)

    def _tree_flatten(self):
        return (self.fields, self.params), (self.waveforms, self.inductive, self.coordinates, self.gauge)

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        obj = object.__new__(cls)
        obj.fields, obj.params = children
        obj.waveforms, obj.inductive, obj.coordinates, obj.gauge = aux_data
        return obj


tree_util.register_pytree_node(TimeDependentField,
                               TimeDependentField._tree_flatten,
                               TimeDependentField._tree_unflatten)


def _bspline_prefilter(n, periodic):
    """Matrix mapping n node values to cubic B-spline coefficients (periodic, or not-a-knot with 2 ghosts)."""
    if periodic:
        A = (4 * np.eye(n) + np.roll(np.eye(n), 1, 1) + np.roll(np.eye(n), -1, 1)) / 6
        return np.linalg.inv(A)
    A = np.zeros((n + 2, n + 2))
    for i in range(n):
        A[i, i:i + 3] = (1 / 6, 4 / 6, 1 / 6)
    A[n, :5] = A[n + 1, -5:] = (-1, 4, -6, 4, -1)  # third derivative continuous at the 2nd and penultimate knots
    return np.linalg.inv(A)[:, :n]


def _bspline_weights(u, n, periodic):
    """Indices, weights and derivative weights (per unit u) of the 4 cubic B-splines at grid coordinate u."""
    i = jnp.floor(u) if periodic else jnp.clip(jnp.floor(u), 0, n - 2)
    t = u - i
    i = i.astype(int) + jnp.arange(4)
    w = jnp.array([(1 - t)**3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3]) / 6
    dw = jnp.array([-(1 - t)**2, 3 * t**2 - 4 * t, -3 * t**2 + 2 * t + 1, t**2]) / 2
    return (i - 1) % n if periodic else i, jnp.stack((w, dw))


def _inside(surface, nfp, nphi, z, r):
    """Boolean (nphi, nz, nr) mask of the table nodes inside the toroidal ``surface`` (nearest cross-section, even-odd rule)."""
    g = np.asarray(surface.gamma)
    RR, ZZ, planes = np.hypot(g[..., 0], g[..., 1]), g[..., 2], np.mod(np.arctan2(g[:, 0, 1], g[:, 0, 0]), 2 * np.pi)
    zq, rq = np.meshgrid(z, r, indexing="ij")
    out = np.zeros((nphi,) + zq.shape, bool)
    for k, phi in enumerate(np.arange(nphi) * 2 * np.pi / (nfp * nphi)):
        d = np.abs(np.mod(planes - phi + np.pi, 2 * np.pi) - np.pi)
        pr, pz = RR[d.argmin()], ZZ[d.argmin()]
        qr, qz, nr_, nz_ = rq[..., None], zq[..., None], np.roll(pr, -1), np.roll(pz, -1)
        cross = ((pz > qz) != (nz_ > qz)) & (qr < (nr_ - pr) * (qz - pz) / np.where(nz_ == pz, 1, nz_ - pz) + pr)
        out[k] = cross.sum(-1) % 2 == 1
    return out


def _declared_stellsym(field):
    """Whether ``field`` is a coil field built with stellarator symmetry (``Coils(stellsym=True)``; every term of a sum)."""
    if isinstance(field, CombinedField):
        return all(map(_declared_stellsym, field.fields))
    return isinstance(field, BiotSavart) and bool(getattr(field.coils, "stellsym", False))


class InterpolatedField(MagneticField):
    """Any Cartesian field tabulated on a cylindrical grid and evaluated by tricubic B-splines.

    The source ``field`` (BiotSavart, CombinedField, MGrid, ExternalField, a
    dipole field, ...) is sampled once with ``field.B`` on ``nphi`` toroidal
    planes of one field period (``nfp``), ``nr`` radii in ``R=(rmin, rmax)``
    and ``nz`` heights in ``Z=(zmin, zmax)``; with ``stellsym`` only half a
    period is evaluated (Z must then be symmetric). By default (``None``) this
    is chosen when nphi is even, Z is symmetric and the source declares the
    symmetry: a ``BiotSavart`` of coils built with ``stellsym=True``, or a
    ``CombinedField`` of such fields. It is never inferred from field values,
    so any other source is tabulated on the full period unless
    ``stellsym=True`` is passed; ``self.stellsym`` records the choice. Points
    are evaluated in batches of ``chunk_size`` (by default sized to the source).
    The cylindrical components are interpolated by a C2 tricubic spline
    (periodic in phi, not-a-knot in R and Z) that is exact at the nodes, so B
    converges as h^4 and dB/dX as h^3. ``B``, ``dB_by_dX`` and the fused ``gc_quantities`` come from one 4x4x4
    stencil. Points outside the R, Z box return NaN (no extrapolation).

    A source that jumps across a surface (e.g. the exterior field of a
    free-boundary equilibrium, which differs inside the plasma) cannot be
    splined across the jump. Pass ``exclude=surface`` (anything with ``gamma``,
    e.g. the LCFS): nodes inside it are not evaluated, are filled with the
    nearest outside value in periodic grid indices, and every cell with a corner within
    ``guard`` cells of the excluded region is not read from the table: B and its
    Jacobian there come from the source itself (exact, at the cost of a direct
    evaluation, so the shell between the surface and a wall is always right).
    Beyond that margin the error is the interpolation error of the exterior
    field plus the ringing of the fill, which decays by about a factor 4 per
    cell.
    """

    def __init__(self, field=None, R=(1.0, 2.0), Z=(-0.5, 0.5), nr=32, nz=32, nphi=32, nfp=1,
                 stellsym=None, chunk_size=None, table=None, exclude=None, guard=3):
        (self.rmin, self.rmax), (self.zmin, self.zmax), self.nfp = map(float, R), map(float, Z), int(nfp)
        if field is not None and not isinstance(field, MagneticField):
            field = ExternalField(field)  # a batched source, e.g. a VMEX VmecExtender or MgridField
        dims = (nphi, nz, nr) if table is None else table.shape[:3]
        inside = None if exclude is None else _inside(exclude, nfp, dims[0], np.linspace(*Z, dims[1]), np.linspace(*R, dims[2]))
        if inside is not None:
            if guard < 0:
                raise ValueError("guard must be nonnegative")
            if inside.all():
                raise ValueError("No exterior grid nodes remain after exclusion")
        if table is None:
            symmetric_grid = nphi % 2 == 0 and np.isclose(self.zmin, -self.zmax)
            if stellsym and not symmetric_grid:
                raise ValueError("stellsym needs an even nphi and Z = (-zmax, zmax)")
            stellsym = bool(symmetric_grid and _declared_stellsym(field)) if stellsym is None else stellsym
            nph = nphi // 2 + 1 if stellsym else nphi
            phi, z, r = np.meshgrid(np.arange(nph) * 2 * np.pi / (nfp * nphi), np.linspace(*Z, nz),
                                    np.linspace(*R, nr), indexing="ij")
            xyz = jnp.stack((r * np.cos(phi), r * np.sin(phi), z), -1).reshape(-1, 3)
            keep = np.arange(len(xyz)) if exclude is None else np.flatnonzero(~inside[:nph].ravel())
            source = field.source if isinstance(field, ExternalField) and field.params is None and not hasattr(field.source, "b_cyl") else None
            batched = getattr(source, "B", source) if source is not None else vmap(field.B)  # one batched call is far cheaper than a vmap of single-point calls
            if chunk_size is None and source is not None:
                chunk_size = 256  # a batched source bounds its own temporaries; 64 to 256 points per call are equally fast
            elif chunk_size is None:  # as many points per batch as fit in ~64 MiB of the source's compiled temporaries
                temp = jit(batched).lower(xyz[:8]).compile().memory_analysis().temp_size_in_bytes
                chunk_size = max(1, 8 * 2**26 // max(1, temp))
            pts, size = xyz[keep], min(chunk_size, len(keep))
            pad = jnp.concatenate((pts, jnp.broadcast_to(pts[:1], (-len(pts) % size, 3))))
            B = jnp.zeros((len(xyz), 3)).at[keep].set(lax.map(batched, pad.reshape(-1, size, 3)).reshape(-1, 3)[:len(pts)]).reshape(phi.shape + (3,))
            c, s = jnp.cos(phi), jnp.sin(phi)
            table = jnp.stack((c * B[..., 0] + s * B[..., 1], c * B[..., 1] - s * B[..., 0], B[..., 2]), -1)
            if stellsym:  # B_R(R, -phi, -Z) = -B_R(R, phi, Z); B_phi, B_Z even
                table = jnp.concatenate((table, table[1:nphi // 2, ::-1][::-1] * jnp.array([-1., 1., 1.])))
        self.stellsym = bool(stellsym)  # whether only half a period was evaluated
        self.valid = jnp.ones((dims[0], dims[1] - 1, dims[2] - 1))  # float: a pytree leaf grad can pass through
        if exclude is not None:
            # The nearest exterior point can lie across the toroidal seam.
            n = dims[0]
            tiled = np.tile(inside, (3, 1, 1))
            nearest = ndimage.distance_transform_edt(tiled, return_distances=False, return_indices=True)[:, n:2*n]
            nearest[0] %= n
            table = jnp.where(~inside[..., None], table, table[tuple(nearest)])
            bad = inside
            if guard:
                padded = np.pad(inside, ((guard, guard), (0, 0), (0, 0)), mode="wrap")
                bad = ndimage.binary_dilation(padded, np.ones((3, 3, 3)), iterations=guard)[guard:-guard]
            bad = bad | np.roll(bad, -1, axis=0)
            self.valid = 1. - jnp.asarray(bad[:, :-1, :-1] | bad[:, 1:, :-1] | bad[:, :-1, 1:] | bad[:, 1:, 1:])
        self.field = field if exclude is not None and field is not None else None  # direct evaluation inside the guard band
        table = jnp.asarray(table)  # (nphi, nz, nr, 3) node values of (B_R, B_phi, B_Z), mgrid layout
        nphi, nz, nr, _ = table.shape
        c = jnp.einsum("pi,ijkc->pjkc", _bspline_prefilter(nphi, True), table)  # one axis at a time: no large intermediate
        c = jnp.einsum("zj,pjkc->pzkc", _bspline_prefilter(nz, False), c)
        self.coefficients = jnp.einsum("rk,pzkc->pzrc", _bspline_prefilter(nr, False), c)

    @property
    def table(self):
        """Cylindrical node values reconstructed from the spline coefficients.

        Field gradients are with respect to ``coefficients``. For gradients with respect
        to node samples, construct ``InterpolatedField(table=nodes, ...)`` inside the loss.
        Reading this property on a gradient object does not give node sensitivities.
        """
        # At a knot the cubic weights are (1, 4, 1)/6. R and Z have ghost coefficients.
        c = self.coefficients
        c = (c[:, :, :-2] + 4*c[:, :, 1:-1] + c[:, :, 2:])/6
        c = (c[:, :-2] + 4*c[:, 1:-1] + c[:, 2:])/6
        return (jnp.roll(c, 1, axis=0) + 4*c + jnp.roll(c, -1, axis=0))/6

    @classmethod
    def around(cls, field, surface, margin=0.05, n=48, **kwargs):
        """Tabulate ``field`` on ``n`` x ``n`` x ``2n`` nodes in the R, Z box of ``surface`` (e.g. a wall) plus ``margin`` [m]."""
        g = np.asarray(surface.gamma)
        R, z = np.hypot(g[..., 0], g[..., 1]), np.abs(g[..., 2]).max() + margin
        return cls(field, R=(R.min() - margin, R.max() + margin), Z=(-z, z),
                   **{"nr": n, "nz": n, "nphi": 2 * n, "nfp": surface.nfp, **kwargs})

    @classmethod
    def load(cls, filename):
        """Read a table written by :meth:`save` (``.npz``), a VMEC mgrid file (``.nc``) or an M3D-C1 run
        (``C1.h5``, its equilibrium tabulated by :func:`essos.m3dc1.field`)."""
        if str(filename).endswith(".h5"):
            from essos.m3dc1 import field
            return field(filename)
        if str(filename).endswith(".nc"):
            from essos.mgrid import MGrid
            g = MGrid.from_file(filename)
            return cls(R=(g.rmin, g.rmax), Z=(g.zmin, g.zmax), nfp=g.nfp, table=g.bvec)
        d = np.load(filename)
        return cls(R=d["R"], Z=d["Z"], nfp=int(d["nfp"]), table=d["table"])

    def save(self, filename):
        """Write current node samples to ``.npz`` or a VMEC mgrid ``.nc`` file.

        Reloading fits a not-a-knot spline. Edits to individual ghost coefficients
        that violate this boundary condition can change the fit between nodes.
        """
        table = np.asarray(self.table)
        if str(filename).endswith(".nc"):
            from essos.mgrid import MGrid
            nphi, nz, nr, _ = table.shape
            g = MGrid(nr=nr, nz=nz, nphi=nphi, nfp=self.nfp, rmin=self.rmin, rmax=self.rmax, zmin=self.zmin, zmax=self.zmax)
            g.add_field_cylindrical(*np.moveaxis(table, -1, 0))
            return g.write(filename)
        np.savez(filename, table=table, R=(self.rmin, self.rmax), Z=(self.zmin, self.zmax), nfp=self.nfp)

    @jit
    def sqrtg(self, points):
        return 1.

    @jit
    def to_xyz(self, points):
        return points

    @jit
    def B_and_dB_by_dX(self, points):
        """Cartesian B and its Jacobian dB_i/dx_j at one point, from one spline stencil."""
        x, y, z = points
        R, phi = jnp.hypot(x, y), jnp.arctan2(y, x)
        nphi, nz2, nr2, _ = self.coefficients.shape
        hp, hz, hr = 2 * jnp.pi / (self.nfp * nphi), (self.zmax - self.zmin) / (nz2 - 3), (self.rmax - self.rmin) / (nr2 - 3)
        ip, wp = _bspline_weights(phi / hp, nphi, True)
        iz, wz = _bspline_weights((z - self.zmin) / hz, nz2 - 2, False)
        ir, wr = _bspline_weights((R - self.rmin) / hr, nr2 - 2, False)
        C = self.coefficients[ip[:, None, None], iz[None, :, None], ir[None, None, :]]  # (4, 4, 4, 3)
        eps = 1e-9 * (self.rmax - self.rmin)  # the box faces belong to the box
        ok = (R >= self.rmin - eps) & (R <= self.rmax + eps) & (z >= self.zmin - eps) & (z <= self.zmax + eps)
        good = self.valid[ip[1], iz[0], ir[0]] > 0
        inbox, ok = ok, ok & good
        Cr = jnp.einsum("abrc,nr->nabc", C, wr)
        Cz = jnp.einsum("nabc,mb->nmac", Cr, wz)
        V = jnp.einsum("nmac,la->lmnc", Cz, wp)  # V[l, m, n] = d^l/dphi d^m/dZ d^n/dR of (B_R, B_phi, B_Z)
        b, dR, dphi, dZ = V[0, 0, 0], V[0, 0, 1] / hr, V[1, 0, 0] / hp, V[0, 1, 0] / hz
        c, s = jnp.cos(phi), jnp.sin(phi)
        rot = jnp.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        drot = jnp.array([[-s, -c, 0.], [c, -s, 0.], [0., 0., 0.]])
        dB_dcyl = jnp.stack((rot @ dR, rot @ dphi + drot @ b, rot @ dZ), -1)  # d B_xyz / d(R, phi, Z)
        dcyl_dx = jnp.array([[c, s, 0.], [-s / R, c / R, 0.], [0., 0., 1.]])
        # outside the box (or the guard band without a source): NaN, never an extrapolation; a where, not a NaN
        # factor, so the masked branch passes a zero cotangent in reverse mode instead of 0 * NaN
        B, J = jnp.where(ok, rot @ b, jnp.nan), jnp.where(ok, dB_dcyl @ dcyl_dx, jnp.nan)
        if self.field is not None:  # the guard band inside the box is evaluated directly from the source
            field, miss = self.field, inbox & ~good

            def one(p):
                J, B = jacfwd(lambda q: (field.B(q),) * 2, has_aux=True)(p)  # the value and its Jacobian from one evaluation
                return B, J

            @custom_vmap
            def direct(p, need):
                return lax.cond(need, one, lambda p: (jnp.full(3, jnp.nan), jnp.full((3, 3), jnp.nan)), p)

            @direct.def_vmap
            def _(size, batched, p, need):  # gather the points that need the source, evaluate them in batches of 32, skip empty batches
                p, need = (jnp.broadcast_to(a, (size,) + jnp.shape(a)[int(bt):]) if not bt else a for a, bt in zip((p, need), batched))
                count, pad = need.sum(), -size % 32
                idx = jnp.concatenate((jnp.nonzero(need, size=size, fill_value=0)[0], jnp.zeros(pad, int)))
                empty = lambda i: (jnp.full((32, 3), jnp.nan), jnp.full((32, 3, 3), jnp.nan))
                Bs, Js = lax.map(lambda a: lax.cond(a[1] * 32 < count, lambda i: vmap(one)(p[i]), empty, a[0]), (idx.reshape(-1, 32), jnp.arange(len(idx) // 32)))
                at = jnp.where(jnp.arange(len(idx)) < count, idx, size)  # padding is dropped
                return (jnp.full((size, 3), jnp.nan).at[at].set(Bs.reshape(-1, 3), mode="drop"),
                        jnp.full((size, 3, 3), jnp.nan).at[at].set(Js.reshape(-1, 3, 3), mode="drop")), (True, True)

            Bd, Jd = direct(points, miss)
            B, J = jnp.where(miss, Bd, B), jnp.where(miss, Jd, J)
        return B, J

    @jit
    def B(self, points):
        return self.B_and_dB_by_dX(points)[0]

    @jit
    def dB_by_dX(self, points):
        return self.B_and_dB_by_dX(points)[1]

    @jit
    def gc_quantities(self, points):
        return _gc_from_jacobian(*self.B_and_dB_by_dX(points))

    def _tree_flatten(self):
        return (self.coefficients, self.valid), (self.rmin, self.rmax, self.zmin, self.zmax, self.nfp, self.field, self.stellsym)

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        obj = object.__new__(cls)
        obj.coefficients, obj.valid = children
        obj.rmin, obj.rmax, obj.zmin, obj.zmax, obj.nfp, obj.field, obj.stellsym = aux_data
        return obj


tree_util.register_pytree_node(InterpolatedField, InterpolatedField._tree_flatten, InterpolatedField._tree_unflatten)
