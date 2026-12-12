import os
import copy
from functools import lru_cache, partial
from operator import index
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.interpolate import RegularGridInterpolator
from jax import lax, tree_util, jit, vmap
from jax.sharding import Mesh
from solvax.autodiff import chunk_map
from essos.plot import fix_matplotlib_3d
import jaxkd


def _cacheable(*values):
    """Return false for values created while an outer JAX transform is tracing."""
    return not any(isinstance(leaf, jax.core.Tracer)
                   for leaf in tree_util.tree_leaves(values))


def _nonnegative_index(value, name):
    message = f"{name} must be a non-negative integer"
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(message)
    try:
        value = index(value)
    except TypeError as exc:
        raise TypeError(message) from exc
    if value < 0:
        raise ValueError(message)
    return value


@jit
def toroidal_flux(surface, field, idx=0) -> jnp.ndarray:
    """Signed magnetic flux through the poloidal loop at toroidal grid index idx.

    Integrate ``A . dx`` using the analytic theta tangent and periodic
    quadrature. For ``R = R0 + a cos(theta), Z = b sin(theta)`` the loop
    normal points in the negative toroidal direction: positive B_phi gives
    negative flux. The vector potential must be single-valued on the loop.
    """
    count = surface.ntheta - int(surface.close)
    if count < 2:
        raise ValueError('Toroidal flux requires at least two distinct theta points')
    curve = surface.gamma[idx, :count]
    tangent = surface.gammadash_theta[idx, :count]
    return 2 * jnp.pi * jnp.mean(jnp.sum(vmap(field.A)(curve) * tangent, axis=-1))


@jit
def poloidal_flux(surface, field, idx=0) -> jnp.ndarray:
    """Signed flux through the full toroidal loop at poloidal grid index idx.

    Integrate ``A . dx`` in increasing phi with periodic quadrature. A half
    period surface is an open arc and cannot define this flux; use a surface
    with ``range_torus='full torus'``. The vector potential must be
    single-valued on the full loop.
    """
    if surface.range_torus != 'full torus':
        raise ValueError("Poloidal flux requires range_torus='full torus'")
    count = surface.nphi - int(surface.close)
    if count < 2:
        raise ValueError('Poloidal flux requires at least two distinct phi points')
    curve = surface.gamma[:count, idx]
    tangent = surface.gammadash_phi[:count, idx]
    return 2 * jnp.pi * jnp.mean(jnp.sum(vmap(field.A)(curve) * tangent, axis=-1))


@lru_cache(maxsize=None)
def _device_mesh():
    """Every local device of the default backend, or None for one. Local devices, so that every task of a
    multi-process run evaluates its own loss."""
    devices = jax.local_devices()
    return Mesh(np.asarray(devices), ("points",)) if len(devices) > 1 else None


def _points_per_chunk(field, n_points):
    """How many points each device of B_on_surface evaluates at once: all of them unless that takes more than an eighth
    of the free memory of a device (at most 1 GiB; CPU devices share one memory, so they share the budget), at 200
    bytes per point and coil quadrature node, the measured cost of the reverse pass. ``ESSOS_SURFACE_CHUNK``
    overrides it; 0 means all points at once."""
    if os.environ.get("ESSOS_SURFACE_CHUNK", "").strip().isdigit():
        return int(os.environ["ESSOS_SURFACE_CHUNK"]) or n_points
    gamma = getattr(getattr(field, "coils", None), "gamma", None)
    if gamma is None:
        return n_points
    devices = jax.local_devices()
    stats = devices[0].memory_stats() or {}
    free = stats.get("bytes_limit", 0) - stats.get("bytes_in_use", 0)
    if free <= 0:
        free = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2
    per_point = 200 * int(np.prod(jnp.shape(gamma)[:-1])) * (len(devices) if devices[0].platform == "cpu" else 1)
    most = max(1, min(2**30, free // 8) // per_point)
    return -(-n_points // -(-n_points // most))  # equal chunks


def B_on_surface(surface, field, chunk_size=None):
    """``field.B`` at every point of ``surface``, shape ``(nphi, ntheta, 3)``.

    The points are split over the devices when there are several, and evaluated ``chunk_size`` at a time (default:
    from the free device memory, see ``ESSOS_SURFACE_CHUNK``), each chunk recomputed in reverse mode, so memory
    stays bounded on large surfaces and coil sets.
    """
    if chunk_size is not None:
        chunk_size = _nonnegative_index(chunk_size, "chunk_size")
    return _B_on_surface(surface, field, chunk_size)


@partial(jit, static_argnames=["chunk_size"])
def _B_on_surface(surface, field, chunk_size):
    points = surface.gamma.reshape(-1, 3)
    chunk = chunk_size or _points_per_chunk(field, len(points))
    mesh = _device_mesh()
    if chunk >= len(points) and mesh is None:
        B = vmap(field.B)(points)
    else:
        B = chunk_map(jax.checkpoint(lambda x: field.B(x)), points, chunk_size=min(chunk, len(points)), mesh=mesh)
    return B.reshape(surface.nphi, surface.ntheta, 3)


B_on_surface.clear_cache = _B_on_surface.clear_cache


@jit
def BdotN(surface, field):
    B_surface = B_on_surface(surface, field)
    B_dot_n = jnp.sum(B_surface * surface.unitnormal, axis=2)
    return B_dot_n

@jit
def BdotN_over_B(surface, field, **kwargs):
    B = B_on_surface(surface, field)
    return jnp.sum(B * surface.unitnormal, axis=2) / jnp.linalg.norm(B, axis=2)

def _surface_mean(surface, values):
    """Average of ``values`` (on the ``(nphi, ntheta)`` grid) over the whole torus.

    Theta is periodic, so a duplicated ``close=True`` end column is dropped.
    Over a full torus phi is treated the same way; over a half period with
    ``close=True`` both ends are sampled and the trapezoid rule is used.
    A half period with ``close=False`` is a midpoint grid. Surfaces without
    ``close``/``range_torus`` (e.g. VMEX's) are taken as open full-torus grids.
    Integrals over the torus are this mean times ``(2 pi)**2``, because the
    normal is taken with respect to theta and phi in radians and a
    half-period integrand repeats over the ``2 nfp`` half periods.
    """
    close = getattr(surface, "close", False)
    if close:
        values = values[:, :-1]
    if getattr(surface, "range_torus", "full torus") == "full torus" or not close:
        return jnp.mean(values[:-1] if close else values)
    weights = jnp.ones(values.shape[0]).at[jnp.array([0, -1])].set(0.5)
    return jnp.sum(weights @ values) / (jnp.sum(weights) * values.shape[1])

@jit
def _squared_flux_local(surface, field):
    return 0.5 * _surface_mean(surface, BdotN(surface, field)**2 / jnp.sum(B_on_surface(surface, field)**2, axis=2)
                                       * surface.area_element) * (2 * jnp.pi)**2

@jit
def _squared_flux_global(surface, field):
    return 0.5 * _surface_mean(surface, BdotN(surface, field)**2 * surface.area_element) * (2 * jnp.pi)**2

@jit
def _squared_flux_normalized(surface, field):
    return 0.5 * _surface_mean(surface, BdotN(surface, field)**2 * surface.area_element) / \
                 _surface_mean(surface, jnp.sum(B_on_surface(surface, field)**2, axis=2) * surface.area_element)

def SquaredFlux(surface, field, definition='local'):
    """Squared normal field on ``surface``.

    ``'quadratic flux'``: (1/2) int (B.n)^2 dS, in T^2 m^2.
    ``'local'``: (1/2) int (B.n)^2 / ``|B|^2`` dS, in m^2.
    ``'normalized'``: (1/2) int (B.n)^2 dS / int ``|B|^2`` dS, dimensionless.
    The integrals are over the whole torus in the units of ``area``.
    On a half-period grid the field is assumed stellarator symmetric.
    Breaking after v0.23.0: through v0.23.0 'quadratic flux' and 'local' omitted
    the (2 pi)^2 of the d(theta) d(phi) measure and were (2 pi)^2 smaller; divide
    a weight tuned for those values by (2 pi)^2 to keep the same optimum.
    """
    if definition == 'local':
        return _squared_flux_local(surface, field)
    elif definition == 'quadratic flux':
        return _squared_flux_global(surface, field)
    elif definition == 'normalized':
        return _squared_flux_normalized(surface, field)
    else:
        raise ValueError(f"Unknown definition: {definition}")

def surfacerzfourier_from_boundary(rbc, zbs, nfp, ntheta=30, nphi=30,
                                   close=False, range_torus="full torus", *, rbs=None, zbc=None, _cls=None):
    """Create a differentiable surface from VMEC ``rbc`` and ``zbs`` arrays.

    VMEC stores arrays as ``[n + ntor, m]`` and omits negative-``n`` modes
    when ``m=0``. ESSOS stores the same independent coefficients as flat mode
    vectors; this function performs only that ordering conversion.
    """
    rbc, zbs = jnp.asarray(rbc), jnp.asarray(zbs)
    if rbc.ndim != 2 or rbc.shape != zbs.shape or rbc.shape[0] % 2 != 1:
        raise ValueError("rbc and zbs must have equal shape (2*ntor+1, mpol+1)")
    ntor, mpol = (rbc.shape[0] - 1) // 2, rbc.shape[1] - 1
    def pack(table):
        table = jnp.asarray(table)
        if table.shape != rbc.shape:
            raise ValueError("Fourier partner arrays must match rbc.shape")
        return jnp.concatenate((table[ntor:, 0], table[:, 1:].T.ravel()))
    partners = {name: pack(table) for name, table in (('rs', rbs), ('zc', zbc)) if table is not None}
    cls = SurfaceRZFourier if _cls is None else _cls
    return cls(pack(rbc), pack(zbs), int(nfp), mpol, ntor, ntheta=ntheta, nphi=nphi,
                            close=close, range_torus=range_torus, **partners)

    

class SurfaceRZFourier:
    """Toroidal surface ``R(theta, phi)``, ``Z(theta, phi)`` from Fourier coefficients ``rc`` and ``zs`` (and ``rs``, ``zc`` when asymmetric), sampled on an ``ntheta`` by ``nphi`` grid, with its normals and areas."""
    def __init__(self, rc, zs, nfp, mpol, ntor, ntheta=30, nphi=30, close=True, range_torus='full torus',
                 scaling_type=2, scaling_factor=0, *, rs=None, zc=None):
        """Initialize a Fourier surface.

        Args:
            rc: cosine Fourier coefficients for R.
            zs: sine Fourier coefficients for Z.
            rs, zc: optional sine R and cosine Z coefficients for asymmetric surfaces.
            nfp: number of field periods.
            mpol: maximum poloidal mode number.
            ntor: maximum toroidal mode number.
            ntheta: number of theta grid points.
            nphi: number of phi grid points.
            close: whether the surface mesh includes the endpoint.
            range_torus: either ``'full torus'`` or ``'half period'``.
            scaling_type: norm used in the mode scaling. Accepted values are
                ``'L1'`` or ``1``, ``'L2'`` or ``2``, and ``'Linfty'`` or ``-1``.
            scaling_factor: exponential weight used in the scaling
                ``exp(scaling_factor * ||(xm, xn)||)``.

        Note:
            Dofs contain scaled ``rc, zs``, followed by any active ``rs, zc`` arrays.
        """

        assert isinstance(nfp, int) and nfp > 0, "nfp must be a positive integer."
        mpol = _nonnegative_index(mpol, "mpol")
        ntor = _nonnegative_index(ntor, "ntor")
        assert isinstance(ntheta, int) and ntheta > 0, "ntheta must be a positive integer."
        assert isinstance(nphi, int) and nphi > 0, "nphi must be a positive integer."
        assert isinstance(close, bool), "close must be a boolean."
        assert range_torus in ['full torus', 'half period'], f"Unknown range_torus: {range_torus}. Choose 'full torus' or 'half period'."
        self._initialize_state(
            rc,
            zs,
            nfp,
            mpol,
            ntor,
            ntheta,
            nphi,
            close,
            range_torus,
            self._normalize_scaling_type(scaling_type),
            scaling_factor, rs, zc,
        )

    def _initialize_state(self, rc, zs, nfp, mpol, ntor, ntheta, nphi, close, range_torus, scaling_type, scaling_factor, rs=None, zc=None):
        self._rc = rc
        self._zs = zs
        for name, table in (('rs', rs), ('zc', zc)):
            if table is not None and hasattr(table, 'shape') and table.shape != rc.shape:
                raise ValueError(f"{name} must match rc.shape")
            setattr(self, '_' + name, table)
        self._nfp = nfp
        self._mpol = mpol
        self._ntor = ntor

        self._gamma = None
        self._gammadash_theta = None
        self._gammadash_phi = None
        self._normal = None
        self._unitnormal = None
        self._area_element = None
        self._xm = None
        self._xn = None
        self._mode_numbers = None

        self._ntheta = ntheta
        self._nphi = nphi
        self._close = close
        self._range_torus = range_torus
        
        self._quadpoints_theta = None
        self._quadpoints_phi = None
        self._theta2d = None
        self._phi2d = None
        self._angles = None
        self._scaling_type = scaling_type
        self._scaling_factor = scaling_factor
        self._scaling = None

    @staticmethod
    def _normalize_scaling_type(scaling_type):
        """Map public scaling_type inputs to norm orders used internally."""
        if scaling_type == "L1" or scaling_type == 1:
            return 1
        if scaling_type == "L2" or scaling_type == 2:
            return 2
        if scaling_type == "Linfty" or scaling_type == -1 or scaling_type == jnp.inf:
            return jnp.inf
        raise ValueError(
            f"Unknown scaling_type: {scaling_type}. "
            "Expected 'L1', 1, 'L2', 2, 'Linfty', -1, or jnp.inf."
        )

    @staticmethod
    def _compute_scaling(xm, xn, scaling_type, scaling_factor):
        return jnp.exp(scaling_factor * jnp.linalg.norm(jnp.vstack([xm, xn]), ord=scaling_type, axis=0))


    @classmethod
    def from_input_file(cls, file, ntheta=30, nphi=30, close=True, range_torus='full torus',
                        *, mpol=None, ntor=None, max_mode=None):
        """Read the boundary of a VMEC input namelist.

        By default the surface is the boundary VMEC solves for: MPOL is a count,
        so VMEC keeps ``0 <= m <= MPOL-1`` and ``|n| <= NTOR`` (defaults 6 and 0)
        and ignores other coefficients. The surface holds the nonzero modes in
        that range, with asymmetric partners when LASYM is true. Explicit
        ``mpol`` and ``ntor`` are maximum surface mode numbers that replace
        these limits: smaller values truncate the boundary, larger values pad it
        with zeros or read coefficients VMEC would ignore. An index without an
        explicit limit keeps VMEC's limit. ``max_mode`` sets both.
        """
        from f90nml import Parser
        nml = Parser().read(file)['indata']

        def mode_limit(value, name):
            if value is not None and (isinstance(value, bool) or
                                      not isinstance(value, (int, np.integer)) or value < 0):
                raise ValueError(f'{name} must be a non-negative integer')
            return int(value) if value is not None else None

        mpol, ntor = mode_limit(mpol, 'mpol'), mode_limit(ntor, 'ntor')
        max_mode = mode_limit(max_mode, 'max_mode')
        if max_mode is not None:
            if any(value is not None and value != max_mode for value in (mpol, ntor)):
                raise ValueError('max_mode conflicts with mpol or ntor')
            mpol = ntor = max_mode

        # f90nml reverses Fortran's axes: rows vary m, entries within a row
        # vary n. Each family can have its own lower bounds and ragged rows.
        names = ['rbc', 'zbs']
        if nml.get('lasym', False):
            names += [name for name in ('rbs', 'zbc') if name in nml]
        tables = {}
        for name in names:
            table = {}
            if name in nml:
                n0, m0 = nml.start_index[name]
                for i, row in enumerate(nml[name]):
                    for j, value in enumerate(row or []):
                        m, n = m0 + i, n0 + j
                        if value is None or m < 0:
                            continue
                        # The m=0 negative-n modes duplicate positive-n modes.
                        sign = -1 if m == 0 and n < 0 and name in ('rbs', 'zbs') else 1
                        n = abs(n) if m == 0 else n
                        table[m, n] = table.get((m, n), 0.0) + sign * value
            tables[name] = table
        vmec_mpol, vmec_ntor = int(nml.get('mpol', 6)) - 1, int(nml.get('ntor', 0))
        if (mpol is None and vmec_mpol < 0) or (ntor is None and vmec_ntor < 0):
            raise ValueError('Require MPOL >= 1 and NTOR >= 0')
        # An explicit limit replaces VMEC's limit on its own index.
        m_max = vmec_mpol if mpol is None else np.inf
        n_max = vmec_ntor if ntor is None else np.inf
        support = [(m, n) for table in tables.values() for (m, n), value in table.items()
                   if value != 0 and m <= m_max and abs(n) <= n_max]
        if mpol is None:
            mpol = max((m for m, n in support), default=0)
        if ntor is None:
            ntor = max((abs(n) for m, n in support), default=0)

        def coefficients(name):
            matrix = np.zeros((2 * ntor + 1, mpol + 1))
            for (m, n), value in tables[name].items():
                if m <= mpol and abs(n) <= ntor:
                    matrix[n + ntor, m] = value
            return jnp.asarray(matrix)

        partners = {name: coefficients(name) for name in ('rbs', 'zbc') if name in tables}
        return surfacerzfourier_from_boundary(coefficients('rbc'), coefficients('zbs'), int(nml.get('nfp', 1)),
                                             ntheta=ntheta, nphi=nphi, close=close, range_torus=range_torus, _cls=cls, **partners)

    @classmethod
    def from_vmec(cls, vmec, s=1, ntheta=30, nphi=30, close=True, range_torus='full torus', offset=0.):
        """Flux surface ``s`` of a VMEC field; ``offset`` [m] grows its m = 1, n = 0 modes, e.g. a wall that far outside the LCFS."""
        from essos.fields import _radial_interp
        nfp = vmec.nfp
        mpol = vmec.mpol
        ntor = vmec.ntor

        s_full_grid = vmec.s_full_grid
        rc = _radial_interp(s, s_full_grid, vmec.rmnc, vmec.xm)
        zs = _radial_interp(s, s_full_grid, vmec.zmns, vmec.xm)
        m1 = (vmec.xm == 1) & (vmec.xn == 0)
        rc, zs = rc + offset * m1, zs + offset * jnp.sign(jnp.sum(zs * m1)) * m1

        partners = {target: _radial_interp(s, s_full_grid, table, vmec.xm)
                    for target, table in (('rs', getattr(vmec, 'rmns', None)), ('zc', getattr(vmec, 'zmnc', None)))
                    if table is not None}
        surface = cls(rc, zs, nfp, mpol, ntor, ntheta=ntheta, nphi=nphi, close=close, range_torus=range_torus, **partners)
        surface._mode_numbers = tuple(tuple(np.asarray(a).astype(int)) for a in (vmec.xm, vmec.xn))
        surface._xm = vmec.xm
        surface._xn = vmec.xn

        return surface

    @classmethod
    def from_wout_file(cls, file, s=1, ntheta=30, nphi=30, close=True, range_torus='full torus'):
        from essos.fields import _radial_interp
        from netCDF4 import Dataset
        with Dataset(file) as nc:
            nfp = int(nc.variables["nfp"][0])
            xm = jnp.array(nc.variables["xm"][:])
            xn = jnp.array(nc.variables["xn"][:])
            mpol = int(jnp.max(xm))
            ntor = int(jnp.max(jnp.abs(xn)) / nfp)

            ns = int(nc.variables["ns"][0])
            if ns < 3:
                raise ValueError("Require ns >= 3")
            s_full_grid = jnp.linspace(0, 1, ns)
            rc = _radial_interp(s, s_full_grid, jnp.array(nc.variables["rmnc"][:]), xm)
            zs = _radial_interp(s, s_full_grid, jnp.array(nc.variables["zmns"][:]), xm)
        
            lasym = any(bool(nc.variables[name][:].item())
                        for name in ('lasym__logical__', 'lasym') if name in nc.variables)
            if lasym and any(name not in nc.variables for name in ('rmns', 'zmnc')):
                raise ValueError("Asymmetric wout is missing geometry partner tables")
            partners = {target: _radial_interp(s, s_full_grid, jnp.array(nc.variables[name][:]), xm)
                        for target, name in (('rs', 'rmns'), ('zc', 'zmnc')) if name in nc.variables and np.any(nc.variables[name][:])}
            surface = cls(rc, zs, nfp, mpol, ntor, ntheta=ntheta, nphi=nphi, close=close, range_torus=range_torus, **partners)
            surface._mode_numbers = tuple(tuple(np.asarray(a).astype(int)) for a in (xm, xn))
            surface._xm = xm
            surface._xn = xn

        return surface

    # reset_cache method
    def reset_cache(self):
        self._gamma = None
        self._gammadash_theta = None
        self._gammadash_phi = None
        self._normal = None
        self._unitnormal = None
        self._area_element = None
        self._xm = None
        self._xn = None
        self._angles = None
    
    # reset_mesh method
    def reset_mesh(self):
        self._quadpoints_theta = None
        self._quadpoints_phi = None
        self._theta2d = None
        self._phi2d = None
        self._angles = None

    # rc property and setter
    @property
    def rc(self):
        return self._rc
    
    @rc.setter
    def rc(self, new_rc):
        self._rc = new_rc
        self.reset_cache()

    # zs property and setter
    @property
    def zs(self):
        return self._zs

    @zs.setter
    def zs(self, new_zs):
        self._zs = new_zs
        self.reset_cache()

    @property
    def rs(self):
        return self._rs

    @rs.setter
    def rs(self, value):
        if value is not None and value.shape != self.rc.shape:
            raise ValueError("rs must match rc.shape")
        self._rs = value
        self.reset_cache()

    @property
    def zc(self):
        return self._zc

    @zc.setter
    def zc(self, value):
        if value is not None and value.shape != self.rc.shape:
            raise ValueError("zc must match rc.shape")
        self._zc = value
        self.reset_cache()

    # nfp property
    @property
    def nfp(self):
        return self._nfp
    
    # mpol property
    @property
    def mpol(self):
        return self._mpol
    
    # ntor property
    @property
    def ntor(self):
        return self._ntor

    # xm property
    @property
    def xm(self):
        if self._xm is None:
            value = (jnp.asarray(self._mode_numbers[0]) if self._mode_numbers is not None
                     else jnp.repeat(jnp.arange(self.mpol + 1), 2 * self.ntor + 1)[self.ntor:])
            if _cacheable(value):
                self._xm = value
            return value
        return self._xm

    # xn property
    @property
    def xn(self):
        if self._xn is None:
            value = (jnp.asarray(self._mode_numbers[1]) if self._mode_numbers is not None
                     else self.nfp * jnp.tile(jnp.arange(-self.ntor, self.ntor + 1), self.mpol + 1)[self.ntor:])
            if _cacheable(value):
                self._xn = value
            return value
        return self._xn

    # _ntheta property and setter
    @property
    def ntheta(self):
        return self._ntheta

    @ntheta.setter
    def ntheta(self, new_ntheta):
        self._ntheta = new_ntheta
        self.reset_mesh()

    # n_phi property and setter
    @property
    def nphi(self):
        return self._nphi

    @nphi.setter
    def nphi(self, new_nphi):
        self._nphi = new_nphi
        self.reset_mesh()

    # close property and setter
    @property
    def close(self):
        return self._close

    @close.setter
    def close(self, new_close):
        self._close = new_close
        self.reset_mesh()

    # range_torus property and setter
    @property
    def range_torus(self):
        return self._range_torus

    @range_torus.setter
    def range_torus(self, new_range):
        self._range_torus = new_range
        self.reset_mesh()

    # _compute_meshgrid method
    @jit
    def _compute_meshgrid(self):
        if self.range_torus == "full torus":
            div, end_val = 1., 1.
        elif self.range_torus == "half period":
            div, end_val = self.nfp, 0.5
        quadpoints_theta = jnp.linspace(0, 2 * jnp.pi, num=self.ntheta, endpoint=self.close)
        quadpoints_phi   = jnp.linspace(0, 2 * jnp.pi * end_val / div, num=self.nphi, endpoint=self.close)
        if self.range_torus == "half period" and not self.close:
            # Midpoint grid (as in simsopt): spectrally accurate for stellarator-symmetric integrands.
            quadpoints_phi = quadpoints_phi + jnp.pi * end_val / div / self.nphi
        theta2d, phi2d = jnp.meshgrid(quadpoints_theta, quadpoints_phi)
        return quadpoints_theta, quadpoints_phi, theta2d, phi2d

    # theta2d property
    @property
    def theta2d(self):
        if self._theta2d is None:
            values = self._compute_meshgrid()
            if _cacheable(*values):
                self._quadpoints_theta, self._quadpoints_phi, self._theta2d, self._phi2d = values
            return values[2]
        return self._theta2d

    # phi2d property
    @property
    def phi2d(self):
        if self._phi2d is None:
            values = self._compute_meshgrid()
            if _cacheable(*values):
                self._quadpoints_theta, self._quadpoints_phi, self._theta2d, self._phi2d = values
            return values[3]
        return self._phi2d

    # angles property
    @property
    def angles(self):
        if self._angles is None:
            value = (jnp.einsum('i,jk->ijk', self.xm, self.theta2d)
                     - jnp.einsum('i,jk->ijk', self.xn, self.phi2d))
            if _cacheable(value):
                self._angles = value
            return value
        return self._angles
    
    # scaling_type property and setter
    @property
    def scaling_type(self):
        return self._scaling_type
    
    @scaling_type.setter
    def scaling_type(self, new_type):
        self._scaling_type = self._normalize_scaling_type(new_type)
        self._scaling = None

    # scaling_factor property and setter
    @property
    def scaling_factor(self):
        return self._scaling_factor
    
    @scaling_factor.setter
    def scaling_factor(self, new_factor):
        self._scaling_factor = new_factor
        self._scaling = None

    # scaling property
    @property
    def scaling(self):
        """Mode-by-mode scaling ``exp(scaling_factor * ||(xm, xn)||)``."""
        if self._scaling is None:
            scaling = self._compute_scaling(self.xm, self.xn, self.scaling_type, self.scaling_factor)
            if not isinstance(scaling, jax.core.Tracer):
                self._scaling = scaling
            return scaling
        return self._scaling
    
    # dofs property and setter
    @property
    def dofs(self):
        return jnp.hstack([table * self.scaling for table in (self.rc, self.zs, self.rs, self.zc) if table is not None])
    
    @dofs.setter
    def dofs(self, new_dofs):
        names = [name for name in ('rc', 'zs', 'rs', 'zc') if getattr(self, name) is not None]
        if new_dofs.size != len(names) * self.rc.size:
            raise ValueError("dofs must contain every active Fourier coefficient family")
        for name, table in zip(names, jnp.split(new_dofs, len(names))):
            setattr(self, '_' + name, table / self.scaling)
        self.reset_cache()
        
    @property
    def dof_names(self):
        """Names ordered exactly like :attr:`dofs`: ``rc(m,n)``, ``zs(m,n)``, then ``rs(m,n)`` and ``zc(m,n)`` if active.

        ``m`` is the poloidal mode number and ``n`` the toroidal one in units of ``nfp``, so ``rc(1,0)`` multiplies
        ``cos(theta)`` and ``zs(0,1)`` multiplies ``sin(-nfp*phi)``.
        """
        modes = [f"({int(m)},{int(round(int(n) / self.nfp))})" for m, n in zip(self.xm, self.xn)]
        return tuple(f"{name}{mode}" for name in ('rc', 'zs', 'rs', 'zc')
                     if getattr(self, name) is not None for mode in modes)

    def free_dofs(self, *names):
        """Return the initial values and a callable that rebuilds the surface with those DOFs replaced.

        Select unique names from :attr:`dof_names` in optimizer order. The callable takes a one-dimensional vector
        in the same order and keeps the starting values of all other coefficients. Both vectors use the scaling of
        :attr:`dofs`.
        """
        if len(set(names)) != len(names):
            raise ValueError("free DOF names must be unique")
        by_name = {name: i for i, name in enumerate(self.dof_names)}
        try:
            indices = jnp.asarray([by_name[name] for name in names], dtype=int)
        except KeyError as exc:
            raise ValueError(f"unknown surface DOF {exc.args[0]!r}") from exc
        surface = copy.copy(self)
        starting = surface.dofs

        def rebuild(values):
            values = jnp.asarray(values)
            if values.shape != indices.shape:
                raise ValueError(f"expected {len(names)} free DOF values in a one-dimensional vector")
            rebuilt = copy.copy(surface)
            rebuilt.dofs = starting.at[indices].set(values)
            return rebuilt

        return starting[indices], rebuild

    # _compute_gamma method
    @jit
    def _compute_gamma(self):
        angles = self.angles
        sin_angles = jnp.sin(angles)
        cos_angles = jnp.cos(angles)
        phi2d = self.phi2d
        sin_phi2d = jnp.sin(phi2d)
        cos_phi2d = jnp.cos(phi2d)
        rc = self.rc; zs = self.zs; xm = self.xm; xn = self.xn

        R = jnp.einsum('i,ijk->jk', rc, cos_angles)
        Z = jnp.einsum('i,ijk->jk', zs, sin_angles)
        dR_dtheta = -jnp.einsum('i,ijk->jk', xm * rc, sin_angles)
        dZ_dtheta = jnp.einsum('i,ijk->jk', xm * zs, cos_angles)
        dR_dphi = jnp.einsum('i,ijk->jk', xn * rc, sin_angles)
        dZ_dphi = -jnp.einsum('i,ijk->jk', xn * zs, cos_angles)
        if self.rs is not None:
            R += jnp.einsum('i,ijk->jk', self.rs, sin_angles)
            dR_dtheta += jnp.einsum('i,ijk->jk', xm * self.rs, cos_angles)
            dR_dphi -= jnp.einsum('i,ijk->jk', xn * self.rs, cos_angles)
        if self.zc is not None:
            Z += jnp.einsum('i,ijk->jk', self.zc, cos_angles)
            dZ_dtheta -= jnp.einsum('i,ijk->jk', xm * self.zc, sin_angles)
            dZ_dphi += jnp.einsum('i,ijk->jk', xn * self.zc, sin_angles)
        gamma = jnp.stack([R * cos_phi2d, R * sin_phi2d, Z], axis=-1)
        gammadash_theta = jnp.stack([dR_dtheta * cos_phi2d, dR_dtheta * sin_phi2d, dZ_dtheta], axis=-1)

        dX_dphi = dR_dphi * cos_phi2d - R * sin_phi2d
        dY_dphi = dR_dphi * sin_phi2d + R * cos_phi2d
        gammadash_phi = jnp.stack([dX_dphi, dY_dphi, dZ_dphi], axis=-1)
        
        return gamma, gammadash_theta, gammadash_phi
    
    # gamma, gammadash_theta, gammadash_phi properties
    @property
    def gamma(self):
        if self._gamma is None:
            values = self._compute_gamma()
            if _cacheable(*values):
                self._gamma, self._gammadash_theta, self._gammadash_phi = values
            return values[0]
        return self._gamma
    
    @property
    def gammadash_theta(self):
        if self._gammadash_theta is None:
            values = self._compute_gamma()
            if _cacheable(*values):
                self._gamma, self._gammadash_theta, self._gammadash_phi = values
            return values[1]
        return self._gammadash_theta
    
    @property
    def gammadash_phi(self):
        if self._gammadash_phi is None:
            values = self._compute_gamma()
            if _cacheable(*values):
                self._gamma, self._gammadash_theta, self._gammadash_phi = values
            return values[2]
        return self._gammadash_phi

    # _compute_properties method
    @jit
    def _compute_properties(self):
        normal = jnp.cross(self.gammadash_theta, self.gammadash_phi, axis=2)
        unitnormal = normal / jnp.linalg.norm(normal, axis=2, keepdims=True)
        area_element = jnp.linalg.norm(normal, axis=2)
        return normal, unitnormal, area_element
    
    # normal, unitnormal, area_element properties
    @property
    def normal(self):
        if self._normal is None:
            values = self._compute_properties()
            if _cacheable(*values):
                self._normal, self._unitnormal, self._area_element = values
            return values[0]
        return self._normal
    
    @property
    def unitnormal(self):
        if self._unitnormal is None:
            values = self._compute_properties()
            if _cacheable(*values):
                self._normal, self._unitnormal, self._area_element = values
            return values[1]
        return self._unitnormal
    
    @property
    def area_element(self):
        if self._area_element is None:
            values = self._compute_properties()
            if _cacheable(*values):
                self._normal, self._unitnormal, self._area_element = values
            return values[2]
        return self._area_element

    # TODO: remove x property. This is a placeholder for compatibility with the examples that need to be updated.
    # x property and setter 
    @property
    def x(self):
        return self.dofs

    @x.setter
    def x(self, new_dofs):
        self.dofs = new_dofs

    @property
    def volume(self):
        """Enclosed volume, ``(1/3) |integral of x . n dtheta dphi|``."""
        integrand = jnp.sum(self.gamma * self.normal, axis=2)
        return jnp.abs(_surface_mean(self, integrand)) * (2 * jnp.pi)**2 / 3.0

    @property
    def area(self):
        """Surface area, ``integral of |n| dtheta dphi``."""
        return _surface_mean(self, jnp.linalg.norm(self.normal, axis=2)) * (2 * jnp.pi)**2

    def plot(self, ax=None, show=True, close=False, axis_equal=True, **kwargs):
        if close: raise NotImplementedError("Call close=True when instantiating the VMEC/SurfaceRZFourier object.")
        
        kwargs.setdefault('alpha', 0.6)

        import matplotlib.pyplot as plt 
        from matplotlib import cm
        if ax is None or ax.name != "3d":
            fig = plt.figure()
            ax = fig.add_subplot(projection='3d')
        
        boundary = self.gamma
        
        if hasattr(self, 'bmnc'):
            Bmag = self.AbsB
            B_rescaled = (Bmag - Bmag.min()) / (Bmag.max() - Bmag.min())
            ax.plot_surface(boundary[:, :, 0], boundary[:, :, 1], boundary[:, :, 2], facecolors=cm.jet(B_rescaled), linewidth=0, antialiased=True, **kwargs)
        else:
            ax.plot_surface(boundary[:, :, 0], boundary[:, :, 1], boundary[:, :, 2], linewidth=0, antialiased=True, **kwargs)
        ax.grid(False)

        if axis_equal:
            fix_matplotlib_3d(ax)
        if show:
            plt.show()
    
    def to_vtk(self, filename, extra_data=None, field=None):
        try: import numpy as np
        except ImportError: raise ImportError("The 'numpy' library is required. Please install it using 'pip install numpy'.")
        try: from pyevtk.hl import gridToVTK
        except ImportError: raise ImportError("The 'pyevtk' library is required. Please install it using 'pip install pyevtk'.")
        boundary = np.array(self.gamma)
        if hasattr(self, 'bmnc'):
            Bmag = np.array(self.AbsB)
            Bmag = Bmag.reshape((1, self.nphi, self.ntheta)).copy()
        x = boundary[:, :, 0].reshape((1, self.nphi, self.ntheta)).copy()
        y = boundary[:, :, 1].reshape((1, self.nphi, self.ntheta)).copy()
        z = boundary[:, :, 2].reshape((1, self.nphi, self.ntheta)).copy()
        pointData = {}
        if field is not None:
            B_dot_n_over_B = np.array(BdotN_over_B(self, field)).reshape((1,self. nphi, self.ntheta)).copy()
            pointData["B_dot_n_over_B"] = B_dot_n_over_B
            B_BiotSavart = np.array(vmap(lambda surf: vmap(lambda x: field.AbsB(x))(surf))(boundary)).reshape((1, self.nphi, self.ntheta)).copy()
            pointData["B_BiotSavart"] = B_BiotSavart
        if hasattr(self, 'bmnc'):
            pointData["B_VMEC"]=Bmag
        if extra_data is not None:
            pointData = {**pointData, **extra_data}
        gridToVTK(str(filename), x, y, z, pointData=pointData)

    def to_vmec(self, filename, *, mpol=None, ntor=None,
                ftol_array=(1e-12,), ns_array=(51,), niter_array=(3500,)):
        """Write a vacuum VMEC input, including any asymmetric boundary partners.

        Solver MPOL/NTOR default to the boundary maxima plus two. Since MPOL
        is a count, this retains ``m`` through the boundary maximum plus one
        and ``|n|`` through the boundary maximum plus two. Override these
        independently and check convergence.
        The default zero-current constraint lets VMEC compute vacuum iota.
        """
        families = {'RBC': self.rc, 'ZBS': self.zs, 'RBS': self.rs, 'ZBC': self.zc}
        asym = self.rs is not None or self.zc is not None
        solver_mpol = self.mpol + 2 if mpol is None else _nonnegative_index(mpol, 'mpol')
        solver_ntor = self.ntor + 2 if ntor is None else _nonnegative_index(ntor, 'ntor')
        if solver_mpol <= self.mpol or solver_ntor < self.ntor:
            raise ValueError('Solver MPOL/NTOR must retain all surface modes')
        lines = ['&INDATA', f'LASYM = .{str(asym).upper()}.', f'NFP = {self.nfp}',
                 f'MPOL = {solver_mpol}', f'NTOR = {solver_ntor}',
                 'NCURR = 1', 'CURTOR = 0.0', 'AC = 0.0', 'AM = 0.0']
        for name, values in (('FTOL_ARRAY', ftol_array), ('NS_ARRAY', ns_array), ('NITER_ARRAY', niter_array)):
            lines.append(f'{name} = ' + ', '.join(str(value) for value in np.atleast_1d(values)))
        for m, xn, i in zip(self.xm, self.xn, range(len(self.xm))):
            if int(xn) % self.nfp:
                raise ValueError('Toroidal mode numbers must be multiples of nfp')
            n = int(xn) // self.nfp
            lines.append(', '.join(f'{name}({n},{int(m)}) = {float(table[i]):.15e}'
                                   for name, table in families.items() if table is not None))
        with open(filename, 'w') as f:
            f.write('\n'.join(lines) + '\n/\n')

    def mean_cross_sectional_area(self):
        """Mean over phi of the constant-phi cross-section area ``int R dZ/dtheta dtheta``.

        ``dZ/dtheta`` at fixed cylindrical phi is ``Z_theta - Z_u phi_theta / phi_u``
        (u the surface toroidal angle); the phi average uses ``_surface_mean``.
        """
        x, y = self.gamma[..., 0], self.gamma[..., 1]
        d_phi, d_theta = self.gammadash_phi, self.gammadash_theta
        r2 = x**2 + y**2
        phi_u = (x * d_phi[..., 1] - y * d_phi[..., 0]) / r2
        phi_theta = (x * d_theta[..., 1] - y * d_theta[..., 0]) / r2
        # R dZ/dtheta times the Jacobian phi_u of the change of toroidal angle.
        integrand = jnp.sqrt(r2) * (d_theta[..., 2] * phi_u - d_phi[..., 2] * phi_theta)
        return 2 * jnp.pi * jnp.abs(_surface_mean(self, integrand))

    def _tree_flatten(self):
        tables = (self._rc, self._zs, self._rs, self._zc)
        children = tuple(table * self.scaling if hasattr(table, "shape") else table for table in tables)
        aux_data = {"nfp": self._nfp,
                    "mpol": self._mpol,
                    "ntor": self._ntor,
                    "ntheta": self._ntheta,
                    "nphi": self._nphi,
                    "close": self._close,
                    "range_torus": self._range_torus,
                    "scaling_type": self._scaling_type,
                    "scaling_factor": self._scaling_factor,
                    "mode_numbers": self._mode_numbers}  # static values
        return (children, aux_data)

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        rc_scaled, zs_scaled = children[:2]

        if hasattr(rc_scaled, "shape") and hasattr(zs_scaled, "shape"):
            mpol = aux_data["mpol"]
            ntor = aux_data["ntor"]
            nfp = aux_data["nfp"]
            scaling_type = cls._normalize_scaling_type(aux_data["scaling_type"])
            scaling_factor = aux_data["scaling_factor"]

            modes = aux_data["mode_numbers"]
            xm = jnp.repeat(jnp.arange(mpol + 1), 2 * ntor + 1)[ntor:] if modes is None else jnp.asarray(modes[0])
            xn = nfp * jnp.tile(jnp.arange(-ntor, ntor + 1), mpol + 1)[ntor:] if modes is None else jnp.asarray(modes[1])
            scaling = cls._compute_scaling(xm, xn, scaling_type, scaling_factor)

            rc, zs, rs, zc = (table / scaling if table is not None else None for table in children)
        else:
            rc, zs, rs, zc = children

        obj = object.__new__(cls)
        obj._initialize_state(
            rc,
            zs,
            aux_data["nfp"],
            aux_data["mpol"],
            aux_data["ntor"],
            aux_data["ntheta"],
            aux_data["nphi"],
            aux_data["close"],
            aux_data["range_torus"],
            aux_data["scaling_type"],
            aux_data["scaling_factor"], rs, zc,
        )
        obj._mode_numbers = aux_data["mode_numbers"]
        return obj

tree_util.register_pytree_node(SurfaceRZFourier,
                               SurfaceRZFourier._tree_flatten,
                               SurfaceRZFourier._tree_unflatten)

#This class is based on simsopt classifier but translated to fit jax    
class SurfaceClassifier():
    """
    Takes in a toroidal surface and constructs an interpolant of the signed distance function
    :math:`f:R^3\to R` that is positive inside the volume contained by the surface,
    (approximately) zero on the surface, and negative outisde the volume contained by the surface.
    The table covers one field period of a surface with ``nfp``, and half of it when the
    surface is stellarator symmetric (no ``rs``/``zc`` coefficients, or all zero).
    """

    def __init__(self, surface, h=0.05, padding=0.1):
        """
        Args:
            surface: the surface to contruct the distance from.
            h: grid resolution of the interpolant
            padding: distance represented outside the surface
        """
        if padding <= 0.0:
            raise ValueError("padding must be positive")
        gammas = surface.gamma
        r = jnp.linalg.norm(gammas[:, :, :2], axis=2)
        z = gammas[:, :, 2]
        rmin = max(jnp.min(r) - padding, 0.)
        rmax = jnp.max(r) + padding
        zmin = jnp.min(z) - padding
        zmax = jnp.max(z) + padding

        self.zrange = (zmin, zmax)
        self.rrange = (rmin, rmax)

        self.period = 2 * np.pi / int(getattr(surface, "nfp", 1))
        self.stellsym = hasattr(surface, "rc") and not any(
            np.any(np.asarray(getattr(surface, name))) for name in ("rs", "zc") if getattr(surface, name, None) is not None)
        span = self.period / (1 + self.stellsym)  # the rest of the torus maps onto [0, span] by symmetry
        nr = int((self.rrange[1]-self.rrange[0])/h)
        nphi = int(np.ceil(span * (int(2 * np.pi / h) - 1) / (2 * np.pi) - 1e-9)) + 1  # the full-torus spacing 2 pi / (int(2 pi / h) - 1)
        nz = int((self.zrange[1]-self.zrange[0])/h)

        gammas_flat = surface.gamma.reshape((-1, 3))
        normals_flat = surface.unitnormal.reshape((-1, 3))
        tree = jaxkd.build_tree(gammas_flat)
        interior = jnp.mean(surface.gamma[0, :, :], axis=0)
        sign_of_interior = jnp.sign(jnp.sum(
            (interior - gammas_flat[0]) * normals_flat[0]))

        def fbatch(rs, phis, zs):
            xyz = jnp.zeros(( 3))
            xyz=xyz.at[0].set( rs * jnp.cos(phis))
            xyz=xyz.at[1].set(rs * jnp.sin(phis))
            xyz=xyz.at[2].set(zs)
            nearest, _ = jaxkd.query_neighbors(tree, xyz, k=1)
            distance = jnp.sum(
                (xyz - gammas_flat[nearest]) * normals_flat[nearest], axis=1)
            return distance * sign_of_interior

        #rule = sopp.UniformInterpolationRule(p) 
        #self.dist = RegularGridInterpolator((jnp.linspace(rmin,rmax,nr),
        #            jnp.linspace(0., 2*jnp.pi, nphi), jnp.linspace(zmin, zmax, nz)),
        #            vmap(vmap(vmap(fbatch,in_axes=(0,None,None)),in_axes=(None,0,None)),in_axes=(None,None,0))(jnp.linspace(rmin,rmax,nr),
        #            jnp.linspace(0., 2*jnp.pi, nphi), jnp.linspace(zmin, zmax, nz)))
        #self.r_list=jnp.linspace(16.9,17.1,nr)
        #self.phi_list=jnp.linspace(0., 0.01, nphi)
        #self.z_list=jnp.linspace(-0.1, 0.1, nz)
        #self.test= vmap(vmap(vmap(fbatch,in_axes=(0,None,None)),in_axes=(None,0,None)),in_axes=(None,None,0))(self.r_list,
        #            self.phi_list, self.z_list)
        #self.r_list=jnp.linspace(rmin,rmax,nr)
        #self.phi_list=jnp.linspace(0., 2*jnp.pi, nphi)
        #self.z_list=jnp.linspace(zmin, zmax, nz)
        #self.test= vmap(vmap(vmap(fbatch,in_axes=(None,None,0)),in_axes=(None,0,None)),in_axes=(0,None,None))(jnp.linspace(rmin,rmax,nr),
        #            jnp.linspace(0., 2*jnp.pi, nphi), jnp.linspace(zmin, zmax, nz))
        #self.dist = RegularGridInterpolator((self.r_list,self.phi_list, self.z_list),
        #            vmap(vmap(vmap(fbatch,in_axes=(None,None,0)),in_axes=(None,0,None)),in_axes=(0,None,None))(self.r_list,self.phi_list, self.z_list),fill_value=-1.)        
        self.dist = RegularGridInterpolator((jnp.linspace(rmin,rmax,nr),
                    jnp.linspace(0., span, nphi), jnp.linspace(zmin, zmax, nz)),
                    vmap(vmap(vmap(fbatch,in_axes=(None,None,0)),in_axes=(None,0,None)),in_axes=(0,None,None))(jnp.linspace(rmin,rmax,nr),
                    jnp.linspace(0., span, nphi), jnp.linspace(zmin, zmax, nz)),fill_value=-1.)

    @partial(jit, static_argnames=['self'])
    def evaluate_xyz(self, xyz):
        return self.evaluate_rphiz(jnp.array([jnp.linalg.norm(xyz[:2]), jnp.arctan2(xyz[1], xyz[0]), xyz[2]]))

    @partial(jit, static_argnames=['self'])
    def evaluate_rphiz(self, rphiz):
        phi = jnp.mod(rphiz[1], self.period)
        flip = self.stellsym & (phi > self.period / 2)  # (R, phi, Z) -> (R, -phi, -Z)
        # initialize to -1 since the regular grid interpolant will just keep
        # that value when evaluated outside of bounds
        return self.dist(jnp.array([rphiz[0], jnp.where(flip, self.period - phi, phi), jnp.where(flip, -rphiz[2], rphiz[2])]))[0][0]
    

def _single_or_batch(single):
    """Let a one-point signed-distance function also accept an ``(N, 3)`` array of points."""
    def wrapped(xyz, surface):
        if jnp.ndim(xyz) == 2:
            return vmap(lambda p: single(p, surface)[0])(xyz)
        return single(xyz, surface)
    wrapped.__doc__ = single.__doc__
    wrapped.__name__ = single.__name__
    return wrapped


@partial(jit, static_argnames=['surface'])
@_single_or_batch
def signed_distance_from_surface_jax(xyz, surface):
    """
    Compute the signed distances from points ``xyz`` to a surface.  The sign is
    positive for points inside the volume surrounded by the surface.
    """
    gammas = surface.gamma.reshape((-1, 3))
    tree = jaxkd.build_tree(gammas)
    mins, _ = jaxkd.query_neighbors(tree, xyz, k=1)    
    n = surface.unitnormal.reshape((-1, 3))
    nmins = n[mins]
    gammamins = gammas[mins]
    # Now that we have found the closest node, we approximate the surface with
    # a plane through that node with the appropriate normal and then compute
    # the distance from the point to that plane
    # https://stackoverflow.com/questions/55189333/how-to-get-distance-from-point-to-plane-in-3d
    mindist = jnp.sum((xyz-gammamins) * nmins, axis=1)
    a_point_in_the_surface = jnp.mean(surface.gamma[0, :, :], axis=0)
    sign_of_interiorpoint = jnp.sign(jnp.sum((a_point_in_the_surface-gammas[0, :])*n[0, :]))
    signed_dists = mindist * sign_of_interiorpoint
    return signed_dists


class QfmResult(NamedTuple):
    """Outcome of ``qfm_surface``: ``quadratic_flux`` is the final objective, ``volume_error`` the relative
    deviation of the enclosed volume from its target, ``iterations`` the optimizer iterations."""
    quadratic_flux: float
    volume_error: float
    iterations: int
    success: bool
    message: str


def qfm_surface(field, surface, volume=None, *, maxiter=50, tol=1e-20, ftol=1e-6, callback=None):
    """Quadratic-flux-minimizing surface of ``field`` near ``surface``.

    Minimizes ``SquaredFlux(surface, field, 'local') / area``, that is half the area average of
    ``(B.n)^2 / |B|^2``, over the Fourier coefficients of a copy of ``surface`` with the enclosed volume held at
    ``volume`` (default: that of ``surface``). The constraint is eliminated exactly: the coefficients are scaled
    by ``(volume / V)^(1/3)``, with ``V`` the volume they enclose. The objective is a sum of squares of
    one residual per grid point, minimized by Levenberg-Marquardt steps with the exact JAX Jacobian; the damping
    also fixes the coefficients that do not change the surface (such as that of ``sin(0)`` in ``Z``).
    Stops after ``maxiter`` iterations, when the objective is below ``tol``, or when a step lowers it by less than
    ``ftol`` of its value. Needs float64 (``jax_enable_x64``).
    ``surface`` is not changed. ``callback(iteration, quadratic_flux, volume_error)`` is called after each
    iteration. Returns ``(optimized surface, QfmResult)``.
    """
    if not jax.config.jax_enable_x64:
        raise ValueError('qfm_surface needs float64: call jax.config.update("jax_enable_x64", True) first')
    surface = copy.copy(surface)
    target = float(surface.volume if volume is None else volume)
    x0 = jnp.asarray(surface.dofs)
    weights = jax.grad(lambda v: _surface_mean(surface, v))(jnp.zeros(surface.gamma.shape[:2]))

    def place(x):
        surface.dofs = x
        return x * (target / surface.volume) ** (1 / 3)

    def residual(x):
        surface.dofs = place(x)
        B = B_on_surface(surface, field)
        ratio = jnp.sum(B * surface.unitnormal, axis=2) / jnp.linalg.norm(B, axis=2)
        return (jnp.sqrt(0.5 * weights * surface.area_element / surface.area) * 2 * jnp.pi * ratio).ravel()

    def volume_error(x):
        surface.dofs = place(x)
        return surface.volume / target - 1.0

    # One column of the Jacobian per coefficient, a few at a time: all at once a coil field holds one copy of its
    # point-to-segment arrays per coefficient.
    jacobian = lambda x: lax.map(lambda v: jax.jvp(residual, (x,), (v,))[1], jnp.eye(x.size), batch_size=8).T
    residual_and_jacobian = jax.jit(lambda x: (residual(x), jacobian(x)))
    volume_error = jax.jit(volume_error)
    x, damping, iterations, message = x0, 1e-3, 0, "maximum iterations"
    r, J = (np.asarray(v) for v in residual_and_jacobian(x))
    for iterations in range(1, maxiter + 1):
        cost = r @ r
        if cost < tol:
            message = "converged"
            break
        while True:
            step = np.linalg.lstsq(np.vstack([J, np.sqrt(damping) * np.eye(x.size)]), np.concatenate([-r, np.zeros(x.size)]),
                                   rcond=None)[0]
            trial_r, trial_J = (np.asarray(v) for v in residual_and_jacobian(x + step))
            if trial_r @ trial_r < cost:
                stalled = trial_r @ trial_r > (1 - ftol) * cost
                x, r, J, damping = x + step, trial_r, trial_J, max(damping / 10, 1e-24)
                break
            damping *= 10
            if damping > 1e12:
                message = "no step lowers the objective"
                break
        if message != "maximum iterations":
            break
        if stalled:
            message = "no further decrease"
            break
        if callback is not None:
            callback(iterations, float(r @ r), float(volume_error(x)))
    error = float(volume_error(x))
    surface.dofs = place(x)
    steps = iterations - (message == "converged")  # the last pass only checked the objective
    return surface, QfmResult(float(r @ r), abs(error), steps, message in ("converged", "no further decrease"), message)
