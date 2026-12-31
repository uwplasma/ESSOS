"""M3D-C1 output (``C1.h5`` and the ``equilibrium.h5``/``time_NNN.h5`` it links) as a differentiable field.

Only h5py, NumPy, SciPy and JAX are used. Each scalar is stored per triangle as the 20 coefficients of the
reduced quintic (Jardin, J. Comput. Phys. 200, 133 (2004)) in the element's local (xi, eta) frame, times a
Hermite cubic in phi (4 x 20) in 3D runs, or as a complex amplitude of exp(i ntor phi) in linear runs. The
field is

    B = grad psi x grad phi + F grad phi - grad_perp f'      (B_phi = F / R)

with the equilibrium psi and F added when ``eqsubtract`` is set. Stellarator runs (``igeometry = 1``) are
solved on a logical mesh mapped to (R, Z) by the fields ``rst`` and ``zst`` (Zhou et al., Nucl. Fusion 61,
086015 (2021)), and Newton iterations invert the map. Positions are in metres, B in tesla and E in V/m.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import jit, lax, tree_util
from scipy import ndimage
from scipy.spatial import cKDTree

from essos.constants import PROTON_MASS
from essos.electric_field import ElectricField
from essos.fields import InterpolatedField, MagneticField, _cartesian_gc_quantities

MI = np.array([0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0, 5, 3, 2, 1, 0])
NI = np.array([0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 2, 3, 4, 5])
EDGE = 1e-4  # a point this close to a triangle, relative to a + b + c, is inside it


def monomials(xi, eta, d=(0, 0)):
    """The 20 basis monomials xi^m eta^n, or their (d_xi, d_eta) derivative, at points (..., 20)."""
    def power(x, k, dk):
        table = jnp.stack([jnp.asarray(x) ** j for j in range(6)], -1)
        return table[..., np.maximum(k - dk, 0)] * np.prod([k - j for j in range(dk)], axis=0)
    return power(xi, MI, d[0]) * power(eta, NI, d[1])


def _read(group, name, path):
    """An entry of ``group``, or an error that names it and the M3D-C1 setting that writes it."""
    setting = {"f": "ifout = 1", "fp": "ifout = 1", "E_R": "iwrite_aux_vars = 1", "E_PHI": "iwrite_aux_vars = 1",
               "E_Z": "iwrite_aux_vars = 1"}.get(name.removesuffix("_i"))
    try:
        return group[name]
    except (KeyError, OSError):
        raise ValueError(f"{path}: {name} is missing, or a file that it links to"
                         + f" (M3D-C1 writes it with {setting})" * (setting is not None)) from None


def _vertices(mesh):
    """The three (x, y) corners of the triangles (a, b, c, theta, x, z), counterclockwise, shape (n, 3, 2)."""
    a, b, c, theta, x, z = mesh.T
    co, sn = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([x, z], -1), np.stack([x + (a + b) * co, z + (a + b) * sn], -1),
                     np.stack([x + b * co - c * sn, z + b * sn + c * co], -1)], 1)


def _cells(mesh, most=12, max_cells=2**21):
    """A uniform grid over the mesh with the triangles that meet each cell: (origin, step, shape, first, members).
    The grid is refined until no cell holds more than ``most`` triangles or it has ``max_cells`` cells."""
    v = _vertices(mesh)
    size = EDGE * mesh[:, :3].sum(1)
    low, high = v.min(1) - size[:, None], v.max(1) + size[:, None]
    origin, extent = low.min(0), high.max(0) - low.min(0)
    step = np.sqrt(np.prod(extent) / len(mesh))
    while True:
        shape = np.ceil(extent / step).astype(int) + 1
        i0, i1 = (np.floor((w - origin) / step).astype(int) for w in (low, high))
        ni = i1 - i0 + 1
        count = ni.prod(1)
        tri = np.repeat(np.arange(len(mesh)), count)
        k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        cell = i0[tri] + np.stack([k % ni[tri, 0], k // ni[tri, 0]], -1)
        center, keep = origin + (cell + 0.5) * step, np.ones(len(tri), bool)
        for e in range(3):  # drop the cells of the bounding box that lie outside an edge
            t = v[:, (e + 1) % 3] - v[:, e]
            normal = np.stack([-t[:, 1], t[:, 0]], -1) / np.linalg.norm(t, axis=1)[:, None]
            reach = np.abs(normal).sum(1) * step / 2 + 2 * size
            keep &= np.sum(normal[tri] * (center - v[tri, e]), 1) > -reach[tri]
        tri, flat = tri[keep], cell[keep, 1] * shape[0] + cell[keep, 0]
        filled = np.bincount(flat, minlength=shape.prod())
        if filled.max() <= most or 4 * shape.prod() > max_cells:
            return origin, step, shape, np.r_[0, np.cumsum(filled)], tri[np.argsort(flat, kind="stable")]
        step /= 2


class M3DC1(MagneticField):
    """The fields of time slice ``time`` (-1: the equilibrium) of an M3D-C1 run, usable in ``Tracing``.

    ``B(points)`` is Cartesian and ``b_cyl(R, phi, Z)`` cylindrical, both NaN outside the mesh.
    ``scale`` and ``phase`` (radians) multiply and rotate the perturbation of a linear run: ``phase`` shifts the
    toroidal angle, or phi / R0 in a straight run (``itor = 0``) of period 2 pi R0. ``perturbation_only`` leaves its equilibrium out. ``electric=True`` also loads E, for :meth:`E` and
    :meth:`electric_field`. ``use_f`` chooses whether - grad_perp f' is added. It is by default in 3D and
    complex time slices and in a stellarator equilibrium, where fusion-io leaves it out."""

    def __init__(self, path, time=-1, use_f=None, scale=1., phase=0., perturbation_only=False, electric=False):
        import h5py
        with h5py.File(path, "r") as f:
            p = {k: np.asarray(v).item() for k, v in f.attrs.items() if np.size(v) == 1}
            version, self.itor = p.get("version", 0), int(p.get("itor", 1))
            self.is3d, self.stell = bool(p.get("3d", 0)), bool(p.get("igeometry", 0))
            self.B0, self.L0 = p.get("b0_norm", 1e4) / 1e4, p.get("l0_norm", 100.) / 100.
            if self.is3d and version < 1:
                raise ValueError(f"{path}: 3D outputs older than version 1 are not read")
            slice_ = _read(f, "equilibrium" if time < 0 else f"time_{time:03d}", path)
            eq = _read(f, "equilibrium", path)
            linear = bool(p.get("linear", 0) or p.get("icomplex", 0)) and time >= 0
            traced = isinstance(scale, jax.core.Tracer) or isinstance(phase, jax.core.Tracer)
            if not linear and (traced or scale != 1 or phase != 0):
                raise ValueError("scale and phase act on the perturbation of a linear time slice")
            self.complex, ntor = linear and bool(p.get("icomplex", 0)) and not self.is3d, p.get("ntor", 0)
            self.use_f = bool((self.is3d or self.complex) and (time >= 0 or self.stell) if use_f is None else use_f)
            self.f_is_prime = version >= 38 or (version >= 35 and p.get("numvar", 0) > 1)
            if self.stell and self.use_f and not self.f_is_prime:
                raise ValueError(f"{path}: stellarator outputs with f (not f') are not read")
            sc = f.get("scalars", {})
            axis = [float(sc[k][0]) if k in sc else p.get(k) for k in ("xmag", "zmag")]
            self.axis = None if None in axis else tuple(self.L0 * v for v in axis)
            mesh = np.asarray(slice_["mesh/elements"], float)
            nplanes = int(slice_["mesh"].attrs.get("nplanes", 1)) if self.is3d else 1

            def load(group, name, imaginary=False):
                data = np.asarray(_read(group["fields"], name, path), float)
                if imaginary:
                    data = data + 1j * np.asarray(_read(group["fields"], name + "_i", path), float)
                if not np.isfinite(data).all():
                    raise ValueError(f"{path}: {name} has coefficients that are not finite")
                return data.reshape(len(mesh), 4 if self.is3d else 1, 20)

            fname = "fp" if self.f_is_prime else "f"
            names = ["psi", "I"] + [fname] * self.use_f + ["E_R", "E_PHI", "E_Z"] * electric
            own = np.stack([load(slice_, k, self.complex) for k in names], -1)
            if p.get("extsubtract", 0) and version < 8:  # later versions store psi, I and f with the external field
                for i, k in enumerate(names[:2 + self.use_f]):
                    own[..., i] += load(slice_, k + "_ext", self.complex)
            base = None
            if p.get("eqsubtract", 0) and time >= 0 and not perturbation_only:  # f' vanishes in an axisymmetric equilibrium
                base = np.stack([load(eq, k) if k != fname or self.stell else np.zeros(own.shape[:3]) for k in names], -1)
                if not linear:
                    own, base = own + base, None
            maps = np.stack([load(eq, k) for k in ("rst", "zst")], -1) if self.stell else None

        self.n = n = len(mesh) // nplanes
        planes = mesh[::n, -1] if self.is3d else np.zeros(1)
        self.period = float(planes[-1] + mesh[-1, -2]) if self.is3d else 2 * np.pi * (1. if self.itor else p["rzero"])
        self.nfp = int(round(2 * np.pi / self.period)) if self.is3d else abs(int(ntor)) or 1 if self.complex else 1
        self.k_phi = float(ntor * 2 * np.pi / self.period) if self.complex else 0.
        # E = v0 B0 with the Alfven speed v0 of the density n0_norm (cm^-3) of ions of ion_mass proton masses
        rho = p.get("ion_mass", 1.) * PROTON_MASS * p.get("n0_norm", 1e14) * 1e6
        self.E0 = float(self.B0**2 / np.sqrt(4e-7 * np.pi * rho))
        mesh = mesh[:n, :6]
        origin, step, shape, first, members = _cells(mesh)
        self.shape, self.most = tuple(int(s) for s in shape), int(np.diff(first).max())
        radius = 1. if self.itor or not linear else p["rzero"]  # a straight run repeats over 2 pi rzero
        self.arrays = tree_util.tree_map(jnp.asarray, dict(
            mesh=np.c_[mesh, np.cos(mesh[:, 3]), np.sin(mesh[:, 3])], planes=planes, own=own.real,
            own_i=own.imag if self.complex else None, base=base, maps=maps,
            scale=jnp.asarray(scale, float), phase=radius * jnp.asarray(phase, float), origin=origin, step=step,
            first=first.astype(np.int32), members=members.astype(np.int32), start=None))
        if self.stell:  # the element whose mapped centroid is nearest, on a grid of (phi, R, Z)
            phi = (np.arange(2 * nplanes) + 0.5) * self.period / (2 * nplanes)
            centroid = jax.vmap(lambda t, p: self._map(t, self._corner(t).mean(0), p)[0], (0, None))
            c = np.asarray(jit(jax.vmap(centroid, (None, 0)))(jnp.arange(n), phi))
            low, high = c.min((0, 1)), c.max((0, 1))
            nodes = np.stack(np.meshgrid(*np.linspace(low, high, 96).T, indexing="ij"), -1)
            self.arrays |= dict(start=jnp.asarray(np.stack([cKDTree(q).query(nodes)[1] for q in c]).astype(np.int32)),
                                low=jnp.asarray(low), high=jnp.asarray(high))

    def _corner(self, tri):
        a, b, c, _, x, z, co, sn = self.arrays["mesh"][tri]
        return jnp.array([[x, z], [x + (a + b) * co, z + (a + b) * sn], [x + b * co - c * sn, z + b * sn + c * co]])

    def _frame(self, tri, xy):
        """The local (xi, eta) of a mesh point in triangle(s) ``tri``."""
        _, b, _, _, x, z, co, sn = jnp.moveaxis(self.arrays["mesh"][tri], -1, 0)
        dx, dy = xy[0] - x, xy[1] - z
        return dx * co + dy * sn - b, dy * co - dx * sn

    def locate(self, xy):
        """The triangle holding the mesh point ``xy`` and whether there is one."""
        q, xy = self.arrays, lax.stop_gradient(xy)
        i = jnp.clip(jnp.floor((xy - q["origin"]) / q["step"]).astype(int), 0, jnp.array(self.shape) - 1)
        first, last = q["first"][i[1] * self.shape[0] + i[0] + np.arange(2)]
        slot = first + jnp.arange(self.most)
        tri = q["members"][jnp.minimum(slot, len(q["members"]) - 1)]
        xi, eta = self._frame(tri, xy)
        a, b, c = q["mesh"][tri, :3].T
        s = 1 - eta / c
        margin = jnp.min(jnp.array([eta, xi + b * s, a * s - xi]), 0) / (a + b + c)
        margin = jnp.where(slot < last, margin, -jnp.inf)
        best = jnp.argmax(margin)
        return tri[best], margin[best] > -EDGE

    def _planar(self, coefficients, tri, phi):
        """The in-plane coefficients (20, fields) in triangle ``tri`` at the angle ``phi``."""
        if not self.is3d:
            return coefficients[tri, 0]
        phi, planes = jnp.mod(phi, self.period), self.arrays["planes"]
        plane = jnp.clip(jnp.searchsorted(planes, phi, "right") - 1, 0)
        zi = phi - planes[plane]
        return jnp.tensordot(jnp.array([zi**0, zi, zi**2, zi**3]), coefficients[plane * self.n + tri], 1)

    def _total(self, tri, phi):
        """The planar coefficients of the time slice, with its scale and phase, plus the equilibrium."""
        q = self.arrays
        c = self._planar(q["own"], tri, phi - q["phase"])
        if self.complex:
            angle = self.k_phi * (phi - q["phase"])
            c = c * jnp.cos(angle) - self._planar(q["own_i"], tri, phi) * jnp.sin(angle)
        c = q["scale"] * c
        return c if q["base"] is None else c + self._planar(q["base"], tri, phi)

    def _values(self, planar, tri, xy):
        """Value and mesh (d_x, d_y) of the fields with coefficients (20, fields), each of shape (fields,)."""
        xi, eta = self._frame(tri, xy)
        co, sn = self.arrays["mesh"][tri, 6:]
        dxi, deta = monomials(xi, eta, (1, 0)), monomials(xi, eta, (0, 1))
        return monomials(xi, eta) @ planar, (co * dxi - sn * deta) @ planar, (sn * dxi + co * deta) @ planar

    def _map(self, tri, xy, phi):
        """The real (R, Z) of a logical point of a stellarator run and the Jacobian d(R, Z) / d(x, y)."""
        value, dx, dy = self._values(self._planar(self.arrays["maps"], tri, phi), tri, xy)
        return value, jnp.stack([dx, dy], -1)

    def _logical(self, target, phi, iterations=60):
        """The logical point of the real (R, Z) ``target`` and whether it was found, by damped Newton steps."""
        q = self.arrays
        goal, angle = lax.stop_gradient((target, phi))
        tolerance = 5e3 * jnp.finfo(target.dtype).eps

        def step(state):
            xy, last, _, i = state
            tri, inside = self.locate(xy)
            value, jacobian = self._map(tri, xy, angle)
            residual = goal - value
            move = jnp.linalg.solve(jacobian, residual)
            limit = q["mesh"][tri, :3].sum() / 4
            move = move * jnp.minimum(1., limit / jnp.maximum(jnp.abs(move).max(), 1e-30))
            done = inside & (jnp.linalg.norm(residual) < tolerance)
            new = jnp.where(done, xy, jnp.where(inside, xy + move, (xy + last) / 2))  # back off the mesh edge
            return new, jnp.where(inside, xy, last), done, i + 1

        size = jnp.array(q["start"].shape[1:]) - 1
        node = jnp.clip(jnp.round((goal - q["low"]) / (q["high"] - q["low"]) * size), 0, size).astype(int)
        plane = (jnp.mod(angle, self.period) / self.period * len(q["start"])).astype(int) % len(q["start"])
        first = self._corner(q["start"][plane, node[0], node[1]]).mean(0)
        xy, _, done, _ = lax.stop_gradient(lax.while_loop(lambda s: ~s[2] & (s[3] < iterations), step,
                                                          (first, first, jnp.array(False), 0)))
        tri, _ = self.locate(xy)
        for _ in range(2):  # Newton steps from the solution carry the derivatives of the inverse map, to third order
            value, jacobian = self._map(tri, xy, phi)
            xy = xy + jnp.linalg.solve(jacobian, target - value)
        return xy, done

    def _fields(self, R, phi, Z):
        """(B_R, B_phi, B_Z) and (E_R, E_phi, E_Z) at one point, NaN outside the mesh."""
        r, xy, found = R / self.L0, jnp.array([R, Z]) / self.L0, True
        phi = phi if self.itor else phi / self.L0  # the axial coordinate of a straight run is a length
        if self.stell:
            xy, found = self._logical(xy, phi)
        tri, inside = self.locate(xy)
        planar, d_planar = self._total(tri, phi), None
        if self.use_f and not self.f_is_prime:  # f itself is stored: f' = d f / d phi
            d_planar = jax.jvp(lambda p: self._total(tri, p)[:, 2], (phi,), (jnp.ones_like(phi),))[1]
            planar = planar.at[:, 2].set(d_planar)
        value, dR, dZ = self._values(planar, tri, xy)
        if self.stell:
            dR, dZ = jnp.linalg.solve(self._map(tri, xy, phi)[1].T, jnp.stack([dR, dZ]))
        r = r if self.itor else 1.
        B = jnp.array([-dZ[0] / r, value[1] / r, dR[0] / r])
        if self.use_f:
            B = B - jnp.array([dR[2], 0., dZ[2]])
        good = inside & found
        return jnp.where(good, self.B0 * B, jnp.nan), jnp.where(good, self.E0 * value[-3:], jnp.nan)

    @jit
    def b_cyl(self, R, phi, Z):
        """(B_R, B_phi, B_Z) at the points (R, phi, Z), arrays that broadcast together. phi is the toroidal angle in
        radians, or the axial position in metres in a straight run (``itor = 0``)."""
        R, phi, Z = jnp.broadcast_arrays(*(jnp.asarray(v, float) for v in (R, phi, Z)))
        B = lax.map(lambda x: self._fields(*x)[0], (R.ravel(), phi.ravel(), Z.ravel()), batch_size=4096)
        return tuple(B.T.reshape((3,) + R.shape))

    def _cartesian(self, points, which):
        if not self.itor:
            raise ValueError("A run with itor = 0 is a straight cylinder: use b_cyl")
        x, y, z = jnp.asarray(points, float)
        R = jnp.hypot(x, y)
        vR, vphi, vz = self._fields(R, jnp.arctan2(y, x), z)[which]
        return jnp.array([vR * x - vphi * y, vR * y + vphi * x, vz * R]) / R

    @jit
    def B(self, points):
        return self._cartesian(points, 0)

    @jit
    def E(self, points):
        """The Cartesian electric field [V/m] at a point (x, y, z), for a run read with ``electric=True``."""
        if self.arrays["own"].shape[-1] < 5:
            raise ValueError("Read the run with electric=True for its electric field")
        return self._cartesian(points, 1)

    def electric_field(self):
        """E as the ``electric_field`` of ``Tracing``."""
        return ElectricField(field=_electric, params=self)

    @jit
    def sqrtg(self, points):
        return 1.

    @jit
    def to_xyz(self, points):
        return points

    @jit
    def gc_quantities(self, points):
        return _cartesian_gc_quantities(self, points)

    @classmethod
    def _unflatten(cls, static, children):
        run = object.__new__(cls)
        run.__dict__.update(static, arrays=children[0])
        return run


def _electric(points, run):
    return run.E(points)


tree_util.register_pytree_node(M3DC1, lambda m: ((m.arrays,), tuple((k, v) for k, v in vars(m).items() if k != "arrays")),
                               M3DC1._unflatten)


def field(path, time=-1, R=None, Z=None, nr=64, nz=64, nphi=32, **kwargs):
    """An :class:`essos.fields.InterpolatedField` of an M3D-C1 run on an (R, phi, Z) grid of one field period.
    Nodes outside the mesh take the nearest value inside (orbits are lost before reaching them)."""
    run = M3DC1(path, time, **kwargs)
    if not run.itor:
        raise ValueError("A run with itor = 0 is a straight cylinder: use M3DC1.b_cyl")
    if R is None or Z is None:
        lim = _extent(run)
        R, Z = lim[0] if R is None else R, lim[1] if Z is None else Z
    phi, z, r = np.meshgrid(np.arange(nphi) * 2 * np.pi / (run.nfp * nphi), np.linspace(*Z, nz),
                            np.linspace(*R, nr), indexing="ij")
    table = np.stack(run.b_cyl(r, phi, z), -1)
    out = np.isnan(table).all(-1)
    if out.all():
        raise ValueError(f"No node of the box R = {tuple(R)}, Z = {tuple(Z)} m is inside the mesh of {path}")
    if not np.isfinite(table[~out]).all():
        raise ValueError(f"{path}: B is not finite at nodes inside the mesh")
    # The nearest node inside can lie across the toroidal seam.
    nearest = ndimage.distance_transform_edt(np.tile(out, (3, 1, 1)), return_distances=False, return_indices=True)
    nearest = nearest[:, nphi:2 * nphi]
    nearest[0] %= nphi
    table = table[tuple(nearest)]
    return InterpolatedField(R=R, Z=Z, nfp=run.nfp, table=table)


def _extent(run):
    """The (R, Z) box of the mesh (of its image, for a stellarator run)."""
    tri = jnp.arange(run.n)
    corners = jax.vmap(run._corner)(tri)
    if run.stell:
        at = lambda t, xy, p: run._map(t, xy, p)[0]
        corners = jax.vmap(lambda p: jax.vmap(lambda t, c: jax.vmap(lambda xy: at(t, xy, p))(c))(tri, corners))(
            jnp.linspace(0, run.period, 8))
    low, high = (run.L0 * np.asarray(m(corners.reshape(-1, 2), 0)) for m in (jnp.min, jnp.max))
    return (float(low[0]), float(high[0])), (float(low[1]), float(high[1]))
