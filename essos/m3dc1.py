"""M3D-C1 output (``C1.h5`` and the ``equilibrium.h5``/``time_NNN.h5`` it links) read without fusion-io.

Each field is stored per triangular element as the 20 coefficients of the reduced quintic
(Jardin, J. Comput. Phys. 200, 133 (2004)) in the element's local (xi, eta) frame, times a
Hermite cubic in phi (4 x 20) in 3D runs. The magnetic field is, as in fusion-io,

    B = grad psi x grad phi + F grad phi - grad_perp f'      (B_phi = F / R)

with the equilibrium psi and F added when ``eqsubtract`` is set. Stellarator runs
(``igeometry = 1``) are solved on a logical mesh mapped to (R, Z) by the fields ``rst``
and ``zst`` (Zhou et al., Nucl. Fusion 61, 086015 (2021)); the map is inverted by Newton
iterations. Positions are in metres and fields in tesla.
"""
import numpy as np
from scipy.spatial import cKDTree

MI = np.array([0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0, 5, 3, 2, 1, 0])
NI = np.array([0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 2, 3, 4, 5])


def monomials(xi, eta, d=(0, 0)):
    """The 20 basis monomials xi^m eta^n, or their (d_xi, d_eta) derivative, at points (..., 20)."""
    def power(x, k, dk):
        c = np.prod([k - j for j in range(dk)], axis=0) if dk else 1
        return c * np.where(k >= dk, x[..., None] ** np.maximum(k - dk, 0), 0.)
    return power(xi, MI, d[0]) * power(eta, NI, d[1])


class M3DC1:
    """The magnetic field of time slice ``time`` (-1: the equilibrium) of an M3D-C1 run, ``b_cyl(R, phi, Z)``.

    ``use_f`` chooses whether - grad_perp f' is added. It is by default in 3D and complex time slices and in a
    stellarator equilibrium, where fusion-io leaves it out (``use_f=False`` reproduces fusion-io there; with it
    div B / ``|B|`` is 4 times smaller in the W7-X equilibrium tested)."""

    def __init__(self, path, time=-1, use_f=None):
        import h5py
        with h5py.File(path, "r") as f:
            p = {k: int(v) if np.ndim(v) == 0 and float(v).is_integer() else v for k, v in f.attrs.items()}
            get = lambda k, default=0: p.get(k, default)
            self.version, self.itor, self.is3d, self.stell = get("version"), get("itor", 1), get("3d"), get("igeometry")
            self.B0, self.L0 = get("b0_norm", 1e4) / 1e4, get("l0_norm", 100.) / 100.
            if self.is3d and not 0 < self.version:
                raise ValueError(f"{path}: 3D outputs older than version 1 are not read")
            slice_ = f["equilibrium" if time < 0 else f"time_{time:03d}"]
            sc = f.get("scalars", {})
            self.axis = tuple(self.L0 * float(sc[k][0]) for k in ("xmag", "zmag")) if "xmag" in sc else None
            mesh = np.asarray(slice_["mesh/elements"], float)
            nplanes = int(slice_["mesh"].attrs.get("nplanes", 1)) if self.is3d else 1
            self.complex = bool(get("icomplex")) and not self.is3d and time >= 0
            self.ntor = get("ntor")
            ifprime = self.version >= 38 or (self.version >= 35 and get("numvar") > 1)
            eqsub = bool(get("eqsubtract")) and time >= 0
            use_f = (self.is3d or self.complex) and (time >= 0 or self.stell) if use_f is None else use_f

            def load(group, name):
                data = np.asarray(group["fields"][name], float)
                if self.complex:
                    data = data + 1j * np.asarray(group["fields"][name + "_i"], float)
                return data.reshape(len(mesh), 4 if self.is3d else 1, 20)

            eq = f["equilibrium"]
            terms = [(load(slice_, "psi"), load(slice_, "I"))]
            if eqsub:
                terms.append((load(eq, "psi"), load(eq, "I")))
            self.fp = None
            if use_f:
                name = "fp" if ifprime else "f"
                self.fp, self.f_is_prime = load(slice_, name), ifprime
            self.psi_c, self.I_c = (sum(t[k] for t in terms) for k in (0, 1))
            if self.stell:
                self.rst, self.zst = load(eq, "rst"), load(eq, "zst")
                if self.fp is not None and not ifprime:
                    raise ValueError(f"{path}: stellarator outputs with f (not f') are not read")

        n = len(mesh) // nplanes
        a, b, c, theta, x, z = mesh[:n, :6].T
        self.a, self.b, self.c, self.co, self.sn, self.x, self.z = a, b, c, np.cos(theta), np.sin(theta), x, z
        self.n = n
        if self.is3d:
            d, phi = mesh[::n, -2], mesh[::n, -1]
            self.plane_phi, self.period = phi, float(phi[-1] + d[-1])
        centroids = np.c_[x + ((a + b) * self.co + b * self.co - c * self.sn) / 3,
                          z + ((a + b) * self.sn + b * self.sn + c * self.co) / 3]
        self.tree = cKDTree(centroids)
        self.nfp = int(round(2 * np.pi / self.period)) if self.is3d else 1

    def locate(self, X, Y, k=16):
        """The triangle holding each mesh point (X, Y) (-1 outside) and the local (xi, eta)."""
        X, Y = np.nan_to_num(X, nan=1e9), np.nan_to_num(Y, nan=1e9)
        cand = self.tree.query(np.c_[X, Y], k=min(k, self.n))[1].reshape(len(X), -1)
        dx, dy = X[:, None] - self.x[cand], Y[:, None] - self.z[cand]
        co, sn = self.co[cand], self.sn[cand]
        xi, eta = dx * co + dy * sn - self.b[cand], -dx * sn + dy * co
        t = (self.a + self.b + self.c)[cand] * 1e-4
        s = 1 - eta / self.c[cand]
        inside = (eta > -t) & (eta < self.c[cand] + t) & (xi > -self.b[cand] * s - t) & (xi < self.a[cand] * s + t)
        j = np.argmax(inside, 1)
        rows = np.arange(len(X))
        return np.where(inside[rows, j], cand[rows, j], -1), xi[rows, j], eta[rows, j]

    def evaluate(self, coef, tri, xi, eta, phi, mixed=False):
        """A field and its derivatives in the mesh coordinates: value, d_X, d_Y, d_phi (and d_X d_phi, d_Y d_phi)."""
        co, sn = self.co[tri], self.sn[tri]
        if self.is3d:
            plane = np.searchsorted(self.plane_phi, np.mod(phi, self.period), "right") - 1
            zi = np.mod(phi, self.period) - self.plane_phi[plane]
            l = np.arange(4)
            zp = [np.where(l >= k, np.prod([l - j for j in range(k)], 0) * zi[:, None] ** np.maximum(l - k, 0), 0.)
                  for k in (0, 1)]
            c = coef[plane * self.n + tri]
            ct, cp = np.einsum("pl,plk->pk", zp[0], c), np.einsum("pl,plk->pk", zp[1], c)
        else:
            ct, cp = coef[tri, 0], np.zeros_like(coef[tri, 0])
        ev = lambda c, d: np.einsum("pk,pk->p", c, monomials(xi, eta, d))
        rot = lambda c: (co * ev(c, (1, 0)) - sn * ev(c, (0, 1)), sn * ev(c, (1, 0)) + co * ev(c, (0, 1)))
        out = [ev(ct, (0, 0)), *rot(ct), ev(cp, (0, 0))]
        if mixed:
            out += rot(cp)
        if self.complex:  # Re[(c_r + i c_i) exp(i n phi)]
            k = self.ntor * 2 * np.pi / (2 * np.pi if self.itor else self.period)
            e = np.exp(1j * k * phi)
            out = [np.real(v * e) for v in out[:3]] + [np.real(1j * k * out[0] * e)] + \
                  ([np.real(1j * k * v * e) for v in out[1:3]] if mixed else [])
        return out

    def logical(self, R, phi, Z, iterations=30):
        """The logical (x, y) of the real (R, Z) of a stellarator run, by Newton iterations from the nearest
        mapped centroid; NaN outside the mapped domain."""
        X, Y = np.full(len(R), np.nan), np.full(len(R), np.nan)
        for p in np.unique(phi):
            on = phi == p
            g = self.tree.data
            tri = np.arange(self.n)
            xi0 = (self.a - self.b) / 3
            eta0 = self.c / 3
            Rc, Zc = (self.evaluate(m, tri, xi0, eta0, np.full(self.n, p))[0] for m in (self.rst, self.zst))
            start = cKDTree(np.c_[Rc, Zc]).query(np.c_[R[on], Z[on]])[1]
            x, y = g[start, 0].copy(), g[start, 1].copy()
            last, done = (x, y), np.zeros(len(x), bool)
            for _ in range(iterations):
                tri, xi, eta = self.locate(x, y)
                ok = tri >= 0
                x, y = np.where(ok, x, (x + last[0]) / 2), np.where(ok, y, (y + last[1]) / 2)  # back off the edge
                tri, xi, eta = self.locate(x, y)
                ok = tri >= 0
                r, z = (self.evaluate(m, np.where(ok, tri, 0), xi, eta, np.full(len(x), p)) for m in (self.rst, self.zst))
                fr, fz, det = r[0] - R[on], z[0] - Z[on], r[1] * z[2] - r[2] * z[1]
                done = ok & (np.hypot(fr, fz) < 1e-12)
                step = np.array([(z[2] * fr - r[2] * fz) / det, (-z[1] * fr + r[1] * fz) / det])
                h = (self.a + self.b + self.c)[np.where(ok, tri, 0)] / 4
                step *= np.minimum(1, h / np.maximum(np.abs(step).max(0), 1e-300))
                last = (x, y)
                x, y = np.where(ok, x - step[0], x), np.where(ok, y - step[1], y)
            X[on], Y[on] = np.where(done, x, np.nan), np.where(done, y, np.nan)
        return X, Y

    def b_cyl(self, R, phi, Z):
        """(B_R, B_phi, B_Z) at the points (R, phi, Z); NaN outside the mesh."""
        R, phi, Z = (np.ravel(np.asarray(v, float)) for v in np.broadcast_arrays(R, phi, Z))
        X, Y = (R / self.L0, Z / self.L0) if not self.stell else self.logical(R / self.L0, phi, Z / self.L0)
        tri, xi, eta = self.locate(X, Y)
        ok, tri = tri >= 0, np.maximum(tri, 0)
        psi, I = self.evaluate(self.psi_c, tri, xi, eta, phi), self.evaluate(self.I_c, tri, xi, eta, phi)
        f = None if self.fp is None else self.evaluate(self.fp, tri, xi, eta, phi, mixed=not self.f_is_prime)
        if self.stell:  # logical (x, y) derivatives to (R, Z), Zhou et al. (2021)
            r, z = (self.evaluate(m, tri, xi, eta, phi) for m in (self.rst, self.zst))
            D = r[1] * z[2] - r[2] * z[1]
            real = lambda v: [v[0], (z[2] * v[1] - z[1] * v[2]) / D, (-r[2] * v[1] + r[1] * v[2]) / D]
            psi, f = real(psi), None if f is None else real(f)
        r = R / self.L0 if self.itor else 1.
        BR, Bphi, BZ = -psi[2] / r, I[0] / r, psi[1] / r
        if f is not None:  # - grad_perp f' (f' = d f / d phi when f itself is stored)
            BR, BZ = BR - (f[1] if self.f_is_prime else f[4]), BZ - (f[2] if self.f_is_prime else f[5])
        return tuple(np.where(ok, self.B0 * v, np.nan) for v in (BR, Bphi, BZ))


def field(path, time=-1, R=None, Z=None, nr=64, nz=64, nphi=32, **kwargs):
    """An :class:`essos.fields.InterpolatedField` of an M3D-C1 run on an (R, phi, Z) grid of one field period;
    nodes outside the mesh take the nearest value inside (orbits are lost before reaching them)."""
    from scipy import ndimage
    from essos.fields import InterpolatedField
    run = M3DC1(path, time, **kwargs)
    if R is None or Z is None:
        lim = _extent(run)
        R, Z = R or lim[0], Z or lim[1]
    phi, z, r = np.meshgrid(np.arange(nphi) * 2 * np.pi / (run.nfp * nphi), np.linspace(*Z, nz),
                            np.linspace(*R, nr), indexing="ij")
    table = np.stack(run.b_cyl(r, phi, z), -1).reshape(phi.shape + (3,))
    out = np.isnan(table[..., 0])
    table = table[tuple(ndimage.distance_transform_edt(out, return_distances=False, return_indices=True))]
    return InterpolatedField(R=R, Z=Z, nfp=run.nfp, table=table)


def _extent(run):
    """The (R, Z) box of the mesh (of its image, for a stellarator run)."""
    if run.stell:
        tri = np.repeat(np.arange(run.n), 3)
        xi = np.c_[-run.b, run.a, 0 * run.a].ravel()
        eta = np.c_[0 * run.a, 0 * run.a, run.c].ravel()
        pts = [run.evaluate(m, tri, xi, eta, np.full(len(tri), p))[0] for m in (run.rst, run.zst)
               for p in np.linspace(0, run.period, 8)]
        Rs, Zs = np.concatenate(pts[:8]), np.concatenate(pts[8:])
    else:
        Rs = np.r_[run.x, run.x + (run.a + run.b) * run.co, run.x + run.b * run.co - run.c * run.sn]
        Zs = np.r_[run.z, run.z + (run.a + run.b) * run.sn, run.z + run.c * run.co + run.b * run.sn]
    return (run.L0 * Rs.min(), run.L0 * Rs.max()), (run.L0 * Zs.min(), run.L0 * Zs.max())
