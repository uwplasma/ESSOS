from __future__ import annotations

from functools import partial
import inspect
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import grad, jit, tree_util


class Electric_field_flux():
    """Radial electric field read from an HDF5 file and mapped to VMEC ``s``.

    The file needs datasets ``rho`` (normalized minor radius) and ``Er``.
    ``E_covariant`` returns ``(E_s, 0, 0)``, with ``E_s = Er / (2 rho) * a``
    and ``a`` the VMEC ``Aminor_p``; ``E_s`` is set to zero on the axis.
    ``Er`` must be in V/m: the guiding-center force adds ``-q E_s`` in J to ``mu dB/ds``.
    The bundled ``examples/input_files/Er.h5`` carries no unit, so its unit is not established.
    Needs ``h5py`` (``pip install 'essos[efield]'``).
    """
    def __init__(self, Er_filename, vmec):
        self.Er_filename = Er_filename
        from h5py import File
        with File(self.Er_filename, 'r') as h5:
            self.rho = jnp.array(h5['rho'][()])
            self.Er = jnp.array(h5['Er'][()])
        self.E_theta = 0.0 * self.Er
        self.E_phi = 0.0 * self.Er
        self.Aminor_p = vmec.Aminor_p
        self.Es = self.Er * 0.5 / self.rho * self.Aminor_p
        # Setting E_s(0) = 0, because the transformation is singular
        self.Es = self.Es.at[0].set(0.0)

    @partial(jit, static_argnames=['self'])
    def E_covariant(self, points):
        s, theta, phi = points
        # rho**2 here comes from going from E_r to E_s used by VMEC, variable drds is not stored to save memory
        Er_interp = jnp.interp(s, self.rho**2, self.Es, left='extrapolate')
        return jnp.array([Er_interp, 0.0, 0.0])


class Electric_field_zero():
    """No electric field; ``E_covariant`` returns zeros."""
    def __init__(self):
        self.Er_filename = None

    # Stateless: every instance equals every other, so jit calls with it as a static argument share one compilation.
    def __eq__(self, other):
        return type(other) is Electric_field_zero

    def __hash__(self):
        return hash(Electric_field_zero)

    @partial(jit, static_argnames=['self'])
    def E_covariant(self, points):
        return jnp.array([0.0, 0.0, 0.0])


def _arity(fn) -> int:
    try:
        params = [
            p for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if any(p.kind == p.VAR_POSITIONAL for p in inspect.signature(fn).parameters.values()):
            return 3
        return len(params)
    except (TypeError, ValueError):
        return 1


class ElectricField:
    """Cartesian or coordinate electric field from ``potential`` Phi [V] or ``field`` E [V/m].

    Give either ``potential`` (so ``E = -grad Phi`` via ``jax.grad``) or ``field`` (a 3-vector array or
    callable). Callables may take ``(points)``, ``(points, params)`` (or ``(points, t)`` when
    ``time_dependent=True`` and ``params is None``), or ``(points, t, params)``. Registered as a JAX
    pytree in ``params`` so trajectories differentiate with respect to potential or field parameters.
    """

    def __init__(self, potential=None, field=None, params=None, *, time_dependent: bool = False):
        if (potential is None) == (field is None):
            raise ValueError("Specify exactly one of potential or field")
        self.time_dependent = bool(time_dependent)
        if field is not None and not callable(field):
            vec = jnp.asarray(field, dtype=float)
            if vec.shape != (3,):
                raise ValueError(f"Constant electric field must have shape (3,), got {vec.shape}")
            self._potential_fn = None
            self._field_fn = None
            self.params = vec if params is None else params
        else:
            self._potential_fn = potential
            self._field_fn = field
            self.params = params

    def _call(self, fn, points, t):
        pts = jnp.asarray(points, dtype=float)
        n = _arity(fn)
        if self.time_dependent:
            if self.params is None or n == 2:
                return fn(pts, t)
            return fn(pts, t, self.params)
        if self.params is None or n == 1:
            return fn(pts)
        return fn(pts, self.params)

    def potential(self, points, t=0.0):
        """Scalar electrostatic potential Phi(points, t) [V]."""
        if self._potential_fn is None:
            raise ValueError("This ElectricField was constructed from a vector field, not a scalar potential")
        return jnp.squeeze(self._call(self._potential_fn, points, t))

    def E(self, points, t=0.0):
        """Cartesian electric field vector E(points, t) [V/m]."""
        if self._potential_fn is not None:
            return -grad(lambda x: self.potential(x, t))(jnp.asarray(points, dtype=float))
        if self._field_fn is None:
            return jnp.asarray(self.params, dtype=float)
        return jnp.asarray(self._call(self._field_fn, points, t), dtype=float)

    def E_covariant(self, points, t=0.0):
        return self.E(points, t)

    def _tree_flatten(self):
        return (self.params,), (self._potential_fn, self._field_fn, self.time_dependent)

    @classmethod
    def _tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj._potential_fn, obj._field_fn, obj.time_dependent = aux
        obj.params = children[0]
        return obj


tree_util.register_pytree_node(ElectricField, ElectricField._tree_flatten, ElectricField._tree_unflatten)


def eval_electric_field(electric_field, points, t=0.0):
    """Evaluate ``electric_field`` at ``points`` and time ``t``, preserving 1-arg compatibility."""
    if electric_field is None or isinstance(electric_field, Electric_field_zero):
        return jnp.zeros(3, dtype=jnp.asarray(points).dtype)
    if isinstance(electric_field, ElectricField):
        return electric_field.E_covariant(points, t)
    return electric_field.E_covariant(points)
