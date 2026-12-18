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
    and ``a`` the VMEC ``Aminor_p``. For a regular field, ``Er`` vanishes
    linearly or faster at the axis. Estimate the axis limit of ``E_s``
    by linear extrapolation in ``s`` from the first two positive radii,
    or by the sole positive sample for a two-point grid starting at zero.
    ``Er`` must be in V/m: the guiding-center force adds ``-q E_s`` in J to ``mu dB/ds``.
    The bundled ``examples/input_files/Er.h5`` carries no unit, so its unit is not established.
    Needs ``h5py`` (``pip install 'essos[efield]'``).
    """
    def __init__(self, Er_filename, vmec):
        self.Er_filename = Er_filename
        import numpy as np
        from h5py import File
        with File(self.Er_filename, 'r') as h5:
            rho = h5['rho'][()]
            self.rho = jnp.array(rho)
            self.Er = jnp.array(h5['Er'][()])
        self.E_theta = 0.0 * self.Er
        self.E_phi = 0.0 * self.Er
        self.Aminor_p = vmec.Aminor_p
        if (self.rho.ndim != 1 or self.Er.shape != self.rho.shape or self.rho.size < 2
                or rho[0] < 0 or not np.all(np.isfinite(rho)) or not np.all(rho[1:] > rho[:-1])):
            raise ValueError("Expected matching Er and rho vectors with at least two increasing nonnegative radii.")
        self.Es = self.Er * 0.5 / jnp.where(self.rho == 0, 1., self.rho) * self.Aminor_p
        if rho[0] == 0:
            axis = self.Es[1]
            if self.rho.size > 2:
                s1, s2 = self.rho[1:3] ** 2
                axis -= s1 * (self.Es[2] - self.Es[1]) / (s2 - s1)
            self.Es = self.Es.at[0].set(axis)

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


class ElectricField:
    """Cartesian or coordinate electric field from ``potential`` Phi [V] or ``field`` E [V/m].

    Give either ``potential`` (so ``E = -grad Phi`` via ``jax.grad``) or ``field`` (a constant 3-vector, which
    becomes ``params``, or a callable). A callable is called as ``fn(points)``, with ``t`` after ``points`` when
    ``time_dependent=True`` and ``params`` last when given: ``fn(points[, t][, params])``. A callable whose
    number of positional arguments differs from that call is rejected, so a time argument cannot stay at its
    default unnoticed. ``params`` are pytree children, so
    trajectories differentiate with respect to them.
    """

    def __init__(self, potential=None, field=None, params=None, *, time_dependent: bool = False):
        if (potential is None) == (field is None):
            raise ValueError("Specify exactly one of potential or field")
        self.time_dependent = bool(time_dependent)
        fn = potential if potential is not None else field
        if not callable(fn):
            if potential is not None or params is not None:
                raise ValueError("A constant field is its own params: pass field=<3-vector> without params")
            vec = jnp.asarray(field, dtype=float)
            if vec.shape != (3,):
                raise ValueError(f"Constant electric field must have shape (3,), got {vec.shape}")
            self._potential_fn, self._field_fn, self.params = None, None, vec
            return
        try:
            kinds = [q.kind for q in inspect.signature(fn).parameters.values()]
        except (TypeError, ValueError):
            kinds = [inspect.Parameter.VAR_POSITIONAL]
        n_positional = sum(k in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) for k in kinds)
        n_called = 1 + self.time_dependent + (params is not None)
        if inspect.Parameter.VAR_POSITIONAL not in kinds and n_positional != n_called:
            raise ValueError(f"The callable takes {n_positional} positional arguments but is called with {n_called}, "
                             "fn(points[, t][, params]): set time_dependent and params to match it")
        self._potential_fn, self._field_fn, self.params = potential, field, params

    def _call(self, fn, points, t):
        args = (jnp.asarray(points, dtype=float),) + ((t,) if self.time_dependent else ())
        return fn(*args) if self.params is None else fn(*args, self.params)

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
