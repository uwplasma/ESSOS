# Fields and field-line tools

Short recipes for fields that the case files do not reach. Each block runs as
written from `examples/input_files`.

## Point dipoles

`PointDipoleField(positions, moments)` sums the fields of dipoles at `positions`
(metres, shape `(n, 3)`) with `moments` (A m^2, same shape). The moments are
its degrees of freedom, so `jax.grad` gives their derivatives. `chunk_size`
sums the dipoles in chunks and recomputes each chunk in the reverse pass, so
the memory per point follows the chunk and not the number of dipoles. Leave it
out for the default, which picks a size from the backend.

```python
import jax
import jax.numpy as jnp
from essos.fields import PointDipoleField

n = 5000
angle = jnp.linspace(0, 2 * jnp.pi, n, endpoint=False)
positions = jnp.stack([1.5 * jnp.cos(angle), 1.5 * jnp.sin(angle), jnp.zeros(n)], axis=1)
moments = jnp.stack([jnp.zeros(n), jnp.zeros(n), jnp.full(n, 1e3)], axis=1)   # A m^2

field = PointDipoleField(positions, moments, chunk_size=512)
print(field.B(jnp.array([1.0, 0.2, 0.1])))

def B2(moments):
    return jnp.sum(PointDipoleField(positions, moments, chunk_size=512).B(jnp.array([1.0, 0.2, 0.1])) ** 2)

print(jax.grad(B2)(moments).shape)   # one gradient entry per moment
```

## Near-axis fields

`NearAxisField` wraps a first-order near-axis equilibrium from
[NEARAX](https://github.com/uwplasma/NEARAX) (`pip install nearax`, or
`pip install 'essos[nearax]'` from the next ESSOS release).
Points are `(r, theta, varphi)` in Boozer coordinates. `to_xyz` maps them to
Cartesian space and `B` returns the Cartesian field. Build a new field for each
equilibrium (see `examples/fieldline_tracing/trace_fieldlines_nearaxis.py`).

```python
import jax.numpy as jnp
from nearax.near_axis import near_axis
from essos.fields import NearAxisField

qsc = near_axis(rc=jnp.array([1.0, 0.1]), zs=jnp.array([0.0, 0.1]), etabar=1.0, nfp=3)
field = NearAxisField(qsc)
point = jnp.array([0.05, 0.3, 0.2])   # r, theta, varphi in Boozer coordinates
print(field.to_xyz(point), field.B(point))
```

## MRX fields

`MRXField.from_mrx` computes a vacuum field on the domain of a VMEC or DESC
equilibrium with [MRX](https://github.com/ToBlick/mrx) (`pip install
git+https://github.com/ToBlick/mrx.git`). Points are `(s, theta, phi)`. Pass
`checkpoint=` to load a relaxed field, with the geometry and `zeta` convention
it was made with.

```python
import jax.numpy as jnp
import numpy as np
from essos.dynamics import Tracing
from essos.fields import MRXField

field = MRXField.from_mrx("wout_LandremanPaul2021_QA_reactorScale_lowres.nc", resolution=(5, 8, 8), degree=2)
starts = jnp.array([[0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])   # s, theta, phi
tracing = Tracing(field=field, model="FieldLineToroidal", initial_conditions=starts,
                  maxtime=2 * np.pi * 8 / field.nfp, times_to_trace=9, timestep=0.01, progress=False)
print(tracing.trajectories.shape)
```

## Flux through a section

`section_flux(field, vertices, phi, order=4)` integrates `B_phi dR dZ` over a
polygon in the section at angle `phi`. `vertices` are `(R, Z)` in metres, not
closed. Counterclockwise order gives a positive planar integral. The field must
be regular over the whole polygon, and the polygon simple. The result is
differentiable in the field and the vertices.

```python
import jax.numpy as jnp
from essos.coils import Coils
from essos.fields import BiotSavart, section_flux

field = BiotSavart(Coils.from_json("ESSOS_biot_savart_LandremanPaulQA.json"))
angle = jnp.linspace(0, 2 * jnp.pi, 64, endpoint=False)
vertices = jnp.stack([1.0 + 0.2 * jnp.cos(angle), 0.2 * jnp.sin(angle)], axis=1)   # R, Z, counterclockwise
print(section_flux(field, vertices, phi=0.0, order=4), "Wb")
```

## Connection length

`connection_length` follows each seed along `+B` and `-B` until it crosses the
wall or travels `max_length`. The wall is a function that is positive inside and
zero on it, or an object with `evaluate_xyz` such as `SurfaceClassifier`. The
result has `lengths` (forward and backward), `connection_length` (their sum),
`strike_points` and `hit`. A seed outside the wall gets length 0. Without
`devices`, the seeds use every local GPU, or one CPU device. `chunk_size` traces
that many seeds at a time, so memory follows the chunk and not the number of
seeds.

```python
import jax.numpy as jnp
from essos.coils import Coils
from essos.dynamics import connection_length
from essos.fields import BiotSavart

field = BiotSavart(Coils.from_json("ESSOS_biot_savart_LandremanPaulQA.json"))

def wall(xyz):   # positive inside a torus of minor radius 0.2 m around R = 1 m
    return 0.2 - jnp.hypot(jnp.hypot(xyz[0], xyz[1]) - 1.0, xyz[2])

seeds = jnp.array([[1.05, 0.0, 0.0], [1.15, 0.0, 0.0], [1.19, 0.0, 0.0], [1.21, 0.0, 0.0]])
result = connection_length(field, seeds, wall, max_length=50.0, chunk_size=2)
print(result["connection_length"], result["hit"])
```
