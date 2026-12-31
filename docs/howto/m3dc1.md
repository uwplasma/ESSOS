# Trace orbits in an M3D-C1 field

`essos.m3dc1` reads the output of M3D-C1 with h5py. No part of M3D-C1 or
fusion-io is needed. Keep `C1.h5` in one folder with the `equilibrium.h5` and
`time_NNN.h5` files that it links.

## Read a run

```python
from essos.m3dc1 import M3DC1

run = M3DC1("C1.h5", time=1)       # time=-1 is the equilibrium
print(run.axis, run.nfp)           # R, Z of the axis in m, field periods
BR, Bphi, BZ = run.b_cyl(1.8, 0.0, 0.1)   # metres, radians, tesla
```

Points and arrays that broadcast together both work. A point outside the mesh
gives NaN. `run.B(xyz)` is the Cartesian field at one point.

| Run | What `B` holds |
| --- | --- |
| 2D | $\nabla\psi\times\nabla\varphi + F\nabla\varphi$ |
| 3D | the same with a Hermite cubic in $\varphi$, and $-\nabla_\perp f'$ |
| Linear, one toroidal mode $n$ | the equilibrium plus the real part of the amplitude times $e^{in\varphi}$ |
| Stellarator (`igeometry = 1`) | the 3D field, with the logical mesh mapped to $(R, Z)$ |

The equilibrium is added when the run stores it apart (`eqsubtract`).

## Scale a linear perturbation

A linear run sets the shape of the perturbation and not its size. `scale`
multiplies it, `phase` rotates it by an angle in radians, and
`perturbation_only=True` leaves the equilibrium out.

```python
run = M3DC1("C1.h5", time=1, scale=50.0, phase=0.4)
```

## Derivatives

`B`, `b_cyl` and `E` work with `jax.jit`, `jax.vmap` and `jax.grad`, with
respect to the position, `scale` and `phase`.

```python
import jax
import jax.numpy as jnp

point = jnp.array([1.8, 0.0, 0.1])
print(run.dB_by_dX(point))
print(jax.grad(lambda s: M3DC1("C1.h5", 1, scale=s).AbsB(point))(50.0))
```

## Trace

Any `Tracing` model takes `run` as its field. A table is faster for many
orbits, and it extends past the mesh edge with the nearest value inside.
`electric=True` also reads E.

```python
from essos.dynamics import Tracing
from essos.m3dc1 import field

run = M3DC1("C1.h5", time=1, electric=True)
table = field("C1.h5", time=1, nr=96, nz=96, nphi=32)   # one field period
tracing = Tracing(field=table, electric_field=run.electric_field(), particles=particles,
                  model="GuidingCenterAdaptative", maxtime=1e-5, times_to_trace=500)
```

`examples/particle_tracing/trace_particles_m3dc1.py` is a complete script.
E is NaN outside the mesh, so keep the orbits inside it when you use E.
Runs with `itor = 0` are straight cylinders, and only `b_cyl` reads them.
M3D-C1 writes E when `iwrite_aux_vars = 1`. ESSOS does not read the electrostatic potential, `potential`, that some runs store.
E in volts per metre uses the units `b0_norm`, `n0_norm` and `ion_mass` of the run.
