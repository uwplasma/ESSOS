# Trace alpha particles

## From a case file

`examples/input_files/trace_alphas_vmec.toml` traces 64 alphas of 3.52 MeV
from `s = 0.25` of the reactor-scale QA for 1 ms; without `particles` and
`time_s` it traces the `vmex --trace` defaults, 500 alphas for 10 ms:

```{literalinclude} ../../examples/input_files/trace_alphas_vmec.toml
:language: toml
```

For a loss fraction at reactor size from an equilibrium of any size, leave
`scale_to_aries_cs = true` in `[field]` (the default with a wout, off with coils, written
out in every example): the equilibrium is scaled to a minor
radius of 1.7044 m and a volume-rms `|B|` of 5.8646 T, as `vmex --scale` does
(`trace_alphas_aries_cs.toml`). A list `s = [0.3, 0.6]` deals the particles to
several surfaces in turn. With `[[species]]` tables the alphas slow down on a
background plasma (`slowing_down_alphas.toml`, see
{doc}`../explanation/collisions`).

## From Python, in VMEC coordinates

`Particles(initial_xyz=..., field=vmec)` takes `(s, theta, phi)` start points in
a `Vmec` field; `Tracing` integrates guiding centres in `sqrt(s) (cos theta, sin theta)`,
regular on the magnetic axis, and stops each orbit at the exact boundary
crossing:

```python
import jax.numpy as jnp
from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, FUSION_ALPHA_PARTICLE_ENERGY
from essos.dynamics import Particles, Tracing
from essos.fields import Vmec

vmec = Vmec("wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
n = 8
start = jnp.array([jnp.full(n, 0.25), jnp.linspace(0, 2 * jnp.pi, n), jnp.zeros(n)]).T  # s, theta, phi
particles = Particles(initial_xyz=start, mass=ALPHA_PARTICLE_MASS, charge=ALPHA_PARTICLE_CHARGE,
                      energy=FUSION_ALPHA_PARTICLE_ENERGY, field=vmec)
tracing = Tracing(field=vmec, model="GuidingCenterAdaptative", particles=particles,
                  maxtime=1e-4, times_to_trace=100)
print(tracing.loss_fractions[-1], tracing.lost_times)
```

`tracing.loss_fractions` is the lost fraction at each saved time, over the
orbits resolved at that time ({doc}`../explanation/losses`). To follow orbits
beyond the boundary to a wall, pass `exterior_field=` and `wall=`; see
`examples/particle_tracing/trace_particles_vmec_to_wall.py`.

## Field lines and orbits in a coil field

The same calls work in the field of a coil set. The two README snippets as
written, 8 field lines and 8 guiding centres of 4 keV alphas in the
Landreman-Paul QA coils (`python docs/gallery/make_gallery.py`, panel
`docs_snippets`):

![Poincare section of the QA coil field at phi = 0](../readme_fieldlines.png)

![Guiding-centre alpha orbits in the QA coil field, from above and in R and Z](../readme_particles.png)

## Boozer coordinates

`essos.boozer.trace_boozer` traces guiding centres in Boozer coordinates from a
`booz_xform` spectrum (`pip install 'essos[booz]'`). It is the tracer of the
cross-code comparison in {doc}`../reference/validation`.

```python
import numpy as np
from netCDF4 import Dataset
from booz_xform_jax import Booz_xform
from essos.boozer import BoozerField, trace_boozer
from essos.constants import ALPHA_PARTICLE_CHARGE, ALPHA_PARTICLE_MASS, ONE_EV

wout = "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
booz = Booz_xform(verbose=0, mboz=32, nboz=32)
booz.read_wout(wout, flux=False)
with Dataset(wout) as f:
    phi_edge = float(f.variables["phi"][-1])  # boundary toroidal flux
field = BoozerField.from_booz_xform(booz, dpsi_ds=phi_edge / (2 * np.pi))

n, rng = 100, np.random.default_rng(0)
speed = np.sqrt(2 * 3.5e6 * ONE_EV / ALPHA_PARTICLE_MASS)
result = trace_boozer(field, s=np.full(n, 0.5), theta=rng.uniform(0, 2 * np.pi, n),
                      zeta=rng.uniform(0, 2 * np.pi, n), pitch=rng.uniform(-1, 1, n),
                      speed=speed, mass=ALPHA_PARTICLE_MASS, charge=ALPHA_PARTICLE_CHARGE,
                      tmax=1e-3)      # species=BackgroundSpecies(...) adds collisions
print(result.lost.mean())
```

The step method is `method="dopri8"` (default), `"dopri5"` or `"rk4"` at a
fixed step, or `"adaptive"` (Dopri5) and `"adaptive8"` (Dopri8) with a
per-particle step controlled to `tolerance`. For an energy error near 1e-6,
`"dopri5"` costs 0.4-0.5 times the CPU time of `"dopri8"` in QA and ARIES-CS;
in W7-X use `"adaptive"`.

`dpsi_ds` is VMEC's signed boundary toroidal flux over `2 pi`; with
`signgs = -1` (VMEC's left-handed coordinates, the default) the tracer uses
`psi0 = -dpsi_ds`. A particle is lost at `s = 1`; `result.loss_times` and
`result.states` hold when and where. `from_booz_xform(..., with_K=True)` adds
the radial covariant component `K` of `B` (White and Zakharov 2003), which is
zero in vacuum and 0.5-2% of `G + iota I` at 4-5% beta.
Over 80 microseconds, 3.5 MeV alphas in W7-X at 4.5% beta stay within `s` of
`2e-3` of the VMEC-coordinate tracer with `K` and `1.3e-2` without (medians).
