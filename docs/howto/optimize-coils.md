# Optimize coils

## From a case file

An `[optimize]` table optimizes coils for the boundary of the `wout` in
`[field]`, scaled to ARIES-CS size first unless `scale_to_aries_cs = false`. Without keys it uses sizes and penalty thresholds scaled by the
major radius `R` of the boundary (coils of minor radius `R / 2`, curvature
below `5 / R`, coil-coil distance above `R / 10`, coil-boundary distance above
`3 R / 10`); set them explicitly for compact or very elongated configurations:

```{literalinclude} ../../examples/input_files/optimize_coils_and_trace_alphas.toml
:language: toml
```

The same optimization is `essos.objective_functions.optimize_coils_for_wout`
from Python; it returns the coils and the summary that the case file writes.

## From Python

A loss is a sum of `custom_loss` terms, each a function of the objects named in
`L.dependencies`. `L.starting_dofs` are the degrees of freedom of those objects
(coil Fourier coefficients and currents), `L.value_and_grad` the loss and its
exact gradient, and `L.dofs_to_pytree(x)` the objects at a point `x`. This adds
the engineering terms of `essos.objective_functions` to the normal field:

```python
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.losses import custom_loss
from essos.objective_functions import (loss_coil_separation, loss_coil_surface_distance,
                                       loss_linkingnumber, loss_lorentz_force_coils)
from essos.surfaces import BdotN_over_B, SurfaceRZFourier
from scipy.optimize import minimize

surface = SurfaceRZFourier.from_wout_file("wout_LandremanPaul2021_QA_reactorScale_lowres.nc", s=1,
                                          ntheta=30, nphi=30, range_torus="half period")
coils = Coils(curves=CreateEquallySpacedCurves(3, 3, 10.0, 5.6, n_segments=45, nfp=2, stellsym=True),
              currents=[1.0] * 3)

L = (custom_loss(lambda field, surface: abs(BdotN_over_B(surface, field)).sum(), "field", surface=surface)
     + custom_loss(lambda field: loss_coil_separation(field.coils, min_separation=0.2), "field")
     + custom_loss(lambda field: loss_coil_surface_distance(field.coils, surface, min_distance=0.2), "field")
     + custom_loss(lambda field: loss_lorentz_force_coils(field.coils, threshold=0.5e6,
                                                          conductor_radius=0.1), "field")
     + custom_loss(lambda field: loss_linkingnumber(field.coils), "field"))
L.dependencies = {"field": BiotSavart(coils)}

result = minimize(L.value_and_grad, L.starting_dofs, jac=True, method="L-BFGS-B", options={"maxfun": 50})
optimized = L.dofs_to_pytree(result.x)["field"].coils
optimized.to_json("coils.json")
```

Four numbered scripts in `examples/coil_optimization` build this up one group of
terms at a time, each with a case file of the same name in `examples/input_files`:
`optimize_coils_1_normal_field.py` (normal field and length),
`optimize_coils_2_distances.py` (curvature, coil-coil and coil-plasma distance),
`optimize_coils_3_forces.py` (arclength variation and force per unit length) and
`optimize_coils_4_net_loads.py` (net force and torque on each coil). Each prints the
same report: ``|B.n|/|B|``, lengths, curvature, exact coil-coil distance,
coil-plasma distance, linking number and forces.
The definitions of the terms are in {doc}`../explanation/coil-objectives`.

### Use more Fourier modes

From circles, a high order can stop in a poorer minimum than a low one.
`optimize_coils_for_wout` therefore optimizes at order 4 first and raises the
order by two up to `order`, each time from the coils of the order below. Within
one run the objective then cannot rise from one order to the next, which does
not mean that it always falls. Runs with different `order` can take different
paths (4, 5 for order 5 and 4, 6 for order 6), so this does not hold between them.

```python
coils, summary = optimize_coils_for_wout(wout, order=8, max_length_m=47.0)                 # orders 4, 6, 8
coils, summary = optimize_coils_for_wout(wout, order=8, start_order=8, max_length_m=47.0)  # circles at order 8
coils, summary = optimize_coils_for_wout(wout, order=8, max_evaluations=200)               # a quick look
```

With the defaults the precise QA boundary takes about a minute on a small
computer and the precise QH boundary takes several, because its coils need more
evaluations. For a quick look lower `max_evaluations`, which applies to each
order, or `order`. At order 8 and 200 evaluations the QA coils were within 1% of
the full run, while the QH coils kept 2.6 times its ``|B.n|/|B|``.
If an order ends at `max_evaluations`, the printed summary says so and
`summary["orders_at_limit"]` lists it.

Once the modes suffice, the coil length sets the remaining normal field.
`optimize_coils_fourier_order.py` in `examples/coil_optimization` compares the
two starts, with the length as an input.

### Select coil variables

Use `coils.free_dofs` to vary a subset of the names in `coils.dof_names`.
The starting vector follows the order you give. The rebuilt coils retain the
initial values of the other coefficients and currents, including those on other
base coils. Print `coils.dof_names` to see the exact names for your coil set.
The starting and trial vectors use the scaling of `coils.dofs`. The geometric
coefficients are multiplied by `coils.curves.scaling` and the currents divided
by `coils.currents_scale`.

For `n_base_coils` base coils of Fourier order `M`, each index
`i = 0, ..., n_base_coils - 1` has these degrees of freedom. The Fourier angle
`t` runs from zero to `2π` around the coil parameterization.

| Variable | Names for each base coil `i` |
|---|---|
| Center coordinates | `coil[i].xc(0)`, `coil[i].yc(0)`, `coil[i].zc(0)` |
| Coefficients of `sin(m*t)` for `m = 1, ..., M` | `coil[i].xs(m)`, `coil[i].ys(m)`, `coil[i].zs(m)` |
| Coefficients of `cos(m*t)` for `m = 1, ..., M` | `coil[i].xc(m)`, `coil[i].yc(m)`, `coil[i].zc(m)` |
| Current | `coil[i].current` |

The first x harmonic consists of `coil[i].xc(1) * cos(t)` and
`coil[i].xs(1) * sin(t)`. For a loop initialized with `x = R cos(t)` and
`y = R sin(t)`, adding `coil[0].xc(1)` lets the optimizer vary the x radius.
Adding `coil[0].xs(1)` allows a phase change in the x harmonic and also changes
its amplitude when the cosine coefficient is held fixed. To vary a shared
circular radius, tie `coil[0].xc(1)` and `coil[0].ys(1)` to the same value.

This example varies two coefficients to reduce the normal field on the surface
from above.

```python
import jax

start, rebuild = coils.free_dofs("coil[0].xc(1)", "coil[0].ys(1)")

def loss(values):
    return abs(BdotN_over_B(surface, BiotSavart(rebuild(values)))).sum()

result = minimize(jax.jit(jax.value_and_grad(loss)), start, jac=True, method="L-BFGS-B")
optimized = rebuild(result.x)
```

For current-only optimization, pass names such as `"coil[0].current"`.

`SurfaceRZFourier.free_dofs` works the same way for the plasma boundary. Its
names are `rc(m,n)` and `zs(m,n)` (and `rs`, `zc` for asymmetric surfaces),
with `m` the poloidal and `n` the toroidal mode number in units of `nfp`;
print `surface.dof_names` to list them. Modes that are not named keep their
starting values.

```python
start, rebuild = surface.free_dofs("rc(0,0)", "rc(1,0)")
```

`python examples/simple_examples/free_surface_dofs.py` fits the major radius
of a torus to the volume in the adjacent TOML file with `rc(1,0)` and `zs(1,0)` held fixed.

Run `python examples/coil_optimization/optimize_selected_coil_dofs.py` to fit
a circular coil’s axial position and current while holding its radius fixed.
The TOML file beside the driver sets the targets and free variables.

On a multi-core CPU, the loss splits its surface points over the devices, and
the coils or coil pairs of the separation, distance, linking and force terms.

Three coils per half period fitted to the QA boundary with the normal-field,
length and curvature terms of the README example, after 341 L-BFGS-B
iterations (`python docs/gallery/make_gallery.py`, panel `coil_movie`):

![Coils fitted to a QA boundary, which is coloured by B.n/|B|, and the loss at each iteration](../readme_coil_optimization.png)

## Other optimizers and targets

| Example | What it shows |
|---|---|
| `optimize_coils_vmec_surface_augmented_lagrangian_comparison.py` | Constraints with an augmented Lagrangian |
| `optimize_coils_vmec_surface_augmented_lagrangian_stochastic.py` | Expected loss over Gaussian coil perturbations |
| `optimize_multiple_objectives.py` | Pareto search over the weights (`essos[multiobjective]`) |
| `optimize_coils_for_nearaxis.py`, `optimize_coils_and_nearaxis.py` | A near-axis field as the target (`nearax` / `essos[nearax]`) |
| `optimize_coils_particle_confinement_guidingcenter.py` | Particle confinement as the target |
| `optimize_coils_finite_beta_vmex.py`, `optimize_coils_virtual_casing.py` | A finite-beta boundary (`essos[vmex]`) |

All are in `examples/coil_optimization`; see {doc}`../examples/index`.
