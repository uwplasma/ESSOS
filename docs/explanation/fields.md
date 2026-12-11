# MRX fields and flux through a section

## MRX

`MRXField` traces field lines and guiding centers in a vacuum or relaxed
spline field. JAX can differentiate evaluations with respect to the spline
coefficients. Install [MRX](https://github.com/ToBlick/mrx) with
`pip install git+https://github.com/ToBlick/mrx.git`, then run
`python examples/fieldline_tracing/trace_fieldlines_mrx.py`. Edit the paired
TOML case, `examples/fieldline_tracing/trace_fieldlines_mrx.toml`, to change
the mesh or load a checkpoint with its original geometry.

## Flux through a section

For a resolved polygon on a fixed toroidal section,
`essos.fields.section_flux(field, vertices, phi, order=4)` integrates the
physical measure `B_phi dR dZ` using Cartesian `field.B`, without an extra
radius factor. Its derivatives include the field and polygon vertices.
`BiotSavart.A(xyz)` supplies the filament vector potential for independent
closed-loop Stokes checks. Counterclockwise vertices give positive planar
flux; the corresponding action for the `+e_phi` normal follows the clockwise
boundary in `(R,Z)`. These primitives require separate boundary, quadrature,
branch and transversality checks before use as a turnstile objective.
