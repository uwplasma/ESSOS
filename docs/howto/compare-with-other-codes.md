# Compare with another code

## Alpha losses against SIMPLE, FIRM3D and SIMSOPT

`examples/cross_code_benchmark/benchmark.py` traces the same collisionless
3.5 MeV alpha guiding centres in the QA, ARIES-CS and W7-X equilibria with each
code, with the same `booz_xform` resolution for the Boozer codes and the same
number of CPU cores. Set the inputs in `benchmark.toml` beside the script
(`mode = "alphas"`, the paths of the other codes, `w7x`, `particles`, `tmax`,
`cores`), then run it:

```console
cd examples/cross_code_benchmark
python benchmark.py
```

It prints the loss fraction and energy error of each code. The other
codes are not ESSOS dependencies: install them separately and set their paths.
{doc}`../reference/validation` shows the result.

## Coils, fields and orbits against SIMSOPT

The scripts in `examples/comparisons_simsopt` build the same coils, surfaces,
VMEC fields, field lines, guiding-centre and full-orbit traces and losses in
ESSOS and SIMSOPT (`pip install simsopt`) and print or plot the differences.

## Your own comparison

Match what the codes count as lost and when:

- **Start points.** ESSOS tracers take VMEC angles (`Tracing`) or Boozer
  angles (`trace_boozer`); map them when the other code uses the other set.
- **Energy and mass.** `essos.constants` has the particle masses and
  `FUSION_ALPHA_PARTICLE_ENERGY = 3.52 MeV`; SIMPLE and the benchmark above use
  3.5 MeV.
- **Loss surface and failed orbits.** ESSOS loses a particle at `s = 1` and
  reports failed orbits separately ({doc}`../explanation/losses`).
- **Flux sign.** `trace_boozer` follows VMEC's `signgs`; see
  {doc}`trace-alphas`. SIMSOPT 1.11.1 sets `psi0` of `BoozerRadialInterpolant`
  to `phi[-1]/(2*pi)` without `signgs`, which reverses the drifts for a `wout`
  with `signgs = -1`. SIMSOPT commit `8c11949a` changes the sign, which is right
  for such files.
