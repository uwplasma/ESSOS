# Compare with another code

## Alpha losses against SIMPLE, FIRM3D, SIMSOPT and DESC

`examples/cross_code_benchmark/benchmark.py` traces the same collisionless
3.5 MeV alpha guiding centres in three equilibria with each code, using the
same `booz_xform` resolution for the Boozer codes and the same number of CPU
cores, and writes `cross_code_benchmark.json`:

```console
cd examples/cross_code_benchmark
python benchmark.py alphas --simple PATH/simple.x --firm3d-python PATH/python \
    --w7x PATH/wout_w7x_standardConfig.nc --particles 256 --tmax 1e-2 --cores 8
python benchmark.py figure
```

The other codes are not ESSOS dependencies: install them separately and pass
their paths. The docstring of the script lists every setting, and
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
  {doc}`trace-alphas`.
