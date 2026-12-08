# A first case file

This tutorial runs the two case files of the README and reads their outputs.
Everything happens in a scratch folder with the reactor-scale Landreman-Paul QA
equilibrium from `examples/input_files`.

## Trace alpha particles

Copy `wout_LandremanPaul2021_QA_reactorScale_lowres.nc` into an empty folder
and save this as `alphas.toml` next to it:

```{literalinclude} ../make_readme_figures.py
:language: toml
:start-after: 'ALPHAS_TOML = '
:end-before: '"""'
```

Run it:

```console
essos alphas.toml
```

ESSOS births 64 alphas of 3.52 MeV at random angles on the surface `s = 0.25`
(the normalized toroidal flux), weighted by the volume element, with a random
pitch, and traces their guiding centres for 1 ms. A line near the end reports
how many crossed the boundary (with the default seed, 0 of 64 do here). The
folder now holds

- `alphas_summary.json`: the inputs with every default resolved, the versions,
  and under `trace` the loss fraction and the largest relative energy change
  (`trace.loss_fraction`, `trace.max_relative_energy_change`);
- `alphas_trace.npz`: times, trajectories, end states and loss times, read with
  `numpy.load`;
- `alphas_orbits.png`, `alphas_losses.png`, `alphas_energy.png`.

```python
import numpy as np
trace = np.load("alphas_trace.npz")
print(trace["trajectories"].shape, trace["lost_times"])   # lost_times is -1 for a confined orbit
```

The shape is `(64, 100, 4)`: particles, saved times, and the four state
numbers.

`scale_to_aries_cs = true` is the default for a wout without coils: the
equilibrium is first scaled to ARIES-CS size, which changes nothing for this
reactor-scale file (the factors are about 1, 0.99999 here, written to the
`aries_cs_scaling` entry of the summary).
Change `s`, `particles` or `time_s` and run again; `essos --help` lists every
other key.

## Optimize coils

Copy `examples/input_files/optimize_coils_2_distances.toml` into the same folder:

```{literalinclude} ../../examples/input_files/optimize_coils_2_distances.toml
:language: toml
```

```console
essos optimize_coils_2_distances.toml
```

The `[optimize]` table asks for 4 coils per half field period for the wout
boundary, with Fourier order 5, 100 points per coil, a length limit of 47 m, a
curvature limit of 0.5 per metre and coil-coil and coil-boundary distance
limits of 1 m and 3 m. It sets the weights of the length and distance penalties
and allows 300 L-BFGS-B evaluations. Keys you leave out take the defaults
listed in {doc}`../command_line`. The run prints the final mean `|B.n|/|B|`,
coil lengths and curvatures (here 301 evaluations, a mean `|B.n|/|B|` of 0.0012
and coils of 44.7 m), and writes, named after the case file,
`optimize_coils_2_distances_coils.json` (read back with
`essos.coils.Coils.from_json`), `optimize_coils_2_distances_coils.png`,
`optimize_coils_2_distances_optimization.png` and
`optimize_coils_2_distances_summary.json`, whose `optimize` entry holds the loss
terms, lengths, curvatures, currents and distances.

Add a `[trace]` table to the same file and the particles are traced in the
optimized coils instead of the VMEC field;
`examples/input_files/optimize_coils_and_trace_alphas.toml` does that with
explicit coil limits. The {doc}`../command_line` page documents every table.

## Next

- {doc}`../howto/trace-alphas` for reactor-size loss fractions and Boozer tracing.
- {doc}`../howto/optimize-coils` for coil optimization from Python.
- {doc}`../explanation/guiding-centre-and-full-orbit` for the equations.
