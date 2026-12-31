# ESSOS

ESSOS optimizes stellarator coils and traces charged particles and field lines
in their fields, in JAX. It computes Biot-Savart fields from coils, reads VMEC
equilibria and Boozer spectra, traces guiding centres, full orbits and field
lines with Monte Carlo collisions, and counts alpha-particle losses. Coil
objectives and adaptive tracing support `jax.grad`, on a CPU, a GPU or several
nodes.

```console
git clone https://github.com/uwplasma/ESSOS.git && cd ESSOS
pip install .
python -m essos.doctor
cd examples/input_files
essos trace_alphas_vmec.toml       # alphas from s = 0.25 of a reactor-scale QA, lost at its boundary
essos optimize_coils_2_distances.toml          # coils for the same boundary
```

The pages follow the [Diataxis](https://diataxis.fr) layout: tutorials to start,
how-to guides for one task each, explanations of the models and numerics, and
reference material.

```{toctree}
:maxdepth: 2
:caption: Tutorials

getting_started
tutorials/first-case-file
```

```{toctree}
:maxdepth: 1
:caption: How-to guides

howto/trace-alphas
howto/optimize-coils
howto/fields
howto/m3dc1
howto/run-on-gpu-and-hpc
howto/compare-with-other-codes
```

```{toctree}
:maxdepth: 1
:caption: Explanation

explanation/guiding-centre-and-full-orbit
explanation/integrators-and-gradients
explanation/collisions
explanation/losses
explanation/alfven-perturbations
explanation/field-evaluation
explanation/rotational-transform
explanation/helium-ash
explanation/coil-objectives
explanation/biot-savart
explanation/fields
explanation/helium-residence
```

```{toctree}
:maxdepth: 1
:caption: Reference

command_line
reference/file-formats
reference/api
examples/index
reference/validation
```
