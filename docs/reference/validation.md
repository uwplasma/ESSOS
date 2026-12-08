# Validation

The test suite checks these quantities against analytic and published
references. Tests marked `slow` run in the nightly job.

## Tests against references

| Quantity | Reference | Test |
|---|---|---|
| Biot-Savart field of a circular loop on and off the axis, its derivatives and sensitivities | Elliptic-integral closed form | `test_fields.py`, `test_gpu.py` |
| Length, curvature and axis field of a sampled circle | Exact central differences | `test_fields.py` |
| Coil force per unit length | Hoop force of a ring of finite conductor radius | `test_objective_functions.py` |
| Linking number | Integer Gauss linking number, also for coils closer than the quadrature spacing | `test_objective_functions.py` |
| Guiding-centre drift in a vacuum toroidal field | $v_d = m(v_\parallel^2 + v_\perp^2/2)/(qBR)$ | `test_dynamics.py` |
| Guiding-centre energy with an electric potential | $m v_\parallel^2/2 + \mu B + q\Phi$ conserved | `test_dynamics.py` |
| Loss fraction of gyro-orbits about a sphere | Geometric crossing condition | `test_dynamics.py` |
| Energy and toroidal canonical momentum in axisymmetry | Exact invariants | `test_boozer.py` |
| Bounce period of a trapped orbit | Pendulum period | `test_boozer.py` |
| Alpha slowing down on electrons | Spitzer time (Stix 1972) | `test_boozer.py` |
| Deflection rate | Rutherford pitch decay; decay of a Maxwellian flow | `test_background_species.py` |
| Coulomb logarithm | NRL Plasma Formulary (2019), per species pair | `test_background_species.py` |
| Collisional drift and diffusion in $(v_\parallel, \mu)$ | Velocity-space tensor and its divergence; zero flux for a Maxwellian | `test_collision_mu_drifts.py` |
