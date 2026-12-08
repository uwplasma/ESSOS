"""Compare a field line with and without two point dipoles near the QA coils."""

from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos.coils import Coils
from essos.dynamics import Tracing
from essos.fields import BiotSavart, CombinedField, PointDipoleField

CASE_FILE = Path(__file__).with_suffix(".toml")
with CASE_FILE.open("rb") as case_file:
    case = tomllib.load(case_file)
COIL_FILE = CASE_FILE.parent / case["coil_file"]
DIPOLE_POSITIONS = case["dipole_positions_m"]
DIPOLE_MOMENTS = case["dipole_moments_am2"]
INITIAL_XYZ = jnp.array([case["initial_xyz_m"]])
LENGTH = case["length_m"]
SAMPLES = case["samples"]

coils = BiotSavart(Coils.from_json(COIL_FILE))
dipoles = PointDipoleField(DIPOLE_POSITIONS, DIPOLE_MOMENTS)
combined = CombinedField(coils, dipoles)
print(f"Dipole field at the starting point {dipoles.AbsB(INITIAL_XYZ[0]):.3e} T")

endpoints = []
for name, field in (("coils", coils), ("coils and dipoles", combined)):
    print(f"Tracing {LENGTH:g} m in the field of the {name}")
    start_time = perf_counter()
    trace = Tracing(field=field, model="FieldLineArclength", initial_conditions=INITIAL_XYZ,
                    maxtime=LENGTH, times_to_trace=SAMPLES, timestep=0.01, progress=False)
    points = np.asarray(trace.trajectories_xyz)
    if np.any(trace.failed) or not np.isfinite(points).all():
        raise RuntimeError(f"The field line in the field of the {name} did not reach the final sample")
    endpoints.append(points[0, -1])
    print(f"Finished tracing in {perf_counter() - start_time:.2f} s")

print(f"Distance between endpoints {np.linalg.norm(endpoints[1] - endpoints[0]):.3e} m")
