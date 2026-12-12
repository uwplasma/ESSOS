"""Trace field lines in the Landreman-Paul QA vacuum field computed by MRX."""

from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos.dynamics import Tracing
from essos.fields import MRXField

CASE_FILE = Path(__file__).with_suffix(".toml")
with CASE_FILE.open("rb") as case_file:
    case = tomllib.load(case_file)
GEOMETRY = CASE_FILE.parent / case["geometry"]
CHECKPOINT = CASE_FILE.parent / case["checkpoint"] if "checkpoint" in case else None
RESOLUTION = tuple(case["resolution"])
DEGREE = case["degree"]
ZETA = case.get("zeta")
STARTING_S = case["starting_s"]
FIELD_PERIODS = case["field_periods"]

print(f"Loading the MRX field for {GEOMETRY.name}")
start_time = perf_counter()
field = MRXField.from_mrx(GEOMETRY, CHECKPOINT, resolution=RESOLUTION, degree=DEGREE, zeta=ZETA)
print(f"Loaded the field with {field.nfp} periods in {perf_counter() - start_time:.1f} s")

# Start in the first toroidal section. Save one point per field period.
starts = jnp.column_stack((jnp.asarray(STARTING_S), jnp.zeros(len(STARTING_S)), jnp.zeros(len(STARTING_S))))
print(f"Tracing {len(starts)} field lines over {FIELD_PERIODS} field periods")
start_time = perf_counter()
tracing = Tracing(field=field, model="FieldLineToroidal", initial_conditions=starts,
                  maxtime=2 * np.pi * FIELD_PERIODS / field.nfp, times_to_trace=FIELD_PERIODS + 1,
                  timestep=0.01, rtol=1e-8, progress=False)
trajectories = np.asarray(tracing.trajectories)
if np.any(tracing.failed | tracing.stopped):
    raise RuntimeError("A field line did not reach the final toroidal section")
print(f"Finished tracing in {perf_counter() - start_time:.1f} s")

# The mean winding is the poloidal angle change per radian of toroidal advance.
for line in trajectories:
    initial, final = line[0], line[-1]
    winding = (final[1] - initial[1]) / (final[2] - initial[2])
    print(f"Starting s {initial[0]:.3f}, final s {final[0]:.3f}, mean winding {winding:.4f}")
