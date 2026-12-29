"""Trace field lines in a first-order NEARAX equilibrium using NearAxisField."""

from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from nearax.near_axis import near_axis

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos.dynamics import Tracing
from essos.fields import NearAxisField

CASE_FILE = Path(__file__).with_suffix(".toml")
with CASE_FILE.open("rb") as case_file:
    case = tomllib.load(case_file)

NFP = int(case["nfp"])
RC = jnp.asarray(case["rc"])
ZS = jnp.asarray(case["zs"])
ETABAR = float(case["etabar"])
NPHI = int(case["nphi"])
STARTING_R = case["starting_r"]
FIELD_PERIODS = int(case["field_periods"])

print(f"Building first-order NEARAX equilibrium (nfp={NFP}, nphi={NPHI})")
start_time = perf_counter()
qsc = near_axis(rc=RC, zs=ZS, etabar=ETABAR, nfp=NFP, nphi=NPHI)
field = NearAxisField(qsc)
print(f"Built NearAxisField with iota={float(qsc.iota):.6f} in {perf_counter() - start_time:.2f} s")

# Start at theta = 0, varphi = 0 in Boozer coordinates (r, theta, varphi).
starts = jnp.column_stack(
    (jnp.asarray(STARTING_R), jnp.zeros(len(STARTING_R)), jnp.zeros(len(STARTING_R)))
)
print(f"Tracing {len(starts)} field lines over {FIELD_PERIODS} field periods")
start_time = perf_counter()
tracing = Tracing(
    field=field,
    model="FieldLineToroidal",
    initial_conditions=starts,
    maxtime=2 * np.pi * FIELD_PERIODS / field.nfp,
    times_to_trace=FIELD_PERIODS + 1,
    timestep=0.01,
    rtol=1e-8,
    progress=False,
)
trajectories = np.asarray(tracing.trajectories)
if np.any(tracing.failed | tracing.stopped):
    raise RuntimeError("A field line did not reach the final toroidal section")
print(f"Finished tracing in {perf_counter() - start_time:.2f} s")

# In Boozer coordinates, d(theta)/d(varphi) equals the rotational transform iota.
for line in trajectories:
    initial, final = line[0], line[-1]
    winding = (final[1] - initial[1]) / (final[2] - initial[2])
    xyz_end = np.asarray(field.to_xyz(jnp.asarray(final)))
    print(
        f"r0={initial[0]:.3f}, r_end={final[0]:.3f}, "
        f"winding={winding:.6f} (iota={float(qsc.iota):.6f}), "
        f"end_xyz=({xyz_end[0]:.3f}, {xyz_end[1]:.3f}, {xyz_end[2]:.3f})"
    )
