"""Trace the neutral_beam.toml case and inspect the birth pitch and radial excursion of each ion."""
from pathlib import Path

import numpy as np

from essos.__main__ import run, tomllib

case = Path(__file__).with_suffix(".toml")
with case.open("rb") as stream:
    inputs = tomllib.load(stream)

# Change the equilibrium and the Cartesian birth points together, in metres.
# Keep the nominal energy in eV. For another energy component, run a separate case.
trace = inputs["trace"]
markers = np.array(trace["beam"], dtype=float)
height_shift_m = 0.0  # try 0.02 to raise the chord by 2 cm
direction_sign = 1    # use -1 to reverse velocities at the same birth points
markers[:, 2] += height_shift_m
markers[:, 3:6] *= direction_sign
trace["beam"] = markers.tolist()

run(inputs, folder=case.parent, name=case.stem)
print("Input row    pitch    birth s    max |Δs| at saved times    status")
output = inputs.get("output", {})
path = Path(output.get("directory", ".")) / (output.get("prefix", case.stem) + "_trace.npz")
with np.load(path) as data:
    for i, row in enumerate(data["beam_index"]):
        s = data["trajectories"][i, :, 0]
        status = "failed" if data["failed"][i] else "lost" if data["lost_times"][i] >= 0 else "confined to end"
        print(f"{row:9d} {data['pitch'][i]:8.4f} {s[0]:10.4f} {np.nanmax(abs(s - s[0])):25.4g}    {status}")
