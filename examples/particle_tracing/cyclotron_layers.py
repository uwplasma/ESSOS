"""Locate candidate ECRH and ICRH layers on the bundled QH equilibrium."""
from pathlib import Path

from essos.__main__ import run, tomllib

case = Path(__file__).with_suffix(".toml")
with case.open("rb") as stream:
    inputs = tomllib.load(stream)

# Change the wout, frequencies and sections together for a different device.
scan = inputs["cyclotron"]
scan["toroidal_angles_deg"] = [0.0, 45.0]
# For a frequency scan, add another layer, for example
# scan["resonances"].append(dict(species="electron", harmonic=2, frequency_hz=330e9))

result = run(inputs, folder=case.parent, name=case.stem)["cyclotron"]
for i, layer in enumerate(result["resonances"]):
    angles = [s["toroidal_angle_deg"] for s in result["sections"] if s["contour_in_sampled_range"][i]]
    print(f"{layer['label']} at {layer['resonant_B_T']:.4f} T falls within the field range at {angles} deg.")
