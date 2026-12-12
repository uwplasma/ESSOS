"""Recover the rotational transform of synthetic field lines traced in both toroidal directions."""

from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos.poincare import rotational_transform, section_crossings

CASE_FILE = Path(__file__).with_suffix(".toml")
with CASE_FILE.open("rb") as case_file:
    case = tomllib.load(case_file)
iotas = case["iotas"]
number_of_turns = case["number_of_turns"]
samples_per_turn = case["samples_per_turn"]
major_radius = case["major_radius"]
minor_radius = case["minor_radius"]
print(f"Case {CASE_FILE.name}: iotas {iotas}, {number_of_turns} turns, {samples_per_turn} samples per turn, "
      f"R0 {major_radius}, a {minor_radius}")

for iota in iotas:
    for direction in (1, -1):
        phi = direction * np.linspace(0.2, 2 * np.pi * number_of_turns + 0.2, number_of_turns * samples_per_turn + 1)
        theta = iota * phi + 0.4
        radius = major_radius + minor_radius * np.cos(theta)
        trajectory = np.column_stack((radius * np.cos(phi), radius * np.sin(phi), minor_radius * np.sin(theta)))
        winding, section_radius, section_height = section_crossings(trajectory)
        estimate = rotational_transform(winding, section_radius, section_height, major_radius, 0.0)
        print(f"iota = {iota:+.2f}, direction {direction:+d}: {len(winding)} crossings, "
              f"estimate {estimate:+.8f}, error {abs(estimate - iota):.1e}")
print("Done: winding recovered in both directions; nothing written to disk.")
