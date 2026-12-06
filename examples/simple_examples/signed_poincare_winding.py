"""Recover the rotational transform of synthetic field lines traced in both toroidal directions."""

import numpy as np

from essos.poincare import rotational_transform, section_crossings

# Parameters
iotas = (-0.33, 0.20)  # prescribed rotational transform
number_of_turns = 12  # full toroidal turns of each trace
samples_per_turn = 40  # saved points per turn (the phase step must stay below pi)
major_radius = 1.6
minor_radius = 0.2

for iota in iotas:
    for direction in (1, -1):
        phi = direction * np.linspace(0.2, 2 * np.pi * number_of_turns + 0.2, number_of_turns * samples_per_turn + 1)
        theta = iota * phi + 0.4
        radius = major_radius + minor_radius * np.cos(theta)
        trajectory = np.column_stack((radius * np.cos(phi), radius * np.sin(phi), minor_radius * np.sin(theta)))
        winding, section_radius, section_height = section_crossings(trajectory)
        estimate = rotational_transform(winding, section_radius, section_height, major_radius, 0.0)
        print(f"iota = {iota:+.2f}, direction {direction:+d}: {len(winding)} crossings, "
              f"estimate {estimate:+.8f}, error {abs(estimate - iota):.1e}", flush=True)
