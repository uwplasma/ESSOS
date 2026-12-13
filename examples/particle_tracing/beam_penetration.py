"""Compare a diagnostic blip and a longer injection at fixed plasma conditions."""
from pathlib import Path

from essos.__main__ import run, tomllib

case = Path(__file__).with_suffix(".toml")
with case.open("rb") as stream:
    inputs = tomllib.load(stream)

# Change the injector and wout together. For a finite beam add parallel rays
# to origins_m and set their relative powers in ray_weights.
beam = inputs["injector"]
beam["steps"] = 128  # refine on several grids to check spatial convergence
# Omit the ion orbits for a fast neutral transmission scan.
# inputs.pop("trace")
result = run(inputs, folder=case.parent, name=case.stem)
budget = result["injector"]

# For square pulses in a fixed plasma the source energies scale with duration.
# The pulse length is independent of the tracking time of each newborn ion.
for label, duration_s in (("Diagnostic blip", 0.001), ("Sustained beam", 0.050)):
    print(f"{label} ({duration_s * 1e3:g} ms), injected {duration_s * budget['injected_W']:.3f} J, "
          f"transmitted {duration_s * budget['transmitted_W']:.3f} J, "
          f"fast ions born with {duration_s * budget['ion_birth_W']:.3f} J, "
          f"other removal {duration_s * budget['other_removed_W']:.3f} J.")
print("Ion birth energy is a source for slowing down. Deposited heat requires a separate calculation.")
