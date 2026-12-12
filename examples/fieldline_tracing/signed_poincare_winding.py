"""Plot field-line crossings and signed rotational transform in the Landreman–Paul QA equilibrium.

Run ../input_files/signed_poincare_winding.toml for the same trace from the command line.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from essos.dynamics import trace_field_lines
from essos.fields import Vmec
from essos.poincare import iota_from_crossings, section_crossings

# Seed positions are (s, theta, phi): normalized toroidal flux and angles in radians.
wout = Path(__file__).resolve().parents[1] / "input_files" / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc"
s = np.array([0.10, 0.25, 0.40, 0.55, 0.70, 0.85])
theta0, phi0 = 0.0, 0.017
toroidal_turns, samples = 512, 20_480
tolerance = 1e-9
output = Path("signed_poincare_winding.png")

print(f"Loading {wout.name} and tracing {len(s)} surfaces for {toroidal_turns} toroidal turns.")
vmec = Vmec(wout)
s_grid = np.asarray(vmec.s_full_grid)
iota_vmec = np.asarray(vmec.nc["iotaf"][:])  # VMEC full-mesh rotational transform
axis = np.asarray(vmec.to_xyz(np.array([0.0, 0.0, 0.0])))[[0, 2]]
starts = np.column_stack((s, np.full_like(s, theta0), np.full_like(s, phi0)))
tracing = trace_field_lines(vmec, starts, toroidal_turns=toroidal_turns, samples=samples, tolerance=tolerance)
vmec.nc.close()
if np.any(tracing.failed):
    raise RuntimeError("A field line failed before the requested number of turns.")

fig, (section, profile) = plt.subplots(1, 2, figsize=(8.5, 4.5), gridspec_kw={"width_ratios": [0.75, 1]}, layout="constrained")
section.plot(*axis, "k+", label="Magnetic axis")
profile.plot(s_grid, iota_vmec, color="0.3", label="VMEC full mesh")
reference = np.interp(s, s_grid, iota_vmec)
estimates = []
# Twofold toroidal symmetry makes (R, Z) and the magnetic axis repeat at phi = 0 and pi.
# One sample per field period keeps the geometric poloidal advance below pi on these surfaces.
print(f"Estimating winding at equivalent sections every 2π/{vmec.nfp} radians.")
print("     s   crossings       Poincaré           VMEC    Absolute error")
for flux, trajectory, target in zip(s, np.asarray(tracing.trajectories_xyz), reference):
    turns, radius, height = section_crossings(trajectory, nfp=vmec.nfp)
    estimate = iota_from_crossings(turns, radius, height, *axis, nfp=vmec.nfp)
    if estimate is None:
        raise RuntimeError(f"Insufficient toroidal winding at s = {flux:.2f}.")
    estimates.append(estimate)
    print(f"{flux:6.2f} {len(turns):11d} {estimate:+14.7f} {target:+14.7f} {abs(estimate - target):17.2e}")
    at_phi_zero = turns % vmec.nfp == 0
    section.scatter(radius[at_phi_zero], height[at_phi_zero], s=8, label=f"{flux:.2f}")
section.set(xlabel="R (m)", ylabel="Z (m)", title=r"Poincaré section at $\phi = 0$", aspect="equal")
section.legend(title="Flux surface s", loc="upper left", bbox_to_anchor=(1.03, 1.0))
profile.scatter(s, estimates, marker="x", color="tab:blue", label="Poincaré winding")
profile.set(xlabel="Normalized toroidal flux s", ylabel=r"Rotational transform $\iota$")
profile.legend()
fig.savefig(output, dpi=180)
plt.close(fig)
print(f"Wrote {output.resolve()}")
