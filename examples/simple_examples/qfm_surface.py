"""Quadratic-flux-minimizing surface of an analytic axisymmetric field.

The field is a toroidal field plus a poloidal field along circles about (R0, 0), so its flux surfaces are circles of
minor radius a. ``qfm_surface`` starts from a shifted, elliptical, helically perturbed surface and moves it, at fixed
enclosed volume, to the circle of that volume. The quadratic flux printed is half the area average of (B.n)^2/|B|^2.
"""
import os

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from essos.surfaces import SurfaceRZFourier, qfm_surface
jax.config.update("jax_enable_x64", True)

# Inputs come from qfm_surface.toml next to this script.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qfm_surface.toml"), "rb") as f:
    deck = tomllib.load(f)
R0, MINOR_RADIUS, NFP, MAX_ITERATIONS = deck["R0"], deck["minor_radius"], deck["nfp"], deck["max_iterations"]
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qfm_surface.png")


class CircleField(eqx.Module):
    def B(self, xyz):
        R = jnp.hypot(xyz[0], xyz[1])
        c, s = xyz[0] / R, xyz[1] / R
        B_R, B_Z, B_phi = -0.4 * xyz[2] / R, 0.4 * (R - R0) / R, 2.0 * R0 / R
        return jnp.array([B_R * c - B_phi * s, B_R * s + B_phi * c, B_Z])


start = SurfaceRZFourier(jnp.array(deck["rc"]), jnp.array(deck["zs"]), nfp=NFP, mpol=deck["mpol"], ntor=deck["ntor"],
                         ntheta=deck["ntheta"], nphi=deck["nphi"], close=False)
volume = 2 * np.pi**2 * R0 * MINOR_RADIUS**2
print(f"QFM surface: R0={R0} m, a={MINOR_RADIUS} m, nfp={NFP}, mpol={deck['mpol']}, ntor={deck['ntor']}, "
      f"target volume={volume:.6f} m^3, max iterations={MAX_ITERATIONS}")
surface, result = qfm_surface(CircleField(), start, volume, maxiter=MAX_ITERATIONS,
                              callback=lambda i, flux, error: print(f"iteration {i:3d}  quadratic flux {flux:.3e}  "
                                                                    f"volume error {error:.1e}"))
R, Z = np.asarray(surface.gamma[0, :, 0]), np.asarray(surface.gamma[0, :, 2])
centre_R, centre_Z, c = np.linalg.lstsq(np.stack([2 * R, 2 * Z, np.ones_like(R)], 1), R**2 + Z**2, rcond=None)[0]
radius = np.sqrt(c + centre_R**2 + centre_Z**2)
print(f"Section at phi = 0: centre ({centre_R:.12f}, {centre_Z:.1e}) m, radius {radius:.12f} m; "
      f"flux surface: centre ({R0}, 0), radius {MINOR_RADIUS}")
print(f"Finished: {result.message}; quadratic flux {result.quadratic_flux:.3e}, volume error {result.volume_error:.1e}, "
      f"{result.iterations} iterations")

fig, ax = plt.subplots(figsize=(4, 4))
for s, label in ((start, "start"), (surface, "QFM")):
    section = np.asarray(s.gamma[0])
    ax.plot(*np.append(section, section[:1], axis=0)[:, [0, 2]].T, label=label)  # closed: the grid omits theta = 2 pi
ax.add_patch(plt.Circle((R0, 0), MINOR_RADIUS, fill=False, ls="--", color="k", label="flux surface"))
ax.set_aspect("equal"); ax.set_xlabel("R (m)"); ax.set_ylabel("Z (m)"); ax.legend()
fig.savefig(OUTPUT, dpi=150, bbox_inches="tight")
print(f"Wrote {OUTPUT}")
