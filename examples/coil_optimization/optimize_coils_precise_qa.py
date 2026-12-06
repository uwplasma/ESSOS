"""The precise QA coils of Wechsung et al. (PNAS 119, e2202084119, 2022), at a major radius of 1 m."""
# The boundary is the precise QA of Landreman & Paul (PRL 128, 035001, 2022). Four coils per half period (16 in all),
# each a Fourier series of order 16, minimize the squared flux int (B.n/|B|)^2 dS under the constraints of the paper,
# imposed as quadratic penalties. The paper reports max |B.n|/|B| up to 3.3e-3 at 18 m of total length of the four coils.
# This takes 3000 L-BFGS-B iterations, about 0.35 s each on a laptop CPU (18 min); it reaches max |B.n|/|B| = 3.4e-3.
import os
from time import time

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.losses import custom_loss
from essos.objective_functions import coil_separation, loss_coil_separation, loss_linkingnumber
from essos.surfaces import BdotN_over_B, SquaredFlux, SurfaceRZFourier

# Inputs
N_COILS = 4              # per half period
ORDER = 16               # Fourier modes of each coil coordinate
N_SEGMENTS = 160         # quadrature points along each coil
L_MAX = 18.0             # m, total length of the four coils
MAX_CURVATURE = 5.0      # 1/m
MAX_MSC = 5.0            # 1/m^2, mean squared curvature of each coil
MIN_DISTANCE = 0.1       # m, between coils
MAXITER = 3000

boundary = os.path.join(os.path.dirname(__file__), "..", "input_files", "input.LandremanPaul2021_QA_reactorScale_lowres")
surface = SurfaceRZFourier.from_input_file(boundary, ntheta=32, nphi=32, range_torus="half period")
scale = 1 / surface.rc[0]  # (m, n) = (0, 0): major radius 1 m
surface.rc, surface.zs = surface.rc * scale, surface.zs * scale
coils = Coils(curves=CreateEquallySpacedCurves(N_COILS, ORDER, 1.0, 0.5, n_segments=N_SEGMENTS, nfp=2, stellsym=True),
              currents=[1.0] * N_COILS)


def mean_squared_curvature(coils):
    dl = jnp.linalg.norm(coils.gamma_dash[:N_COILS], axis=-1)
    return jnp.sum(coils.curvature[:N_COILS] ** 2 * dl, axis=1) / jnp.sum(dl, axis=1)


def penalties(field):
    c = field.coils
    length = jnp.maximum(jnp.sum(c.length[:N_COILS]) - L_MAX, 0) ** 2
    dl = jnp.linalg.norm(c.gamma_dash[:N_COILS], axis=-1)
    curvature = jnp.sum(jnp.mean(jnp.maximum(c.curvature[:N_COILS] - MAX_CURVATURE, 0) ** 2 * dl, axis=1))
    msc = jnp.sum(jnp.maximum(mean_squared_curvature(c) - MAX_MSC, 0) ** 2)
    return length + 1e-4 * curvature + 1e-4 * msc + 1e3 * loss_coil_separation(c, MIN_DISTANCE)


loss = custom_loss(lambda field, surface: SquaredFlux(surface, field), "field", surface=surface) + custom_loss(penalties, "field")
loss.dependencies = {"field": BiotSavart(coils)}

start = time()
result = minimize(loss.value_and_grad, loss.starting_dofs, jac=True, method="L-BFGS-B",
                  options={"maxiter": MAXITER, "maxfun": 2 * MAXITER, "maxcor": 300, "ftol": 0, "gtol": 0})
field = loss.dofs_to_pytree(result.x)["field"]
print(f"{result.nit} iterations in {time() - start:.0f} s")

full = SurfaceRZFourier.from_input_file(boundary, ntheta=64, nphi=64)  # whole torus, finer grid
full.rc, full.zs = full.rc * scale, full.zs * scale
bn = np.abs(np.asarray(BdotN_over_B(full, field)))
print(f"max |B.n|/|B| = {bn.max():.2e} (Wechsung et al. 2022 at 18 m: up to 3.3e-3), mean {bn.mean():.2e}")
print(f"total length {np.sum(np.asarray(field.coils.length)[:N_COILS]):.3f} m (L_MAX {L_MAX}), "
      f"max curvature {np.max(np.asarray(field.coils.curvature)[:N_COILS]):.2f} /m, "
      f"max msc {np.max(np.asarray(mean_squared_curvature(field.coils))):.2f} /m^2")
print(f"coil-coil distance (exact) {float(coil_separation(field.coils)):.3f} m (MIN_DISTANCE {MIN_DISTANCE}), "
      f"linking number {int(loss_linkingnumber(field.coils))}")
