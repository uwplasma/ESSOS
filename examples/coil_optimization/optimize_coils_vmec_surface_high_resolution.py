"""Coils for a QA boundary on a fine surface grid, with the normal-field loss evaluated in chunks.

``B_on_surface`` (and every loss built on it) evaluates the surface a chunk of points at a time and recomputes
each chunk in the reverse pass, so the gradient needs memory for one chunk, not for all points times all coil
segments; with several devices (GPUs, or one CPU device per core) the points are split over them. The chunk comes from the free device memory;
``ESSOS_SURFACE_CHUNK`` or ``B_on_surface(..., chunk_size=)`` sets it. Here 16,384 points and 16 coils of 200
segments: unchunked, the gradient would hold about 10 GB of temporaries.
"""
import os
import resource
import sys
from time import time
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.objective_functions import coil_separation, loss_linkingnumber
from essos.surfaces import SurfaceRZFourier, BdotN_over_B

wout = os.path.join(os.path.dirname(__file__), "..", "input_files", "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
surface = SurfaceRZFourier.from_wout_file(wout, s=1, ntheta=128, nphi=128, range_torus="half period")
coils = Coils(curves=CreateEquallySpacedCurves(4, 4, 10.0, 5.6, n_segments=200, nfp=2, stellsym=True), currents=[1.0] * 4)


def loss(dofs):
    c = coils.with_dofs(dofs)
    return (jnp.mean(BdotN_over_B(surface, BiotSavart(c)) ** 2) + 1e-3 * jnp.mean(jnp.maximum(0, c.length - 40.0) ** 2)
            + 1e-3 * jnp.mean(jnp.maximum(0, c.curvature - 0.4) ** 2))


value_and_grad = jax.jit(jax.value_and_grad(loss))
start = time()
result = minimize(lambda x: [jax.device_get(v) for v in value_and_grad(jnp.asarray(x))], coils.dofs, jac=True,
                  method="L-BFGS-B", options=dict(maxiter=30))
gpus = [d for d in jax.devices() if d.platform != "cpu"]
peak = (max(d.memory_stats()["peak_bytes_in_use"] for d in gpus) if gpus
        else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
print(f"loss {loss(coils.dofs):.3e} -> {result.fun:.3e} in {result.nit} iterations, {time() - start:.1f} s; "
      f"{surface.gamma.shape[0] * surface.gamma.shape[1]:,} surface points, peak memory {peak / 2**30:.2f} GiB")
opt_coils = coils.with_dofs(result.x)
print(f"Exact coil separation: {coil_separation(opt_coils):.3f} m")
print(f"Coil linking number: {round(float(loss_linkingnumber(opt_coils)))}")
