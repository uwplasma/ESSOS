"""Coil field on a million points, in chunks, split over every GPU of this process.

``solvax.chunk_map`` evaluates ``chunk`` points at a time on each device, so memory stays bounded however many
points there are; with several GPUs each one takes its share. On a CPU the points stay on one device to keep memory
low; a mesh over the CPU devices, Mesh(np.asarray(jax.devices()), ("points",)), can be faster at several times the memory.
"""
import os
from time import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from solvax.autodiff import chunk_map
from essos.coils import Coils
from essos.fields import BiotSavart

coils = Coils.from_json(os.path.join(os.path.dirname(__file__), "..", "input_files", "ESSOS_biot_savart_LandremanPaulQA.json"))
field = BiotSavart(coils)
R, phi, Z = np.meshgrid(np.linspace(0.8, 1.5, 100), np.linspace(0, 2 * np.pi, 100, endpoint=False),
                        np.linspace(-0.35, 0.35, 100), indexing="ij")
points = jnp.asarray(np.stack([R * np.cos(phi), R * np.sin(phi), Z], -1).reshape(-1, 3))

gpus = [d for d in jax.devices() if d.platform != "cpu"]
mesh = Mesh(np.asarray(gpus), ("points",)) if len(gpus) > 1 else None
chunk = 4096  # points per device at a time; temporaries grow with chunk x coils x segments
evaluate = jax.jit(lambda p: chunk_map(field.B, p, chunk_size=chunk, mesh=mesh))
evaluate(points).block_until_ready()  # compile
start = time()
B = evaluate(points).block_until_ready()
elapsed = time() - start
print(f"|B| on {len(points):,} points in {elapsed:.2f} s on {max(1, len(gpus))} {jax.default_backend()} device(s), "
      f"{1e9 * elapsed / len(points):.0f} ns per point; mean |B| = {float(jnp.mean(jnp.linalg.norm(B, axis=1))):.4f} T")
