"""Tracing under ``jax.distributed``: each process traces its own particles on its own devices."""

import os
import socket
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent("""
    import os
    import jax
    jax.distributed.initialize(f"localhost:{os.environ['PORT']}", num_processes=2, process_id=int(os.environ["PROCESS_ID"]))
    jax.config.update("jax_enable_x64", True)
    import numpy as np
    from essos.boozer import BoozerField, trace_boozer
    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.constants import ALPHA_PARTICLE_CHARGE as Q, ALPHA_PARTICLE_MASS as M, ONE_EV
    from essos.dynamics import Particles, Tracing
    from essos.fields import BiotSavart

    assert len(jax.devices()) == 2 * len(jax.local_devices()) == 4
    s = np.linspace(0.005, 0.995, 50)
    field = BoozerField.from_booz(s, np.stack([np.full_like(s, 5.0), -1.25 * np.sqrt(s)]), [0, 1], [0, 0],
                                  np.full_like(s, 0.4), np.full_like(s, 40.0), np.zeros_like(s), dpsi_ds=-40.0,
                                  nfp=1, angle_grid=None)
    n = 6
    births = (np.full(n, 0.3), np.linspace(0, 6, n), np.zeros(n), np.linspace(-0.9, 0.9, n))
    kw = dict(speed=1.3e7, mass=M, charge=Q, tmax=1e-6, n_save=3, progress=False)
    a, b = (trace_boozer(field, *births, devices=d, **kw).states for d in (None, jax.local_devices()[:1]))
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)
    coils = Coils(curves=CreateEquallySpacedCurves(2, 2, 1.0, 0.3, n_segments=20, nfp=2, stellsym=True), currents=[1e5] * 2)
    xyz = np.stack([np.linspace(0.95, 1.05, n), np.zeros(n), np.zeros(n)], 1)
    a, b = (Tracing(field=BiotSavart(coils), model="GuidingCenter", maxtime=1e-8, timestep=1e-9, times_to_trace=3,
                    particles=Particles(initial_xyz=xyz, mass=M, charge=Q, energy=1e3 * ONE_EV), progress=False,
                    devices=d).trajectories for d in (None, jax.local_devices()[:1]))
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=0)
""")


@pytest.mark.slow
def test_tracing_defaults_to_the_devices_of_the_process():
    """Two CPU processes of two devices each: the default devices are the process's own, as with ``devices=``.

    ``jax.devices()`` lists all four; arrays sharded over them cannot be read back by one process."""
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, JAX_PLATFORMS="cpu", ESSOS_CPU_DEVICES="2",
               XLA_FLAGS="--xla_force_host_platform_device_count=2")
    procs = [subprocess.Popen([sys.executable, "-c", SCRIPT], env=dict(env, PORT=str(port), PROCESS_ID=str(i)),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in range(2)]
    outputs = [p.communicate(timeout=300)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(o[-3000:] for o in outputs)
