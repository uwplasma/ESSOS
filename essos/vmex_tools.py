"""Run VMEX on a VMEC input file and read back diagnostics.

VMEX is an optional dependency of ESSOS (``pip install 'essos[vmex]'``), so it is
imported inside each function: ``import essos`` keeps working without it.
"""
import os
import numpy as np
import netCDF4

def _import_vmex():
    try:
        import vmex
    except ImportError as error:
        raise ImportError("This function requires VMEX: pip install 'essos[vmex]'") from error
    return vmex


def vmex_run(input_file, output_dir, *, name=None, booz=True, verbose=False):
    """Solve a fixed-boundary VMEX equilibrium and save its results.

    Args:
        input_file: path to a VMEC input namelist (``input.<name>``).
        output_dir: folder for the results; created if it does not exist.
        name: run name used in the output files. Default: the input file name without its ``input.`` prefix.
        booz: if True, also run the Boozer transform.
        verbose: if True, print VMEX's iteration log.

    Returns:
        dict with ``wout`` (path of ``wout_<name>.nc``), ``boozmn`` (path of
        ``boozmn_<name>.nc``, or None if ``booz`` is False), ``converged``,
        ``iterations`` and ``wout_data`` (the in-memory wout).

    Raises:
        RuntimeError: if the equilibrium does not converge.
    """
    vj = _import_vmex()
    os.makedirs(output_dir, exist_ok=True)
    if name is None:
        name = os.path.basename(input_file).removeprefix("input.")

    # Read the input and solve the equilibrium on VMEX's radial grids.
    inp = vj.VmecInput.from_file(input_file)
    result = vj.solve_multigrid(inp, verbose=verbose)
    if not bool(result.converged):
        raise RuntimeError(f"VMEX did not converge for '{input_file}'; "
                           "increase the solver resolution or iteration limit")

    # The equilibrium is saved as a wout file; its Boozer spectrum as a boozmn file.
    wout = vj.wout_from_result(inp, result)
    wout_file = vj.write_wout(os.path.join(output_dir, f"wout_{name}.nc"), wout)
    boozmn_file = vj.run_booz_xform(wout_file, outdir=output_dir) if booz else None

    return {"wout": wout_file, "boozmn": boozmn_file, "converged": bool(result.converged),
            "iterations": int(result.iterations), "wout_data": wout}

def vmex_diagnostics(wout_file, boozmn_file=None, *, helicity=(1, 0), surfaces=(0.25, 0.5, 1.0), verbose=True):
    """Rotational transform, aspect ratio and quasisymmetry breaking of a VMEC equilibrium.

    Reads only the output files, so it works for any wout/boozmn pair (VMEX, VMEC2000, simsopt).

    Args:
        wout_file: path to a ``wout_<name>.nc`` file.
        boozmn_file: path to its ``boozmn_<name>.nc`` file. If None, the symmetry breaking is skipped.
        helicity: quasisymmetry helicity (M, N): |B| depends on M*theta - N*nfp*phi.
            (1, 0) is quasi-axisymmetry (QA), (1, 1) or (1, -1) quasi-helical symmetry (QH).
        surfaces: normalized toroidal flux s where the symmetry breaking is reported;
            the nearest Boozer surface is used.
        verbose: if True, print the diagnostics.

    Returns:
        dict with ``iota_axis``, ``iota_edge``, ``aspect`` and, if boozmn_file is given,
        ``s`` (the Boozer surfaces used) and ``symmetry_breaking`` (relative to B00 on each).
    """
    # Scalars and the rotational transform profile from the wout file.
    with netCDF4.Dataset(wout_file) as wout:
        nfp, ns = int(wout["nfp"][()]), int(wout["ns"][()])
        iota = np.asarray(wout["iotaf"][:])
        diagnostics = {"iota_axis": float(iota[0]), "iota_edge": float(iota[-1]),
                       "aspect": float(wout["aspect"][()])}

    # Symmetry breaking: norm of the Boozer |B| modes that are not on the helicity, relative to B00.
    # The Boozer surfaces sit on VMEC's half grid: s = (jlist - 1.5) / (ns - 1).
    if boozmn_file is not None:
        with netCDF4.Dataset(boozmn_file) as booz:
            bmnc = np.asarray(booz["bmnc_b"][:])
            xm, xn = np.asarray(booz["ixm_b"][:]), np.asarray(booz["ixn_b"][:])
            s_booz = (np.asarray(booz["jlist"][:]) - 1.5) / (ns - 1)
        M, N = helicity
        symmetric = xm * N * nfp == xn * M
        B00 = bmnc[:, (xm == 0) & (xn == 0)][:, 0]
        breaking = np.sqrt(np.sum(bmnc[:, ~symmetric]**2, axis=1)) / np.abs(B00)
        index = [int(np.argmin(np.abs(s_booz - s))) for s in surfaces]
        diagnostics["s"] = [float(s_booz[i]) for i in index]
        diagnostics["symmetry_breaking"] = [float(breaking[i]) for i in index]

    if verbose:
        print("\nVMEX diagnostics:")
        print(f"  iota (axis, edge): {diagnostics['iota_axis']:.6f}, {diagnostics['iota_edge']:.6f}")
        print(f"  aspect ratio: {diagnostics['aspect']:.4f}")
        if boozmn_file is not None:
            print(f"  symmetry breaking for helicity (M, N) = {helicity}, non-symmetric modes / B00:")
            for s, value in zip(diagnostics["s"], diagnostics["symmetry_breaking"]):
                print(f"    s = {s:.2f}: {100 * value:.2f} %")
    return diagnostics

def surface_to_vmex_input(surface, name, output_dir, *, field=None, mpol=None, ntor=None, verbose=True):
    """Write VMEC input files of a boundary: always fixed boundary, and free boundary when coils are given.

    Args:
        surface: SurfaceRZFourier with the plasma boundary.
        name: run name; the files are ``input.<name>_fixb`` and ``input.<name>_freeb``.
        output_dir: folder for the files; created if it does not exist.
        field: coil field (e.g. BiotSavart). If given, PHIEDGE is set to the coils' toroidal flux
            through the boundary, and the free-boundary input is also written.
        mpol, ntor: VMEX resolution (VMEC convention: MPOL is a count). Default: to_vmec's.
        verbose: if True, print the files written and the flux.

    Returns:
        dict with ``fixb`` and ``freeb`` (paths; ``freeb`` is None without a field),
        ``phiedge`` and ``flux_spread`` (None without a field).
    """
    import f90nml
    import jax.numpy as jnp
    from essos.surfaces import SurfaceRZFourier, toroidal_flux

    os.makedirs(output_dir, exist_ok=True)
    fixb_file = os.path.join(output_dir, f"input.{name}_fixb")
    surface.to_vmec(fixb_file, mpol=mpol, ntor=ntor)
    inputs = {"fixb": fixb_file, "freeb": None, "phiedge": None, "flux_spread": None}

    if field is not None:
        # Toroidal flux of the coil field through 64 cross sections of the exact boundary VMEX reads.
        # The section orientation fixes the sign; the spread between sections reflects the B.n error.
        boundary = SurfaceRZFourier.from_input_file(fixb_file, ntheta=128, nphi=64, close=False, range_torus="full torus")
        signed_area = jnp.sum(jnp.linalg.norm(boundary.gamma[..., :2], axis=-1) * boundary.gammadash_theta[..., 2], axis=1)
        if bool(jnp.any(signed_area == 0)):
            raise ValueError("VMEX requires valid boundary cross sections (nonzero area)")
        fluxes = jnp.array([-jnp.sign(signed_area[k]) * toroidal_flux(boundary, field, k) for k in range(boundary.nphi)])
        phiedge = float(jnp.mean(fluxes))
        if not np.isfinite(phiedge) or phiedge == 0:
            raise ValueError("VMEX requires a finite, nonzero toroidal flux")
        flux_spread = float(jnp.ptp(fluxes) / abs(phiedge))

        # PHIEDGE into the fixed-boundary input; a free-boundary copy that takes the field from the coils.
        f90nml.patch(fixb_file, {"indata": {"phiedge": phiedge}}, fixb_file + ".tmp")
        os.replace(fixb_file + ".tmp", fixb_file)
        freeb_file = os.path.join(output_dir, f"input.{name}_freeb")
        f90nml.patch(fixb_file, {"indata": {"lfreeb": True, "mgrid_file": "DIRECT_COILS"}}, freeb_file)
        inputs.update(freeb=freeb_file, phiedge=phiedge, flux_spread=flux_spread)

    if verbose:
        print(f"\nVMEX input, fixed boundary: {os.path.basename(fixb_file)}")
        if field is not None:
            print(f"VMEX input, free boundary (coils): {os.path.basename(inputs['freeb'])}")
            print(f"  PHIEDGE (coil toroidal flux): {inputs['phiedge']:.6e} Wb, relative spread: {inputs['flux_spread']:.2e}")
    return inputs