"""Helium residence from exported coefficients or a manufactured cylinder.

Same inputs as ``examples/particle_tracing/helium_ash_removal.toml``. With COEFFICIENTS = None the script solves a
manufactured unit cylinder, which tests the pipeline only. Otherwise COEFFICIENTS is a JSON bundle with
``coefficients`` matching evaluate_helium_residence keywords and ``metadata`` with the keys of
essos.ash._REQUIRED_METADATA (null kappa means absorbing), and WOUT is the equilibrium it was exported for.
The coefficients must cover the modeled radius; WOUT supplies geometry identity, not missing transport or profiles.
"""
import json
from pathlib import Path
import jax
from essos.ash import evaluate_helium_residence, check_helium_residence, load_response, manufactured_response

# Inputs
COEFFICIENTS = None  # path to the JSON coefficient bundle, or None for the manufactured cylinder
WOUT = None          # path to the matching wout.nc; required with COEFFICIENTS
CELLS = 128          # radial cells of the manufactured cylinder
OUTPUT = None        # path to also write the report as JSON, or None

jax.config.update("jax_enable_x64", True)
if COEFFICIENTS is not None:
    if WOUT is None:
        raise ValueError("COEFFICIENTS requires WOUT")
    coefficients, metadata = load_response(Path(COEFFICIENTS), Path(WOUT))
else:
    if WOUT is not None:
        raise ValueError("The manufactured cylinder has no WOUT; set COEFFICIENTS")
    coefficients, metadata = manufactured_response(CELLS)
result = check_helium_residence(evaluate_helium_residence(**coefficients))
fields = ("source_rate_s", "inventory", "cost", "mean_residence_s", "mean_occupation_s",
          "boundary_particle_rate_s", "forward_residual", "backward_residual",
          "duality_relative_error", "balance_relative_error", "minimum_relative_pivot", "maximum_peclet")
report = dict(metadata=metadata, result={name: float(getattr(result, name)) for name in fields},
              numerical_status="discrete checks passed; radial convergence not evaluated",
              alpha_energy_retention="not evaluated", thermal_core_passage="coefficient-model estimate",
              wall_interception="not evaluated", pumped_fraction="not modeled",
              thermal_orbit_verification="not evaluated")
text = json.dumps(report, indent=2, allow_nan=False)+"\n"
print(text)
if OUTPUT is not None:
    Path(OUTPUT).write_text(text)
