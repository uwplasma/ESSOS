"""Plot cold cyclotron resonance layers in the shipped reactor-scale QH wout.

Run this script directly or use ``python -m essos cyclotron_layers.toml`` from
this example directory. The paired TOML supplies the same wout, toroidal
sections, and illustrative electron and proton frequencies to both entry points.

The archive stores s (normalized toroidal flux), the poloidal grid in radians,
toroidal angles in degrees, R and Z in metres, and |B| and resonance levels in
tesla. Section arrays have shape (section, radial point, poloidal point). The
sampled-range flags indicate where the requested levels can be contoured on
this grid. Wave accessibility, absorption, and power deposition require
separate models.
"""

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from essos.__main__ import Outputs
from essos.cyclotron import run_cyclotron
from essos.fields import Vmec


def main():
    case = Path(__file__).with_suffix(".toml")
    with case.open("rb") as file:
        parameters = tomllib.load(file)
    wout = case.parent / parameters["field"]["wout"]
    source = Vmec(wout)
    output = Outputs(parameters["output"].get("prefix", case.stem), parameters["output"])
    try:
        field = source.scaled_to_aries_cs() if parameters["field"]["scale_to_aries_cs"] else source
        output.summary["cyclotron"] = run_cyclotron(field, parameters["cyclotron"], output, equilibrium=wout.name)
        output.write_summary()
    finally:
        source.nc.close()
    for name in output.summary["files"]:
        print(f"Wrote {output.stem}_{name}")
    print(f"Wrote {output.stem}_summary.json")


if __name__ == "__main__":
    main()
