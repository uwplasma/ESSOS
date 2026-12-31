"""Load the input deck next to a standalone Python example."""

from pathlib import Path
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def read_example_inputs(script):
    """Read the sibling TOML file regardless of the launch directory."""
    with Path(script).with_suffix(".toml").open("rb") as stream:
        return tomllib.load(stream)
