"""Fit an array of permanent magnets to the QA boundary and trace the combined field."""
from pathlib import Path

from essos.__main__ import run, tomllib


if __name__ == "__main__":
    deck = Path(__file__).resolve().parents[1] / "input_files" / "optimize_dipoles.toml"
    case = tomllib.loads(deck.read_text())
    # Change the moment bound here to study how much shaping a smaller magnet can supply.
    case["dipoles"]["max_moment_A_m2"] = 3e7
    summary = run(case, deck.parent, deck.stem)
    print("Boundary rms B.n after the fit [T]", summary["dipoles"]["after"]["rms_Bn_T"])
