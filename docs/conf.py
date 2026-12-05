"""Sphinx configuration. The examples page is generated from examples/ at build time."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

project = "ESSOS"
author = "UWPlasma"
copyright = "2025, UWPlasma"
html_title = "ESSOS documentation"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.duration",
]
myst_enable_extensions = ["dollarmath", "amsmath"]
myst_heading_anchors = 3
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "furo"
html_static_path = []

autodoc_member_order = "bysource"
napoleon_use_ivar = True  # "Attributes:" sections, not a second description of each attribute
autodoc_default_options = {"members": True, "undoc-members": False}
autodoc_mock_imports = ["booz_xform_jax", "optuna", "plotly", "qsc", "h5py", "vmex"]
# Docstrings predate the documentation build and are written for help(), not for reStructuredText.
suppress_warnings = ["docutils", "ref.python"]

GITHUB = "https://github.com/uwplasma/ESSOS/blob/main/"
FOLDERS = {
    "input_files": "Case files for the command line",
    "coil_optimization": "Coil optimization",
    "particle_tracing": "Particle tracing",
    "particle_tracing_collisions": "Collisions",
    "fieldline_tracing": "Field-line tracing",
    "simple_examples": "Fields, coils and surfaces",
    "comparisons_simsopt": "Comparisons with SIMSOPT",
    "cross_code_benchmark": "Cross-code alpha-loss benchmark",
    "paper": "Paper figures",
}


def _summary(path):
    """First paragraph of a script's docstring, or the leading comment of a case file."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        doc = ast.get_docstring(ast.parse(text)) or ""
        lines = [line for line in text.splitlines() if line.startswith("#") and not line.startswith("#!")]
        doc = doc or " ".join(line.lstrip("# ") for line in lines[:3])
    else:
        doc = " ".join(line.lstrip("# ") for line in text.splitlines() if line.startswith("#"))
    return doc.split("\n\n")[0].replace("\n", " ").strip() or "No description."


def _write(path, text):
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _write_gallery(app):
    """One page per folder of examples/, listing each file with its description and source."""
    folder_dir = Path(app.srcdir) / "examples"
    folder_dir.mkdir(exist_ok=True)
    index = ["# Examples\n\nEvery file of `examples/`, generated from the files themselves when the documentation is "
             "built. Run a Python example with `python example.py` and a case file with `essos case.toml`, from the "
             "folder of the example; most run in about a minute on a laptop CPU.\n\n```{toctree}\n:maxdepth: 1\n\n"]
    for folder, title in FOLDERS.items():
        files = sorted(p for p in (ROOT / "examples" / folder).glob("*") if p.suffix in (".py", ".toml", ".sbatch"))
        if not files:
            continue
        index.append(f"{folder}\n")
        page = [f"# {title}\n\nFiles in [`examples/{folder}`]({GITHUB}examples/{folder}).\n"]
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            language = {".py": "python", ".toml": "toml"}.get(path.suffix, "bash")
            page.append(f"\n## `{path.name}`\n\n{_summary(path)} [Source]({GITHUB}{rel})\n\n"
                        f"```{{literalinclude}} ../../{rel}\n:language: {language}\n```\n")
        _write(folder_dir / f"{folder}.md", "".join(page))
    _write(folder_dir / "index.md", "".join(index) + "```\n")


def setup(app):
    app.connect("builder-inited", _write_gallery)
