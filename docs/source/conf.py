"""Configuration file for the Sphinx documentation builder.

For the full list of built-in configuration values, see the documentation:
https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, os.path.abspath("../.."))


def sync_example_notebooks() -> None:
    """Copy example notebooks into the Sphinx source tree."""
    project_root = Path(__file__).resolve().parents[2]
    source_examples = project_root / "examples"
    generated_examples = Path(__file__).resolve().parent / "_examples"

    if generated_examples.exists():
        for generated_file in generated_examples.rglob("*"):
            if generated_file.is_file():
                generated_file.unlink()
        for generated_dir in sorted(generated_examples.rglob("*"), reverse=True):
            if generated_dir.is_dir():
                generated_dir.rmdir()

    generated_examples.mkdir(parents=True, exist_ok=True)
    notebooks = sorted(source_examples.rglob("*.ipynb"))

    index_entries = []
    for notebook in notebooks:
        relative_path = notebook.relative_to(source_examples)
        destination = generated_examples / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(notebook, destination)
        index_entries.append(relative_path.with_suffix("").as_posix())

    index_lines = [
        "Examples",
        "========",
        "",
        ".. toctree::",
        "   :maxdepth: 2",
        "",
    ]
    index_lines.extend(f"   {entry}" for entry in index_entries)
    (generated_examples / "index.rst").write_text(
        "\n".join(index_lines) + "\n",
        encoding="utf-8",
    )


sync_example_notebooks()


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "QCMet"
copyright = "2026, QCMet Contributors"
author = "QCMet Contributors"
try:
    release = version("qcmet")
except PackageNotFoundError:
    release = "unknown"


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "sphinx_design",
    "myst_nb",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Include notebook files
source_suffix = {
    ".rst": "restructuredtext",
    ".ipynb": "myst-nb",
}

# myst-nb settings - don't execute notebooks during build
nb_execution_mode = "off"
myst_enable_extensions = ["colon_fence", "deflist"]

# Autodoc settings
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "undoc-members": True,
    "exclude-members": "__init__",
}

# Autosummary settings - automatically generate API docs
autosummary_generate = True
autosummary_imported_members = False

# Show full module path but trim it to the importable path
python_use_unqualified_type_names = True

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False

# Intersphinx mapping
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "qiskit": ("https://docs.quantum.ibm.com/api/qiskit/", None),
}

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]

html_theme_options = {
    "github_url": "https://github.com/qcmet/qcmet",
    "header_links_before_dropdown": 10,  # Show all main nav items
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["navbar-icon-links", "theme-switcher"],
    "navbar_persistent": ["search-button"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
    "show_nav_level": 2,
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "search_bar_text": "Search the docs...",
}

html_logo = "./_static/qcmet-logo.png"
html_favicon = None

html_context = {"default_mode": "light"}

html_sidebars = {
    "index": [],
    "tutorials/01_installation": [],
    "tutorials/02_quickstart": [],
    "**": ["sidebar-nav-bs", "sidebar-ethical-ads"],
}
