"""Sphinx configuration for the cuEChem-sim user guide and Python reference."""

project = "cuEChem-sim"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
autosummary_generate = True
autodoc_default_options = {"members": True}
autodoc_typehints = "description"
exclude_patterns = ["_build"]
html_theme = "pydata_sphinx_theme"
html_title = project
html_static_path = ["_static"]
html_css_files = ["simulator.css"]
html_theme_options = {"github_url": "https://github.com/UNCSciML/cuEChem-sim"}
