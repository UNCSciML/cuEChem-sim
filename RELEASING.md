# Releasing cuechem on PyPI

One source archive and one wheel serve both installs. The `cpu` and `cuda` extras select the PyTorch build. Both archives contain the sources that PyTorch compiles on first use.

## Prepare the release

1. Check that the publishing account can create or manage [cuechem on PyPI](https://pypi.org/project/cuechem/). A missing project page does not reserve the name.
2. Set an unused version in `pyproject.toml`. When updating PyTorch, check the [official wheel list](https://download.pytorch.org/whl/torch/) for both builds on each supported Python version. Update the CUDA toolkit version in the README and manual if needed.
3. Start from a clean checkout of the release commit, with an empty `dist/` directory and a fresh virtual environment. Build the wheel from the source archive and validate both files.

```bash
python -m pip install --upgrade pip build twine
python -m build
python -m twine check --strict dist/*
```

## Test the artifacts

The GitHub Actions checks install the CPU wheel, run the tests outside the checkout, and check CUDA dependency resolution. On a Linux machine with an NVIDIA GPU and the matching CUDA toolkit, use a fresh virtual environment to test the same wheel on hardware.

```bash
repo="$PWD"
for wheel in dist/*.whl; do
    python -m pip install "${wheel}[cuda,test]" --find-links https://download.pytorch.org/whl/torch/
done
python -m pip check
(
    cd "$(mktemp -d)"
    python -c 'import cuechem.sim, torch; assert torch.cuda.is_available()'
    python -m pytest -q "$repo/tests" --import-mode=importlib -o pythonpath=
)
```

## Publish

Inspect the files in `dist/` and confirm the version and release commit. When ready to publish, use the build environment to upload the two tested files. Twine prompts for credentials if needed. Keep API tokens out of the repository.

```bash
python -m twine upload dist/*.tar.gz dist/*.whl
```

Verify both installation commands from the README in separate fresh environments outside the checkout. Check `import cuechem.sim` and `torch.version.cuda` in each. PyPI does not allow reusing an uploaded filename, so publish fixes under a new version.
