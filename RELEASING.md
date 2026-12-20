# Releasing cuechem on PyPI

One source archive and one wheel serve both installs. The `cpu` and `cuda` extras select the PyTorch build. Both archives contain the sources that PyTorch compiles on first use.

## Set up Trusted Publishing once

Before the first release, add a [pending publisher on PyPI](https://pypi.org/manage/account/publishing/). Use the following values.

| PyPI field | Value |
| --- | --- |
| PyPI Project Name | `cuechem` |
| Owner | `UNCSciML` |
| Repository name | `cuEChem-sim` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

In the repository's [environment settings](https://github.com/UNCSciML/cuEChem-sim/settings/environments), restrict the `pypi` environment to release tags matching `v*`. Consider requiring a reviewer for deployments. Only the publish job receives permission to request a short-lived OpenID Connect token. No PyPI API token is needed.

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

Confirm the release commit is on `main` and its checks passed. **Pushing the version tag publishes to production PyPI.** From a clean, up-to-date checkout of that commit, use the version from `pyproject.toml`. For example, for 0.1.0 run

```bash
git tag -a v0.1.0 -m "cuechem 0.1.0"
git push origin refs/tags/v0.1.0
```

Follow the [publishing workflow](https://github.com/UNCSciML/cuEChem-sim/actions/workflows/publish.yml). It checks the tag against the version and the commit against `main`, builds both distributions from the tag, checks them with Twine, then publishes them using the `pypi` environment. Approve the deployment if a reviewer is configured.

Verify both installation commands from the README in separate fresh environments outside the checkout. Check `import cuechem.sim` and `torch.version.cuda` in each. PyPI does not allow reusing an uploaded filename, so publish fixes under a new version.
