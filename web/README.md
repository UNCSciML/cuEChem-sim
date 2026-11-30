# Browser CV simulator

The [CV workbench](https://uncsciml.github.io/cuEChem-sim/simulator/) provides a reaction-graph editor, experiment controls, voltammograms and concentration plots. A Web Worker loads Python, PyTorch and the compiled CPU solver on the first run.

Enter one or more comma-separated scan rates in V/s. Chemical waiting evolves the homogeneous reaction mixture before the electrode rest. Automatic timestep configuration applies the simulator’s resolution planner to each scan. Clear the checkbox to set the output points per segment and internal time substeps. **Solver resolution** under the voltammogram shows the settings used for each scan rate.

The voltammogram and CSV use anodic-positive current density in A/m². Multiply the Python solver’s reduction-positive current by −1 to compare it with the workbench. The concentration panel shows each dissolved species at the electrode surface against scan time for the selected rate. When a chemical wait is specified, the table also reports the bulk concentrations before and after that wait. The CSV includes the full current and surface concentration histories for every rate. [IUPAC current-density convention](https://goldbook.iupac.org/terms/view/E01952)

## Build and preview

Use Node.js 24, Python 3.11 or newer, and an activated [Emscripten 6.0.8 SDK](https://emscripten.org/docs/getting_started/downloads.html). Run from the repository root:

```sh
npm ci --prefix web/app
npm run build --prefix web/app
python web/runtime/build.py --output web/app/dist/runtime
python -m http.server --directory web/app/dist 8000
```

Open the workbench at `http://localhost:8000/`. To serve it under an HTTPS project site, copy that directory to `simulator/` beside the manual’s `index.html`. Serve `.wasm` files as `application/wasm`. No simulation API URL or credentials are needed.

The build cross-compiles the sources in `cuEChem/sim/native/cpu/` against the wasm32 LibTorch headers, then packages the extension with the matching Python/PyTorch runtime. `web/runtime/packages.lock.json` records the target packages and checksums. The build caches its downloads under `build/web-cache/`. When developing the UI against an existing compatible extension, pass its path to `web/runtime/build.py --engine`.

## Verify

`npm test --prefix web/app` runs the frontend tests. The Pages workflow also builds the Sphinx site, launches Chromium from the documentation homepage, runs an edited case, downloads its CSV, and compares browser output with the committed native CPU fixtures. To repeat that check locally, serve the assembled documentation and simulator, then run:

```sh
web/app/node_modules/.bin/playwright install --only-shell chromium
node web/app/e2e/verify.mjs http://localhost:8000/
```
