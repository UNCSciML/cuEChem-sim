# Browser CV simulator

The [CV workbench](https://uncsciml.github.io/cuEChem-sim/simulator/) runs the native double-precision CPU solver on the visitor’s device. The React graph editor, experiment controls and voltammogram follow the historical cuEChem workbench. A Web Worker loads Python, PyTorch and the compiled extension on the first run. The static site serves these files from the same origin. Mechanisms and traces stay in the browser.

The app posts one graph and experiment per scan rate to the worker. The worker uses the simulator’s Python graph compiler and numerical defaults, calls the native CPU solve directly, and returns time in seconds, potential in volts, and current density in A/m². The worker persists between runs. Cancel terminates the worker and the next run creates a new one.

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
