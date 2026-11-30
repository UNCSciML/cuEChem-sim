const asset = (path) => new URL(path, import.meta.url).href;
let runtimePromise;

async function initialize(progress) {
  progress("Loading the simulation runtime…");
  const response = await fetch(asset("./manifest.json"), { cache: "no-cache" });
  if (!response.ok) throw new Error(`Runtime manifest returned HTTP ${response.status}`);
  const { pyjs, application, packages, archives } = await response.json();
  const { initializePyjsRuntime } = await import(asset(`./${pyjs}/dist/wasm32.js`));
  let lastUpdate = 0;
  const runtime = await initializePyjsRuntime({
    assetsUrl: asset(`./${pyjs}/assets/`),
    cdnFallback: false,
    urls: packages.map(({ file, sha256 }) => ({ url: asset(`./packages/${file}`), sha256 })),
    archives: [
      ...archives.map(({ file, sha256 }) => ({ url: asset(`./packages/${file}`), path: "/", sha256 })),
      { url: asset(application.file), path: "/cuechem", sha256: application.sha256 },
    ],
    verifySha256: true,
    preloadSharedLibs: false,
    onProgress({ item, phase }) {
      const now = performance.now();
      if (now - lastUpdate > 600) {
        progress(phase === "start" ? "Starting Python…" : `Loading ${String(item).split("/").pop()}…`);
        lastUpdate = now;
      }
    },
  });
  progress("Loading the native CPU solver…");
  runtime.runPython("import sys\nsys.path.insert(0, '/cuechem')\nfrom cuechem_browser import run");
  return runtime.globals.get("run");
}

async function handle({ data }) {
  const { id, type, payload, config } = data;
  const progress = (message) => self.postMessage({ id, type: "progress", message });
  try {
    if (type !== "simulate") throw new Error(`Unknown request type: ${type}`);
    if (!runtimePromise) runtimePromise = initialize(progress).catch((error) => {
      runtimePromise = undefined;
      throw new Error(`Could not start the simulator. Check your connection and retry in an up-to-date browser. ${error.message || error}`);
    });
    const run = await runtimePromise;
    progress("Simulating the voltammogram…");
    const result = JSON.parse(run(JSON.stringify({ payload, config })));
    self.postMessage({ id, type: "result", ...result });
  } catch (error) {
    self.postMessage({ id, type: "error", message: error.message || String(error) });
  }
}

self.addEventListener("message", handle);
