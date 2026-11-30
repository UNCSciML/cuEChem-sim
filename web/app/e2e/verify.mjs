// Run against the assembled Pages site. Exercise the UI, then compare the real
// worker's output with the native CPU currents shipped in this repository.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const site = new URL(process.argv[2] ?? 'http://127.0.0.1:4173/');
const fixtures = JSON.parse(await readFile(
  new URL('../../../tests/data/simulator_regression.json', import.meta.url), 'utf8'
));
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
const errors = [];
page.on('pageerror', error => errors.push(error.message));

try {
  await page.goto(site.href);
  await page.getByRole('link', { name: 'Launch the CV simulator' }).click();
  await page.waitForURL(new URL('simulator/', site).href);
  // Computation must be possible using static files alone. Catch both legacy
  // backend calls and accidental transmission of edited mechanisms.
  const outbound = [];
  await page.context().route('**/*', async route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.protocol.startsWith('http') &&
        (url.origin !== site.origin || request.method() !== 'GET')) {
      outbound.push(request.method() + ' ' + url.href);
      await route.abort();
    } else {
      await route.continue();
    }
  });
  await page.getByLabel('Preset', { exact: true }).selectOption('E');
  const removeRate = page.getByRole('button', { name: /Remove scan rate/ });
  while (await removeRate.count() > 1) {
    await removeRate.last().click();
  }
  await page.getByLabel('Scan rate 1 V/s', { exact: true }).fill('1');
  await page.getByLabel('Rest s', { exact: true }).fill('0');
  await page.getByRole('button', { name: 'Run CV simulation' }).click();
  const csv = page.getByRole('button', { name: 'Download CSV' });
  await page.waitForFunction(() =>
    document.querySelector('button[aria-label="Download CSV"]:enabled') ||
    document.querySelector('[role="alert"]'), undefined, { timeout: 240_000 });
  assert.equal(await csv.isEnabled(), true, await page.locator('[role="status"], [role="alert"]').allTextContents().then(x => x.join(' ')));
  await page.locator('.recharts-line-curve').first().waitFor({ state: 'visible' });
  const axisLabelFits = await page.getByText('Current density (A/m²)', {exact: true}).evaluate(label => {
    const bounds = label.getBoundingClientRect();
    const plot = label.closest('svg').getBoundingClientRect();
    return bounds.top >= plot.top && bounds.bottom <= plot.bottom;
  });
  assert.ok(axisLabelFits, 'The full current density label and unit should fit inside the plot.');
  const downloadEvent = page.waitForEvent('download');
  await csv.click();
  const download = await downloadEvent;
  const rows = (await readFile(await download.path(), 'utf8')).trim().split(/\r?\n/);
  const header = rows.shift().split(',');
  const voltageColumn = header.indexOf('voltage_v');
  const currentColumn = header.indexOf('current_density_a_per_m2');
  assert.ok(voltageColumn >= 0 && currentColumn >= 0 && rows.length > 2);
  const values = rows.map(row => row.split(',').map(Number));
  assert.ok(values.every(row => Number.isFinite(row[voltageColumn]) && Number.isFinite(row[currentColumn])));
  assert.ok(values.some(row => row[currentColumn] > 0) && values.some(row => row[currentColumn] < 0));
  console.log(`Interactive scan and CSV export passed (${rows.length} samples).`);
  await page.reload(); // releases the UI worker before loading the parity worker
  const cases = fixtures.calls.flatMap(call => call.payloads.map((payload, lane) => ({
    payload, config: call.config, reference: call.cpu_current[lane],
  })));
  const checked = await page.evaluate(async cases => {
    const worker = new Worker(new URL('runtime/worker.js', document.baseURI), { type: 'module' });
    const measurements = [];
    try {
      for (const [id, { payload, config, reference }] of cases.entries()) {
        const data = await new Promise((resolve, reject) => {
          const timer = setTimeout(() => reject(Error('Timed out running ' + payload.name)), 240_000);
          worker.onerror = event => { clearTimeout(timer); reject(Error(event.message)); };
          worker.onmessage = ({ data }) => {
            if (data.id !== id || data.type === 'progress') return;
            clearTimeout(timer);
            if (data.type === 'result') resolve(data);
            else reject(Error(payload.name + ': ' + (data.message ?? data.type)));
          };
          worker.postMessage({ type: 'simulate', id, payload, config });
        });
        const current = data.current_density_a_per_m2;
        const times = data.times_s;
        const voltages = data.voltage_v;
        if ([current, times, voltages].some(array => array.length !== reference.length)) {
          throw Error(payload.name + ': output lengths do not match the native waveform');
        }
        const exp = payload.experiment;
        const dt = Math.abs(exp.e_start_volt - exp.e_vertex_volt) / exp.scan_rate_v_per_s / exp.points_per_segment;
        let error = 0;
        let peak = 0;
        for (let k = 0; k < reference.length; k++) {
          const phase = (k / exp.points_per_segment) % 2;
          const voltage = exp.e_start_volt + (exp.e_vertex_volt - exp.e_start_volt) * (1 - Math.abs(1 - phase));
          if (!(Math.abs(times[k] - k * dt) < 1e-10 && Math.abs(voltages[k] - voltage) < 1e-12)) {
            throw Error(payload.name + ': unexpected waveform at sample ' + k);
          }
          error = Math.max(error, Math.abs(current[k] - reference[k]));
          peak = Math.max(peak, Math.abs(reference[k]));
        }
        const relative = error / peak;
        if (!(relative <= 1e-10)) throw Error(payload.name + ': peak-normalized current error ' + relative);
        measurements.push({ name: payload.name, relative });
      }
    } finally {
      worker.terminate();
    }
    return measurements;
  }, cases);
  console.log(`${checked.length} native reference traces passed. Maximum peak-normalized current error: ${Math.max(...checked.map(x => x.relative))}.`);
  assert.deepEqual(errors, []);
  assert.deepEqual(outbound, []);
} finally {
  await browser.close();
}
