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

async function runAndExport() {
  await page.getByRole('button', {name: 'Run CV simulation'}).click();
  await page.waitForFunction(() =>
    document.querySelector('[role="status"]')?.textContent.includes('completed in') ||
    document.querySelector('[role="alert"]'), undefined, {timeout: 240_000});
  const alert = page.getByRole('alert');
  if (await alert.count()) throw Error(await alert.innerText());
  const event = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Download CSV'}).click();
  const download = await event;
  const [header, ...rows] = (await readFile(await download.path(), 'utf8')).trim().split(/\r?\n/);
  const columns = header.split(',');
  return rows.map(row => Object.fromEntries(row.split(',').map((cell, i) => [columns[i], Number(cell)])));
}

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
  const preset = page.getByLabel('Preset', {exact: true});
  const automatic = page.getByLabel('Automatic timestep configuration');
  assert.equal(await preset.inputValue(), 'EC');
  assert.equal(await automatic.isChecked(), true);
  assert.equal(await page.getByLabel('Time substeps', {exact: true}).isVisible(), false);
  const ec = await runAndExport();
  const current = ec.map(row => row.current_density_anodic_positive_a_per_m2);
  const vertex = (current.length - 1) / 2;
  const min = Math.min(...current), max = Math.max(...current);
  assert.ok(min < 0 && max > 0 && current.indexOf(min) < vertex && current.indexOf(max) > vertex);
  assert.ok(max / -min > 0.15 && max / -min < 0.8, 'Default EC should show a diminished return peak');
  const surface = id => 'surface_concentration_mol_per_m3[' + id + ']';
  assert.ok(ec.every(row => Math.abs(row[surface('Ox')] + row[surface('Red')] + row[surface('P')] - 5) < 1e-7));
  assert.ok(Math.max(...ec.map(row => row[surface('P')])) > 0.2);
  const panel = page.getByRole('region', {name: 'Concentration results'});
  await panel.locator('.recharts-line-curve').first().waitFor({state: 'visible'});
  assert.equal(await panel.locator('.recharts-line-curve').count(), 3);
  for (const name of ['Current density (A/m²)', 'Concentration (mol/m³)']) {
    const fits = await page.getByText(name, {exact: true}).evaluate(label => {
      const bounds = label.getBoundingClientRect();
      const plot = label.closest('svg').getBoundingClientRect();
      return bounds.top >= plot.top && bounds.bottom <= plot.bottom;
    });
    assert.ok(fits, name + ' should fit inside the plot');
  }
  console.log('Default EC:', ec.length, 'samples; anodic-positive extrema', min, max, 'A/m²; electrode species conserve total concentration.');

  await preset.selectOption('CE');
  await automatic.uncheck();
  await page.getByLabel('Points per segment', {exact: true}).fill('60');
  await page.getByLabel('Time substeps', {exact: true}).fill('2');
  await page.getByLabel('Scan rates (V/s)', {exact: true}).fill('0.2, 0.4');
  await page.getByLabel('Rest s', {exact: true}).fill('0');
  await page.getByLabel('Chemical waiting time (s)', {exact: true}).fill('1');
  const ce = await runAndExport();
  assert.deepEqual([...new Set(ce.map(row => row.scan_rate_v_per_s))], [0.2, 0.4]);
  assert.equal(ce.length, 242);
  const rates = panel.getByLabel('Concentration scan rate');
  await rates.selectOption({label: '0.4 V/s'});
  const precursor = panel.getByRole('row', {name: /^Pre /}).getByRole('cell');
  assert.equal(Number(await precursor.nth(0).innerText()), 5);
  assert.ok(Number(await precursor.nth(1).innerText()) < 1, 'Precursor was consumed during chemical wait');
  await page.getByText('Solver resolution', {exact: true}).click();
  assert.equal(await page.getByText(/60 points per segment · 2 substeps per interval/).count(), 2);
  console.log('Chemical wait, manual resolution, multi-rate concentration selection and CSV passed.');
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
