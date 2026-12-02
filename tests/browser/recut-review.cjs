// Pass the private overnight_blind_review directory via HIGHLIGHTCRAFT_TEST_RECUT_INPUT.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');
const net = require('node:net');

(async () => {
  const input = process.env.HIGHLIGHTCRAFT_TEST_RECUT_INPUT;
  assert(input, 'Set HIGHLIGHTCRAFT_TEST_RECUT_INPUT to the original and recut review directory');
  const root = path.resolve(__dirname, '../..');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'highlightcraft-recut-test-'));
  const prefix = '/pingpong';
  const port = await new Promise(resolve => {
    const probe = net.createServer();
    probe.listen(0, '127.0.0.1', () => {
      const value = probe.address().port;
      probe.close(() => resolve(value));
    });
  });
  const url = `http://127.0.0.1:${port}${prefix}`;
  const server = spawn(process.env.HIGHLIGHTCRAFT_TEST_PYTHON || 'python',
    [path.join(__dirname, 'server.py'), path.join(dir, 'state'), String(port), path.join(input, 'A01.mp4')],
    { cwd: root, env: { ...process.env, PYTHONPATH: path.join(root, 'src'), HIGHLIGHTCRAFT_TEST_PREFIX: prefix } });
  let serverLog = '';
  server.stderr.on('data', chunk => { serverLog += chunk; });
  const browser = await chromium.launch({ headless: true });
  const errors = [];
  try {
    for (let i = 0; i < 100; i++) {
      try { if ((await fetch(`${url}/api/health`)).ok) break; } catch (_) {}
      if (server.exitCode !== null) throw new Error(serverLog);
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    assert.equal((await fetch(`${url}/api/health`)).status, 200);
    const page = await browser.newPage({ locale: 'zh-TW', viewport: { width: 1440, height: 900 } });
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(`${url}/experiment/recut`);
    await page.getByRole('heading', { name: '請登入後查看實驗' }).waitFor();
    await page.getByRole('link', { name: '前往工作區登入' }).click();
    await page.locator('#loginUsername').fill('admin');
    await page.locator('#loginPassword').fill('browser-test-password');
    await page.locator('#loginButton').click();
    await page.waitForURL(`${url}/experiment/recut`);

    await page.locator('#recutContent').waitFor();
    assert.equal(await page.locator('#recutDuration').innerText(), '59.37 秒');
    assert.equal(await page.locator('#recutSamples button').count(), 8);
    assert.deepEqual(await page.locator('#recutSamples button').allTextContents(),
      ['A01', 'A02', 'A03', 'A04', 'A05', 'A06', 'A07', 'A08']);
    const assertMedia = selector => page.waitForFunction(
      selector => document.querySelector(selector).readyState >= 1, selector,
    );
    for (const sample of await page.locator('#recutSamples button').all()) {
      await sample.click();
      await Promise.all([assertMedia('#originalVideo'), assertMedia('#recutVideo')]);
      assert.equal(await sample.getAttribute('aria-pressed'), 'true');
    }
    await page.getByRole('button', { name: 'A07', exact: true }).click();
    await Promise.all([assertMedia('#originalVideo'), assertMedia('#recutVideo'), assertMedia('#recutReel')]);
    assert.equal(await page.locator('#originalTime').innerText(), '原片 41:58.164–42:02.124');
    assert.equal(await page.locator('#recutTime').innerText(), '原片 41:57.164–42:03.624');
    assert.match(await page.locator('#recutDifference').innerText(), /前 1\.00 秒、後 1\.50 秒/);
    const fullDuration = await page.locator('#recutReel').evaluate(media => media.duration);
    assert(Math.abs(fullDuration - 59.366667) < 0.05, `Unexpected media duration ${fullDuration}`);
    for (const selector of ['#originalVideo', '#recutVideo']) {
      const player = page.locator(selector);
      await player.evaluate(media => media.play());
      await page.waitForFunction(selector => document.querySelector(selector).currentTime > 0.2, selector);
      assert.equal(await player.evaluate(media => media.playbackRate), 1);
      await player.evaluate(media => media.pause());
    }
    await page.getByRole('button', { name: '從 A07 播放集錦' }).click();
    await page.waitForFunction(() => document.querySelector('#recutReel').currentTime > 43.53);
    await page.locator('#recutReel').evaluate(media => media.pause());
    assert.equal(await page.locator('#recutReelRetry').isVisible(), false);
    await page.locator('#languageToggle').click();
    assert.equal(await page.locator('h1').innerText(), 'Original and revised cuts');
    await page.locator('#languageToggle').click();

    for (const width of [1440, 768, 390]) {
      await page.setViewportSize({ width, height: width === 390 ? 844 : 900 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      await page.screenshot({ path: path.join(dir, `recut-A07-${width}.png`), fullPage: true });
    }
    const mediaPath = await page.locator('#recutVideo').getAttribute('src');
    const anonymous = await browser.newContext();
    assert.equal((await anonymous.request.get(new URL(mediaPath, url).href)).status(), 401);
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ result: 'PASS', artifacts: dir, samples: 8, fullDuration }));
  } finally {
    await browser.close();
    server.kill();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
