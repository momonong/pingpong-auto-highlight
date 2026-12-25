// Run with Playwright resolvable and HIGHLIGHTCRAFT_TEST_PYTHON set to a dev Python.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { spawn } = require('node:child_process');
const net = require('node:net');

(async () => {
  const root = path.resolve(__dirname, '../..');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'highlightcraft-desktop-test-'));
  const prefix = process.env.HIGHLIGHTCRAFT_TEST_PREFIX || '';
  const browser = await chromium.launch({headless: true});
  let server;
  const errors = [];
  try {
    const graphics = (await (await browser.newBrowserCDPSession()).send('SystemInfo.getInfo')).gpu;
    console.log('Renderer', graphics.auxAttributes.glRenderer);
    const maker = await browser.newPage();
    const bytes = await maker.evaluate(async () => {
      const canvas = document.createElement('canvas');
      canvas.width = 320; canvas.height = 180;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#17202b'; ctx.fillRect(0, 0, 320, 180);
      const stream = canvas.captureStream(15);
      const recorder = new MediaRecorder(stream, {mimeType: 'video/mp4'});
      const chunks = [];
      recorder.ondataavailable = e => chunks.push(e.data);
      const finished = new Promise(resolve => recorder.onstop = resolve);
      recorder.start();
      for (let i = 0; i < 30; i++) {
        ctx.fillStyle = '#17202b'; ctx.fillRect(0, 0, 320, 180);
        ctx.fillStyle = '#c8ff4d'; ctx.fillRect(i * 10, 80, 20, 20);
        await new Promise(resolve => setTimeout(resolve, 70));
      }
      recorder.stop(); await finished;
      stream.getTracks().forEach(track => track.stop());
      return Array.from(new Uint8Array(await new Blob(chunks).arrayBuffer()));
    });
    const media = path.join(dir, 'sample.mp4');
    fs.writeFileSync(media, Buffer.from(bytes));
    await maker.close();
    const port = await new Promise(resolve => {
      const probe = net.createServer();
      probe.listen(0, '127.0.0.1', () => {
        const value = probe.address().port; probe.close(() => resolve(value));
      });
    });
    const url = `http://127.0.0.1:${port}${prefix}`;
    server = spawn(process.env.HIGHLIGHTCRAFT_TEST_PYTHON || 'python',
      [path.join(__dirname, 'server.py'), path.join(dir, 'state'), String(port), media],
      {cwd: root, windowsHide: true, env: {...process.env, PYTHONPATH: path.join(root, 'src')}});
    let serverLog = '';
    server.stderr.on('data', chunk => serverLog += chunk);
    for (let i = 0; i < 100; i++) {
      try { if ((await fetch(`${url}/api/health`)).ok) break; } catch (_) {}
      if (server.exitCode !== null) throw new Error(serverLog);
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    assert.equal((await fetch(`${url}/api/health`)).status, 200);
    const context = await browser.newContext({locale: 'zh-TW', viewport: {width: 1440, height: 1000}});
    let page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/static/mobile/latest.json', route => {
      assert.equal(new URL(route.request().url()).pathname, `${prefix}/static/mobile/latest.json`);
      return route.fulfill({json: {versionCode: 21, versionName: '0.2.1', apkUrl: 'highlightcraft-21.apk'}});
    });
    await page.goto(`${url}/`);
    await page.locator('#loginView [data-mobile-version]').waitFor();
    assert.equal(await page.locator('#loginView [data-mobile-download]').count(), 0);
    assert.equal(await page.locator('#loginView [data-mobile-version]').innerText(), '版本 0.2.1');
    assert.equal(await page.locator('h1:visible').count(), 1);
    assert.equal(await page.locator('h1:visible').innerText(), '登入剪輯工作區');
    assert.equal(await page.locator('.brand').getAttribute('href'), `${prefix}/`);
    await page.screenshot({path: path.join(dir, 'login-desktop.png')});
    await page.locator('#loginUsername').fill('admin');
    await page.locator('#loginPassword').fill('browser-test-password');
    await page.locator('#loginButton').click();
    await page.locator('#appShell').waitFor({state: 'visible'});
    assert.equal(await page.locator('#appShell [data-mobile-download]').getAttribute('href'),
      `${prefix}/static/mobile/highlightcraft-21.apk`);
    assert.equal(await page.locator('#addFootage').isVisible(), false);
    assert.equal(await page.locator('#adminPanel').isVisible(), false);
    assert.equal(await page.locator('h1:visible').count(), 1);
    assert.equal(await page.locator('h1:visible').innerText(), '我的影片');
    await page.waitForFunction(() => document.querySelector('#serviceStatus').dataset.state === 'online');

    // The data field can post a timestamp, but only the signed-in browser can link it.
    const pair = await (await fetch(url + '/api/garmin/pair', {method: 'POST'})).json();
    await page.locator('#accountSettingsButton').click();
    await page.getByText('尚未配對', {exact: true}).waitFor();
    await page.locator('#watchCode').fill(pair.code);
    await page.locator('#watchForm button[type=submit]').click();
    await page.locator('#unlinkWatch').waitFor();
    const marker = await fetch(url + '/api/highlights/markers', {
      method: 'POST', headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + pair.token},
      body: JSON.stringify({occurred_at: Math.floor(Date.now() / 1000)}),
    });
    assert.equal(marker.status, 200);
    await page.locator('#checkWatch').click();
    await page.getByText(/最近一次計圈/).waitFor();
    await page.setViewportSize({width: 390, height: 844});
    await page.locator('#watchForm').screenshot({path: path.join(dir, 'watch-mobile.png')});
    assert(await page.locator('#watchForm').evaluate(el => el.scrollWidth <= el.clientWidth));
    page.once('dialog', dialog => dialog.accept());
    await page.locator('#unlinkWatch').click();
    await page.locator('#unlinkWatch').waitFor({state: 'hidden'});
    await page.setViewportSize({width: 1440, height: 1000});
    await page.locator('#accountSecurity summary').click();

    // An in-flight final chunk is not a receipt. Do not count previously saved bytes as speed.
    const inFlight = await page.evaluate(() => {
      const mib = 1024 ** 2;
      const state = {sent: 12 * mib, total: 16 * mib, confirmed: 8 * mib,
        resumedAt: 8 * mib, startedAt: performance.now() - 2000};
      setTransferProgress(state);
      const progress = elements.transferDetail.textContent;
      setTransferProgress({...state, sent: state.total});
      return [progress, elements.transferPercent.textContent, elements.transferDetail.textContent];
    });
    assert.match(inFlight[0], /已送出 12.0 MiB .*\n工作區已確認 8.0 MiB · 平均 2.0 MiB\/s/);
    assert.equal(inFlight[1], '99%');
    assert.match(inFlight[2], /等待最後確認/);

    // Persist one real PATCH but lose its reply. Reconcile via HEAD before sending more.
    const patchOffsets = [];
    await page.route('**/api/uploads/*', async route => {
      if (route.request().method() !== 'PATCH') return route.continue();
      patchOffsets.push(route.request().headers()['upload-offset']);
      if (patchOffsets.length === 1) assert.equal((await route.fetch()).status(), 204);
      return route.abort();
    });
    await page.locator('#addVideoButton').click();
    await page.locator('#videoInput').setInputFiles(media);
    const nextChunk = page.waitForRequest(request =>
      request.method() === 'PATCH' && request.headers()['upload-offset'] === '1024');
    await page.locator('#uploadButton').click();
    await nextChunk;
    await page.waitForFunction(() => document.querySelector('#transferDetail').textContent.includes('工作區已確認 1 KB'));
    assert.deepEqual(patchOffsets.slice(0, 2), ['0', '1024']);
    await page.reload();
    await page.unroute('**/api/uploads/*');
    await page.locator('#appShell').waitFor({state: 'visible'});
    const partial = await context.request.get(`${url}/api/uploads`);
    const uploads = (await partial.json()).uploads;
    assert.equal(uploads.length, 1); assert.equal(uploads[0].offset, 1024);
    const originalUploadId = uploads[0].id;
    await page.locator('#addVideoButton').click();
    await page.locator('#videoInput').setInputFiles(media);
    await page.locator('#uploadButton').click();
    await page.locator('#jobList .job.completed').waitFor({timeout: 20000});
    assert.equal(await page.locator('#transferPercent').textContent(), '100%');
    const jobs = (await (await context.request.get(`${url}/api/jobs?scope=mine`)).json()).jobs;
    assert.equal(jobs.length, 1); assert.equal(jobs[0].upload_id, originalUploadId);
    const card = page.locator('#jobList .job').first();
    await card.locator('.job-title').scrollIntoViewIfNeeded();
    const thumbnail = card.locator('canvas.job-thumbnail[data-ready="true"]');
    await thumbnail.waitFor();
    await page.screenshot({path: path.join(dir, 'thumbnail.png')});
    const frame = await thumbnail.evaluate(canvas => {
      const pixel = canvas.getContext('2d').getImageData(96, 54, 1, 1).data;
      return { pixel: [...pixel], left: canvas.getBoundingClientRect().left,
        titleRight: canvas.closest('.job-title').querySelector('strong').getBoundingClientRect().right };
    });
    assert(frame.pixel[3] === 255 && frame.pixel[2] > 12, JSON.stringify(frame));
    assert(frame.left > frame.titleRight, JSON.stringify(frame));
    assert.equal(await card.locator('source').getAttribute('src'), null);
    assert.equal(await card.locator('[data-job-action="delete"]').isVisible(), false);
    const downloadEvent = page.waitForEvent('download');
    await card.locator('.quick-download').click();
    const download = await downloadEvent;
    assert.equal(await download.failure(), null);
    assert.equal(download.suggestedFilename(), 'sample_整場精華.mp4');
    await card.locator('.result-panel > summary').click();
    await page.waitForFunction(() => document.querySelector('#jobList video').readyState >= 2);
    await card.locator('.result-panel video').evaluate(video => video.play());
    await page.waitForFunction(() => document.querySelector('#jobList video').currentTime > 0.2);
    await card.locator('.result-panel > summary').click();
    await page.waitForFunction(() => !document.querySelector('#jobList source').hasAttribute('src'));

    await card.locator('.candidate-review > summary').click();
    assert.equal(await card.locator('.candidate-list li').count(), 2);
    const selectedCandidate = card.locator('.candidate-list button[aria-pressed="true"]');
    assert.match(await selectedCandidate.innerText(), /第 1 球/);
    assert.match(await selectedCandidate.innerText(), /0:00\.000–0:01\.589/);
    assert.match(await selectedCandidate.innerText(), /0:00\.343–0:01\.123/);
    assert.match(await selectedCandidate.innerText(), /前 0\.343 秒 · 後 0\.466 秒/);
    const pointDownloadEvent = page.waitForEvent('download');
    await card.locator('.candidate-download').click();
    assert.equal((await pointDownloadEvent).suggestedFilename(), 'sample_第 1 球.mp4');
    await card.locator('.candidate-play').click();
    await page.waitForFunction(() => document.querySelector('.candidate-review video').currentTime > 0.2);
    assert.match(await card.locator('.candidate-review video').getAttribute('src'), /point_001_rank_01\.mp4$/);
    await page.screenshot({path: path.join(dir, 'candidate-preview-desktop.png')});
    await card.locator('.candidate-list button').nth(1).click();
    assert.equal(await card.locator('[data-candidate-cut]').innerText(), '未知');
    assert.match(await card.locator('[data-candidate-padding]').innerText(), /前 未知 · 後 未知/);
    assert.equal(await card.locator('.candidate-review video').isVisible(), false);
    await card.locator('.candidate-review > summary').click();

    // A previously unselected candidate must be playable and trimmable from the source.
    await card.locator('[data-review-cuts]').click();
    const editor = page.locator('#cutEditor');
    await editor.locator('[data-clip="c2"]').click();
    await page.waitForFunction(() => document.querySelector('#cutEditor video')?.readyState >= 2);
    await editor.locator('[data-action="trim"]').click();
    await editor.locator('[data-edge="start_ms"] [data-step="100"]').click();
    await editor.locator('[data-action="keep"]').click();
    await editor.locator('[data-clip="c2"][data-choice="keep"]').waitFor();
    await editor.locator('[data-action="close"]').click();
    await editor.waitFor({ state: 'detached' });
    const decisions = await (await context.request.get(url + '/api/jobs/' + jobs[0].id + '/cuts/export')).json();
    assert.equal(decisions.exported_revision, null);
    assert.equal(decisions.clips[0].decision, 'pending');
    assert.equal(decisions.clips[1].decision, 'keep');
    assert.equal(decisions.clips[1].start_ms, decisions.clips[1].initial_start_ms + 100);

    // Multiple picks are staged before consent and use separate TUS sessions.
    const batch = ['PXL_20261128_074945585.mp4', 'PXL_20261202_091100000.mp4'].map(name => ({
      name, mimeType: 'video/mp4', buffer: fs.readFileSync(media),
    }));
    await page.locator('#videoInput').setInputFiles(batch);
    assert.equal(await page.locator('#uploadSelection li').count(), 2);
    assert.equal((await (await context.request.get(`${url}/api/uploads`)).json()).uploads.length, 0);
    await page.locator('#uploadButton').click();
    await page.getByText('2 支影片已排入剪輯', {exact: true}).waitFor({timeout: 20_000});
    await page.waitForFunction(() => document.querySelectorAll('#jobList .job.completed').length === 3, null, {timeout: 20_000});
    const batchJobs = (await (await context.request.get(`${url}/api/jobs?scope=mine`)).json()).jobs;
    assert.equal(new Set(batchJobs.map(job => job.upload_id)).size, 3);

    const recordingGroups = page.locator('#jobList .recording-group');
    assert.deepEqual(await recordingGroups.evaluateAll(groups => groups.map(group => group.dataset.recordingDay)),
      ['2026-12-02', '2026-11-28', '']);
    assert.match(await recordingGroups.first().locator('h4').innerText(), /2026年12月2日/);
    assert.equal(await recordingGroups.last().locator('h4').innerText(), '錄影日期未知');
    assert.deepEqual(await page.locator('#jobList .job-title strong').allTextContents(),
      ['2026/12/02 09:11:00', '2026/11/28 07:49:45', 'sample']);
    await recordingGroups.first().locator('.job-title').scrollIntoViewIfNeeded();
    await recordingGroups.first().locator('.job-thumbnail[data-ready="true"]').waitFor();
    for (const group of await recordingGroups.all()) {
      assert.equal(await group.locator('.result-panel').count(), 1);
      assert.equal(await group.locator('.candidate-review').count(), 1);
    }
    await page.screenshot({path: path.join(dir, 'recording-groups-desktop.png'), fullPage: true});

    // Desktop archival UX consumes the new backend contract using controlled archive statuses.
    let archiveStatus = 'failed';
    let phaseOverride;
    const archivedJob = batchJobs.find(job => job.upload_id === originalUploadId);
    const archivedJobCard = page.locator('#jobList article[data-job-id="' + archivedJob.id + '"]');
    await page.route('**/api/jobs?**', async route => {
      const response = await route.fetch();
      const payload = await response.json();
      for (const job of payload.jobs) {
        if (job.id !== archivedJob.id) continue;
        job.drive_archive = {
          status: archiveStatus, attempts: 1,
          ...(archiveStatus === 'failed' && {error: 'Fixture Drive request failed'}),
          ...(archiveStatus === 'archived' && {
            filename: 'original [fixture].mp4',
            web_view_link: 'https://drive.google.com/file/d/fixture_184/view',
          }),
        };
        if (phaseOverride) Object.assign(job, phaseOverride);
      }
      await route.fulfill({response, json: payload});
    });
    await page.route('**/api/uploads/*/drive-archive/retry', route => {
      assert.equal(new URL(route.request().url()).pathname, `${prefix}/api/uploads/${originalUploadId}/drive-archive/retry`);
      assert.equal(route.request().method(), 'POST');
      archiveStatus = 'queued';
      return route.fulfill({status: 202, json: {status: 'queued'}});
    });
    await page.locator('#refreshButton').click();
    await archivedJobCard.locator('[data-retry-drive-archive]').waitFor();
    assert.equal(await archivedJobCard.locator('.job-archive-error').innerText(), 'Fixture Drive request failed');
    assert.equal(await archivedJobCard.locator('.job-archive-receipt').count(), 0);
    await page.locator('[data-filter="failed"]').click();
    assert.equal(await archivedJobCard.isVisible(), true);
    await page.screenshot({path: path.join(dir, 'archive-error-desktop.png')});
    await page.locator('[data-filter="all"]').click();
    await archivedJobCard.locator('[data-retry-drive-archive]').click();
    await archivedJobCard.locator('.job-archive[data-state="queued"]').waitFor();
    const stage = archivedJobCard.locator('.job-workflow [aria-current="step"]');
    for (const [status, step, label] of [
      ['queued', 'queued', '排程'],
      ['processing', 'exporting-point-1', '剪輯'],
      ['processing', 'editing-point-reel', '產生預覽'],
    ]) {
      phaseOverride = {status, stage: step, result: null};
      await page.locator('#refreshButton').click();
      await stage.getByText(label, {exact: true}).waitFor();
    }
    phaseOverride = null;
    archiveStatus = 'archiving';
    await page.locator('#refreshButton').click();
    await archivedJobCard.locator('.status').getByText('Google Drive 歸檔中', {exact: true}).waitFor();
    assert.equal(await archivedJobCard.locator('.job-archive-receipt').count(), 0);
    await page.locator('[data-filter="active"]').click();
    assert.equal(await archivedJobCard.isVisible(), true);
    await page.screenshot({path: path.join(dir, 'archive-progress-desktop.png')});
    await page.locator('[data-filter="ready"]').click();
    assert.equal(await archivedJobCard.isVisible(), false);
    await page.locator('[data-filter="all"]').click();
    await archivedJobCard.locator('.result-panel > summary').click();
    const preview = await archivedJobCard.locator('.result-panel video').elementHandle();
    archiveStatus = 'archived';
    await page.locator('#refreshButton').click();
    await stage.getByText('完成', {exact: true}).waitFor();
    assert.equal(await preview.evaluate(video => video.isConnected), true);
    await page.locator('[data-filter="ready"]').click();
    assert.equal(await archivedJobCard.isVisible(), true);
    await page.locator('[data-filter="all"]').click();
    const receipt = archivedJobCard.locator('.job-archive-receipt');
    assert.match(await receipt.innerText(), /original \[fixture\]\.mp4/);
    assert.equal(await receipt.locator('a').getAttribute('href'), 'https://drive.google.com/file/d/fixture_184/view');
    await archivedJobCard.locator('.result-panel > summary').click();
    await page.screenshot({path: path.join(dir, 'archive-receipt-desktop.png')});
    await page.unroute('**/api/jobs?**');
    await page.unroute('**/api/uploads/*/drive-archive/retry');

    // Real Drive API and pipeline handoff, with an explicitly synthetic downloader.
    await page.locator('#openDriveButton').click();
    assert.equal(await page.evaluate(() => document.activeElement.id), 'driveUrl');
    await page.locator('#driveUrl').fill('https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/view');
    await page.locator('#driveButton').click();
    await page.waitForFunction(() => document.querySelectorAll('#jobList .job.completed').length === 4, null, {timeout: 20000});
    await page.locator('[data-filter="active"]').click();
    assert.equal(await page.locator('#filterEmpty').isVisible(), true);
    await page.locator('[data-filter="all"]').click();
    await page.locator('#addVideoButton').click();
    assert(await page.locator('.jobs-card').evaluate(card => card.clientWidth > 1000));
    await page.screenshot({path: path.join(dir, 'desktop.png'), fullPage: true});

    await page.locator('[data-view="admin"]').click();
    await page.locator('#adminPanel').waitFor({state: 'visible'});
    await page.locator('#newUsername').fill('viewer');
    await page.locator('#newDisplayName').fill('Browser Viewer');
    await page.locator('#newPassword').fill('browser-test-password');
    await page.locator('#createUserButton').click();
    await page.locator('#adminUserList').getByText('Browser Viewer').waitFor();
    await page.locator('[data-view="annotations"]').click();
    await page.locator('#annotationDevBlock').waitFor({state: 'visible'});
    await page.locator('.open-annotation-workspace').first().click();
    await page.locator('#annotationWorkspace').waitFor({state: 'visible'});
    await page.locator('#annotationWorkspaceClose').click();
    await page.locator('[data-view="library"]').click();

    // Offline, server failure, malformed health payload and delayed request recovery.
    await context.setOffline(true);
    await page.waitForFunction(() => document.querySelector('#serviceStatus').dataset.state === 'offline');
    assert.equal(await page.locator('#activityNotice').isVisible(), true);
    await context.setOffline(false);
    await page.waitForFunction(() => document.querySelector('#serviceStatus').dataset.state === 'online');
    await page.route('**/api/health', route => route.fulfill({status: 503, body: 'unavailable'}));
    await page.waitForFunction(() => document.querySelector('#serviceStatus').dataset.state === 'unavailable', {timeout: 15000});
    await page.unroute('**/api/health');
    await page.route('**/api/health', route => route.fulfill({status: 200, contentType: 'text/html', body: '<html>proxy error</html>'}));
    await new Promise(resolve => setTimeout(resolve, 5500));
    assert.equal(await page.locator('#serviceStatus').getAttribute('data-state'), 'unavailable');
    await page.unroute('**/api/health');
    await page.waitForFunction(() => document.querySelector('#serviceStatus').dataset.state === 'online', {timeout: 15000});
    await page.route('**/api/health', async route => {
      await new Promise(resolve => setTimeout(resolve, 7500));
      await route.fulfill({status: 200, contentType: 'application/json', body: '{"status":"ok"}'}).catch(() => {});
    });
    await page.waitForFunction(() => document.querySelector('#serviceStatus').dataset.state === 'unavailable', null, {timeout: 15000});
    await page.unroute('**/api/health');
    await page.waitForFunction(() => document.querySelector('#serviceStatus').dataset.state === 'online', null, {timeout: 15000});
    await page.route('**/api/jobs?**', route => route.fulfill({status: 503, body: 'unavailable'}));
    await page.locator('#refreshButton').click();
    await page.waitForFunction(() => !document.querySelector('#activityNotice').hidden);
    assert.equal(await page.locator('#jobList .job').count(), 4);
    await page.unroute('**/api/jobs?**');
    await page.waitForFunction(() => document.querySelector('#activityNotice').hidden);

    const mobileContext = await browser.newContext({
      locale: 'zh-TW', viewport: {width: 390, height: 844}, isMobile: true, hasTouch: true,
      storageState: await context.storageState(),
    });
    await page.close();
    page = await mobileContext.newPage();
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(`${url}/`);
    await page.locator('#appShell').waitFor({state: 'visible'});
    await page.locator('#jobList .job-title').first().scrollIntoViewIfNeeded();
    await page.locator('#jobList .job-thumbnail[data-ready="true"]').first().waitFor();
    await page.evaluate(() => scrollTo(0, 0));
    assert.equal(await page.locator('#serviceStatus').isVisible(), true);
    assert.equal(await page.locator('[data-view="annotations"]').isVisible(), false);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.screenshot({path: path.join(dir, 'mobile.png'), fullPage: true});
    await page.locator('#guideButton').click();
    assert.equal(await page.locator('#quickGuide').getAttribute('open'), '');
    await page.locator('#quickGuide > summary').click();
    await page.locator('#languageToggle').click();
    assert.equal(await page.locator('.workspace-heading h1').innerText(), 'My videos');
    await page.locator('#languageToggle').click();
    await page.locator('#logoutButton').click();
    await page.locator('#loginUsername').fill('viewer');
    await page.locator('#loginPassword').fill('browser-test-password');
    await page.locator('#loginButton').click();
    await page.locator('#appShell').waitFor({state: 'visible'});
    assert.equal(await page.locator('#jobList .job').count(), 0);
    assert.equal(await page.locator('[data-view="admin"]').isVisible(), false);
    assert.equal(await page.locator('#addFootage').isVisible(), false);
    await page.setViewportSize({width: 320, height: 740});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({result: 'PASS', artifacts: dir, checks: ['desktop/mobile', 'prefixed Android feed', 'batch intake', 'candidate windows and preview', 'capture date groups and friendly source names', 'full workflow and Drive archive fixture', 'resume after reload', 'playback/download', 'Drive fixture', 'admin/annotations', 'offline/503/malformed health', 'stale progress/recovery', 'language', 'account isolation']}));
    await context.close();
    await mobileContext.close();
  } finally {
    await browser.close();
    if (server) server.kill();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
