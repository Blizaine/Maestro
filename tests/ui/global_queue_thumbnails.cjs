// Queue cards use available image previews without fetching video previews.
// Run: node tests/ui/global_queue_thumbnails.cjs
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const esbuild = require(path.join(root, 'ui/node_modules/esbuild'));
const playwright = require(process.env.MAESTRO_PLAYWRIGHT || 'playwright');

(async () => {
  const bundle = await esbuild.build({
    stdin: { contents: `
      import React from 'react';
      import { createRoot } from 'react-dom/client';
      import { useStore } from './src/stores/useStore';
      import { GlobalQueuePopover } from './src/components/GlobalQueuePopover';
      window.store = useStore;
      window.mountQueue = () => {
        const node = document.createElement('div');
        document.body.appendChild(node);
        createRoot(node).render(<GlobalQueuePopover/>);
      };
    `, resolveDir: path.join(root, 'ui'), loader: 'tsx' },
    bundle: true, write: false, jsx: 'automatic', logLevel: 'silent',
  });
  const browser = await playwright.chromium.launch({headless: true,
    ...(process.env.MAESTRO_CHROME || process.platform === 'win32'
      ? {executablePath: process.env.MAESTRO_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe'} : {})});
  try {
    const page = await browser.newPage();
    const previewRequests = [];
    page.on('request', request => {
      const pathname = new URL(request.url()).pathname;
      if (pathname.startsWith('/api/v1/jobs/')) previewRequests.push(pathname);
    });
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.pathname === '/api/v1/director/queue') {
        return route.fulfill({json: {version: 1, paused: false, running: false, entries: []}});
      }
      if (url.pathname === '/api/v1/jobs/image-job/preview/1') {
        return route.fulfill({status: 200, contentType: 'image/svg+xml',
          body: '<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"></svg>'});
      }
      if (url.pathname.startsWith('/api/')) return route.fulfill({json: {}});
      return route.fulfill({contentType: 'text/html', body: '<div id="root"></div>'});
    });

    await page.goto('http://queue-thumbnails.test');
    await page.addScriptTag({content: bundle.outputFiles[0].text});
    await page.evaluate(() => {
      const job = (id, status, prompt, preview = null) => ({
        id, status, progress: 0, step: 0, totalSteps: 0, phase: '', message: status,
        outputFiles: [], error: null, generationDetails: {params: {prompt}}, preview,
      });
      window.store.setState({jobs: [
        job('image-job', 'running', 'A visible generated image', {
          url: '/api/v1/jobs/image-job/preview/1', kind: 'image', revision: 1,
          mode: 'rgb', window: 1, total_windows: 1, clip: 1, total_clips: 1,
        }),
        job('video-job', 'running', 'Video preview without a poster', {
          url: '/api/v1/jobs/video-job/preview/1', kind: 'video', revision: 1,
          mode: 'tiny_vae_video', window: 1, total_windows: 1, clip: 1, total_clips: 1,
        }),
        job('held-job', 'held', 'Held item with prompt only'),
      ]});
      window.mountQueue();
    });

    await page.getByRole('button', {name: /^Generation queue,/}).click();
    const queue = page.getByRole('dialog', {name: 'Generation queue', exact: true});
    await queue.getByText('A visible generated image', {exact: true}).waitFor();
    await queue.getByText('Held item with prompt only', {exact: true}).waitFor();
    const image = queue.locator('img[loading="lazy"]');
    await image.waitFor();
    await page.waitForFunction(() => {
      const preview = document.querySelector('img[loading="lazy"]');
      return preview instanceof HTMLImageElement && preview.complete && preview.naturalWidth > 0;
    });
    assert.equal(await image.getAttribute('src'), '/api/v1/jobs/image-job/preview/1');
    assert.equal(await queue.locator('video').count(), 0, 'Video previews are not auto-loaded in the queue');
    assert.deepEqual(previewRequests, ['/api/v1/jobs/image-job/preview/1'],
      'Only the available image preview is fetched; unsupported video and absent held previews are skipped');
    console.log('Queue thumbnails stay lazy and skip video or missing previews');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
