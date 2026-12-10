// Studio Image Edit and Ideogram 4.6 layout, exercised in the real App with
// synthetic uploads and intercepted API requests. No user data or GPU jobs.
// Build the UI first, then run this test with MAESTRO_PLAYWRIGHT set to the Playwright module path.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const { createRequire } = require('node:module')
const zlib = require('node:zlib')
const root = path.resolve(__dirname, '../..')
const ui = path.join(root, 'ui')
const requireFromUi = createRequire(path.join(ui, 'package.json'))
const esbuild = requireFromUi('esbuild')
const { chromium } = require(process.env.MAESTRO_PLAYWRIGHT || 'playwright')

const MODEL_TYPE = 'ideogram46_dev_fp8'
const SOURCE_SIZE = { width: 320, height: 200 }
const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, index) => {
  let value = index
  for (let bit = 0; bit < 8; bit++) value = (value & 1) ? (0xedb88320 ^ (value >>> 1)) : (value >>> 1)
  return value >>> 0
})

function crc32(buffer) {
  let value = 0xffffffff
  for (const byte of buffer) value = CRC_TABLE[(value ^ byte) & 0xff] ^ (value >>> 8)
  return (value ^ 0xffffffff) >>> 0
}

function pngChunk(type, data) {
  const name = Buffer.from(type)
  const chunk = Buffer.alloc(12 + data.length)
  chunk.writeUInt32BE(data.length, 0)
  name.copy(chunk, 4)
  data.copy(chunk, 8)
  chunk.writeUInt32BE(crc32(Buffer.concat([name, data])), 8 + data.length)
  return chunk
}

function solidPng(width, height, color, covers = () => true) {
  const rows = Buffer.alloc((width * 4 + 1) * height)
  for (let y = 0; y < height; y++) {
    const row = y * (width * 4 + 1)
    rows[row] = 0
    for (let x = 0; x < width; x++) {
      const pixel = row + 1 + x * 4
      rows[pixel] = color[0]
      rows[pixel + 1] = color[1]
      rows[pixel + 2] = color[2]
      rows[pixel + 3] = covers(x, y) ? 255 : 0
    }
  }
  const header = Buffer.alloc(13)
  header.writeUInt32BE(width, 0)
  header.writeUInt32BE(height, 4)
  header[8] = 8
  header[9] = 6
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk('IHDR', header),
    pngChunk('IDAT', zlib.deflateSync(rows)),
    pngChunk('IEND', Buffer.alloc(0)),
  ])
}

const imageFixtures = new Map([
  ['source.png', solidPng(SOURCE_SIZE.width, SOURCE_SIZE.height, [40, 100, 190])],
  ['gallery-square-source.png', solidPng(512, 512, [40, 100, 190])],
  ['product.png', solidPng(80, 80, [210, 70, 60])],
  ['style.png', solidPng(96, 64, [70, 170, 110])],
  ['ideogram-edit-result.png', solidPng(SOURCE_SIZE.width, SOURCE_SIZE.height, [190, 130, 40])],
  ['ideogram-hand-result.png', solidPng(SOURCE_SIZE.width, SOURCE_SIZE.height, [90, 160, 110])],
  ['ideogram-queued-result.png', solidPng(SOURCE_SIZE.width, SOURCE_SIZE.height, [90, 110, 160])],
])

const selectionWidth = 80
const selectionHeight = 50
const outerMask = solidPng(selectionWidth, selectionHeight, [255, 255, 255], (x, y) => x >= 8 && x < 64 && y >= 4 && y < 43)
const innerMask = solidPng(selectionWidth, selectionHeight, [255, 255, 255], (x, y) => x >= 24 && x < 43 && y >= 13 && y < 32)
const refinedMask = solidPng(selectionWidth, selectionHeight, [255, 255, 255], (x, y) => x >= 20 && x < 46 && y >= 14 && y < 31)
const squareOuterMask = solidPng(selectionWidth, selectionWidth, [255, 255, 255], (x, y) => x >= 8 && x < 64 && y >= 6 && y < 68)
const squareInnerMask = solidPng(selectionWidth, selectionWidth, [255, 255, 255], (x, y) => x >= 24 && x < 43 && y >= 20 && y < 52)
const squareRefinedMask = solidPng(selectionWidth, selectionWidth, [255, 255, 255], (x, y) => x >= 20 && x < 46 && y >= 22 && y < 50)
function regionMask(height, bounds) {
  const [left, right, top, bottom] = bounds
  return solidPng(selectionWidth, height, [255, 255, 255], (x, y) => (
    x >= Math.floor(left * selectionWidth) && x < Math.ceil(right * selectionWidth)
    && y >= Math.floor(top * height) && y < Math.ceil(bottom * height)
  ))
}
function disjointObjectMasks(height) {
  return {
    left: regionMask(height, [0.06, 0.24, 0.32, 0.70]),
    right: regionMask(height, [0.72, 0.93, 0.32, 0.70]),
    rightAlternate: regionMask(height, [0.66, 0.98, 0.27, 0.75]),
    rightIncluded: regionMask(height, [0.66, 0.99, 0.27, 0.75]),
    rightExcluded: regionMask(height, [0.72, 0.93, 0.32, 0.70]),
  }
}
const rectangularObjectMasks = disjointObjectMasks(selectionHeight)
const squareObjectMasks = disjointObjectMasks(selectionWidth)
function nestedJeansMasks(height) {
  return {
    person: regionMask(height, [0.22, 0.78, 0.18, 0.84]),
    jeansAndShoe: regionMask(height, [0.31, 0.69, 0.34, 0.80]),
    jeans: regionMask(height, [0.32, 0.62, 0.34, 0.75]),
  }
}
const rectangularJeansMasks = nestedJeansMasks(selectionHeight)
const squareJeansMasks = nestedJeansMasks(selectionWidth)

function uploadedFile(request) {
  const contentType = request.headers()['content-type'] || ''
  const boundary = /boundary=(?:"([^"]+)"|([^;]+))/i.exec(contentType)?.slice(1).find(Boolean)
  assert.ok(boundary, 'The image upload uses a multipart boundary.')
  const body = request.postDataBuffer()
  assert.ok(body, 'The image upload contains a multipart body.')
  const filenameMarker = Buffer.from('filename="')
  const filenameStart = body.indexOf(filenameMarker)
  assert.ok(filenameStart >= 0, 'The multipart body includes a file name.')
  const filenameEnd = body.indexOf(Buffer.from('"'), filenameStart + filenameMarker.length)
  const name = body.toString('utf8', filenameStart + filenameMarker.length, filenameEnd)
  const dataStart = body.indexOf(Buffer.from('\r\n\r\n'), filenameEnd) + 4
  const dataEnd = body.indexOf(Buffer.from(`\r\n--${boundary}`), dataStart)
  assert.ok(dataStart >= 4 && dataEnd > dataStart, 'The multipart body includes file bytes.')
  return { name, bytes: body.subarray(dataStart, dataEnd) }
}

function stylesheetFrom(distDir) {
  const indexPath = path.join(distDir, 'index.html')
  if (fs.existsSync(indexPath)) {
    const html = fs.readFileSync(indexPath, 'utf8')
    for (const [, href] of html.matchAll(/<link\b[^>]*href=["']([^"']+\.css(?:\?[^"']*)?)["']/gi)) {
      const clean = href.split('?')[0].replace(/^\//, '')
      const candidate = path.join(distDir, clean)
      if (fs.existsSync(candidate)) return fs.readFileSync(candidate, 'utf8')
    }
  }
  const assets = path.join(distDir, 'assets')
  const cssPath = fs.readdirSync(assets).find(name => name.endsWith('.css'))
  assert.ok(cssPath, `A built UI stylesheet exists under ${assets}.`)
  return fs.readFileSync(path.join(assets, cssPath), 'utf8')
}

async function buildApp() {
  const extensions = ['.tsx', '.ts', '.jsx', '.js', '.mjs', '.cjs', '.json', '.svg']
  const resolveFile = candidate => {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return fs.realpathSync(candidate)
    for (const extension of extensions) {
      const withExtension = candidate + extension
      if (fs.existsSync(withExtension) && fs.statSync(withExtension).isFile()) return fs.realpathSync(withExtension)
      const indexFile = path.join(candidate, `index${extension}`)
      if (fs.existsSync(indexFile) && fs.statSync(indexFile).isFile()) return fs.realpathSync(indexFile)
    }
    return null
  }
  const resolver = {
    name: 'ideogram46-test-workspace-resolver',
    setup(build) {
      build.onResolve({ filter: /.*/ }, args => {
        if (args.path.startsWith('node:')) return { path: args.path, external: true }
        if (args.path.startsWith('.') || path.isAbsolute(args.path)) {
          const resolved = resolveFile(path.resolve(args.resolveDir, args.path))
          return resolved
            ? { path: resolved, namespace: 'workspace-fs' }
            : { errors: [{ text: `Unable to resolve ${args.path} from ${args.resolveDir}` }] }
        }
        return {
          path: fs.realpathSync(requireFromUi.resolve(args.path, { paths: [args.resolveDir, ui] })),
          namespace: 'workspace-fs',
        }
      })
      build.onLoad({ filter: /.*/, namespace: 'workspace-fs' }, args => {
        const extension = path.extname(args.path)
        if (extension === '.css') return { contents: '', loader: 'js', resolveDir: path.dirname(args.path) }
        const loader = extension === '.tsx' ? 'tsx' : extension === '.ts' ? 'ts'
          : extension === '.jsx' ? 'jsx' : extension === '.json' ? 'json'
            : extension === '.svg' ? 'file' : 'js'
        return { contents: fs.readFileSync(args.path, 'utf8'), loader, resolveDir: path.dirname(args.path) }
      })
    },
  }
  const result = await esbuild.build({
    stdin: {
      contents: `
        import React from 'react';
        import { createRoot } from 'react-dom/client';
        import App from './src/App';
        import { useStore } from './src/stores/useStore';
        import { useStudioImageEdit } from './src/stores/useStudioImageEdit';
        window.store = useStore;
        window.imageEditStore = useStudioImageEdit;
        window.setup = () => {
          const idle = async () => {};
          const idleModelLoad = async () => useStore.setState({ modelsLoaded: true, modelsLoading: false, modelsLoadError: null });
          const model = {
            model_type: 'ideogram46_dev_fp8', name: 'Ideogram 4.6 Dev FP8', family: 'ideogram46',
            architecture: 'ideogram46', is_downloaded: false, supports_image_edit_workspace: true,
            is_i2v: false, is_t2v: true, guidance_max_phases: 1, fps: 24,
          };
          useStore.setState(state => ({
            loadModels: idleModelLoad, loadOutputs: idle, loadWorkspaces: idle, loadSystemConfig: idle,
            loadServicesConfig: idle, loadLlmStatus: idle, loadLlmModels: idle, loadPipelineList: idle,
            loadPresets: idle, loadLoras: idle, loadDirectorQueue: idle,
            reconnectJobs: idle, loadSystemStats: idle, loadSystemDetect: idle,
            models: [model], families: [{ id: 'ideogram46', label: 'Ideogram 4.6', order: 29 }],
            modelsLoaded: true, modelsLoading: false, modelsLoadError: null,
            enabledModels: new Set(['ideogram46_dev_fp8']),
            modelVisibilityOverrides: {
              'image:generate': { ideogram46_dev_fp8: true },
              'image:image_edit': { ideogram46_dev_fp8: true },
            },
            modelOptions: {
              model_type: 'ideogram46_dev_fp8', family: 'ideogram46', architecture: 'ideogram46',
              max_image_refs: 4, supports_image_edit_workspace: true,
            },
            servicesConfig: {}, generationMode: 'image', studioImageWorkflow: 'generate',
            selectedModelPerMode: { image: 'ideogram46_dev_fp8' },
            sidebarMode: 'studio', sidebarOpen: true, settingsOpen: false,
            galleryInitializing: false, outputs: [], outputsTotal: 0, outputsLoading: false,
            jobs: [], pipelineId: null, pipelineStatus: null, directorQueue: null,
            imageRefs: [], availableLoras: [], lorasLoading: false,
            activeWorkspace: 'Fixture',
            workspaces: [{ name: 'Fixture', path: '/fixture', is_active: true }],
            params: {
              ...state.params, model_type: 'ideogram46_dev_fp8', prompt: 'A small red kite above a quiet beach.',
              resolution: '1024x1024', image_mode: 0, video_prompt_type: '', image_prompt_type: '',
              image_refs: [], image_start: undefined, image_end: undefined, image_guide: undefined,
              image_mask: undefined, custom_settings: {},
            },
          }));
          createRoot(document.getElementById('root')).render(<App />);
        };
      `,
      resolveDir: ui,
      loader: 'tsx',
    },
    bundle: true,
    write: false,
    format: 'iife',
    target: 'es2022',
    jsx: 'automatic',
    define: { 'process.env.NODE_ENV': '"development"' },
    logLevel: 'silent',
    plugins: [resolver],
  })
  return result.outputFiles[0].text
}

async function openApp(browser, bundle, css, viewport, touch = false) {
  const context = await browser.newContext({
    viewport,
    deviceScaleFactor: touch ? 2 : 1,
    hasTouch: touch,
    isMobile: touch,
    ...(touch ? { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 Version/26.0 Mobile/15E148 Safari/604.1' } : {}),
  })
  const page = await context.newPage()
  page.setDefaultTimeout(10000)
  const errors = []
  const fixture = { uploads: [], masks: [], submissions: [], selections: [] }
  page.on('pageerror', error => errors.push(error.stack || error.message))
  page.on('console', message => { if (message.type() === 'error') errors.push(`console: ${message.text()}`) })
  await page.addInitScript(() => {
    localStorage.setItem('maestro_welcome_seen_v1', '1')
  })
  await page.route('**/*', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const method = request.method()
    const json = value => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(value) })
    if (url.pathname === '/' || url.pathname === '/index.html') {
      return route.fulfill({ contentType: 'text/html', body: '<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1" /></head><body><div id="root"></div></body></html>' })
    }
    if (url.pathname === '/api/v1/upload' && method === 'POST') {
      const file = uploadedFile(request)
      fixture.uploads.push(file)
      if (file.name === 'image-edit-mask.png') fixture.masks.push(file.bytes)
      return json({ filename: file.name, path: `/fixture/${file.name}`, url: `/api/v1/uploads/${encodeURIComponent(file.name)}` })
    }
    if (url.pathname === '/api/v1/image-edit/segment' && method === 'POST') {
      const input = request.postDataJSON()
      fixture.selections.push(input)
      if (input.mode === 'point') await new Promise(resolve => setTimeout(resolve, 500))
      const squareSource = input.source_url.includes('gallery-square-source.png')
      const masksForSource = squareSource
        ? { outer: squareOuterMask, inner: squareInnerMask, refined: squareRefinedMask }
        : { outer: outerMask, inner: innerMask, refined: refinedMask }
      const objectMasks = squareSource ? squareObjectMasks : rectangularObjectMasks
      const clothingMasks = squareSource ? squareJeansMasks : rectangularJeansMasks
      const firstPointX = input.points[0]?.x ?? 0.5
      const rightObject = firstPointX > 0.62
      const leftObject = firstPointX < 0.32
      const nestedDetail = input.mode === 'point' && input.points.length === 1
        && firstPointX > 0.38 && firstPointX < 0.48
      const responseCandidates = input.mode === 'discover'
        ? [{ mask: masksForSource.outer, score: 0.96, area: 0.55 }]
        : leftObject
          ? [{ mask: objectMasks.left, score: 0.96, area: 0.11 }]
          : rightObject && input.points.length === 1
            ? [
              { mask: objectMasks.right, score: 0.96, area: 0.11 },
              { mask: objectMasks.rightAlternate, score: 0.92, area: 0.55 },
            ]
            : rightObject && input.points.at(-1)?.label === 0
              ? [{ mask: objectMasks.rightExcluded, score: 0.96, area: 0.11 }]
              : rightObject
                ? [{ mask: objectMasks.rightIncluded, score: 0.96, area: 0.11 }]
                : nestedDetail
                  ? [
                    { mask: clothingMasks.person, score: 0.919, area: 0.146 },
                    { mask: clothingMasks.jeansAndShoe, score: 0.461, area: 0.060 },
                    { mask: clothingMasks.jeans, score: 0.441, area: 0.055 },
                  ]
                  : input.points.length === 1
                    ? [
                      { mask: masksForSource.inner, score: 0.96, area: 0.11 },
                      { mask: masksForSource.outer, score: 0.92, area: 0.55 },
                    ]
                    : [{ mask: masksForSource.refined, score: 0.96, area: 0.11 }]
      const masks = responseCandidates.map(({ mask, score, area }) => ({
        png: mask.toString('base64'), score, area,
      }))
      return json({ width: selectionWidth, height: squareSource ? selectionWidth : selectionHeight, masks })
    }
    if (url.pathname === '/api/v1/generate' && method === 'POST') {
      const payload = request.postDataJSON()
      fixture.submissions.push(payload)
      const id = `ideogram-test-${fixture.submissions.length}`
      return json({ job_id: id, status: payload._queue_mode === 'held' ? 'held' : 'queued' })
    }
    if (url.pathname.startsWith('/api/v1/status/')) {
      const jobId = decodeURIComponent(url.pathname.slice('/api/v1/status/'.length))
      const outputs = {
        'ideogram-test-2': ['ideogram-edit-result.png'],
        'ideogram-test-3': ['ideogram-hand-result.png'],
      }[jobId]
      return json(outputs
        ? { job_id: jobId, status: 'completed', progress: 100, step: 4, total_steps: 4, phase: 'Complete', message: 'Complete', output_files: outputs }
        : { job_id: jobId, status: 'held', progress: 0, step: 0, total_steps: 4, phase: 'Waiting in queue', message: 'Waiting in queue', output_files: [] })
    }
    if (url.pathname === '/api/v1/downloads/active') return json({ downloads: [] })
    if (url.pathname.startsWith('/api/v1/uploads/') || url.pathname.startsWith('/api/v1/file/')) {
      const filename = decodeURIComponent(url.pathname.split('/').pop() || '')
      const bytes = imageFixtures.get(filename) || imageFixtures.get('source.png')
      return route.fulfill({ contentType: 'image/png', body: bytes })
    }
    if (url.pathname.startsWith('/api/')) return json({ jobs: [], outputs: [], models: [], workspaces: [], items: [], downloads: [], loras: [], presets: [], total: 0 })
    return route.fulfill({ status: 204, body: '' })
  })
  await page.goto('http://ideogram46.test')
  await page.addStyleTag({ content: css })
  await page.addScriptTag({ content: bundle })
  await page.evaluate(() => window.setup())
  return { page, context, errors, fixture }
}

async function useEditWorkflow(page) {
  await page.locator('button[title="Create from text or edit supplied images"]').click()
  await page.getByRole('button', { name: /Refine an image and compare versions/ }).click()
  await page.waitForFunction(() => window.store.getState().studioImageWorkflow === 'image_edit')
  await page.getByRole('region', { name: 'Image Edit inputs' }).waitFor()
  await page.getByTestId('gallery-feed').waitFor()
  assert.equal(await page.getByRole('region', { name: 'Image editing canvas' }).isVisible(), false)
}

async function testImageEdit(browser, bundle, css) {
  const { page, context, errors, fixture } = await openApp(browser, bundle, css, { width: 1280, height: 900 })
  try {
    await useEditWorkflow(page)
    await page.getByRole('link', { name: 'Grant access', exact: true }).waitFor()

    await page.getByLabel('Upload source image').setInputFiles({ name: 'source.png', mimeType: 'image/png', buffer: imageFixtures.get('source.png') })
    await page.waitForFunction(() => window.imageEditStore.getState().sessions.some(session => session.versions.some(asset => asset.label === 'source.png')))
    await page.getByRole('img', { name: /Mask drawing surface/ }).waitFor()
    await page.waitForFunction(({ width, height }) => {
      const canvas = document.querySelector('canvas[aria-label^="Mask drawing surface"]')
      return canvas?.width === width && canvas?.height === height
    }, SOURCE_SIZE)

    const referenceInput = page.getByLabel('Upload supporting image')
    await referenceInput.setInputFiles({ name: 'product.png', mimeType: 'image/png', buffer: imageFixtures.get('product.png') })
    await page.waitForFunction(() => window.imageEditStore.getState().sessions.find(session => session.id === window.imageEditStore.getState().sessionId)?.references.length === 1)
    await page.getByLabel('Image 2 reference role').selectOption('Product')
    await referenceInput.setInputFiles({ name: 'style.png', mimeType: 'image/png', buffer: imageFixtures.get('style.png') })
    await page.waitForFunction(() => window.imageEditStore.getState().sessions.find(session => session.id === window.imageEditStore.getState().sessionId)?.references.length === 2)
    await page.getByLabel('Image 3 reference role').selectOption('Style')
    const roles = await page.evaluate(() => window.imageEditStore.getState().sessions.find(session => session.id === window.imageEditStore.getState().sessionId)?.references.map(reference => [reference.label, reference.role]))
    assert.deepEqual(roles, [['product.png', 'Product'], ['style.png', 'Style']], 'Supporting image order and assigned roles are retained.')

    await page.getByRole('button', { name: 'Rectangle mask tool' }).click()
    const maskCanvas = page.getByRole('img', { name: /Mask drawing surface/ })
    const bounds = await maskCanvas.boundingBox()
    assert.ok(bounds && bounds.width > 0 && bounds.height > 0, 'The natural-size mask canvas is visible.')
    await page.mouse.move(bounds.x + bounds.width * 0.125, bounds.y + bounds.height * 0.15)
    await page.mouse.down()
    await page.mouse.move(bounds.x + bounds.width * 0.75, bounds.y + bounds.height * 0.8, { steps: 3 })
    await page.mouse.up()
    await page.waitForFunction(() => {
      const state = window.imageEditStore.getState()
      return state.mask instanceof File && state.maskPending === false
    })

    await page.getByRole('button', { name: 'Hide edit canvas' }).click()
    await page.getByTestId('gallery-feed').waitFor()
    assert.equal(await maskCanvas.isVisible(), false)
    const showCanvas = page.getByRole('button', { name: 'Show edit canvas' })
    assert.equal(await showCanvas.getAttribute('aria-expanded'), 'false')
    await showCanvas.click()
    await maskCanvas.waitFor()
    assert.ok(await maskCanvas.evaluate(canvas => canvas.getContext('2d').getImageData(100, 85, 1, 1).data[3] === 255),
      'A painted mask is preserved on the canvas after collapsing it.')

    const queueButton = page.getByRole('button', { name: 'Add current Studio settings to the queue' })
    const applyButton = page.getByRole('button', { name: 'Apply Edit', exact: true })
    await page.evaluate(() => window.imageEditStore.getState().setMaskPending(true))
    assert.equal(await queueButton.isDisabled(), true, 'Queue waits while mask encoding is pending.')
    assert.equal(await applyButton.isDisabled(), true, 'Apply Edit waits while mask encoding is pending.')
    await page.evaluate(() => window.imageEditStore.getState().setMaskPending(false))
    await page.waitForFunction(() => window.imageEditStore.getState().maskPending === false)
    await queueButton.click()
    await page.waitForFunction(() => window.store.getState().jobs.some(job => job.id === 'ideogram-test-1'))
    const queued = fixture.submissions[0]
    assert.ok(queued, 'The queue action sends one intercepted edit request.')
    assert.equal(queued._queue_mode, 'held')
    assert.equal(queued.generation_engine, 'native')
    assert.equal(queued.spatial_upsampling, '')
    assert.equal(queued.temporal_upsampling, '')
    assert.equal(queued.film_grain_intensity, 0)
    assert.deepEqual(queued.image_refs, ['/fixture/source.png', '/fixture/product.png', '/fixture/style.png'], 'The request numbers the source and references in upload order.')
    assert.equal(queued.video_prompt_type, 'I')
    assert.equal(queued.image_mask, '/fixture/image-edit-mask.png')
    assert.equal(queued.custom_settings.ideogram46_match_source, true)
    assert.equal(queued.custom_settings.ideogram46_snapback, true)
    assert.match(queued.prompt, /Image 1 is the base image\./)
    assert.match(queued.prompt, /Image 2 is the product reference\./)
    assert.match(queued.prompt, /Image 3 is the style reference\./)
    assert.deepEqual(queued._studio_image_edit.references.map(reference => [reference.label, reference.role]), roles)

    await applyButton.click()
    await page.waitForFunction(() => window.store.getState().jobs.some(job => job.id === 'ideogram-test-2')
      || window.imageEditStore.getState().sessions.some(session => session.versions.some(asset => asset.label === 'ideogram-edit-result.png')))
    assert.equal(fixture.submissions.length, 2)
    assert.equal(fixture.submissions[1]._queue_mode, 'now', 'Apply Edit submits immediately.')
    assert.equal(fixture.submissions[1].generation_engine, 'native')
    assert.equal(fixture.submissions[1].spatial_upsampling, '')
    assert.equal(fixture.submissions[1].temporal_upsampling, '')
    assert.equal(fixture.submissions[1].film_grain_intensity, 0)
    assert.deepEqual(fixture.submissions[1].image_refs, queued.image_refs)
    assert.equal(fixture.submissions[1].image_mask, queued.image_mask)

    const imageEditCanvas = page.getByRole('region', { name: 'Image editing canvas', exact: true })
    await page.waitForFunction(() => {
      const state = window.imageEditStore.getState()
      const session = state.sessions.find(item => item.id === state.sessionId)
      return session?.sourceId.includes('ideogram-edit-result.png')
    })
    const firstResultImage = imageEditCanvas.getByRole('img', { name: 'ideogram-edit-result.png', exact: true })
    await firstResultImage.waitFor()
    const firstHandoff = await page.evaluate(() => {
      const state = window.imageEditStore.getState()
      const session = state.sessions.find(item => item.id === state.sessionId)
      const source = session?.versions.find(asset => asset.id === session.sourceId)
      return { label: source?.label, mask: state.mask, lastJobId: session?.lastJobId }
    })
    assert.equal(firstHandoff.label, 'ideogram-edit-result.png', 'Apply Edit makes its completed output the active canvas source.')
    assert.equal(firstHandoff.mask, null, 'The submitted mask is cleared when the completed result becomes active.')
    assert.equal(firstHandoff.lastJobId, 'ideogram-test-2')
    assert.equal(await page.getByRole('button', { name: 'Use result as source' }).count(), 0,
      'The completed result is already active without a separate source handoff action.')
    assert.equal(await firstResultImage.count(), 1, 'The active canvas displays the completed result by file name.')
    const firstImmediateMask = Buffer.from(fixture.masks.at(-1))

    const imageEditToolbar = page.getByTestId('image-edit-toolbar')
    const compareButton = imageEditToolbar.getByRole('button', { name: 'Compare before and after', exact: true })
    assert.equal(await compareButton.count(), 1, 'Compare is a direct, visible image-edit toolbar action after a result.')
    assert.equal(await compareButton.isDisabled(), false)
    await compareButton.click()
    const comparison = page.getByRole('region', { name: 'Before and after image comparison', exact: true })
    await comparison.waitFor()
    await comparison.getByRole('img', { name: 'Before: source.png', exact: true }).waitFor()
    await comparison.getByRole('img', { name: 'After: ideogram-edit-result.png', exact: true }).waitFor()
    assert.equal(await compareButton.getAttribute('aria-pressed'), 'true')
    await page.getByRole('button', { name: 'Return to mask editing', exact: true }).click()
    await imageEditCanvas.waitFor()
    await firstResultImage.waitFor()
    assert.equal(await comparison.count(), 0, 'Returning from comparison restores the editable active result.')
    await page.waitForFunction(() => window.imageEditStore.getState().mask === null
      && !window.imageEditStore.getState().maskPending)
    assert.equal(await maskCanvas.evaluate(canvas => canvas.getContext('2d').getImageData(100, 85, 1, 1).data[3]), 0,
      'The previous source mask is absent from the new result canvas.')

    await page.getByRole('button', { name: 'Rectangle mask tool', exact: true }).click()
    const handMaskBounds = await maskCanvas.boundingBox()
    assert.ok(handMaskBounds && handMaskBounds.width > 0 && handMaskBounds.height > 0,
      'The first result is ready for the next edit mask.')
    await page.mouse.move(handMaskBounds.x + handMaskBounds.width * 0.72, handMaskBounds.y + handMaskBounds.height * 0.58)
    await page.mouse.down()
    await page.mouse.move(handMaskBounds.x + handMaskBounds.width * 0.93, handMaskBounds.y + handMaskBounds.height * 0.86, { steps: 3 })
    await page.mouse.up()
    await page.waitForFunction(() => window.imageEditStore.getState().mask instanceof File
      && !window.imageEditStore.getState().maskPending)
    await page.getByLabel('Generation prompt').fill('Adjust only the hand to rest naturally at the side.')
    const masksBeforeSecondEdit = fixture.masks.length
    await applyButton.click()
    await page.waitForFunction(() => {
      const state = window.imageEditStore.getState()
      const session = state.sessions.find(item => item.id === state.sessionId)
      return session?.sourceId.includes('ideogram-hand-result.png')
    })
    assert.equal(fixture.submissions.length, 3, 'The second immediate edit submits a new request.')
    const secondEdit = fixture.submissions[2]
    assert.equal(secondEdit._queue_mode, 'now')
    assert.equal(secondEdit._studio_image_edit.instruction, 'Adjust only the hand to rest naturally at the side.')
    assert.equal(secondEdit._studio_image_edit.source.label, 'ideogram-edit-result.png',
      'The second edit receipt identifies the first result as its source.')
    assert.match(secondEdit._studio_image_edit.source.id, /ideogram-edit-result\.png/)
    assert.equal(secondEdit._studio_image_edit.original.label, 'source.png')
    assert.deepEqual(secondEdit.image_refs, ['/fixture/ideogram-edit-result.png', '/fixture/product.png', '/fixture/style.png'],
      'The second request sends the first result as its base image, ahead of the supporting references.')
    assert.equal(secondEdit.image_mask, '/fixture/image-edit-mask.png')
    assert.equal(fixture.masks.length, masksBeforeSecondEdit + 1, 'The second edit uploads its newly drawn mask.')
    const secondMask = Buffer.from(fixture.masks.at(-1))
    assert.equal(firstImmediateMask.equals(secondMask), false, 'The hand-region mask bytes differ from the jacket-region mask.')

    const secondResultImage = imageEditCanvas.getByRole('img', { name: 'ideogram-hand-result.png', exact: true })
    await secondResultImage.waitFor()
    const secondHandoff = await page.evaluate(() => {
      const state = window.imageEditStore.getState()
      const session = state.sessions.find(item => item.id === state.sessionId)
      const source = session?.versions.find(asset => asset.id === session.sourceId)
      return { label: source?.label, parentId: source?.parentId, mask: state.mask }
    })
    assert.equal(secondHandoff.label, 'ideogram-hand-result.png', 'The second completed output becomes the active canvas source.')
    assert.match(secondHandoff.parentId, /ideogram-edit-result\.png/)
    assert.equal(secondHandoff.mask, null, 'The second submitted mask is cleared after completion.')

    await page.getByRole('button', { name: /Choose source\.png/ }).click()
    await page.waitForFunction(() => window.imageEditStore.getState().sessions.find(session => session.id === window.imageEditStore.getState().sessionId)?.sourceId.includes('source.png'))
    await page.getByRole('button', { name: /Choose ideogram-edit-result\.png/ }).click()
    await page.waitForFunction(() => window.imageEditStore.getState().sessions.find(session => session.id === window.imageEditStore.getState().sessionId)?.sourceId.includes('ideogram-edit-result.png'))
    await page.getByRole('button', { name: /Choose ideogram-hand-result\.png/ }).click()
    await page.waitForFunction(() => window.imageEditStore.getState().sessions.find(session => session.id === window.imageEditStore.getState().sessionId)?.sourceId.includes('ideogram-hand-result.png'))
    assert.equal(await page.getByRole('button', { name: /Choose source\.png/ }).count(), 1, 'The original source remains available in edit history.')
    assert.equal(await page.getByRole('button', { name: /Choose ideogram-edit-result\.png/ }).count(), 1, 'The first result remains available to branch another edit.')

    await secondResultImage.waitFor()

    assert.deepEqual(fixture.uploads.slice(0, 3).map(upload => upload.name), ['source.png', 'product.png', 'style.png'],
      'Source and supporting files are uploaded in the same order as the edit references.')
    assert.ok(fixture.masks.length >= 1, 'The generated mask is uploaded with the edit request.')
    const mask = await page.evaluate(async base64 => {
      const image = new Image()
      image.src = `data:image/png;base64,${base64}`
      await image.decode()
      const canvas = document.createElement('canvas')
      canvas.width = image.naturalWidth
      canvas.height = image.naturalHeight
      const context = canvas.getContext('2d', { willReadFrequently: true })
      context.drawImage(image, 0, 0)
      const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data
      let editable = 0, protectedPixels = 0, intermediate = 0, transparent = 0
      for (let index = 0; index < rgba.length; index += 4) {
        const [red, green, blue, alpha] = rgba.slice(index, index + 4)
        if (alpha !== 255) transparent++
        else if (red === 255 && green === 255 && blue === 255) editable++
        else if (red === 0 && green === 0 && blue === 0) protectedPixels++
        else intermediate++
      }
      return { width: image.naturalWidth, height: image.naturalHeight, editable, protectedPixels, intermediate, transparent }
    }, fixture.masks[0].toString('base64'))
    assert.deepEqual([mask.width, mask.height], [SOURCE_SIZE.width, SOURCE_SIZE.height], 'The uploaded PNG mask preserves exact natural source dimensions.')
    assert.ok(mask.editable > 0 && mask.protectedPixels > 0, 'The mask contains editable and protected pixels.')
    assert.equal(mask.intermediate, 0, 'The mask has binary black or white coverage.')
    assert.equal(mask.transparent, 0, 'The exported mask is opaque.')
    await page.evaluate(() => {
      const key = 'maestro-studio-image-edits'
      const saved = JSON.parse(localStorage.getItem(key))
      saved.sessionId = window.imageEditStore.getState().sessionId
      localStorage.setItem(key, JSON.stringify(saved))
    })
    await page.reload()
    await page.addStyleTag({ content: css })
    await page.addScriptTag({ content: bundle })
    await page.evaluate(() => window.setup())
    await useEditWorkflow(page)
    const editInputs = page.getByRole('region', { name: 'Image Edit inputs' })
    assert.equal(await editInputs.getByRole('button', { name: 'Show edit canvas', exact: true }).isDisabled(), true,
      'Refreshing clears the active source even when an older version saved its session ID.')
    assert.equal(await editInputs.getByRole('button', { name: 'Upload', exact: true }).isVisible(), true)
    assert.equal(await editInputs.getByText('Supporting images', { exact: true }).count(), 0)
    assert.equal(await page.getByRole('button', { name: 'Need source', exact: true }).isDisabled(), true,
      'A refreshed workspace requires an explicitly selected source.')
    assert.ok(await page.evaluate(() => window.imageEditStore.getState().pending['ideogram-test-1']),
      'A queued edit can still be reconciled after refreshing.')

    await page.getByLabel('Upload source image').setInputFiles({ name: 'source.png', mimeType: 'image/png', buffer: imageFixtures.get('source.png') })
    await page.getByRole('button', { name: /Choose ideogram-edit-result\.png/ }).waitFor()
    await page.getByRole('button', { name: /Choose ideogram-hand-result\.png/ }).waitFor()
    const activeReferenceRoles = await page.evaluate(() => {
      const state = window.imageEditStore.getState()
      return state.sessions.find(session => session.id === state.sessionId)?.references.map(reference => [reference.label, reference.role])
    })
    assert.deepEqual(activeReferenceRoles, roles, 'Reselecting the source reopens its existing edit history and references.')
    assert.equal(await page.evaluate(() => (
      'sessionId' in JSON.parse(localStorage.getItem('maestro-studio-image-edits'))
    )), false, 'Only edit history and pending jobs are persisted.')
    await page.getByRole('button', { name: /Choose ideogram-hand-result\.png/ }).click()
    await page.waitForFunction(() => window.imageEditStore.getState().sessions.find(session => session.id === window.imageEditStore.getState().sessionId)?.sourceId.includes('ideogram-hand-result.png'))
    const beforeQueuedFinish = await page.evaluate(() => {
      const state = window.imageEditStore.getState()
      return state.sessions.find(session => session.id === state.sessionId)?.sourceId
    })
    await page.evaluate(() => window.imageEditStore.getState().finish('ideogram-test-1', ['ideogram-queued-result.png']))
    const afterQueuedFinish = await page.evaluate(() => {
      const state = window.imageEditStore.getState()
      const session = state.sessions.find(item => item.id === state.sessionId)
      return {
        sourceId: session?.sourceId,
        queuedOutput: session?.versions.some(asset => asset.label === 'ideogram-queued-result.png'),
        pending: state.pending['ideogram-test-1'],
      }
    })
    assert.equal(afterQueuedFinish.sourceId, beforeQueuedFinish,
      'A held queue entry completing later does not replace the active result source.')
    assert.equal(afterQueuedFinish.queuedOutput, true, 'A later queued output is still added to edit history.')
    assert.equal(afterQueuedFinish.pending, undefined)
    assert.deepEqual(errors, [], 'The real App runs without browser errors during Image Edit.')
    console.log('PASS Ideogram 4.6 Image Edit: uploads, role order, masks, queue and immediate payloads, history, chaining and refresh')
  } finally {
    await context.close()
  }
}

async function testGalleryObjectSelection(browser, bundle, css, viewport, touch) {
  const { page, context, errors, fixture } = await openApp(browser, bundle, css, viewport, touch)
  try {
    const sourceName = touch ? 'gallery-square-source.png' : 'gallery-source.png'
    const sourceUrl = `/api/v1/file/${sourceName}?workspace=Fixture`
    await page.evaluate(({ url, name }) => window.store.setState({
      outputs: [{ name, type: 'image', mode: 'image', size: 1024,
        created_at: 1796846400, url, workspace: 'Fixture' }],
      outputsTotal: 1,
    }), { url: sourceUrl, name: sourceName })
    await useEditWorkflow(page)
    assert.equal(await page.getByRole('button', { name: 'Show edit canvas' }).isDisabled(), true)
    assert.equal(await page.getByLabel('Upload source image').count(), 1)
    assert.equal(await page.getByLabel('Choose an Image Edit source').count(), 0)
    if (touch) await page.getByRole('button', { name: 'Close sidecar' }).click()

    await page.getByRole('button', { name: 'More clip actions', exact: true }).click()
    await page.getByRole('menuitem', { name: 'Edit Image', exact: true }).click()
    const surface = page.getByRole('img', { name: /Mask drawing surface/ })
    await surface.waitFor()
    const opened = await page.evaluate(() => window.imageEditStore.getState().sessions.find(session => session.id === window.imageEditStore.getState().sessionId))
    assert.equal(opened.sourceId, sourceUrl, 'Gallery Edit Image opens the selected output in the canvas.')
    assert.equal(fixture.uploads.length, 0)

    if (touch) {
      assert.deepEqual(await surface.evaluate(canvas => [canvas.width, canvas.height]), [512, 512], 'The phone case uses a square Gallery source.')
      const imageBounds = await surface.boundingBox()
      assert.ok(imageBounds && imageBounds.width >= viewport.width * 0.85,
        'The square source uses nearly the full phone viewport width.')
      assert.ok(Math.abs(imageBounds.width - imageBounds.height) <= 2, 'The visible source keeps its square aspect ratio.')

      const toolbar = page.getByTestId('image-edit-toolbar')
      await toolbar.waitFor()
      assert.equal(await toolbar.count(), 1, 'Mobile Image Edit has exactly one dedicated toolbar.')
      const toolbarBounds = await toolbar.boundingBox()
      assert.ok(toolbarBounds, 'The mobile toolbar has measurable viewport bounds.')
      assert.ok(toolbarBounds.x >= 0 && toolbarBounds.y >= 0
        && toolbarBounds.x + toolbarBounds.width <= viewport.width + 1
        && toolbarBounds.y + toolbarBounds.height <= viewport.height + 1,
      'The mobile toolbar stays inside the viewport.')
      assert.ok(toolbarBounds.width >= viewport.width * 0.85, 'The toolbar spans the phone canvas width.')
      assert.ok(toolbarBounds.height >= 48 && toolbarBounds.height <= 56, 'The bottom toolbar stays within the 48–56px target.')
      assert.ok(toolbarBounds.y + toolbarBounds.height >= viewport.height - 24, 'The toolbar sits at the bottom of the short viewport.')
      for (const name of ['Object select tool', 'Brush mask tool', 'Rectangle mask tool', 'Erase mask', 'Clear mask']) {
        assert.equal(await toolbar.getByRole('button', { name, exact: true }).count(), 1,
          `${name} remains accessible from the mobile toolbar.`)
      }

      const historyDialog = page.getByRole('dialog', { name: 'Edit history', exact: true })
      assert.equal(await historyDialog.count(), 0, 'Edit history is closed by default on mobile.')
      await page.getByRole('button', { name: 'Edit history', exact: true }).click()
      await historyDialog.waitFor()
      assert.equal(await historyDialog.getByRole('button', { name: /Choose gallery-square-source\.png/ }).count(), 1,
        'The Edit history dialog contains the current source version.')
      await historyDialog.getByRole('button', { name: 'Close edit history', exact: true }).click()
      await historyDialog.waitFor({ state: 'hidden' })

      const toolsDialog = page.getByRole('dialog', { name: 'Image edit tools', exact: true })
      await page.getByRole('button', { name: 'Image edit tools', exact: true }).click()
      await toolsDialog.waitFor()
      const toolsBounds = await toolsDialog.boundingBox()
      assert.ok(toolsBounds && toolsBounds.x >= 0 && toolsBounds.y >= 0
        && toolsBounds.x + toolsBounds.width <= viewport.width + 1
        && toolsBounds.y + toolsBounds.height <= viewport.height + 1,
      'The tools dialog remains bounded by the phone viewport.')
      for (const name of ['Find objects', 'Zoom out', 'Zoom in', 'Fit image to stage']) {
        assert.equal(await toolsDialog.getByRole('button', { name, exact: true }).count(), 1,
          `${name} is accessible from the mobile tools dialog.`)
      }
      assert.equal(await toolsDialog.getByRole('button', { name: /^Clear(?: mask)?$/ }).count(), 0,
        'Clear mask has no duplicate entry in the mobile tools dialog.')
      const compareButton = toolsDialog.getByRole('button', { name: 'Compare before and after', exact: true })
      if (await compareButton.count()) assert.equal(await compareButton.isDisabled(), true, 'Compare waits for a result version.')
      const boundsWhileToolsOpen = await surface.boundingBox()
      assert.ok(boundsWhileToolsOpen
        && Math.abs(boundsWhileToolsOpen.width - imageBounds.width) <= 1
        && Math.abs(boundsWhileToolsOpen.height - imageBounds.height) <= 1,
      'Opening the mobile tools does not shrink the source image.')
      await toolsDialog.getByRole('button', { name: 'Zoom in', exact: true }).click()
      await toolsDialog.getByText('125%', { exact: true }).waitFor()
      await toolsDialog.getByRole('button', { name: 'Fit image to stage', exact: true }).click()
      await toolsDialog.waitFor({ state: 'hidden' })
      assert.ok(await surface.boundingBox(), 'Fit closes the tools dialog after restoring the image view.')
    } else {
      const compareButton = page.getByRole('button', { name: 'Compare before and after', exact: true })
      assert.equal(await compareButton.count(), 1, 'Desktop keeps the compare control in the canvas toolbar.')
      assert.equal(await compareButton.isDisabled(), true, 'Desktop disables compare until a result version exists.')
    }

    const toolbar = page.getByTestId('image-edit-toolbar')
    const objectTool = toolbar.getByRole('button', { name: 'Object select tool', exact: true })
    assert.equal(await objectTool.getAttribute('aria-pressed'), 'true', 'Object is the default mask tool on desktop and touch layouts.')
    const sample = (x, y) => surface.evaluate((canvas, point) => canvas.getContext('2d')
      .getImageData(Math.floor(canvas.width * point.x), Math.floor(canvas.height * point.y), 1, 1).data[3], { x, y })
    const tapRegion = async (x, y) => {
      const imageBounds = await surface.boundingBox()
      assert.ok(imageBounds, 'The image selection surface has viewport bounds.')
      const point = { x: imageBounds.x + imageBounds.width * x, y: imageBounds.y + imageBounds.height * y }
      if (touch) await page.touchscreen.tap(point.x, point.y)
      else await page.mouse.click(point.x, point.y)
    }
    const waitForPointSelection = async () => {
      await page.waitForFunction(() => window.imageEditStore.getState().maskPending)
      await page.waitForFunction(() => !window.imageEditStore.getState().maskPending)
    }
    const waitForMaskIdle = async () => page.waitForFunction(() => !window.imageEditStore.getState().maskPending)
    const waitForDelayedPointRequest = async requestCount => {
      await page.waitForTimeout(100)
      assert.equal(fixture.selections.length, requestCount,
        'A single object tap waits through the double-tap window before sending its point request.')
      await waitForPointSelection()
      assert.equal(fixture.selections.length, requestCount + 1, 'The resolved single tap sends one point request.')
    }
    const captureTapPair = async (first, second, samePlace) => {
      await surface.evaluate(canvas => {
        canvas.__testPointerUps = []
        if (!canvas.__testPointerUpHandler) {
          canvas.__testPointerUpHandler = event => canvas.__testPointerUps.push({
            x: event.clientX, y: event.clientY, time: event.timeStamp, pointerType: event.pointerType,
          })
          canvas.addEventListener('pointerup', canvas.__testPointerUpHandler, true)
        }
      })
      await tapRegion(first.x, first.y)
      await tapRegion(second.x, second.y)
      const events = await surface.evaluate(canvas => canvas.__testPointerUps)
      assert.equal(events.length, 2, 'Both taps reach the image surface.')
      assert.equal(events[0].pointerType, touch ? 'touch' : 'mouse')
      assert.equal(events[1].pointerType, touch ? 'touch' : 'mouse')
      const delta = events[1].time - events[0].time
      assert.ok(delta >= 0 && delta <= 260, 'The tap pair lands inside the 260ms gesture window.')
      const distance = Math.hypot(events[1].x - events[0].x, events[1].y - events[0].y)
      const radius = touch ? 12 : 8
      if (samePlace) assert.ok(distance <= radius, `The double tap stays within ${radius} CSS pixels.`)
      else assert.ok(distance > radius, `The separate taps exceed the ${radius} CSS pixel radius.`)
      return events
    }
    const selectRefinement = async intent => {
      const name = `${intent === 'include' ? 'Include' : 'Exclude'} point`
      if (!touch) {
        await page.getByRole('button', { name, exact: true }).click()
        return
      }
      const toolsDialog = page.getByRole('dialog', { name: 'Image edit tools', exact: true })
      if (!await toolsDialog.isVisible()) {
        await page.getByRole('button', { name: 'Image edit tools', exact: true }).click()
        await toolsDialog.waitFor()
      }
      await toolsDialog.getByRole('button', { name, exact: true }).click()
      await toolsDialog.waitFor({ state: 'hidden' })
    }
    const nextOutline = async () => {
      if (!touch) {
        await page.getByRole('button', { name: 'Next object outline', exact: true }).click()
        return
      }
      const toolsDialog = page.getByRole('dialog', { name: 'Image edit tools', exact: true })
      await page.getByRole('button', { name: 'Image edit tools', exact: true }).click()
      await toolsDialog.waitFor()
      await toolsDialog.getByRole('button', { name: 'Next object outline', exact: true }).click()
      assert.equal(await toolsDialog.isVisible(), true, 'Next object outline stays in the mobile tools dialog.')
      await toolsDialog.getByRole('button', { name: 'Close image edit tools', exact: true }).click()
      await toolsDialog.waitFor({ state: 'hidden' })
    }

    const dragBounds = await surface.boundingBox()
    assert.ok(dragBounds, 'The default Object tool can start a brush gesture on the image.')
    const dragStart = { x: dragBounds.x + dragBounds.width * 0.85, y: dragBounds.y + dragBounds.height * 0.82 }
    const dragMid = { x: dragBounds.x + dragBounds.width * 0.88, y: dragBounds.y + dragBounds.height * 0.85 }
    const dragEnd = { x: dragBounds.x + dragBounds.width * 0.91, y: dragBounds.y + dragBounds.height * 0.88 }
    if (touch) {
      const input = await context.newCDPSession(page)
      try {
        const touchPoint = point => ({ x: point.x, y: point.y, id: 1, radiusX: 2, radiusY: 2, force: 1 })
        await input.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [touchPoint(dragStart)] })
        await input.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [touchPoint(dragMid)] })
        await input.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [touchPoint(dragEnd)] })
        await input.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
      } finally {
        await input.detach()
      }
    } else {
      await page.mouse.move(dragStart.x, dragStart.y)
      await page.mouse.down()
      await page.mouse.move(dragMid.x, dragMid.y, { steps: 2 })
      await page.mouse.move(dragEnd.x, dragEnd.y, { steps: 2 })
      await page.mouse.up()
    }
    await page.waitForFunction(() => window.imageEditStore.getState().mask instanceof File
      && !window.imageEditStore.getState().maskPending)
    assert.equal(await objectTool.getAttribute('aria-pressed'), 'true', 'The Object tool remains selected for the next object tap.')
    assert.equal(fixture.selections.length, 0, 'The Object-to-Brush drag does not call the SAM endpoint.')
    assert.equal(await sample(0.88, 0.85), 255, 'Crossing the tap threshold paints with the brush while keeping the Object tool active.')

    let discoveryResponse
    if (touch) {
      const toolsDialog = page.getByRole('dialog', { name: 'Image edit tools', exact: true })
      await page.getByRole('button', { name: 'Image edit tools', exact: true }).click()
      await toolsDialog.waitFor()
      await toolsDialog.getByText('100%', { exact: true }).waitFor()
      discoveryResponse = page.waitForResponse(response => {
        const request = response.request()
        return new URL(response.url()).pathname === '/api/v1/image-edit/segment'
          && request.postDataJSON().mode === 'discover'
      })
      await toolsDialog.getByRole('button', { name: 'Find objects', exact: true }).click()
      await toolsDialog.waitFor({ state: 'hidden' })
      await discoveryResponse
    } else {
      await page.getByRole('button', { name: 'Find objects', exact: true }).click()
      await page.getByText(/preview its outline/).waitFor()
    }
    assert.deepEqual(fixture.selections[0], { source_url: sourceUrl, mode: 'discover', points: [] })
    const bounds = await surface.boundingBox()
    assert.ok(bounds && bounds.width > 0 && bounds.height > 0)
    const regionPoint = { x: bounds.x + bounds.width * 0.43, y: bounds.y + bounds.height * 0.43 }
    const requestsBeforeDetail = fixture.selections.length
    if (touch) {
      await page.touchscreen.tap(regionPoint.x, regionPoint.y)
    } else {
      const maskBeforeHover = await page.evaluate(() => {
        const mask = window.imageEditStore.getState().mask
        return mask instanceof File ? { name: mask.name, size: mask.size, lastModified: mask.lastModified } : mask
      })
      await page.mouse.move(regionPoint.x, regionPoint.y)
      await page.getByTestId('image-edit-object-hover').waitFor()
      const maskAfterHover = await page.evaluate(() => {
        const mask = window.imageEditStore.getState().mask
        return mask instanceof File ? { name: mask.name, size: mask.size, lastModified: mask.lastModified } : mask
      })
      assert.deepEqual(maskAfterHover, maskBeforeHover, 'Hover previews a region without changing existing hand paint.')
      await page.mouse.click(regionPoint.x, regionPoint.y)
    }
    await waitForDelayedPointRequest(requestsBeforeDetail)
    await page.waitForFunction(() => window.imageEditStore.getState().mask instanceof File)
    assert.equal(await sample(0.43, 0.43), 255)
    assert.equal(await sample(0.27, 0.5), 0,
      'The ordinary tap selects jeans rather than the higher-confidence enclosing person region.')
    assert.equal(await sample(0.65, 0.74), 0,
      'The first detail outline excludes the adjoining shoe from the jeans+shoe candidate.')
    assert.equal(await sample(0.16, 0.43), 0, 'The detail selection excludes pixels outside the enclosing person mask.')
    assert.equal(fixture.selections.at(-1).mode, 'point')
    assert.deepEqual(fixture.selections.at(-1).points.map(point => point.label), [1])

    const requestsBeforeSlowRetap = fixture.selections.length
    await tapRegion(0.43, 0.43)
    await waitForMaskIdle()
    assert.equal(fixture.selections.length, requestsBeforeSlowRetap,
      'A slow subsequent tap at the same point deselects the detail locally.')
    assert.equal(await sample(0.43, 0.43), 0, 'The slow same-point tap removes the selected detail.')
    assert.equal(await sample(0.88, 0.85), 255, 'Deselecting a detail preserves hand-painted pixels.')

    const requestsBeforeReselect = fixture.selections.length
    await tapRegion(0.43, 0.43)
    await waitForDelayedPointRequest(requestsBeforeReselect)
    assert.equal(await sample(0.27, 0.5), 0, 'A new ordinary tap again chooses the smaller nested detail.')
    if (touch) {
      const toolsDialog = page.getByRole('dialog', { name: 'Image edit tools', exact: true })
      await page.getByRole('button', { name: 'Image edit tools', exact: true }).click()
      await toolsDialog.waitFor()
      assert.equal(await toolsDialog.getByRole('button', { name: 'Exclude point', exact: true }).count(), 1)
      await toolsDialog.getByRole('button', { name: 'Next object outline', exact: true }).click()
      assert.equal(await toolsDialog.isVisible(), true, 'Next object outline keeps the mobile tools dialog open.')
      await toolsDialog.getByRole('button', { name: 'Close image edit tools', exact: true }).click()
      await toolsDialog.waitFor({ state: 'hidden' })
    } else {
      await page.getByRole('button', { name: 'Next object outline' }).click()
    }
    assert.equal(await sample(0.65, 0.74), 255, 'Next object outline selects a candidate that includes the shoe area.')
    assert.equal(await sample(0.16, 0.43), 0, 'Cycling outlines keeps the region inside the enclosing person mask.')

    await selectRefinement('exclude')
    await tapRegion(0.17, 0.42)
    await waitForPointSelection()
    assert.deepEqual(fixture.selections.at(-1).points.map(point => point.label), [1, 0])
    assert.equal(fixture.selections.at(-1).mode, 'point')
    assert.equal(await sample(0.16, 0.43), 0)

    const requestsBeforeRefinedRemoval = fixture.selections.length
    await tapRegion(0.43, 0.43)
    await waitForMaskIdle()
    assert.equal(fixture.selections.length, requestsBeforeRefinedRemoval,
      'A tap inside a selected refined outline removes it locally.')
    assert.equal(await sample(0.43, 0.43), 0)

    const requestsBeforePartReselect = fixture.selections.length
    await tapRegion(0.43, 0.43)
    await waitForDelayedPointRequest(requestsBeforePartReselect)
    assert.equal(await sample(0.27, 0.5), 0, 'The selected jeans part is narrower than the whole person.')

    const requestsBeforeFarTaps = fixture.selections.length
    await captureTapPair({ x: 0.15, y: 0.5 }, { x: 0.82, y: 0.5 }, false)
    await waitForPointSelection()
    assert.equal(fixture.selections.length, requestsBeforeFarTaps + 2,
      'Rapid taps at far-apart points add both object requests.')
    const farTapRequests = fixture.selections.slice(requestsBeforeFarTaps)
    assert.ok(Math.abs(farTapRequests[0].points[0].x - 0.15) < 0.02)
    assert.ok(Math.abs(farTapRequests[1].points[0].x - 0.82) < 0.02)
    assert.equal(farTapRequests[0].points[0].label, 1)
    assert.equal(farTapRequests[1].points[0].label, 1)
    assert.equal(await sample(0.15, 0.5), 255, 'The rapid first tap adds the left object.')
    assert.equal(await sample(0.82, 0.5), 255, 'The rapid second tap adds the right object.')
    assert.equal(await sample(0.43, 0.43), 255, 'Object selection preserves hand-painted pixels.')
    assert.equal(await sample(0.27, 0.5), 0, 'Selecting separate objects leaves the nested jeans detail unchanged.')

    await captureTapPair({ x: 0.43, y: 0.43 }, { x: 0.43, y: 0.43 }, true)
    await waitForMaskIdle()
    assert.equal(await sample(0.27, 0.5), 255,
      'A double tap expands the selected jeans detail to its enclosing person region.')
    assert.equal(await sample(0.15, 0.5), 255, 'Expanding the jeans region preserves the unrelated left object.')
    assert.equal(await sample(0.82, 0.5), 255, 'Expanding the jeans region preserves the unrelated right object.')
    assert.equal(await sample(0.88, 0.85), 255, 'Expanding the region preserves hand-painted pixels.')

    const requestsBeforeWholeRetap = fixture.selections.length
    await tapRegion(0.43, 0.43)
    await waitForMaskIdle()
    assert.equal(fixture.selections.length, requestsBeforeWholeRetap,
      'A slow tap at the expanded region removes it locally without another SAM request.')
    assert.equal(await sample(0.27, 0.5), 0, 'The slow same-point tap removes the expanded person region.')
    assert.equal(await sample(0.43, 0.43), 0, 'Removing the expanded region also clears the original detail pixels.')
    assert.equal(await sample(0.15, 0.5), 255, 'Removing the expanded region preserves the left object.')
    assert.equal(await sample(0.82, 0.5), 255, 'Removing the expanded region preserves the right object.')

    const requestsBeforeRemoval = fixture.selections.length
    await tapRegion(0.15, 0.5)
    await waitForMaskIdle()
    assert.equal(fixture.selections.length, requestsBeforeRemoval, 'Re-tapping a selected object removes it locally without a new SAM request.')
    assert.equal(await sample(0.15, 0.5), 0, 'Removing the left object clears only its own pixels.')
    assert.equal(await sample(0.82, 0.5), 255, 'Removing the left object preserves the right object.')
    assert.equal(await sample(0.27, 0.5), 0, 'Removing an object preserves the already-cleared person region.')
    assert.equal(await sample(0.88, 0.85), 255, 'Removing an object preserves the Object-to-Brush hand paint.')

    await nextOutline()
    assert.equal(await sample(0.95, 0.5), 255, 'Next object outline changes the latest active (right) object.')
    assert.equal(await sample(0.15, 0.5), 0, 'Cycling the latest outline leaves the removed left region clear.')

    await selectRefinement('include')
    await tapRegion(0.96, 0.5)
    await waitForPointSelection()
    assert.deepEqual(fixture.selections.at(-1).points.map(point => point.label), [1, 1],
      'Include point refines the most recently selected right object.')
    assert.equal(await sample(0.96, 0.5), 255)
    assert.equal(await sample(0.82, 0.5), 255)
    assert.equal(await sample(0.15, 0.5), 0)

    await selectRefinement('exclude')
    await tapRegion(0.96, 0.5)
    await waitForPointSelection()
    assert.deepEqual(fixture.selections.at(-1).points.map(point => point.label), [1, 1, 0],
      'Exclude point continues refining the latest object after Include point.')
    assert.equal(await sample(0.96, 0.5), 0)
    assert.equal(await sample(0.82, 0.5), 255)
    assert.equal(await sample(0.15, 0.5), 0, 'Refining the latest object preserves the removal of the other object.')
    assert.equal(await sample(0.88, 0.85), 255, 'Include, exclude, and outline changes preserve hand paint.')

    if (touch) {
      const describeEdit = page.getByRole('button', { name: 'Describe edit', exact: true })
      await describeEdit.waitFor()
      await describeEdit.click()
      const prompt = page.getByLabel('Generation prompt')
      await prompt.waitFor()
      assert.equal(await prompt.evaluate(element => document.activeElement === element), true,
        'Describe edit opens the existing sidecar and focuses its prompt on mobile.')
      await page.getByRole('button', { name: 'Close sidecar', exact: true }).click()
    }

    if (touch) {
      await page.getByRole('button', { name: 'Back to Gallery', exact: true }).click()
    } else {
      await page.getByRole('button', { name: 'Hide edit canvas' }).click()
    }
    await page.getByTestId('gallery-feed').waitFor()
    assert.equal(await page.getByTestId('image-edit-object-highlight').isVisible(), false)
    if (touch) await page.getByRole('button', { name: 'Open sidecar' }).click()
    await page.getByRole('button', { name: 'Show edit canvas' }).click()
    await page.getByTestId('image-edit-object-highlight').waitFor()
    assert.equal(await sample(0.82, 0.5), 255, 'The selected right object survives a trip back to Gallery.')
    if (touch) {
      assert.equal(await page.evaluate(() => window.imageEditStore.getState().mask instanceof File), true,
        'The selected mask file survives a trip back to Gallery.')

      await page.evaluate(() => {
        const imageEdit = window.imageEditStore.getState()
        const session = imageEdit.sessions.find(item => item.id === imageEdit.sessionId)
        const source = session.versions.find(asset => asset.id === session.sourceId)
        const submittedMask = imageEdit.mask
        if (!(submittedMask instanceof File)) throw new Error('The phone fixture has a submitted mask.')
        const receipt = {
          sessionId: session.id, source, original: source, references: [], preserve: true,
          instruction: 'A completed phone image edit.',
        }
        imageEdit.track('ideogram-mobile-result', receipt, 'Fixture', submittedMask)
        window.imageEditStore.getState().finish('ideogram-mobile-result', ['ideogram-edit-result.png'])
      })
      await page.waitForFunction(() => {
        const state = window.imageEditStore.getState()
        const session = state.sessions.find(item => item.id === state.sessionId)
        return session?.sourceId.includes('ideogram-edit-result.png') && state.mask === null
      })
      const resultCanvas = page.getByRole('region', { name: 'Image editing canvas', exact: true })
      await resultCanvas.waitFor()
      await resultCanvas.getByRole('img', { name: 'ideogram-edit-result.png', exact: true }).waitFor()
      const resultToolbar = page.getByTestId('image-edit-toolbar')
      const resultCompareButton = resultCanvas.getByRole('button', { name: 'Compare before and after', exact: true })
      await resultCompareButton.waitFor()
      const resultCanvasBounds = await resultCanvas.boundingBox()
      const resultCompareBounds = await resultCompareButton.boundingBox()
      assert.ok(resultCanvasBounds && resultCompareBounds
        && resultCompareBounds.x >= resultCanvasBounds.x
        && resultCompareBounds.y >= resultCanvasBounds.y
        && resultCompareBounds.x + resultCompareBounds.width <= resultCanvasBounds.x + resultCanvasBounds.width + 1
        && resultCompareBounds.y + resultCompareBounds.height <= resultCanvasBounds.y + resultCanvasBounds.height + 1,
      'After a result, Compare stays directly accessible inside the mobile image-edit canvas.')
      await resultCompareButton.click()
      const comparison = page.getByRole('region', { name: 'Before and after image comparison', exact: true })
      await comparison.waitFor()
      await comparison.getByRole('img', { name: 'Before: gallery-square-source.png', exact: true }).waitFor()
      await comparison.getByRole('img', { name: 'After: ideogram-edit-result.png', exact: true }).waitFor()
      await comparison.getByRole('slider', { name: 'Before and after split position', exact: true }).waitFor()
      const comparingToolbarButton = resultToolbar.getByRole('button', { name: 'Compare before and after', exact: true })
      await comparingToolbarButton.waitFor()
      assert.equal(await comparingToolbarButton.getAttribute('aria-pressed'), 'true')
      await comparingToolbarButton.click()
      await resultCanvas.waitFor()
      await resultCanvas.getByRole('img', { name: 'ideogram-edit-result.png', exact: true }).waitFor()
      assert.equal(await page.getByRole('slider', { name: 'Before and after split position', exact: true }).count(), 0,
        'The mobile Compare toolbar button returns to the editable active result.')
      assert.equal(await resultCanvas.getByRole('button', { name: 'Compare before and after', exact: true }).getAttribute('aria-pressed'), 'false')
      assert.equal(await page.getByRole('button', { name: 'Object select tool', exact: true }).getAttribute('aria-pressed'), 'true',
        'The new result starts with fresh mask tools.')
      assert.equal(await sample(0.82, 0.5), 0, 'The previous source mask is cleared from the phone result canvas.')
      assert.equal(await page.evaluate(() => window.imageEditStore.getState().mask), null)
      const clearMaskButton = resultToolbar.getByRole('button', { name: 'Clear mask', exact: true })
      assert.equal(await clearMaskButton.count(), 1, 'Clear mask is a direct icon action in the mobile toolbar.')
      await resultToolbar.getByRole('button', { name: 'Brush mask tool', exact: true }).click()
      await tapRegion(0.82, 0.5)
      await page.waitForFunction(() => window.imageEditStore.getState().mask instanceof File
        && !window.imageEditStore.getState().maskPending)
      assert.equal(await sample(0.82, 0.5), 255, 'The phone can draw a fresh mask on the edited image.')
      await clearMaskButton.click()
      await page.waitForFunction(() => window.imageEditStore.getState().mask === null
        && !window.imageEditStore.getState().maskPending)
      assert.equal(await sample(0.82, 0.5), 0, 'Clear mask removes the fresh selection from the active result.')
    }
    assert.deepEqual(errors, [], 'Gallery and object selection run without browser errors.')
    console.log(`PASS Image Edit Gallery and smart object selection (${touch ? 'phone' : 'desktop'})`)
  } finally {
    await context.close()
  }
}

async function testLayout(browser, bundle, css, name, viewport, touch) {
  const { page, context, errors } = await openApp(browser, bundle, css, viewport, touch)
  try {
    const accessLink = page.getByRole('link', { name: 'Grant access', exact: true })
    await accessLink.waitFor()
    assert.equal(await accessLink.getAttribute('href'), 'https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8')
    assert.equal(await page.getByText('Pinokio Settings → Logins', { exact: true }).count(), 1)
    const layoutButton = page.getByRole('button', { name: 'Layout', exact: true })
    await layoutButton.waitFor()
    await layoutButton.click()
    const dialog = page.getByRole('dialog', { name: 'Ideogram 4.6 Layout' })
    await dialog.waitFor()
    assert.equal(await dialog.getByText('Canvas: 1024 × 1024.').count(), 1, 'The layout composer uses the selected generation resolution.')
    const bounds = await dialog.boundingBox()
    const canvasBounds = await page.getByTestId('ideogram46-layout-canvas').boundingBox()
    assert.ok(bounds && canvasBounds)
    assert.ok(bounds.x >= 0 && bounds.y >= 0 && bounds.x + bounds.width <= viewport.width + 1, `${name}: the layout dialog stays inside the viewport horizontally.`)
    assert.ok(canvasBounds.x >= bounds.x && canvasBounds.x + canvasBounds.width <= bounds.x + bounds.width + 1, `${name}: the layout canvas stays inside the dialog.`)

    await dialog.getByRole('button', { name: 'Text', exact: true }).click()
    await dialog.getByLabel('High-level description').fill('A graphic poster')
    await dialog.getByLabel('Background description').fill('A deep blue sky over a calm beach')
    await dialog.getByLabel('Literal text to render').fill('SUMMER')
    await dialog.getByLabel('Region description').fill('Large white headline')
    await dialog.getByRole('button', { name: 'Apply layout' }).click()
    await page.waitForFunction(() => window.store.getState().params.prompt.includes('compositional_deconstruction'))
    const caption = JSON.parse(await page.evaluate(() => window.store.getState().params.prompt))
    assert.equal(caption.high_level_description, 'A graphic poster')
    assert.equal(caption.compositional_deconstruction.elements[0].text, 'SUMMER')
    assert.deepEqual(errors, [], `${name}: the real App runs without browser errors while editing the layout.`)
    console.log(`PASS Ideogram 4.6 Layout: Generate without references, responsive ${name} dialog and caption apply`)
  } finally {
    await context.close()
  }
}

;(async () => {
  const distDir = path.resolve(process.env.MAESTRO_UI_DIST || path.join(ui, 'dist'))
  const css = stylesheetFrom(distDir)
  const bundle = await buildApp()
  const browser = await chromium.launch({
    headless: true,
    ...(process.platform === 'win32' ? { executablePath: process.env.MAESTRO_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe' } : {}),
  })
  try {
    await testImageEdit(browser, bundle, css)
    await testGalleryObjectSelection(browser, bundle, css, { width: 1280, height: 900 }, false)
    await testGalleryObjectSelection(browser, bundle, css, { width: 390, height: 650 }, true)
    await testLayout(browser, bundle, css, 'desktop', { width: 1280, height: 900 }, false)
    await testLayout(browser, bundle, css, 'phone', { width: 390, height: 844 }, true)
  } finally {
    await browser.close()
  }
})().catch(error => {
  console.error(error)
  process.exitCode = 1
})
