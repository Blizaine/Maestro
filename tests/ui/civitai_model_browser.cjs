// Exercise the real Model Browser and store with an isolated Civitai API.
const assert = require('node:assert/strict')
const http = require('node:http')
const path = require('node:path')

const root = path.resolve(__dirname, '../..')
const ui = path.join(root, 'ui')
const { build } = require(path.join(ui, 'node_modules/esbuild'))
const { chromium } = require(process.env.MAESTRO_PLAYWRIGHT || 'playwright')

const imageModel = { model_type: 'h3_image', name: 'MiniMax H3 Image', architecture: 'h3_image', family: 'minimax_h3_image' }
const ming = { model_type: 'ming_image_0_2_design', name: 'Ming Image 0.2 Design', architecture: 'ming_image_0_1_design', family: 'ming_image' }
const filters = [
  { label: 'LTX-2.5', civitai_base: 'LTXV 2.5', media: 'video', lora: true, checkpoint: true },
  { label: imageModel.name, civitai_base: imageModel.name, media: 'image', lora: true, checkpoint: true },
  { label: ming.name, civitai_base: 'Ming Image Design 0.2', media: 'image', lora: true, checkpoint: true },
  { label: 'ACE-Step', civitai_base: 'ACE Audio', media: 'audio', lora: true, checkpoint: false },
]
const h3Adapter = {
  id: 1, name: 'H3 Image Ink', type: 'LORA', tags: [], stats: { thumbsUpCount: 1, downloadCount: 1 },
  modelVersions: [{
    id: 11, name: 'Video version', baseModel: 'MiniMax H3', trainedWords: [], images: [],
    files: [{ id: 111, name: 'video.safetensors', type: 'Model', sizeKB: 10, metadata: {} }],
  }, {
    id: 12, name: 'Image version', baseModel: imageModel.name, trainedWords: [], images: [],
    adapterTargets: [{ name: imageModel.name, architecture: 'h3_image', model_type: 'h3_image' }],
    files: [{ id: 121, name: 'instructions.json', type: 'Other', sizeKB: 1, metadata: {} },
      { id: 122, name: 'ink.safetensors', type: 'Model', sizeKB: 100, metadata: {}, downloadUrl: 'https://civitai.com/api/download/models/12' }],
  }],
}
const mingCheckpoint = {
  id: 2, name: 'Ming Poster Checkpoint', type: 'Checkpoint', tags: [], stats: { thumbsUpCount: 1, downloadCount: 1 },
  modelVersions: [{
    id: 21, name: '0.2', baseModel: 'Ming Image Design 0.2', trainedWords: [], images: [],
    files: [{ id: 212, name: 'ming_poster.safetensors', type: 'Model', sizeKB: 100, metadata: {}, downloadUrl: 'https://civitai.com/api/download/models/21' }],
  }],
}

async function run() {
  const bundle = await build({
    absWorkingDir: ui, bundle: true, write: false, platform: 'browser', format: 'iife', jsx: 'automatic',
    define: { 'import.meta.hot': 'undefined' },
    stdin: {
      resolveDir: ui, loader: 'tsx',
      contents: `
        import React from 'react'
        import { createRoot } from 'react-dom/client'
        import { LoraBrowser } from './src/components/LoraBrowser/LoraBrowser'
        import { useStore } from './src/stores/useStore'
        window.app = useStore
        useStore.setState(s => ({
          models: ${JSON.stringify([imageModel, ming])},
          enabledModels: new Set(['h3_image', 'ming_image_0_2_design']),
          generationMode: 'image',
          servicesConfig: { ...s.servicesConfig, civitai_api_key_set: true },
          params: { ...s.params, model_type: 'ming_image_0_2_design' },
        }))
        useStore.getState().setLoraBrowserOpen(true, 'ming_image_0_2_design')
        createRoot(document.getElementById('root')).render(<LoraBrowser />)
      `,
    },
  })
  const server = http.createServer((request, response) => {
    if (request.url === '/app.js') {
      response.setHeader('Content-Type', 'application/javascript')
      response.end(bundle.outputFiles[0].text)
    } else {
      response.setHeader('Content-Type', 'text/html')
      response.end('<div id="root"></div><script src="/app.js"></script>')
    }
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  let browser
  try {
    browser = await chromium.launch({
      headless: true,
      ...(process.platform === 'win32' && {
        executablePath: process.env.MAESTRO_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
      }),
    })
    const page = await browser.newPage({ viewport: { width: 390, height: 790 } })
    page.on('pageerror', error => console.error('Browser error:', error.message))
    page.setDefaultTimeout(8000)
    const searches = []
    const submitted = []
    await page.route('**/api/v1/**', async route => {
      const { pathname, searchParams } = new URL(route.request().url())
      let data = {}
      if (pathname.endsWith('/base-models')) {
        const chosen = searchParams.get('model_type') === ming.model_type ? ming : imageModel
        const base = chosen === ming ? 'Ming Image Design 0.2' : imageModel.name
        data = { filters, context: { ...chosen, lora_bases: [base], checkpoint_bases: [base] } }
      } else if (pathname.endsWith('/search')) {
        searches.push(Object.fromEntries(searchParams))
        const onlyMing = searchParams.get('compatible_model') === ming.model_type
        data = {
          items: onlyMing ? [] : [searchParams.get('types') === 'Checkpoint' ? mingCheckpoint : h3Adapter],
          metadata: {},
        }
      } else if (pathname.endsWith('/model/1')) {
        data = h3Adapter
      } else if (pathname.endsWith('/model/2')) {
        data = mingCheckpoint
      } else if (pathname.endsWith('/checkpoint-architectures')) {
        data = {
          supported: true, unsupported_reason: null, suggested_architecture: 'ming_image_0_1_design',
          architectures: [{ ...ming, template_model_type: ming.model_type, target_id: ming.model_type, allow_auto_quantize: false }],
        }
      } else if (pathname.endsWith('/civitai/download')) {
        submitted.push(route.request().postDataJSON())
        data = { status: 'downloading' }
      } else if (pathname.endsWith('/civitai/downloads')) {
        data = { downloads: submitted.length && submitted[0].model_id === 1 ? [{
          id: 'ink', filename: 'ink.safetensors', status: 'completed', source_model_id: 1, source_version_id: 12,
          adapter_architecture: 'h3_image', bytes_total: 102400, progress: 100,
        }] : [] }
      } else if (pathname.endsWith('/loras/h3_image')) {
        data = { loras: ['ink.safetensors'] }
      } else if (pathname.endsWith('/loras/directories')) {
        data = { directories: ['minimax_h3', 'minimax_h3_image'] }
      }
      await route.fulfill({ json: data })
    })
    await page.goto(`http://127.0.0.1:${server.address().port}/`)
    const baseFilter = page.getByRole('combobox', { name: 'Base model' })
    const h3Card = page.getByRole('button', { name: /H3 Image Ink/ })
    await h3Card.waitFor()
    assert.equal(await baseFilter.inputValue(), '')
    assert.equal(searches.at(-1).compatible_model, undefined)
    assert.equal(searches.at(-1).baseModels, undefined)

    const mingCompatible = { label: 'Compatible with Ming Image 0.2 Design' }
    const mingEmpty = page.getByText('No Civitai results for Ming Image 0.2 Design')
    await baseFilter.selectOption(mingCompatible)
    await mingEmpty.waitFor()
    assert.equal(searches.at(-1).compatible_model, ming.model_type)
    const bases = await baseFilter.locator('option').allTextContents()
    for (const label of [imageModel.name, 'LTX-2.5', 'ACE-Step']) {
      assert.ok(bases.includes(label), label)
    }
    await page.getByRole('button', { name: 'Show all base models' }).click()
    await h3Card.waitFor()
    assert.equal(await baseFilter.inputValue(), '')
    assert.equal(searches.at(-1).compatible_model, undefined)

    await baseFilter.selectOption(mingCompatible)
    await mingEmpty.waitFor()
    await baseFilter.selectOption(imageModel.name)
    await h3Card.click()
    assert.equal(searches.at(-1).baseModels, imageModel.name)
    assert.equal(searches.at(-1).compatible_model, undefined)
    assert.equal(await page.evaluate(() => window.app.getState().params.model_type), ming.model_type)
    await page.getByRole('button', { name: 'Download ink.safetensors' }).click()
    assert.equal(submitted[0].version_id, 12)
    assert.equal(submitted[0].file_id, 122)
    assert.equal(submitted[0].target_arch, 'h3_image')

    await page.getByRole('button', { name: 'Use in Studio' }).click()
    await page.getByRole('heading', { name: 'Model Browser' }).waitFor({ state: 'hidden' })
    assert.equal(await page.evaluate(() => window.app.getState().params.model_type), 'h3_image')
    assert.deepEqual(await page.evaluate(() => window.app.getState().params.activated_loras), ['ink.safetensors'])

    await page.evaluate(() => window.app.getState().setLoraBrowserOpen(true, 'ming_image_0_2_design'))
    await page.getByRole('button', { name: 'Checkpoints', exact: true }).click()
    await Promise.all([
      page.waitForResponse(response => new URL(response.url()).searchParams.get('baseModels') === 'Ming Image Design 0.2'),
      baseFilter.selectOption(ming.name),
    ])
    await page.getByRole('button', { name: /Ming Poster Checkpoint/ }).click()
    assert.equal(searches.at(-1).compatible_model, undefined)
    assert.equal(searches.at(-1).baseModels, 'Ming Image Design 0.2')
    await page.getByRole('button', { name: 'Import ming_poster.safetensors' }).click()
    assert.equal(submitted[1].target_architecture, 'ming_image_0_1_design')
    assert.equal(submitted[1].target_id, 'ming_image_0_2_design')
    assert.equal(submitted[1].auto_quantize, false)
    console.log('Model Browser passed unfiltered opening from Ming 0.2, empty-filter recovery, direct model switching, LoRA handoff, and Ming 0.2 checkpoint submission.')
  } finally {
    if (browser) await browser.close()
    server.close()
  }
}

run().catch(error => { console.error(error); process.exitCode = 1 })
