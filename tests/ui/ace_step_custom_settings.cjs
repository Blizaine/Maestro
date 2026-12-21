// Exercise real Advanced controls and generation serialization without a model download.
const assert = require('node:assert/strict')
const path = require('node:path')
const root = path.resolve(__dirname, '../..')
const esbuild = require(path.join(root, 'ui/node_modules/esbuild'))
const { chromium } = require(process.env.MAESTRO_PLAYWRIGHT || 'playwright')
const origin = 'http://ace-settings.test'

async function test() {
  const bundle = await esbuild.build({
    stdin: { resolveDir: path.join(root, 'ui'), loader: 'tsx', contents: `
      import { createRoot } from 'react-dom/client'
      import { useStore } from './src/stores/useStore'
      import { AdvancedSettings } from './src/components/Sidebar/AdvancedSettings'
      const model_type = 'ace_step_v1_5_xl_sft_lm_4b'
      const modelOptions = {
        model_type, architecture: 'ace_step_v1_5', audio_only: true,
        guidance_max_phases: 0, loras_disabled: true, default_params: {},
        custom_settings_def: [
          {id: 'bpm', name: 'BPM', type: 'int'},
          {id: 'language', name: 'Language', type: 'text', default: ''},
          {id: 'keyscale', name: 'KeyScale', type: 'text'},
          {id: 'choice', name: 'Choice', type: 'dropdown', choices: [['One','one'],['Two','two']]},
        ]
      }
      window.store = useStore
      useStore.setState(s => ({
        generationMode:'audio', audioSubMode:'music', durationSeconds: 30, modelOptions,
        params: { ...s.params, model_type, prompt:'[Instrumental]', alt_prompt:'Piano solo',
                  activated_loras:[], custom_settings:{} },
        activeWorkspace:'test', jobs:[], presets:[], loadPresets:async()=>{},
        loadModelOptions:async()=>useStore.setState({modelOptions}),
        loadLoras:async()=>useStore.setState({availableLoras:[]})
      }))
      createRoot(document.getElementById('root')).render(<AdvancedSettings/>)
    ` },
    bundle: true, write: false, jsx: 'automatic', logLevel: 'silent',
    define: { 'process.env.NODE_ENV': '"development"' },
  })
  const browser = await chromium.launch({ headless: true, ...(process.platform === 'win32' ? {
    executablePath: process.env.MAESTRO_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  } : {}) })
  try {
    for (const width of [390, 1280]) {
      const page = await browser.newPage({ viewport: { width, height: 850 } })
      page.setDefaultTimeout(6500)
      const submissions = []
      page.on('pageerror', error => console.error(error.stack))
      await page.route('**/*', route => {
        const request = route.request()
        if (request.resourceType() === 'document') return route.fulfill({ contentType: 'text/html', body: '<div id="root"></div>' })
        if (request.method() === 'POST' && request.url().endsWith('/api/v1/generate')) {
          submissions.push(request.postDataJSON())
          return route.fulfill({ json: { job_id:'mock-step',status:'held' } })
        }
        return route.fulfill({ json: {} })
      })
      await page.goto(origin)
      await page.addScriptTag({ content: bundle.outputFiles[0].text })
      await page.getByRole('button',{name:/Advanced settings/}).click()
      await page.locator('[data-testid=advanced-generation] summary').click()
      const key = page.locator('#custom-setting-keyscale')
      const lang = page.locator('#custom-setting-language')
      const bpm = page.locator('#custom-setting-bpm')
      assert.equal(await key.getAttribute('type'),'text')
      assert.equal(await lang.getAttribute('type'),'text')
      assert.equal(await bpm.getAttribute('type'),'number')
      await key.fill('F# major')
      await lang.fill('en')
      await bpm.fill('112')
      await page.locator('#custom-setting-choice').selectOption('two')
      const settings = () => page.evaluate(() => window.store.getState().params.custom_settings)
      const expected = {keyscale:'F# major', language:'en', bpm:112, choice:'two'}
      assert.deepEqual(await settings(),expected)
      await page.evaluate(() => window.store.getState().startGeneration('queue'))
      assert.equal(submissions.length,1)
      assert.deepEqual(submissions[0].custom_settings,expected)
      await key.fill('G minor')
      assert.equal((await settings()).keyscale,'G minor')
      await key.fill('   ')
      await lang.fill('')
      assert.deepEqual(await settings(),{bpm:112,choice:'two'})
      await page.close()
    }
    console.log('ACE-Step text and numeric settings passed on mobile and desktop')
  } finally {
    await browser.close()
  }
}
test().catch(error => { console.error(error); process.exitCode = 1 })
