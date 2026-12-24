// Render the production panel against a small store fixture; no browser or GPU required.
const assert = require('node:assert/strict')
const path = require('node:path')
const ui = path.resolve(__dirname, '../../ui')
const { build } = require(path.join(ui, 'node_modules/esbuild'))

async function run() {
  const result = await build({
    stdin: { resolveDir: ui, contents: `
      import React from 'react'
      import {renderToStaticMarkup} from 'react-dom/server'
      import {KreaIdentityControls} from './src/components/Sidebar/KreaIdentityControls'
      import * as controls from './src/lib/kreaIdentityControls'
      export {controls}
      export const render = () => renderToStaticMarkup(React.createElement(KreaIdentityControls))
    ` },
    plugins: [{name:'fixture', setup(build) {
      build.onResolve({filter:/stores\/useStore$/}, () => ({path:'store', namespace:'fixture'}))
      build.onLoad({filter:/.*/, namespace:'fixture'}, () => ({contents:'export const useStore = fn => fn(global.fixture)'}))
    }}], jsx:'automatic', platform:'node', format:'cjs', bundle:true, write:false,
  })
  const module = {exports:{}}
  new Function('module','exports','require',result.outputFiles[0].text)(module,module.exports,require)
  const {controls,render} = module.exports
  const native = 'krea_identity_' + '1'.repeat(32)
  controls.indexKreaVariants([{variant_id:native,source_model_type:'stock',adapter_version:'v2_r128'}])
  global.fixture = {params:{model_type:native,custom_settings:{ref_position:'beside',ref_position_a:'bag of features'}},
    models:[],generationMode:'image',studioImageWorkflow:'generate',imageRefs:[1]}
  assert.match(render(), /Subject placement/)
  assert.doesNotMatch(render(), /Scene placement/)
  global.fixture.imageRefs.push(2)
  assert.match(render(), /Subject placement · Image 2/)
  assert.match(render(), /Scene placement · Image 1/)
  assert.match(render(), /value="bag of features" selected/)
  global.fixture.imageRefs.shift()
  assert.doesNotMatch(render(), /Scene placement/)
  assert.match(render(), /value="beside" selected/)
  global.fixture.params.model_type = 'krea2_turbo_edit'
  assert.doesNotMatch(render(), /Subject placement/)
  const defaults = controls.normalizeKreaIdentitySettings({}, true)
  assert.equal(defaults.ref_position, 'aligned')
  assert.equal(defaults.ref_position_a, 'aligned')
  console.log('Placement panel and defaults passed')
}
run().catch(error => {console.error(error); process.exitCode=1})
