// Mounted picker, workflow fallback and Generate button. All API calls are mocked.
const assert = require('node:assert/strict')
const path = require('node:path')
const ui = path.resolve(__dirname, '../../ui')
const {build} = require(path.join(ui, 'node_modules/esbuild'))
const {chromium} = require(process.env.MAESTRO_PLAYWRIGHT || 'playwright')

async function main() {
  const {outputFiles} = await build({stdin:{resolveDir:ui,loader:'tsx',contents:`
    import React from 'react'
    import {createRoot} from 'react-dom/client'
    import {useStore} from './src/stores/useStore'
    import {ModelSelector} from './src/components/Sidebar/ModelSelector'
    import {GenerateButton} from './src/components/Sidebar/GenerateButton'
    import {ImageWorkflowSelector} from './src/components/Sidebar/ImageWorkflowSelector'
    import {KreaIdentityControls} from './src/components/Sidebar/KreaIdentityControls'
    window.store=useStore
    useStore.getState().loadModels().then(() => {
      createRoot(document.body.appendChild(document.createElement('div'))).render(
        <><ModelSelector/><ImageWorkflowSelector/><GenerateButton/><KreaIdentityControls/></>)
    })`},logLevel:'silent',bundle:true,write:false,jsx:'automatic',define:{'process.env.NODE_ENV':'"development"'}})
  const stock='krea2_turbo', imported='civitai_test', edit='krea2_turbo_edit'
  const models=[{model_type:edit,name:'Legacy',architecture:edit,supports_image_edit:true},
    ...[stock,imported].map((id,i)=>({model_type:id,name:i?'Imported':'Stock',architecture:stock,
      krea_identity_variants:['v1_2','v2_r128','v2_full'].map((version,j)=>({adapter_version:version,
        variant_id:'krea_identity_'+String(3*i+j).repeat(32),source_model_type:id,edit_architecture:edit}))})),
    {model_type:'fibo2_dev',family:'fibo2',name:'Fibo',architecture:'fibo2_dev',supports_image_edit:true},
    {model_type:'flux2_klein_9b',family:'flux2',name:'Other',architecture:'flux2_klein_9b'}]
    .map(model=>({family:'krea2',...model}))
  const [baseA,baseB]=models.slice(1,3)
  const idA=baseA.krea_identity_variants[1].variant_id,idB=baseB.krea_identity_variants[1].variant_id
  const browser=await chromium.launch({headless:true,executablePath:process.env.MAESTRO_CHROME})
  try {
    const page=await browser.newPage()
    let missing=false,hold,release,optionRequests=0
    await page.route('**/*',async route=>{
      const key=new URL(route.request().url()).pathname
      const json=body=>route.fulfill({json:body})
      if(key==='/') return route.fulfill({contentType:'text/html',body:'<body><script src="/bundle.js"></script>'})
      if(key==='/bundle.js') return route.fulfill({contentType:'text/javascript',body:outputFiles[0].text})
      if(key.endsWith('/models')) return json({models,families:[{id:'krea2',label:'Krea',order:1},{id:'flux2',label:'Flux',order:2}]})
      if(key.endsWith('/model-visibility')) return json({configured:true,enabled_models:models.map(m=>m.model_type)})
      if(key.endsWith('/studio-preferences')) return json({configured:true,generation_mode:'image',studio_image_workflow:'generate',selected_model_per_mode:{image:idA}})
      if(key.includes('/model-options/')){
        optionRequests++
        const id=key.split('/').pop()
        const base=[baseA,baseB].find(m=>m.model_type===id || m.krea_identity_variants.some(v=>v.variant_id===id))
        if(id===imported && hold){hold();await new Promise(resolve=>{release=resolve})}
        return json({model_type:id,image_outputs:true,krea_identity_variants:base?.krea_identity_variants.map(v=>({...v,
          structural_status:'structurally_compatible',missing_components:missing && v.adapter_version==='v2_r128'?['adapter']:[]}))})
      }
      return json({loras:[],items:[],jobs:[],configured:true})
    })
    await page.goto('http://krea.test')
    const selected=id=>page.waitForFunction(id=>window.store.getState().params.model_type===id,id)
    const pick=async name=>{
      await page.getByRole('button',{name:'Choose model'}).click()
      await page.getByTitle(name,{exact:true}).click()
    }
    await selected(idA)
    await page.evaluate(()=>window.store.setState({imageRefs:[new File(['ref'],'ref.png')]}))
    const description = async control => {
      const id = await control.getAttribute('aria-describedby')
      assert.ok(id)
      return page.locator('[id="' + id + '"]')
    }
    const checkPlacementHelp = async () => {
      const subject = page.getByRole('combobox',{name:/Subject placement/})
      const help = await description(subject)
      await subject.selectOption('aligned')
      assert.match(await help.innerText(), /preserve its layout/)
      await subject.selectOption('beside')
      assert.match(await help.innerText(), /freedom to change pose or position/)
      await subject.selectOption('bag of features')
      assert.match(await help.innerText(), /one position at the canvas center/)
    }
    await checkPlacementHelp()
    await pick('Imported');await selected(idB)
    await pick('Stock');await selected(idA)
    await page.waitForFunction(id=>window.store.getState().modelOptions?.model_type===id,idA)
    const before=optionRequests
    await pick('Stock')
    assert.equal(optionRequests,before);await selected(idA)
    missing=true
    await pick('Imported');await page.getByText('Missing adapter',{exact:true}).waitFor()
    await selected(idA);missing=false
    const waiting=new Promise(resolve=>{hold=resolve})
    await pick('Imported');await waiting
    await page.getByLabel('Krea generation mode').selectOption(stock)
    hold=null;release()
    await selected(stock)
    await page.getByTitle(/Remove the references to use Text-to-image/).first().waitFor()
    assert.equal(await page.evaluate(()=>window.store.getState().imageRefs.length),1)
    await page.evaluate(id=>window.store.getState().selectModel(id),'flux2_klein_9b')
    await selected(edit)
    await page.evaluate(()=>window.store.getState().selectModel('fibo2_dev'))
    await selected('fibo2_dev')
    await pick('Imported');await selected(imported)
    assert.equal(await page.getByLabel('Krea generation mode').inputValue(),imported)
    assert.equal(await page.evaluate(()=>window.store.getState().imageRefs.length),1)
    const modes=page.getByLabel('Krea generation mode')
    await modes.selectOption({label:'Identity Edit V2 Full (structurally compatible)'})
    await pick('Stock');await selected(baseA.krea_identity_variants[2].variant_id)
    await pick('Imported');await selected(baseB.krea_identity_variants[2].variant_id)
    await checkPlacementHelp()
    await page.evaluate(()=>window.store.setState(state=>({imageRefs:[...state.imageRefs,new File(['scene'],'scene.png')]})))
    const scene = page.getByRole('combobox',{name:/Scene placement/})
    const subject = page.getByRole('combobox',{name:/Subject placement/})
    const sceneHelp = await description(scene)
    await scene.selectOption('beside')
    assert.match(await sceneHelp.innerText(), /freedom to change pose or position/)
    assert.match(await (await description(subject)).innerText(), /one position at the canvas center/)
    await page.evaluate(()=>window.store.setState(state=>({imageRefs:state.imageRefs.slice(0,1)})))
    // v1.2 follows the same exact-version rule, even with V2 available.
    await page.getByLabel('Krea generation mode').selectOption(baseB.krea_identity_variants[0].variant_id)
    await pick('Stock');await selected(baseA.krea_identity_variants[0].variant_id)
    assert.equal(await page.getByRole('combobox',{name:/placement/}).count(),0)
    const pendingWorkflow=new Promise(resolve=>{hold=resolve})
    await pick('Imported');await pendingWorkflow
    await page.evaluate(()=>window.store.getState().setStudioImageWorkflow('inpaint'))
    const workflowChoice=await page.evaluate(()=>window.store.getState().params.model_type)
    const response=page.waitForResponse(r=>r.url().endsWith('/model-options/'+imported))
    hold=null;release();await (await response).finished()
    await selected(workflowChoice)
    assert.equal(await page.evaluate(()=>window.store.getState().studioImageWorkflow),'inpaint')
    console.log('Mounted Krea selection A-F, stale lookup and base selection with references passed')
  } finally {await browser.close()}
}
main().catch(error=>{console.error(error);process.exitCode=1})
