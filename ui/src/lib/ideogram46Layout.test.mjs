import assert from 'node:assert/strict'
import test from 'node:test'
import { createJiti } from 'jiti'

const jiti = createJiti(import.meta.url)
const {
  ideogram46BoxProblem,
  ideogram46BoxStyle,
  ideogram46CanvasPoint,
  isIdeogram46Box,
  parseIdeogram46Caption,
  parseIdeogram46Size,
  serializeIdeogram46Caption,
  validateIdeogram46Caption,
} = await jiti.import('./ideogram46Layout.ts')

const canvas = { width: 1024, height: 1536 }

test('plain prompts become the high-level description without rewriting their text', () => {
  const source = 'A poster that says “Good morning” with a small sun.'
  const parsed = parseIdeogram46Caption(source)

  assert.equal(parsed.plain, true)
  assert.equal(parsed.document.high_level_description, source)
  assert.deepEqual(parsed.document.compositional_deconstruction, { background: '', elements: [] })
})

test('valid JSON captions retain extra fields and serialize text elements in canonical key order', () => {
  const source = JSON.stringify({
    high_level_description: 'A bakery poster',
    custom_extension: { preserved: true },
    style_description: { aesthetics: 'warm', lighting: 'soft', art_style: 'screen print', medium: 'graphic_design', vendor_hint: 'keep me' },
    compositional_deconstruction: {
      background: 'Cream paper',
      elements: [{
        type: 'text', bbox: [100, 120, 340, 860], text: 'OPEN DAILY', desc: 'Bold red lettering', color_palette: ['#C44B3D'], custom_element_hint: 7,
      }],
      vendor_layout_hint: 'preserve this too',
    },
  })
  const parsed = parseIdeogram46Caption(source)
  const serialized = serializeIdeogram46Caption(parsed.document)
  const output = JSON.parse(serialized)

  assert.equal(parsed.plain, false)
  assert.deepEqual(output.custom_extension, { preserved: true })
  assert.equal(output.style_description.vendor_hint, 'keep me')
  assert.equal(output.compositional_deconstruction.vendor_layout_hint, 'preserve this too')
  assert.equal(output.compositional_deconstruction.elements[0].custom_element_hint, 7)
  assert.deepEqual(Object.keys(output.compositional_deconstruction.elements[0]).slice(0, 5), [
    'type', 'bbox', 'text', 'desc', 'color_palette',
  ])
  assert.deepEqual(validateIdeogram46Caption(parsed.document), [])
})

test('malformed JSON is surfaced as an error that says the prompt remains untouched', () => {
  assert.throws(
    () => parseIdeogram46Caption('{"high_level_description": "unfinished"'),
    /JSON is invalid.*unchanged/i,
  )
})

test('bounding boxes use integer normalized yxyx coordinates within 0–1000', () => {
  assert.equal(isIdeogram46Box([20, 120, 940, 880]), true)
  assert.equal(isIdeogram46Box([20, 120, 20, 880]), false)
  assert.equal(isIdeogram46Box([20, 120, 940, 1001]), false)
  assert.equal(isIdeogram46Box([20.5, 120, 940, 880]), false)
  assert.match(ideogram46BoxProblem([700, 10, 300, 900]), /top.*bottom/i)
  assert.deepEqual(ideogram46BoxStyle([100, 200, 300, 800]), {
    top: '10%', left: '20%', height: '20%', width: '60%',
  })
})

test('canvas points map to normalized yxyx coordinates and clamp at canvas edges', () => {
  const rect = { left: 10, top: 20, width: 200, height: 300 }
  assert.deepEqual(ideogram46CanvasPoint(110, 170, rect), [500, 500])
  assert.deepEqual(ideogram46CanvasPoint(500, -20, rect), [0, 1000])
})

test('resolution parsing preserves the requested canvas aspect ratio', () => {
  assert.deepEqual(parseIdeogram46Size('1024x1536'), canvas)
  assert.deepEqual(parseIdeogram46Size('768 × 1024'), { width: 768, height: 1024 })
  assert.deepEqual(parseIdeogram46Size(undefined), { width: 1024, height: 1024 })
})

test('caption validation checks required text and each optional region', () => {
  const document = parseIdeogram46Caption('A simple prompt').document
  document.compositional_deconstruction.background = '  '
  document.compositional_deconstruction.elements = [
    { type: 'text', bbox: [-1, 50, 500, 900], text: '', desc: '', color_palette: ['#fff'] },
  ]

  const issues = validateIdeogram46Caption(document)
  assert.match(issues.join(' '), /background/i)
  assert.match(issues.join(' '), /0–1000/)
  assert.match(issues.join(' '), /literal text/i)
  assert.match(issues.join(' '), /description/i)
  assert.match(issues.join(' '), /uppercase #RRGGBB/i)
})
