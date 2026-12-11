export type Ideogram46Box = [number, number, number, number]

export interface Ideogram46Size {
  width: number
  height: number
}

export interface Ideogram46CanvasRect {
  left: number
  top: number
  width: number
  height: number
}

export interface Ideogram46Element extends Record<string, unknown> {
  type?: string
  bbox?: unknown
  text?: unknown
  desc?: unknown
  color_palette?: unknown
}

export interface Ideogram46Composition extends Record<string, unknown> {
  background?: unknown
  elements: Ideogram46Element[]
}

export interface Ideogram46Caption extends Record<string, unknown> {
  high_level_description?: unknown
  style_description?: unknown
  compositional_deconstruction: Ideogram46Composition
}

export interface ParsedIdeogram46Caption {
  document: Ideogram46Caption
  plain: boolean
}

const HEX_COLOR = /^#[0-9A-F]{6}$/

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

export function emptyIdeogram46Caption(description = ''): Ideogram46Caption {
  return {
    high_level_description: description,
    compositional_deconstruction: { background: '', elements: [] },
  }
}

function invalidCaption(message: string): Error {
  return new Error(`${message} The source prompt is unchanged.`)
}

function jsonError(error: unknown, source: string): Error {
  const detail = error instanceof Error ? error.message : String(error)
  const position = /position\s+(\d+)/i.exec(detail)
  if (!position) return invalidCaption(`Ideogram 4.6 prompt JSON is invalid. ${detail}`)
  const offset = Math.min(Number(position[1]), source.length)
  const before = source.slice(0, offset)
  const line = before.split('\n').length
  const column = offset - before.lastIndexOf('\n')
  return invalidCaption(`Ideogram 4.6 prompt JSON is invalid at line ${line}, column ${column}. ${detail}`)
}

export function parseIdeogram46Caption(source: string): ParsedIdeogram46Caption {
  const trimmed = source.trim()
  if (!trimmed || !/^[{[]/.test(trimmed)) {
    if (/^[\s]*["']?(?:high_level_description|style_description|compositional_deconstruction)["']?\s*:/i.test(trimmed)) {
      throw invalidCaption('This looks like a structured Ideogram 4.6 caption but is missing its opening object brace.')
    }
    return { document: emptyIdeogram46Caption(source), plain: true }
  }

  let value: unknown
  try {
    value = JSON.parse(trimmed)
  } catch (error) {
    throw jsonError(error, trimmed)
  }
  if (!isRecord(value)) {
    throw invalidCaption('A structured Ideogram 4.6 caption must be a JSON object.')
  }

  const composition = value.compositional_deconstruction
  if (!isRecord(composition) || !Array.isArray(composition.elements)) {
    throw invalidCaption('Expected compositional_deconstruction with an elements array.')
  }
  if (composition.elements.some(element => !isRecord(element))) {
    throw invalidCaption('Every compositional_deconstruction element must be a JSON object.')
  }

  return { document: value as unknown as Ideogram46Caption, plain: false }
}

export function isIdeogram46Box(value: unknown): value is Ideogram46Box {
  if (!Array.isArray(value) || value.length !== 4 || !value.every(Number.isInteger)) return false
  const [yMin, xMin, yMax, xMax] = value as number[]
  return yMin >= 0 && xMin >= 0 && yMax <= 1000 && xMax <= 1000 && yMin < yMax && xMin < xMax
}

export function ideogram46BoxProblem(value: unknown): string {
  if (!Array.isArray(value) || value.length !== 4 || !value.every(Number.isFinite)) {
    return 'Enter four finite numbers in [ymin, xmin, ymax, xmax] order.'
  }
  if (!value.every(Number.isInteger)) return 'Use integer corners in [ymin, xmin, ymax, xmax] order.'
  const [yMin, xMin, yMax, xMax] = value as number[]
  if (yMin >= yMax || xMin >= xMax) return 'The top and left corners must come before the bottom and right corners.'
  const problems: string[] = []
  if (yMin < 0 || yMax > 1000) problems.push('Y corners must stay in the 0–1000 range')
  if (xMin < 0 || xMax > 1000) problems.push('X corners must stay in the 0–1000 range')
  return problems.join('; ')
}

export function parseIdeogram46BoxDraft(value: string): Ideogram46Box | null {
  try {
    const parsed: unknown = JSON.parse(value)
    return Array.isArray(parsed) && parsed.length === 4 && parsed.every(Number.isFinite)
      ? parsed as Ideogram46Box
      : null
  } catch {
    return null
  }
}

export function ideogram46BoxStyle(box: Ideogram46Box) {
  return {
    top: `${box[0] / 10}%`,
    left: `${box[1] / 10}%`,
    height: `${(box[2] - box[0]) / 10}%`,
    width: `${(box[3] - box[1]) / 10}%`,
  }
}

export function ideogram46CanvasPoint(
  clientX: number,
  clientY: number,
  rect: Ideogram46CanvasRect,
): [number, number] {
  const x = rect.width > 0 ? ((clientX - rect.left) / rect.width) * 1000 : 0
  const y = rect.height > 0 ? ((clientY - rect.top) / rect.height) * 1000 : 0
  return [
    Math.max(0, Math.min(1000, Math.round(y))),
    Math.max(0, Math.min(1000, Math.round(x))),
  ]
}

export function parseIdeogram46Size(resolution: string | null | undefined): Ideogram46Size {
  const match = /^(\d+)\s*[x×]\s*(\d+)$/i.exec(String(resolution || '').trim())
  if (match) {
    const width = Number(match[1])
    const height = Number(match[2])
    if (Number.isSafeInteger(width) && width > 0 && Number.isSafeInteger(height) && height > 0) return { width, height }
  }
  return { width: 1024, height: 1024 }
}

export function isIdeogram46Color(value: unknown): value is string {
  return typeof value === 'string' && HEX_COLOR.test(value)
}

function colorPaletteProblem(value: unknown): string {
  if (!Array.isArray(value)) return 'Color palette must be a list of uppercase #RRGGBB colors.'
  if (value.length > 5) return 'Each element may have up to five color swatches.'
  if (!value.every(isIdeogram46Color)) return 'Use uppercase #RRGGBB colors, such as #1B1B2F.'
  return ''
}

export function validateIdeogram46Caption(document: Ideogram46Caption): string[] {
  const issues: string[] = []
  if (document.high_level_description !== undefined && typeof document.high_level_description !== 'string') {
    issues.push('High-level description must be text.')
  }
  const composition = document.compositional_deconstruction
  if (!composition || typeof composition !== 'object') {
    issues.push('Add a compositional deconstruction object.')
    return issues
  }
  if (typeof composition.background !== 'string' || !composition.background.trim()) {
    issues.push('Add a background description.')
  }
  if (!Array.isArray(composition.elements)) {
    issues.push('Elements must be a list.')
    return issues
  }

  composition.elements.forEach((element, index) => {
    const prefix = `Element ${index + 1}:`
    if (element.type !== 'obj' && element.type !== 'text') {
      issues.push(`${prefix} choose Object or Text.`)
    }
    if (typeof element.desc !== 'string' || !element.desc.trim()) {
      issues.push(`${prefix} add a description.`)
    }
    if (element.type === 'text' && (typeof element.text !== 'string' || !element.text.trim())) {
      issues.push(`${prefix} add the literal text to render.`)
    }
    if (element.bbox !== undefined) {
      const problem = ideogram46BoxProblem(element.bbox)
      if (problem) issues.push(`${prefix} ${problem}`)
    }
    if (element.color_palette !== undefined) {
      const problem = colorPaletteProblem(element.color_palette)
      if (problem) issues.push(`${prefix} ${problem}`)
    }
  })
  return issues
}

function canonicalElement(element: Ideogram46Element): Record<string, unknown> {
  const output: Record<string, unknown> = {}
  const canonicalKeys = ['type', 'bbox']
  if (element.type === 'text') canonicalKeys.push('text')
  canonicalKeys.push('desc', 'color_palette')
  for (const key of canonicalKeys) {
    if (Object.prototype.hasOwnProperty.call(element, key)) output[key] = element[key]
  }

  const knownForElement = new Set(canonicalKeys)
  for (const [key, value] of Object.entries(element)) {
    if (!knownForElement.has(key)) output[key] = value
  }
  return output
}

function canonicalComposition(composition: Ideogram46Composition): Record<string, unknown> {
  const output: Record<string, unknown> = {}
  if (Object.prototype.hasOwnProperty.call(composition, 'background')) output.background = composition.background
  if (Object.prototype.hasOwnProperty.call(composition, 'elements')) {
    output.elements = composition.elements.map(canonicalElement)
  }
  for (const [key, value] of Object.entries(composition)) {
    if (key !== 'background' && key !== 'elements') output[key] = value
  }
  return output
}

export function serializeIdeogram46Caption(document: Ideogram46Caption): string {
  return JSON.stringify({
    ...document,
    compositional_deconstruction: canonicalComposition(document.compositional_deconstruction),
  })
}
