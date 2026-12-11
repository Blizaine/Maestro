interface GalleryAudioGraph {
  source: MediaElementAudioSourceNode | null
  analyser: AnalyserNode | null
  generation: number
}

// Gallery cards own their audio graph separately from editor and notification audio.
let audioContext: AudioContext | null = null
const graphs = new WeakMap<HTMLAudioElement, GalleryAudioGraph>()

function getAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null
  if (audioContext) return audioContext.state === 'closed' ? null : audioContext

  try {
    const Constructor = window.AudioContext
      || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
    if (!Constructor) return null
    audioContext = new Constructor()
    return audioContext
  } catch {
    return null
  }
}

function isConnectedAndSameOrigin(element: HTMLAudioElement): boolean {
  if (typeof window === 'undefined' || !element.isConnected) return false

  try {
    const pageOrigin = window.location.origin
    if (!pageOrigin || pageOrigin === 'null') return false
    const mediaUrl = element.currentSrc || element.src
    if (!mediaUrl) return false
    return new URL(mediaUrl, element.ownerDocument.baseURI).origin === pageOrigin
  } catch {
    return false
  }
}

function getGraph(element: HTMLAudioElement): GalleryAudioGraph {
  let graph = graphs.get(element)
  if (!graph) {
    graph = {
      source: null,
      analyser: null,
      generation: 0,
    }
    graphs.set(element, graph)
  }
  return graph
}

async function resumeContext(context: AudioContext): Promise<boolean> {
  if (context.state === 'closed') return false

  try {
    if (context.state !== 'running') await context.resume()
    return context.state === 'running'
  } catch {
    return false
  }
}

/** Prepare analysis from a user-initiated play path without changing native media controls. */
export async function prepareGalleryAudioSpectrum(element: HTMLAudioElement): Promise<AnalyserNode | null> {
  if (!isConnectedAndSameOrigin(element)) return null
  const graph = getGraph(element)
  const generation = graph.generation
  const context = getAudioContext()
  // Let a new gesture attempt resume even when an earlier call is pending.
  if (!context || !(await resumeContext(context))) return null

  // A card can unmount while resume() is pending.
  if (graph.generation !== generation || !isConnectedAndSameOrigin(element)) return null
  if (graph.analyser) return graph.analyser

  try {
    const analyser = context.createAnalyser()
    analyser.fftSize = 4096
    analyser.smoothingTimeConstant = 0.74
    analyser.minDecibels = -90
    analyser.maxDecibels = -20

    // Route the audible signal directly to the output. The analyser reads
    // a second connection with no output, so it cannot double the volume.
    const source = graph.source ?? context.createMediaElementSource(element)
    graph.source = source
    source.connect(context.destination)
    source.connect(analyser)
    graph.analyser = analyser
    return analyser
  } catch {
    return null
  }
}

/** Disconnect analysis when a Gallery card leaves the page. */
export function releaseGalleryAudioSpectrum(element: HTMLAudioElement): void {
  const graph = graphs.get(element)
  if (!graph) return

  graph.generation += 1
  graph.source?.disconnect()
  graph.analyser = null
}
