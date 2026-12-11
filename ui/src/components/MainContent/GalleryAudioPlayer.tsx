import { useEffect, useRef, useState, type RefObject, type SyntheticEvent } from 'react'
import { Pause, Play } from 'lucide-react'
import { prepareGalleryAudioSpectrum, releaseGalleryAudioSpectrum } from '../../lib/galleryAudioSpectrum'
import './GalleryAudioPlayer.css'

type PlaybackState = 'paused' | 'buffering' | 'playing'

const REDUCED_MOTION = '(prefers-reduced-motion: reduce)'
const FRAME_INTERVAL = 1000 / 30

interface GalleryAudioPlayerProps {
  audioRef: RefObject<HTMLAudioElement | null>
  name: string
  src: string
  onPlay: (event: SyntheticEvent<HTMLAudioElement>) => void
}

function SpectrumArtwork({ analyser, playing }: { analyser: AnalyserNode | null; playing: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    const context = canvas?.getContext('2d')
    if (!canvas || !context) return

    const motion = window.matchMedia(REDUCED_MOTION)
    const frequencies = analyser ? new Uint8Array(analyser.frequencyBinCount) : null
    let frame = 0
    let lastDraw = 0
    let visible = false
    let width = 0
    let height = 0
    let ratio = 1
    let accent = ''
    let highlight = ''

    function draw(active: boolean) {
      if (!context || !width || !height) return
      context.setTransform(ratio, 0, 0, ratio, 0, 0)
      context.clearRect(0, 0, width, height)
      const pairs = Math.max(13, Math.min(52, Math.floor(width / 15)))
      const span = width * 0.9
      const left = (width - span) / 2
      const baseline = height * 0.54
      const pitch = span / (pairs * 2)
      const gradient = context.createLinearGradient(left, 0, left + span, 0)
      gradient.addColorStop(0, highlight)
      gradient.addColorStop(0.34, accent)
      gradient.addColorStop(0.66, accent)
      gradient.addColorStop(1, highlight)
      context.strokeStyle = gradient
      context.lineWidth = Math.max(1.5, Math.min(5, pitch * 0.48))
      context.lineCap = 'round'
      if (active && analyser && frequencies) analyser.getByteFrequencyData(frequencies)

      for (let band = 0; band < pairs; band += 1) {
        const position = band / pairs
        let level = (0.24 + 0.26 * Math.abs(Math.sin(band * 1.64) * Math.cos(band * 0.41)))
          * (1 - position) ** 1.5
        if (active && analyser && frequencies) {
          const hzPerBin = analyser.context.sampleRate / analyser.fftSize
          // Logarithmic bands give bass and speech fundamentals space on the canvas.
          const start = Math.floor(38 * 270 ** position / hzPerBin)
          const end = Math.max(start + 1, Math.ceil(38 * 270 ** ((band + 1) / pairs) / hzPerBin))
          let peak = 0
          for (let bin = start; bin < Math.min(end, frequencies.length); bin += 1) {
            peak = Math.max(peak, frequencies[bin])
          }
          level = (peak / 255) ** 1.65 * (1 - position * 0.33)
        }
        const halfHeight = Math.max(1, height * 0.39 * level)
        const distance = (band + 0.5) * pitch
        context.globalAlpha = active ? 0.22 + 0.75 * level : 0.55 - position * 0.22
        context.beginPath()
        context.moveTo(width / 2 - distance, baseline - halfHeight)
        context.lineTo(width / 2 - distance, baseline + halfHeight)
        context.moveTo(width / 2 + distance, baseline - halfHeight)
        context.lineTo(width / 2 + distance, baseline + halfHeight)
        context.stroke()
      }
      context.globalAlpha = 1
    }

    function canAnimate() {
      return playing && !!analyser && visible && !document.hidden && !motion.matches
    }

    function tick(now: number) {
      frame = 0
      if (!canAnimate()) return
      if (now - lastDraw >= FRAME_INTERVAL) {
        draw(true)
        lastDraw = now
      }
      frame = window.requestAnimationFrame(tick)
    }

    function update() {
      if (frame) window.cancelAnimationFrame(frame)
      const active = canAnimate()
      draw(active)
      frame = active ? window.requestAnimationFrame(tick) : 0
    }

    function measure() {
      if (!canvas) return
      const style = window.getComputedStyle(canvas)
      accent = style.getPropertyValue('--color-accent-blue').trim() || '#ff985f'
      highlight = style.getPropertyValue('--color-accent-cool-to').trim() || accent
      width = canvas.clientWidth
      height = canvas.clientHeight
      ratio = Math.min(2, window.devicePixelRatio || 1)
      canvas.width = Math.round(width * ratio)
      canvas.height = Math.round(height * ratio)
      update()
    }

    const sizeObserver = new ResizeObserver(measure)
    sizeObserver.observe(canvas)
    const intersectionObserver = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting
      update()
    })
    intersectionObserver.observe(canvas)
    const themeObserver = new MutationObserver(measure)
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    document.addEventListener('visibilitychange', update)
    motion.addEventListener('change', update)
    measure()

    return () => {
      if (frame) window.cancelAnimationFrame(frame)
      sizeObserver.disconnect()
      intersectionObserver.disconnect()
      themeObserver.disconnect()
      document.removeEventListener('visibilitychange', update)
      motion.removeEventListener('change', update)
    }
  }, [analyser, playing])

  return <canvas ref={canvasRef} aria-hidden="true" className="gallery-audio-player__spectrum" />
}

export function GalleryAudioPlayer({ audioRef, name, src, onPlay }: GalleryAudioPlayerProps) {
  const [playback, setPlayback] = useState<PlaybackState>('paused')
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null)
  const started = playback !== 'paused'

  useEffect(() => {
    const element = audioRef.current
    return () => {
      if (element) releaseGalleryAudioSpectrum(element)
    }
  }, [audioRef])

  function prepareSpectrum(element: HTMLAudioElement) {
    if (window.matchMedia(REDUCED_MOTION).matches) return
    void prepareGalleryAudioSpectrum(element).then(next => {
      if (next && audioRef.current === element && element.isConnected) setAnalyser(next)
    })
  }

  function togglePlayback(event: SyntheticEvent<HTMLButtonElement>) {
    event.stopPropagation()
    const element = audioRef.current
    if (!element) return
    if (!element.paused && !element.ended) {
      element.pause()
      return
    }
    prepareSpectrum(element)
    void element.play().catch(() => setPlayback('paused'))
  }

  return (
    <div className="gallery-audio-player">
      <div className="gallery-audio-player__art">
        <SpectrumArtwork analyser={analyser} playing={playback === 'playing'} />
        <button
          type="button"
          className="gallery-audio-player__play"
          aria-label={started ? `Pause ${name}` : `Play ${name}`}
          title={started ? 'Pause audio' : 'Play audio'}
          onClick={togglePlayback}
        >
          {started ? <Pause size={20} fill="currentColor" /> : <Play size={20} fill="currentColor" />}
        </button>
      </div>
      <div className="gallery-audio-player__controls">
        <p title={name}>{name}</p>
        <audio
          ref={audioRef}
          src={src}
          aria-label={name}
          controls
          preload="metadata"
          data-gallery-media="true"
          onPointerUp={event => {
            if (!event.currentTarget.paused) prepareSpectrum(event.currentTarget)
          }}
          onPlay={event => {
            onPlay(event)
            setPlayback('buffering')
            prepareSpectrum(event.currentTarget)
          }}
          onPlaying={event => {
            setPlayback('playing')
            prepareSpectrum(event.currentTarget)
          }}
          onWaiting={() => setPlayback('buffering')}
          onPause={() => setPlayback('paused')}
          onEnded={() => setPlayback('paused')}
          onEmptied={() => setPlayback('paused')}
          onError={() => setPlayback('paused')}
        />
      </div>
    </div>
  )
}
