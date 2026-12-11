import { useEffect, useState } from 'react'

export const FILMSTRIP_FRAME_COUNT = 10

export function useVideoFilmstrip(videoUrl: string | undefined, start: number, end: number) {
  const key = JSON.stringify([videoUrl, start, end])
  const [strip, setStrip] = useState<{ key: string; frames: string[]; complete: boolean } | null>(null)

  useEffect(() => {
    if (!videoUrl || !Number.isFinite(start) || !Number.isFinite(end) || end <= start) return
    const video = document.createElement('video')
    const canvas = document.createElement('canvas')
    const context = canvas.getContext('2d')
    const frames: string[] = []
    let active = true

    function release() {
      active = false
      window.clearTimeout(timeout)
      video.onloadedmetadata = video.onloadeddata = video.onseeked = video.onerror = null
      if (video.hasAttribute('src')) {
        video.removeAttribute('src')
        video.load()
      }
    }

    function finish() {
      if (active) setStrip({ key, frames: [...frames], complete: true })
      release()
    }

    function capture() {
      if (!active) return
      if (!context || !video.videoWidth || !video.videoHeight) { finish(); return }
      try {
        context.drawImage(video, 0, 0, canvas.width, canvas.height)
        frames.push(canvas.toDataURL('image/jpeg', 0.68))
      } catch {
        finish()
        return
      }
      if (frames.length === FILMSTRIP_FRAME_COUNT) { finish(); return }
      setStrip({ key, frames: [...frames], complete: false })
      seekNext()
    }

    function seekNext() {
      const sample = start + (end - start) * (frames.length + 0.5) / FILMSTRIP_FRAME_COUNT
      const last = Number.isFinite(video.duration) ? Math.max(0, video.duration - 0.001) : sample
      const time = Math.min(sample, last)
      if (Math.abs(video.currentTime - time) < 0.001) {
        if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) capture()
        else video.onloadeddata = () => { video.onloadeddata = null; capture() }
      } else video.currentTime = time
    }

    // Use the application's seekable preview. No server-side thumbnails or additional import are needed.
    video.crossOrigin = 'anonymous'
    video.muted = true
    video.playsInline = true
    video.preload = 'auto'
    video.onloadedmetadata = () => {
      const scale = Math.min(1, 128 / Math.max(video.videoWidth, video.videoHeight))
      canvas.width = Math.max(1, Math.round(video.videoWidth * scale))
      canvas.height = Math.max(1, Math.round(video.videoHeight * scale))
      seekNext()
    }
    video.onseeked = capture
    video.onerror = finish
    const timeout = window.setTimeout(finish, 15_000)
    video.src = videoUrl
    return release
  }, [videoUrl, start, end, key])

  return strip?.key === key ? strip : null
}
