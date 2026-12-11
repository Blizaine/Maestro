import { useEffect, useRef, useState } from 'react'
import type { ImageEditPoint } from './imageEditGeometry'

export type ObjectSelectionIntent = 'new' | 'include' | 'exclude'
export type ObjectSelectionScope = 'detail' | 'whole'

export interface ImageEditObjectMask {
  image: HTMLImageElement
  alpha: Uint8Array
  area: number
  score: number
}

type SelectionPoint = ImageEditPoint & { label: 0 | 1 }
type RequestMode = 'discover' | 'point'
type Selection = { points: SelectionPoint[]; masks: ImageEditObjectMask[]; index: number }
type Region = Selection & { id: number; lastActive: number; scope: ObjectSelectionScope }
type PendingTap = { point: ImageEditPoint; intent: ObjectSelectionIntent; scope: ObjectSelectionScope }

const MAX_PENDING_TAPS = 16

async function loadObjectMasks(sourceUrl: string, mode: RequestMode, points: SelectionPoint[], signal: AbortSignal) {
  const response = await fetch('/api/v1/image-edit/segment', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source_url: sourceUrl, mode, points }),
    signal,
  })
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw new Error(typeof error?.detail === 'string' ? error.detail : 'Object selection couldn’t finish. Try again.')
  }
  const { width, height, masks } = await response.json() as {
    width: number; height: number; masks: { png: string; area: number; score: number }[]
  }
  if (!Array.isArray(masks) || !Number.isInteger(width) || !Number.isInteger(height)
    || width < 1 || height < 1 || Math.max(width, height) > 1024) {
    throw new Error('Maestro received an invalid object mask.')
  }
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('The browser couldn’t open the object mask.')
  return Promise.all(masks.slice(0, mode === 'discover' ? 24 : 3).map(async (mask): Promise<ImageEditObjectMask> => {
    const image = new Image()
    image.src = `data:image/png;base64,${mask.png}`
    await image.decode()
    if (signal.aborted) throw new DOMException('Selection cancelled', 'AbortError')
    if (image.naturalWidth !== width || image.naturalHeight !== height) {
      throw new Error('The object mask doesn’t match its source preview.')
    }
    context.clearRect(0, 0, width, height)
    context.drawImage(image, 0, 0)
    const rgba = context.getImageData(0, 0, width, height).data
    const alpha = new Uint8Array(width * height)
    for (let i = 0; i < alpha.length; i++) alpha[i] = rgba[i * 4 + 3]
    return { image, alpha, area: mask.area, score: mask.score }
  }))
}

function maskContains(mask: ImageEditObjectMask, point: ImageEditPoint) {
  const { naturalWidth: width, naturalHeight: height } = mask.image
  const x = Math.min(width - 1, Math.max(0, Math.round(point.x * (width - 1))))
  const y = Math.min(height - 1, Math.max(0, Math.round(point.y * (height - 1))))
  return mask.alpha[y * width + x] >= 128
}

function maskCoverage(container: ImageEditObjectMask, contained: ImageEditObjectMask) {
  const { alpha: outer } = container
  const { alpha: inner } = contained
  if (outer.length !== inner.length) return 0
  const pixelCount = outer.length
  let innerPixels = 0
  let overlap = 0
  for (let i = 0; i < pixelCount; i++) {
    if (inner[i] < 128) continue
    innerPixels++
    if (outer[i] >= 128) overlap++
  }
  return innerPixels > 0 ? overlap / innerPixels : 0
}

function maskContainsMask(container: ImageEditObjectMask, contained: ImageEditObjectMask, minimumCoverage = 0.9) {
  return container.area > contained.area && maskCoverage(container, contained) >= minimumCoverage
}

function maskEquivalent(first: ImageEditObjectMask, second: ImageEditObjectMask) {
  const smallerArea = Math.min(first.area, second.area)
  const largerArea = Math.max(first.area, second.area)
  return smallerArea > 0
    && largerArea <= smallerArea * 1.12
    && maskCoverage(first, second) >= 0.9
    && maskCoverage(second, first) >= 0.9
}

function maskScore(mask: ImageEditObjectMask) {
  return Number.isFinite(mask.score) ? mask.score : 0
}

function uniqueMasks(masks: readonly ImageEditObjectMask[]) {
  return [...new Set(masks)]
}

function credibleMasks(masks: readonly ImageEditObjectMask[], point?: ImageEditPoint) {
  if (!masks.length) return []
  const pointHits = point ? masks.filter(mask => maskContains(mask, point)) : [...masks]
  const candidates = pointHits.length ? pointHits : [...masks]
  const bestScore = Math.max(...candidates.map(maskScore))
  const threshold = Math.max(0.36, bestScore * 0.44)
  return candidates.filter(mask => maskScore(mask) >= threshold)
}

function hasCredibleWhole(masks: readonly ImageEditObjectMask[], point: ImageEditPoint | undefined, anchor: ImageEditObjectMask) {
  return credibleMasks(masks, point).some(mask =>
    (mask.area > anchor.area * 1.12 && maskContainsMask(mask, anchor))
    || maskEquivalent(mask, anchor))
}

function rankMasks(
  masks: readonly ImageEditObjectMask[],
  scope: ObjectSelectionScope,
  point?: ImageEditPoint,
  anchor?: ImageEditObjectMask,
) {
  if (!masks.length) return []
  const allMasks = uniqueMasks(masks)
  const pointHits = point ? masks.filter(mask => maskContains(mask, point)) : [...masks]
  const candidates = pointHits.length ? pointHits : [...masks]
  const credible = credibleMasks(candidates)
  const preferred = credible.length ? credible : candidates
  const preferredSet = new Set(preferred)

  if (scope === 'whole') {
    const enclosing = anchor
      ? preferred.filter(mask => mask.area > anchor.area * 1.12 && maskContainsMask(mask, anchor))
      : []
    const equivalent = anchor ? preferred.filter(mask => maskEquivalent(mask, anchor)) : []
    const broad = enclosing.length ? enclosing : equivalent.length ? equivalent : preferred
    const broadFirst = [...broad].sort((a, b) => b.area - a.area || maskScore(b) - maskScore(a))
    const rest = allMasks
      .filter(mask => !broadFirst.includes(mask))
      .sort((a, b) => maskScore(b) - maskScore(a) || b.area - a.area)
    return uniqueMasks([...broadFirst, ...rest])
  }

  if (!credible.length) {
    return [...allMasks].sort((a, b) => maskScore(b) - maskScore(a) || a.area - b.area)
  }

  const nested = preferred.filter(child => preferred.some(parent =>
    parent !== child && parent.area > child.area && maskContainsMask(parent, child)))
  const nestedFirst = [...nested].sort((a, b) => a.area - b.area || maskScore(b) - maskScore(a))
  const credibleRest = preferred
    .filter(mask => !nestedFirst.includes(mask))
    .sort((a, b) => maskScore(b) - maskScore(a) || a.area - b.area)
  const lowerConfidence = allMasks
    .filter(mask => !preferredSet.has(mask))
    .sort((a, b) => maskScore(b) - maskScore(a) || a.area - b.area)
  return uniqueMasks([...nestedFirst, ...credibleRest, ...lowerConfidence])
}

export function useImageEditSelection(
  sourceUrl: string | undefined,
  applyMasks: (masks: readonly ImageEditObjectMask[]) => boolean,
  onMaskPendingChange?: (pending: boolean) => void,
) {
  const [detected, setDetected] = useState<ImageEditObjectMask[]>([])
  const [regions, setRegions] = useState<Region[]>([])
  const [selection, setSelection] = useState<Region | null>(null)
  const [busy, setBusy] = useState<RequestMode | null>(null)
  const [error, setError] = useState('')
  const request = useRef<{ mode: RequestMode; controller: AbortController; discarded: boolean } | null>(null)
  const regionsRef = useRef<Region[]>([])
  const activeRegionRef = useRef<Region | null>(null)
  const pointQueue = useRef<PendingTap[]>([])
  const nextRegionId = useRef(0)
  const activity = useRef(0)
  const pointPending = useRef(false)
  const pendingCallback = useRef(onMaskPendingChange)

  useEffect(() => { pendingCallback.current = onMaskPendingChange }, [onMaskPendingChange])
  useEffect(() => () => {
    pointQueue.current = []
    const active = request.current
    request.current = null
    active?.controller.abort()
    if (pointPending.current) {
      pointPending.current = false
      pendingCallback.current?.(false)
    }
  }, [sourceUrl])

  function setPointPending(pending: boolean) {
    if (pointPending.current === pending) return
    pointPending.current = pending
    pendingCallback.current?.(pending)
  }

  function selectedMasks(items: readonly Region[]) {
    return items.flatMap(region => {
      const mask = region.masks[region.index]
      return mask ? [mask] : []
    })
  }

  function mostRecentlyActive(items: readonly Region[]) {
    return items.reduce<Region | null>((latest, region) =>
      !latest || region.lastActive > latest.lastActive ? region : latest, null)
  }

  function commitRegions(items: Region[], preferredActive: Region | null) {
    if (!applyMasks(selectedMasks(items))) return false
    const active = preferredActive && items.find(region => region.id === preferredActive.id)
      || mostRecentlyActive(items)
    regionsRef.current = items
    activeRegionRef.current = active
    setRegions(items)
    setSelection(active)
    return true
  }

  function activate(region: Region) {
    return { ...region, lastActive: ++activity.current }
  }

  function cancel() {
    pointQueue.current = []
    const active = request.current
    if (active) active.discarded = true
    setBusy(null)
    setPointPending(false)
  }

  function removeRegion(id: number) {
    const current = regionsRef.current
    const removed = current.find(region => region.id === id)
    if (!removed) return
    const remaining = current.filter(region => region.id !== id)
    const preferred = activeRegionRef.current?.id === id ? null : activeRegionRef.current
    if (commitRegions(remaining, preferred)) setError('')
    else setError('The object selection couldn’t be updated. Try again.')
  }

  async function runPoint(
    points: SelectionPoint[],
    regionId: number | null,
    scope: ObjectSelectionScope,
    focusPoint?: ImageEditPoint,
    preserveWholeShape = false,
  ) {
    if (!sourceUrl || request.current) return
    const active = { mode: 'point' as const, controller: new AbortController(), discarded: false }
    request.current = active
    setBusy('point')
    try {
      const responseMasks = await loadObjectMasks(sourceUrl, 'point', points, active.controller.signal)
      if (request.current !== active || active.discarded || active.controller.signal.aborted) return
      const current = regionsRef.current
      const previous = regionId === null ? null : current.find(region => region.id === regionId) ?? null
      // A clear or removal may invalidate a queued refinement before it reaches the response.
      if (regionId !== null && !previous) return
      if (!responseMasks.length) {
        setError('No outline found at those points. Try clicking farther inside the object.')
      } else {
        const anchor = previous?.masks[previous.index]
        if (preserveWholeShape && previous && anchor && !hasCredibleWhole(responseMasks, focusPoint, anchor)) {
          const preserved = activate({ ...previous, scope })
          const next = current.map(region => region.id === preserved.id ? preserved : region)
          if (commitRegions(next, preserved)) setError('')
          else setError('The object selection couldn’t be updated. Try again.')
        } else {
          const masks = rankMasks(responseMasks, scope, focusPoint, anchor)
          const replacement: Region = activate({
            id: previous?.id ?? ++nextRegionId.current,
            points,
            masks,
            index: 0,
            lastActive: 0,
            scope,
          })
          const next = previous
            ? current.map(region => region.id === replacement.id ? replacement : region)
            : [...current, replacement]
          if (commitRegions(next, replacement)) setError('')
          else setError('No outline found at those points. Try clicking farther inside the object.')
        }
      }
    } catch (failure) {
      if (request.current === active && !active.discarded && !active.controller.signal.aborted) {
        setError(failure instanceof Error ? failure.message : 'Object selection couldn’t finish. Try again.')
      }
    } finally {
      if (request.current === active) {
        request.current = null
        setBusy(null)
        drainPointQueue()
      }
    }
  }

  async function runDiscover() {
    if (!sourceUrl || request.current || pointQueue.current.length) return
    const active = { mode: 'discover' as const, controller: new AbortController(), discarded: false }
    request.current = active
    setBusy('discover')
    setError('')
    try {
      const masks = await loadObjectMasks(sourceUrl, 'discover', [], active.controller.signal)
      if (request.current !== active || active.discarded || active.controller.signal.aborted) return
      setDetected(masks.sort((a, b) => a.area - b.area))
      if (!masks.length) setError('No distinct regions found. Click an object to select it directly.')
    } catch (failure) {
      if (request.current === active && !active.discarded && !active.controller.signal.aborted) {
        setError(failure instanceof Error ? failure.message : 'Object selection couldn’t finish. Try again.')
      }
    } finally {
      if (request.current === active) {
        request.current = null
        setBusy(null)
        drainPointQueue()
      }
    }
  }

  function drainPointQueue() {
    if (request.current) return
    while (pointQueue.current.length) {
      const tap = pointQueue.current.shift()!
      let wholeHit: Region | undefined
      if (tap.intent === 'new') {
        // If selected regions overlap, remove the most recently added matching region.
        const hit = [...regionsRef.current].reverse().find(region => {
          const mask = region.masks[region.index]
          return mask && maskContains(mask, tap.point)
        })
        if (hit && tap.scope === 'detail') {
          removeRegion(hit.id)
          continue
        }
        if (hit && tap.scope === 'whole') {
          const activeMask = hit.masks[hit.index]
          if (activeMask) {
            const cached = uniqueMasks([...hit.masks, ...detected])
            const enclosing = credibleMasks(cached, tap.point).filter(mask =>
              mask !== activeMask
              && ((mask.area > activeMask.area * 1.12 && maskContainsMask(mask, activeMask))
                || maskEquivalent(mask, activeMask)))
              .sort((a, b) => b.area - a.area || maskScore(b) - maskScore(a))
            if (enclosing.length) {
              const alternatives = rankMasks(hit.masks, 'detail', tap.point, activeMask)
              const replacement = activate({
                ...hit,
                masks: uniqueMasks([...enclosing, ...alternatives]),
                index: 0,
                scope: 'whole',
              })
              const next = regionsRef.current.map(region => region.id === hit.id ? replacement : region)
              if (commitRegions(next, replacement)) {
                setError('')
                continue
              }
            }
          }
          wholeHit = hit
        }
      }

      const selected = tap.intent === 'new' ? wholeHit ?? null : activeRegionRef.current
      const scope = tap.intent === 'new' ? tap.scope : selected?.scope ?? tap.scope
      const newPoint: SelectionPoint = {
        ...tap.point,
        label: tap.intent === 'exclude' && selected ? 0 : 1,
      }
      const points = tap.intent === 'new' || !selected ? [newPoint] : [...selected.points, newPoint]
      if (points.length > 16) {
        setError('Start a new selection to use more refinement points.')
        continue
      }
      const regionId = tap.intent === 'new' ? wholeHit?.id ?? null : selected?.id ?? null
      void runPoint(
        points,
        regionId,
        scope,
        tap.intent === 'exclude' ? undefined : tap.point,
        tap.intent === 'new' && tap.scope === 'whole' && !!wholeHit,
      )
      return
    }
    setBusy(null)
    setPointPending(false)
  }

  function choose(point: ImageEditPoint, intent: ObjectSelectionIntent, scope: ObjectSelectionScope = 'detail') {
    if (!sourceUrl) return
    const pendingRequests = pointQueue.current.length + (request.current?.mode === 'point' ? 1 : 0)
    if (pendingRequests >= MAX_PENDING_TAPS) {
      setError('Too many object selections are queued. Wait for them to finish before clicking more.')
      return
    }
    pointQueue.current.push({ point, intent, scope })
    setPointPending(true)
    setError('')
    // Discovery only supplies previews. Ignore its result once a precise tap arrives,
    // but let the request settle before starting the point request on the GPU endpoint.
    if (request.current?.mode === 'discover') request.current.discarded = true
    drainPointQueue()
  }

  function clearChoice() {
    pointQueue.current = []
    if (request.current?.mode === 'point') request.current.discarded = true
    regionsRef.current = []
    activeRegionRef.current = null
    setRegions([])
    setSelection(null)
    setError('')
    setPointPending(false)
  }

  return {
    busy, error, selection, regionCount: regions.length, detectedCount: detected.length, cancel, choose,
    discover: () => { void runDiscover() },
    previewAt: (point: ImageEditPoint) => detected.find(mask => maskContains(mask, point)),
    nextOutline: () => {
      const active = activeRegionRef.current
      if (!active || active.masks.length < 2) return
      const nextActive = activate({
        ...active,
        index: (active.index + 1) % active.masks.length,
      })
      const next = regionsRef.current.map(region => region.id === active.id ? nextActive : region)
      if (!commitRegions(next, nextActive)) setError('The object selection couldn’t be updated. Try again.')
    },
    clearChoice,
  }
}
