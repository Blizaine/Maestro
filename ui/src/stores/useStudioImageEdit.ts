import { create } from 'zustand'
import { getFileUrl, uploadImage } from '../api/client'

export interface StudioImageEditAsset {
  id: string
  label: string
  url: string
  path?: string
  parentId?: string
}

export type ImageEditReferenceRole = 'Subject' | 'Product' | 'Style' | 'Scene'

export const imageEditReferenceRoles: readonly ImageEditReferenceRole[] = ['Subject', 'Product', 'Style', 'Scene']

export interface ImageEditReference extends StudioImageEditAsset {
  role: ImageEditReferenceRole
}

export interface StudioImageEditSession {
  id: string
  sourceId: string
  versions: StudioImageEditAsset[]
  references: ImageEditReference[]
  preserve: boolean
  lastJobId?: string
}

export interface StudioImageEditReceipt {
  sessionId: string
  source: StudioImageEditAsset
  original: StudioImageEditAsset
  references: ImageEditReference[]
  preserve: boolean
  instruction: string
  mask?: { url: string; path?: string }
}

function localImageEditUrl(value: unknown): value is string {
  if (typeof value !== 'string' || !value.startsWith('/api/v1/')) return false
  const url = new URL(value, window.location.origin)
  return url.origin === window.location.origin && /^\/api\/v1\/(file|uploads)\/.+/.test(url.pathname)
}

function readAsset(value: unknown): StudioImageEditAsset | undefined {
  if (!value || typeof value !== 'object') return undefined
  const { id, label, url, parentId } = value as Partial<StudioImageEditAsset>
  if (typeof id !== 'string' || typeof label !== 'string' || !localImageEditUrl(url)) return undefined
  return { id, label, url, parentId: typeof parentId === 'string' ? parentId : undefined }
}

export function readStudioImageEditReceipt(value: unknown): StudioImageEditReceipt | undefined {
  if (!value || typeof value !== 'object') return undefined
  const { sessionId, source, original, references, preserve, instruction, mask } = value as Partial<StudioImageEditReceipt>
  const safeSource = readAsset(source)
  const safeOriginal = readAsset(original)
  if (!safeSource || !safeOriginal || typeof sessionId !== 'string' || typeof instruction !== 'string') return undefined
  return {
    sessionId, source: safeSource, original: safeOriginal, instruction, preserve: preserve !== false,
    references: Array.isArray(references) ? references.flatMap(reference => {
      const asset = readAsset(reference)
      return asset && imageEditReferenceRoles.includes(reference.role) ? [{ ...asset, role: reference.role }] : []
    }) : [],
    mask: localImageEditUrl(mask?.url) ? { url: mask.url } : undefined,
  }
}

interface PendingImageEdit {
  receipt: StudioImageEditReceipt
  workspace?: string
}

const storageKey = 'maestro-studio-image-edits'

function restore() {
  const empty = { sessionId: null as string | null, sessions: [] as StudioImageEditSession[],
    pending: {} as Record<string, PendingImageEdit> }
  try {
    const data = JSON.parse(localStorage.getItem(storageKey) ?? 'null')
    if (!data || !Array.isArray(data.sessions)) return empty
    const sessions = data.sessions.filter((session: StudioImageEditSession) => (
      typeof session?.id === 'string' && Array.isArray(session.versions)
      && Array.isArray(session.references)
      && session.versions.some(asset => asset?.id === session.sourceId)
    ))
    return {
      sessionId: sessions.some((session: StudioImageEditSession) => session.id === data.sessionId)
        ? String(data.sessionId) : null,
      sessions,
      pending: data.pending && typeof data.pending === 'object' ? data.pending : {},
    } as typeof empty
  } catch {
    return empty
  }
}

export function studioImageEditAssetId() {
  return globalThis.crypto?.randomUUID?.() ?? (Date.now().toString(36) + Math.random().toString(36).slice(2))
}

interface StudioImageEditState {
  sessionId: string | null
  sessions: StudioImageEditSession[]
  pending: Record<string, PendingImageEdit>
  mask: File | { url: string; path?: string } | null
  maskPending: boolean
  showGallery: boolean
  begin: (source: StudioImageEditAsset) => void
  reopen: (receipt: StudioImageEditReceipt, result?: StudioImageEditAsset, useResultAsSource?: boolean, openCanvas?: boolean) => void
  useVersion: (id: string) => void
  addReference: (reference: ImageEditReference) => void
  removeReference: (id: string) => void
  setReferenceRole: (id: string, role: ImageEditReferenceRole) => void
  setPreserve: (preserve: boolean) => void
  setMask: (mask: StudioImageEditState['mask']) => void
  setMaskPending: (maskPending: boolean) => void
  setShowGallery: (show: boolean) => void
  track: (id: string, receipt: StudioImageEditReceipt, workspace?: string) => void
  finish: (id: string, paths: string[]) => void
}

export const activeImageEditSession = (state: StudioImageEditState) =>
  state.sessions.find(session => session.id === state.sessionId)

export function imageEditReferenceNotes(references: readonly ImageEditReference[]) {
  return [
    'Image 1 is the base image.',
    ...references.map((reference, index) => `Image ${index + 2} is the ${reference.role.toLowerCase()} reference.`),
  ].join(' ')
}

export const useStudioImageEdit = create<StudioImageEditState>((set, get) => {
  const persist = () => {
    try {
      const { sessionId, sessions, pending } = get()
      localStorage.setItem(storageKey, JSON.stringify({ sessionId, sessions, pending }))
    } catch {
      // Generated images and their edit settings are still saved by Maestro.
    }
  }
  const updateSession = (update: (session: StudioImageEditSession) => StudioImageEditSession) => {
    const { sessionId, sessions } = get()
    set({ sessions: sessions.map(session => session.id === sessionId ? update(session) : session) })
    persist()
  }
  return {
    ...restore(),
    mask: null,
    maskPending: false,
    showGallery: true,
    begin(source) {
      const existing = get().sessions.find(session => session.versions.some(asset => asset.id === source.id))
      if (existing) {
        set({ sessionId: existing.id, showGallery: false })
        get().useVersion(source.id)
      } else {
        const session: StudioImageEditSession = {
          id: studioImageEditAssetId(), sourceId: source.id, versions: [source], references: [], preserve: true,
        }
        set(state => ({ sessionId: session.id, sessions: [...state.sessions, session], mask: null, maskPending: false, showGallery: false }))
        persist()
      }
    },
    reopen(receipt, result, useResultAsSource = true, openCanvas = true) {
      const existing = get().sessions.find(session => session.id === receipt.sessionId)
      const versions = [...(existing?.versions ?? [receipt.original])]
      if (!versions.some(asset => asset.id === receipt.source.id)) versions.push(receipt.source)
      if (result && !versions.some(asset => asset.id === result.id)) {
        versions.push({ ...result, parentId: receipt.source.id })
      }
      const useResult = useResultAsSource && Boolean(result)
      const session: StudioImageEditSession = {
        id: receipt.sessionId, sourceId: useResult && result ? result.id : receipt.source.id, versions,
        references: receipt.references, preserve: receipt.preserve,
      }
      set(state => ({ sessionId: session.id, showGallery: !openCanvas, mask: useResult ? null : receipt.mask ?? null, maskPending: false,
        sessions: [...state.sessions.filter(item => item.id !== session.id), session] }))
      persist()
    },
    useVersion(id) {
      const session = activeImageEditSession(get())
      if (!session?.versions.some(asset => asset.id === id)) return
      if (session.sourceId !== id) set({ mask: null, maskPending: false })
      updateSession(item => ({ ...item, sourceId: id }))
    },
    addReference(reference) {
      updateSession(session => session.references.some(asset => asset.id === reference.id)
        ? session : { ...session, references: [...session.references, reference] })
    },
    removeReference(id) {
      updateSession(session => ({ ...session, references: session.references.filter(asset => asset.id !== id) }))
    },
    setReferenceRole(id, role) {
      updateSession(session => ({ ...session,
        references: session.references.map(asset => asset.id === id ? { ...asset, role } : asset) }))
    },
    setPreserve(preserve) {
      updateSession(session => ({ ...session, preserve }))
    },
    setMask: mask => set({ mask, maskPending: false }),
    setMaskPending: maskPending => set({ maskPending }),
    setShowGallery: showGallery => set({ showGallery }),
    track(id, receipt, workspace) {
      set(state => ({
        pending: { ...state.pending, [id]: { receipt, workspace } },
        sessions: state.sessions.map(session => session.id === receipt.sessionId
          ? { ...session, lastJobId: id } : session),
      }))
      persist()
    },
    finish(id, paths) {
      const entry = get().pending[id]
      if (!entry) return
      const pending = { ...get().pending }
      delete pending[id]
      const { receipt, workspace } = entry
      const results = paths.flatMap(path => {
        const label = path.split(/[\\/]/).pop()
        if (!label || !/\.(?:png|jpe?g|webp)$/i.test(label)) return []
        const url = getFileUrl(label, workspace)
        return [{ id: url, label, url, parentId: receipt.source.id }]
      })
      set(state => ({ pending, sessions: state.sessions.map(session => {
        if (session.id !== receipt.sessionId) return session
        const known = new Set(session.versions.map(asset => asset.id))
        return { ...session, versions: [...session.versions, ...results.filter(asset => !known.has(asset.id))] }
      }) }))
      persist()
    },
  }
})

export async function uploadImageEditAsset(file: File): Promise<StudioImageEditAsset & { path: string }> {
  const { path, url } = await uploadImage(file, { reuseIdentical: true })
  return { id: url, path, url, label: file.name }
}

export async function imageEditAssetPath(asset: StudioImageEditAsset): Promise<string> {
  if (asset.path) return asset.path
  if (!localImageEditUrl(asset.url)) throw new Error('Choose an image from this Maestro gallery.')
  const response = await fetch(asset.url)
  if (!response.ok) throw new Error('This edit source could not be opened. Choose an available image.')
  const blob = await response.blob()
  return (await uploadImageEditAsset(new File([blob], asset.label, { type: blob.type }))).path
}
