import { useRef, useState } from 'react'
import { Eye, EyeOff, ImagePlus, Loader2, X } from 'lucide-react'
import {
  activeImageEditSession, imageEditReferenceRoles, uploadImageEditAsset, useStudioImageEdit,
  type ImageEditReferenceRole,
} from '../../stores/useStudioImageEdit'
import { useStore } from '../../stores/useStore'
import { useIsMobileSidecar } from '../../lib/useIsMobile'
import { GalleryInput } from '../shared/GalleryInput'

const acceptedImages = 'image/png,image/jpeg,image/webp,image/bmp'
const inputButton = 'inline-flex min-h-8 items-center gap-1.5 rounded-lg border border-border bg-bg-tertiary px-2.5 py-1 text-xs text-text-secondary hover:border-border-light hover:text-text-primary disabled:opacity-45'

export function StudioImageEditInputs() {
  const isMobile = useIsMobileSidecar()
  const session = useStudioImageEdit(activeImageEditSession)
  const begin = useStudioImageEdit(state => state.begin)
  const showingGallery = useStudioImageEdit(state => state.showGallery)
  const setShowGallery = useStudioImageEdit(state => state.setShowGallery)
  const setPreserve = useStudioImageEdit(state => state.setPreserve)
  const removeReference = useStudioImageEdit(state => state.removeReference)
  const setRole = useStudioImageEdit(state => state.setReferenceRole)
  const modelReferenceLimit = useStore(state => state.modelOptions?.max_image_refs)
  const source = session?.versions.find(asset => asset.id === session.sourceId)
  const canvasOpen = !!source && !showingGallery
  const maxReferences = Math.max(0, (modelReferenceLimit ?? 10) - 1)
  const hasRoom = !!session && session.references.length < maxReferences
  const sourceInput = useRef<HTMLInputElement>(null)
  const referenceInput = useRef<HTMLInputElement>(null)
  const [uploading, setUploading] = useState<'source' | 'reference' | null>(null)
  const [error, setError] = useState('')

  async function receive(file: File, kind: 'source' | 'reference') {
    if (uploading || (kind === 'reference' && !hasRoom)) return
    setUploading(kind)
    setError('')
    try {
      const asset = await uploadImageEditAsset(file)
      if (kind === 'source') {
        begin(asset)
        if (isMobile) useStore.getState().setSidebarOpen(false)
      } else {
        const current = useStudioImageEdit.getState()
        const active = activeImageEditSession(current)
        if (active && active.id === session?.id && active.references.length < maxReferences) {
          current.addReference({ ...asset, role: 'Subject' })
        }
      }
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : 'The image could not be opened.')
    } finally {
      setUploading(null)
    }
  }

  return (
    <section aria-label="Image Edit inputs" className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-text-primary">Edit canvas</span>
        <button type="button" aria-expanded={canvasOpen}
          aria-controls="studio-image-edit-canvas" disabled={!source}
          title={!source ? 'Choose a source image to show the edit canvas' : undefined}
          onClick={() => {
            setShowGallery(canvasOpen)
            if (isMobile) useStore.getState().setSidebarOpen(false)
          }}
          className={`${inputButton} disabled:cursor-not-allowed`}>
          {canvasOpen ? <EyeOff size={13} /> : <Eye size={13} />}
          {canvasOpen ? 'Hide edit canvas' : 'Show edit canvas'}
        </button>
      </div>
      <div
        className="flex min-w-0 items-center gap-2 rounded-lg border border-border bg-bg-secondary p-2"
        onDragOver={event => event.preventDefault()}
        onDrop={event => {
          event.preventDefault()
          const file = event.dataTransfer.files.item(0)
          if (file?.type.startsWith('image/')) void receive(file, 'source')
        }}
      >
        {source && <img src={source.url} alt="" className="h-9 w-9 shrink-0 rounded-md object-cover" />}
        <div className="min-w-0 flex-1">
          <div className="text-xs font-medium text-text-primary">Source image</div>
          {source && <div className="truncate text-[11px] text-text-muted" title={source.label}>{source.label}</div>}
        </div>
        <button type="button" disabled={!!uploading} className={inputButton} onClick={() => sourceInput.current?.click()}>
          {uploading === 'source' ? <Loader2 size={13} className="animate-spin" /> : <ImagePlus size={13} />}
          {source ? 'Change' : 'Upload'}
        </button>
        <input ref={sourceInput} aria-label="Upload source image" type="file" accept={acceptedImages} hidden
          onChange={event => {
            const file = event.currentTarget.files?.item(0)
            event.currentTarget.value = ''
            if (file) void receive(file, 'source')
          }} />
        <GalleryInput kind="image" label="Image Edit source" onFile={file => receive(file, 'source')}
          getImages={() => source ? [{ url: source.url, name: source.label }] : []} />
      </div>
      {source && session && (
        <>
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs text-text-secondary">Supporting images</span>
            <button type="button" disabled={!!uploading || !hasRoom} className={inputButton}
              onClick={() => referenceInput.current?.click()}>
              {uploading === 'reference' ? <Loader2 size={13} className="animate-spin" /> : <ImagePlus size={13} />}
              Add reference
            </button>
            <input ref={referenceInput} aria-label="Upload supporting image" type="file" accept={acceptedImages} hidden
              onChange={event => {
                const file = event.currentTarget.files?.item(0)
                event.currentTarget.value = ''
                if (file) void receive(file, 'reference')
              }} />
            {hasRoom && <GalleryInput kind="image" label="Image Edit supporting reference" onFile={file => receive(file, 'reference')} />}
          </div>
          {session.references.map((asset, index) => (
            <div key={asset.id} className="flex min-w-0 items-center gap-2 rounded-lg border border-border p-1.5">
              <img src={asset.url} alt="" className="h-8 w-8 shrink-0 rounded object-cover" />
              <div className="min-w-0 flex-1 truncate text-xs text-text-secondary" title={asset.label}>
                Image {index + 2} <span className="text-text-muted">· {asset.label}</span>
              </div>
              <select aria-label={`Image ${index + 2} reference role`} value={asset.role}
                onChange={event => setRole(asset.id, event.target.value as ImageEditReferenceRole)}
                className="rounded-md border border-border bg-bg-tertiary px-1.5 py-1 text-xs text-text-primary">
                {imageEditReferenceRoles.map(role => <option key={role}>{role}</option>)}
              </select>
              <button type="button" aria-label={`Remove reference ${index + 2}`} className="p-1 text-text-muted hover:text-text-primary"
                onClick={() => removeReference(asset.id)}><X size={14} /></button>
            </div>
          ))}
          <label className="flex cursor-pointer items-center gap-2 px-1 py-1 text-xs text-text-secondary"
            title="Snapback restores original detail in unchanged areas. A painted region always keeps the pixels outside it.">
            <input type="checkbox" checked={session.preserve} onChange={event => setPreserve(event.target.checked)}
              className="accent-accent-blue" />
            Preserve unchanged areas
          </label>
        </>
      )}
      {error && <p role="alert" className="text-xs text-indicator-warning">{error}</p>}
    </section>
  )
}
