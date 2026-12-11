import { useEffect, useRef } from 'react'

const openDialogs: HTMLDivElement[] = []

/** Keep modal keyboard gestures out of the timeline and return focus on close. */
export function useEditorDialog(open: boolean, onClose: () => void) {
  const root = useRef<HTMLDivElement>(null)
  const latestClose = useRef(onClose)
  useEffect(() => { latestClose.current = onClose }, [onClose])
  useEffect(() => {
    if (!open || !root.current) return
    const element = root.current
    const previous = document.activeElement as HTMLElement | null
    const controls = () => [...element.querySelectorAll<HTMLElement>('button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex="0"]')]
      .filter(control => control.getClientRects().length > 0)
    openDialogs.push(element)
    controls()[0]?.focus()
    const keyboard = (event: KeyboardEvent) => {
      if (openDialogs.at(-1) !== element) return
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopImmediatePropagation()
        latestClose.current()
      } else if (event.key === 'Tab') {
        const available = controls()
        const first = available[0], last = available.at(-1)
        if (!element.contains(document.activeElement)) { event.preventDefault(); first?.focus() }
        else if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus() }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus() }
      }
    }
    document.addEventListener('keydown', keyboard, true)
    return () => {
      document.removeEventListener('keydown', keyboard, true)
      const isTopDialog = openDialogs.at(-1) === element
      openDialogs.splice(openDialogs.indexOf(element), 1)
      if (isTopDialog && previous?.isConnected) previous.focus()
    }
  }, [open])
  return root
}
