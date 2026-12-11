export const kandinskyImageSrOptions = [
  { value: 'kandinsky_image_2x', label: 'Kandinsky ImageSR 2.0 ×2' },
  { value: 'kandinsky_image_4x', label: 'Kandinsky ImageSR 2.0 ×4' },
]

export const kandinskyVideoSrOptions = [
  { value: 'kandinsky_video_2x', label: 'Kandinsky Video SR 2.0 ×2 (Experimental)' },
  { value: 'kandinsky_video_2.25x', label: 'Kandinsky Video SR 2.0 ×2.25 (Experimental)' },
  { value: 'kandinsky_video_4x', label: 'Kandinsky Video SR 2.0 ×4 (Experimental)' },
]

const kandinskyImageSrMethods = new Set(kandinskyImageSrOptions.map(option => option.value))
const kandinskyVideoSrMethods = new Set(kandinskyVideoSrOptions.map(option => option.value))

export function isKandinskyImageSrMethod(method: string): boolean {
  return kandinskyImageSrMethods.has(method)
}

export function isKandinskyVideoSrMethod(method: string): boolean {
  return kandinskyVideoSrMethods.has(method)
}

export function isKandinskySrMethod(method: string): boolean {
  return isKandinskyImageSrMethod(method) || isKandinskyVideoSrMethod(method)
}

export function normalizeKandinskyCreativity(value: unknown): number {
  const numberValue = typeof value === 'number'
    ? value
    : typeof value === 'string' && value.trim() !== '' ? Number(value) : Number.NaN
  return Number.isFinite(numberValue) ? Math.max(0, Math.min(8, Math.round(numberValue))) : 4
}
