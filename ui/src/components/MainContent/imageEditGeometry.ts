export interface ImageEditPoint {
  x: number
  y: number
}

export interface ImageEditRect {
  left: number
  top: number
  width: number
  height: number
}

/** Fit an image inside a stage without changing its aspect ratio. */
export function fitImageToStage(
  imageWidth: number,
  imageHeight: number,
  stageWidth: number,
  stageHeight: number,
): { width: number; height: number } {
  if (imageWidth <= 0 || imageHeight <= 0 || stageWidth <= 0 || stageHeight <= 0) {
    return { width: 0, height: 0 }
  }
  const scale = Math.min(stageWidth / imageWidth, stageHeight / imageHeight)
  return { width: imageWidth * scale, height: imageHeight * scale }
}

/** Map a viewport pointer to source pixels, accounting for fit and zoom transforms. */
export function mapPointerToImage(
  clientX: number,
  clientY: number,
  bounds: ImageEditRect,
  imageWidth: number,
  imageHeight: number,
  clampOutside = false,
): ImageEditPoint | null {
  if (bounds.width <= 0 || bounds.height <= 0 || imageWidth <= 0 || imageHeight <= 0) return null
  const x = ((clientX - bounds.left) / bounds.width) * imageWidth
  const y = ((clientY - bounds.top) / bounds.height) * imageHeight
  if (!clampOutside && (x < 0 || y < 0 || x > imageWidth || y > imageHeight)) return null
  return {
    x: Math.min(imageWidth, Math.max(0, x)),
    y: Math.min(imageHeight, Math.max(0, y)),
  }
}
