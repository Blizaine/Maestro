import { formatBytes } from './format'
import type { ModelDeletePreview } from '../api/client'

/** Human readable confirmation used anywhere Settings can remove model files. */
export function modelDeleteConfirmationMessage(preview: ModelDeletePreview): string {
  const lines = [
    `Delete ${preview.name}?`,
    `This will free ${formatBytes(preview.deletable_bytes)} from ${preview.delete_scope}.`,
    `${preview.files.length} local file${preview.files.length === 1 ? '' : 's'} will be removed.`,
  ]

  if (preview.affected_models.length) {
    lines.push('', 'These models will lose required files:')
    for (const model of preview.affected_models) {
      lines.push(`• ${model.name} (${formatBytes(model.shared_bytes)} shared)`)
    }
  } else {
    lines.push('', 'No other models depend on the files being removed.')
  }

  if (preview.skipped_linked.length) {
    lines.push('', `Linked read-only files will be kept (${preview.skipped_linked.length}).`)
  }
  return lines.join('\n')
}
