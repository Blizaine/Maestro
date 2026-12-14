// Pinokio can block before the app's Python has executed a single line.
// Keep policy failures distinct from a missing or optional package.
const policy = "(?:smart app control|application control|app control|device guard|wdac)"
const refusal = "\\b(?:block(?:ed|ing)?|deny|denied|denial|prevent(?:ed|ing)?|restrict(?:ed|ion)?|unsigned|untrusted|reject(?:ed|ion)?|not allowed|not permitted)\\b"
const appControlFailureEvent = `/${policy}.*${refusal}|${refusal}.*${policy}|this app has been blocked by (?:your )?system administrator|blocked by group policy|\\bWinError (?:4551|1260|577)\\b|\\b0xC0E90002\\b/i`

function runtimeEvents(kernel, { optional = false } = {}) {
  const on = []
  if (kernel.platform === "win32") on.push({ event: appControlFailureEvent, break: true })
  // Optional installers check their downloads and return success on a
  // recoverable failure. Pinokio would otherwise interrupt on stderr text.
  if (optional) on.push({ event: "/error:/i", break: false }, { event: "/errno/i", break: false })
  return on.length ? { on } : {}
}

function startupFailureHelp(kernel) {
  const common = "Maestro did not report a valid Web UI address. Check the first error in Terminal."
  if (kernel.platform !== "win32") return common
  return common + " If Windows blocked Python, _sqlite3.pyd or soxr_ext, keep App Control enabled and preserve the installation. Check CodeIntegrity in Event Viewer for event 3077 and report the blocked file and policy. Reset cannot establish file trust."
}

module.exports = { appControlFailureEvent, runtimeEvents, startupFailureHelp }
