const {
  runtimeProfile,
} = require("./scripts/pinokio/launcher_profile")

module.exports = async (kernel) => {
  const runtime = runtimeProfile(kernel)
  const samReadyMarker = "app/services/sam/env/.maestro-sam-ready"
  // Pinokio can keep the old update steps for the run that pulls this fix.
  // Retry an already-current legacy checkout until its fixed update finishes.
  const requirementsReady = runtime.requirementsMarker
    ? `exists('${runtime.requirementsMarker}')`
    : "true"
  const alreadyCurrentAndReady =
    `{{/already up[- ]to[- ]date/i.test(input.stdout) && exists('${runtime.marker}') && exists('${runtime.flashMarker}') && ${requirementsReady} && exists('ui/dist/index.html') && exists('ui/dist/assets') && (!exists('app/services/sam/env') || exists('${samReadyMarker}')) ? 'uptodate' : 'build'}}`
  return {
    run: [{
    // Pull the latest launcher + app code (single monorepo, so this one
    // pull covers both `ui/` and `app/`). The NEXT step inspects this
    // pull's output: if the repo was already current, there is nothing
    // new to install or rebuild, so we skip straight to the end instead
    // of spending several minutes on a redundant dependency install +
    // UI build.
    method: "shell.run",
    params: {
      // The next step matches Git's English output; keep it untranslated.
      env: { LC_ALL: "C" },
      message: "git pull"
    }
  }, {
    // Branch on the git pull output (captured here as input.stdout — a
    // shell.run always returns its raw terminal content as stdout):
    //   - already current  -> jump to "uptodate" (log a notice, then end)
    //   - new commits found -> jump to "build"   (run the full update)
    // Matches both the modern "Already up to date" and the older git
    // "Already up-to-date" spelling, case-insensitively. If detection
    // ever fails (e.g. empty stdout), the regex simply won't match and
    // we fall through to "build" — the safe default is a full update,
    // never a wrongly-skipped rebuild.
    method: "jump",
    params: {
      // An already-current checkout still enters the build path when either
      // its hardware runtime, optional FlashAttention repair marker, or
      // compiled React bundle is missing. This keeps interrupted installs and
      // updates resumable instead of permanently skipping a failed UI build.
      id: alreadyCurrentAndReady
    }
  }, {
    // Reached ONLY when the repo was already current (the "build" path jumps
    // over this step). Keep the tiny optional Web Push runtime reconciled even
    // on the fast path. This makes the in-app "Run Maestro Update once"
    // recovery instruction truthful for installations that received the UI
    // before pywebpush was installed, without repeating the full dependency
    // install or UI build on every no-op update.
    id: "uptodate",
    method: "shell.run",
    params: {
      venv: runtime.env,
      venv_python: runtime.python,
      path: "app",
      message: "uv pip install pywebpush==2.3.0"
    }
  }, {
    // Reconcile the independent CPU-only Agent Access environment on the
    // fast path too, without touching the selected model runtime.
    method: "shell.run",
    params: {
      venv: "env-agent",
      venv_python: "3.11",
      path: "app",
      message: "uv pip install -r requirements-agent-access.txt"
    }
  }, {
    // Before halting, self-heal the seed-vc component if it's missing
    // (GPL-3.0, cloned from its own repo — see install.js): a failed earlier
    // clone shouldn't leave voice features broken until the next code update.
    when: "{{!exists('app/postprocessing/seedvc/__init__.py')}}",
    method: "shell.run",
    params: {
      message: "git clone --depth 1 --branch v1.0.0 https://github.com/Blizaine/maestro-seedvc app/postprocessing/seedvc"
    }
  }, {
    method: "log",
    params: {
      raw: "Already up to date — Web Push runtime verified; skipped the full dependency install and UI rebuild."
    },
    next: null
  }, {
    // Fetch the seed-vc component if missing (GPL-3.0, own repository —
    // see install.js). Runs at the top of the build path so the update
    // that removed the formerly-tracked tree clones it right back, and
    // any later update self-heals a failed clone. Keep the pinned tag in
    // sync with install.js.
    id: "build",
    when: "{{!exists('app/postprocessing/seedvc/__init__.py')}}",
    method: "shell.run",
    params: {
      message: "git clone --depth 1 --branch v1.0.0 https://github.com/Blizaine/maestro-seedvc app/postprocessing/seedvc"
    }
  }, {
    method: "shell.run",
    params: {
      venv: runtime.env,
      venv_python: runtime.python,
      path: "app",
      message: "uv pip install -r requirements.txt --index-strategy unsafe-best-match"
    }
  }, {
    // Keep the control plane's CPU-only dependencies out of every CUDA model
    // environment; the sidecar starts separately from the selected engine.
    method: "shell.run",
    params: {
      venv: "env-agent",
      venv_python: "3.11",
      path: "app",
      message: "uv pip install -r requirements-agent-access.txt"
    }
  }, {
    // Existing installs may have the main runtime marker but still contain a
    // Windows FlashAttention wheel whose CUDA DLL cannot load. Repair only
    // that optional wheel once; a normal torch.js run writes both markers.
    when: `{{exists('${runtime.marker}') && !exists('${runtime.flashMarker}')}}`,
    method: "script.start",
    params: {
      uri: "torch.js",
      params: {
        venv: runtime.env,
        path: "app",
        flash_only: true
      }
    }
  }, {
    // Skip the full torch.js path when its main runtime marker is present.
    // FlashAttention has a separate marker and targeted repair step above,
    // so an optional DLL problem never forces a multi-gigabyte Torch reinstall.
    // Saves ~60-120s + ~3 GB of redundant downloads on routine updates.
    //
    // Each hardware profile owns its marker. Bumping the marker in
    // scripts/pinokio/launcher_profile.js makes this gate reinstall that profile on Update;
    // old markers remain harmless until Reset removes the environment.
    //
    // Recovery path: if torch ever ends up in a broken state (e.g. CPU
    // wheel installed where CUDA is expected) AND the marker is still
    // present, RTX 50 users can choose Advanced > Repair RTX 50 Runtime;
    // any user can delete their profile marker and re-run Update, or run
    // Reset for a clean slate.
    when: `{{!exists('${runtime.marker}')}}`,
    method: "script.start",
    params: {
      uri: "torch.js",
      params: {
        venv: runtime.env,
        path: "app",
        xformers: true
      }
    }
  }, {
    // Mirror of the install.js GGUF-kernels step — idempotent, so
    // re-runs cheaply on every update. Catches existing installs
    // up to the new behavior without forcing a reinstall.
    method: "shell.run",
    params: {
      venv: runtime.env,
      venv_python: runtime.python,
      path: "app",
      message: ["python scripts/install_gguf_kernels.py", "python scripts/install_wgp_kernels.py", "python scripts/install_sagegp.py"],
      // These wheels are optional and each script handles its own failure.
      // Ignore Pinokio's default error matches so a failed download cannot
      // stop the remaining steps, including the UI build.
      on: [{ event: "/error:/i", break: false }, { event: "/errno/i", break: false }]
    }
  }, {
    when: "{{exists('ui/package.json')}}",
    method: "shell.run",
    params: {
      path: "ui",
      message: [
        "npm install",
        "npm run build"
      ]
    }
  },
  // Update SAM 3.1 service (pull latest + reinstall) ONLY if SAM is
  // already installed. The ready marker is intentionally not used for this gate:
  // an older or interrupted env without the marker must enter sam_install.js so
  // Update can repair it and validate it instead of silently skipping it. This way:
  //   - Users who never installed SAM (most users) don't get a slow
  //     conda env install they didn't ask for during a regular update.
  //   - Users who DID install SAM keep getting it kept up to date
  //     alongside the main app on every update.
  // Fresh-install path: install.js no longer runs sam_install.js;
  // users who want inpaint click "Install Inpaint Support" from the
  // Pinokio menu, which fires sam_install.js once. After that, this
  // gate is satisfied and SAM updates with every regular update.
  {
    when: "{{exists('app/services/sam/env')}}",
    method: "script.start",
    params: {
      uri: "sam_install.js"
    }
  }, {
    when: Boolean(runtime.requirementsMarker),
    method: "fs.write",
    params: {
      path: runtime.requirementsMarker,
      text: "Legacy runtime setup completed.\n"
    }
    }]
  }
}
