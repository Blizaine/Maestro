"""Pinokio launcher regressions that do not require the application runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest


_ROOT = Path(__file__).resolve().parents[1]


class TestPinokioGpuCompatibility(unittest.TestCase):
    def test_web_icon_route_resolves_the_moved_tracked_asset(self):
        launcher = (_ROOT / "app" / "launch.py").read_text(encoding="utf-8")
        icon = _ROOT / "docs" / "images" / "maestro-icon.png"

        self.assertTrue(icon.is_file())
        self.assertIn(
            'os.path.join(_app_dir, "..", "docs", "images", "maestro-icon.png")',
            launcher,
        )
        self.assertIn('@api.get("/maestro-icon.png", include_in_schema=False)', launcher)
        self.assertIn("return FileResponse(", launcher)

    def test_installed_app_menu_is_not_hidden_by_early_gpu_detection(self):
        launcher = (_ROOT / "pinokio.js").read_text(encoding="utf-8")

        self.assertNotIn("if (kernel.gpu", launcher)
        self.assertIn('text: "Start"', launcher)
        self.assertIn('href: "start.js"', launcher)

    def test_fresh_install_still_uses_pinokios_documented_gpu_variable(self):
        installer = (_ROOT / "install.js").read_text(encoding="utf-8")

        self.assertIn("{{gpu !== 'nvidia'}}", installer)
        self.assertIn("This app requires an NVIDIA GPU", installer)

    def test_fresh_install_never_requests_hugging_face_login(self):
        installer = (_ROOT / "install.js").read_text(encoding="utf-8")

        self.assertNotIn('method: "hf.login"', installer)

    def test_hugging_face_login_uses_pinokio_settings_not_maestro_launcher(self):
        menu = (_ROOT / "pinokio.js").read_text(encoding="utf-8")
        rpc = (_ROOT / "scripts" / "pinokio" / "agent_access_rpc.js").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("hf.login", menu)
        self.assertNotIn("huggingface_login.js", menu)
        self.assertNotIn("Connect Hugging Face", menu)
        self.assertNotIn("huggingface_login.js", rpc)
        self.assertFalse((_ROOT / "huggingface_login.js").exists())

    def test_start_url_uses_the_required_capture_object(self):
        start = (_ROOT / "start.js").read_text(encoding="utf-8")

        self.assertIn('"event": "/(http:\\/\\/[0-9.:]+)/"', start)
        self.assertIn('url: "{{input.event[1]}}"', start)
        self.assertIn('"event": "/Incorrect version of mmgp/i"', start)
        self.assertIn('"break": true', start)

    def test_selected_mmgp_runtime_resolves_to_its_bundled_package(self):
        requirements = (_ROOT / "app" / "requirements.txt").read_text(
            encoding="utf-8"
        )
        engine = (_ROOT / "app" / "wgp.py").read_text(encoding="utf-8")
        app_dir = _ROOT / "app"
        self.assertFalse(re.search(r"(?m)^mmgp\s*[<=>!~]", requirements))
        self.assertIn(
            "from services.memory_runtime import read_saved_runtime, select_runtime",
            engine,
        )
        selected = engine.index("memory_runtime_selection = select_runtime(")
        imported = engine.index("import mmgp")
        verified = engine.index("verify_runtime_import(memory_runtime_selection, mmgp)")
        self.assertLess(selected, imported)
        self.assertLess(imported, verified)
        self.assertRegex(
            engine,
            r'target_mmgp_version\s*=\s*\(\s*"4\.0\.0"\s*if\s+'
            r'memory_runtime_selection\.backend\s*==\s*"legacy"\s*else\s*"4\.4\.0"\s*\)',
        )

        runtimes = (
            ("legacy", app_dir / "mmgp", "4.0.0"),
            ("wangp9905", app_dir / "mmgp_backends" / "v43" / "mmgp", "4.4.0"),
        )
        for _backend, package_dir, expected_version in runtimes:
            package_file = package_dir / "__init__.py"
            self.assertTrue(package_file.is_file())
            package_source = package_file.read_text(encoding="utf-8")
            self.assertRegex(
                package_source,
                rf'(?m)^__version__\s*=\s*["\']{re.escape(expected_version)}["\']',
            )

        legacy_metadata = (app_dir / "mmgp" / "pyproject.toml").read_text(
            encoding="utf-8"
        )
        self.assertIn('"allocator/*.dll"', legacy_metadata)
        self.assertIn('"allocator/*.so"', legacy_metadata)
        for filename in (
            "oom_error_linux_x86_64.so",
            "oom_error_win_amd64.dll",
            "vmm_alloc_linux_x86_64.so",
            "vmm_alloc_win_amd64.dll",
        ):
            self.assertTrue((app_dir / "mmgp" / "allocator" / filename).is_file())

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(app_dir), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        probe_source = (
            "import json, sys; "
            "from services.memory_runtime import select_runtime, verify_runtime_import; "
            "selection = select_runtime(sys.argv[1], sys.argv[2]); "
            "import mmgp; "
            "print('__MMGP_RUNTIME_RESULT__' + json.dumps([mmgp.__file__, "
            "verify_runtime_import(selection, mmgp)]))"
        )
        for backend, package_dir, expected_version in runtimes:
            with self.subTest(backend=backend):
                probe = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        probe_source,
                        str(app_dir),
                        backend,
                    ],
                    cwd=_ROOT,
                    env=env,
                    capture_output=True,
                    check=False,
                    text=True,
                )
                self.assertEqual(probe.returncode, 0, probe.stderr)
                result_lines = [
                    line for line in probe.stdout.splitlines()
                    if line.startswith("__MMGP_RUNTIME_RESULT__")
                ]
                self.assertEqual(len(result_lines), 1, probe.stdout)
                imported_path, imported_version = json.loads(
                    result_lines[0].removeprefix("__MMGP_RUNTIME_RESULT__")
                )
                self.assertEqual(
                    Path(imported_path).resolve(),
                    (package_dir / "__init__.py").resolve(),
                )
                self.assertEqual(imported_version, expected_version)

    def test_rtx50_uses_an_isolated_cuda13_runtime(self):
        profile = (_ROOT / "scripts" / "pinokio" / "launcher_profile.js").read_text(encoding="utf-8")
        installer = (_ROOT / "install.js").read_text(encoding="utf-8")
        torch_script = (_ROOT / "torch.js").read_text(encoding="utf-8")

        self.assertIn('target === "sm_120"', profile)
        self.assertIn('env: "env-rtx50"', profile)
        self.assertIn('python: "3.11"', profile)
        self.assertIn("venv_python: runtime.python", installer)
        self.assertIn("torch==2.10.0", torch_script)
        self.assertIn("maestro_torch_rtx50_v2", profile)
        self.assertIn("triton-windows==3.6.0.post25", torch_script)
        self.assertIn("/whl/cu130", torch_script)
        self.assertIn("lightx2v_kernel-0.0.2+torch2.10.0", torch_script)
        menu = (_ROOT / "pinokio.js").read_text(encoding="utf-8")
        self.assertIn("Repair H3 Performance Runtime", menu)

    def test_legacy_windows_flash_wheel_matches_wangp_documented_abi(self):
        profile = (_ROOT / "scripts" / "pinokio" / "launcher_profile.js").read_text(encoding="utf-8")
        torch_script = (_ROOT / "torch.js").read_text(encoding="utf-8")

        self.assertIn("flash_attn-2.7.4.post1+cu128torch2.7.0", torch_script)
        self.assertNotIn("flash_attn-2.8.2%2Bcu128torch2.7", torch_script)
        self.assertIn("--force-reinstall --no-deps", torch_script)
        self.assertIn("legacyWindowsFlashSupported", profile)
        self.assertIn("maestro_flash_disabled_v2", profile)
        self.assertIn("uv pip uninstall flash-attn", torch_script)
        self.assertIn("uses SageAttention/SDPA", torch_script)

    def test_update_can_resume_a_missing_hardware_runtime(self):
        profile = (_ROOT / "scripts" / "pinokio" / "launcher_profile.js").read_text(encoding="utf-8")
        updater = (_ROOT / "update.js").read_text(encoding="utf-8")

        self.assertIn("alreadyCurrentAndReady", updater)
        self.assertIn("exists('${runtime.marker}')", updater)
        self.assertIn("flashMarker", profile)
        self.assertIn("exists('${runtime.flashMarker}')", updater)
        self.assertIn("flash_only: true", updater)
        self.assertIn("venv: runtime.env", updater)

    def test_missing_react_bundle_is_rebuilt_by_update_and_start(self):
        updater = (_ROOT / "update.js").read_text(encoding="utf-8")

        # The no-op Update path must not win merely because git and the GPU
        # runtime are current. Interrupted Vite builds must re-enter `build`.
        self.assertIn("exists('ui/dist/index.html')", updater)
        self.assertIn("exists('ui/dist/assets')", updater)

        # Start is the final safety net for users who already advanced git and
        # then retried without realizing the first UI build was interrupted.
        for filename in ("start.js", "start_sol.js"):
            launcher = (_ROOT / filename).read_text(encoding="utf-8")
            self.assertIn("!exists('ui/dist/index.html')", launcher)
            self.assertIn("!exists('ui/dist/assets')", launcher)
            self.assertIn('path: "ui"', launcher)
            self.assertIn('"npm install"', launcher)
            self.assertIn('"npm run build"', launcher)

    def test_runtime_diagnostics_run_inside_the_loaded_engine(self):
        engine = (_ROOT / "app" / "wgp.py").read_text(encoding="utf-8")

        self.assertIn("from scripts.runtime_preflight import main", engine)
        self.assertIn("_runtime_preflight()", engine)

    def test_broken_optional_flash_is_guarded_before_mmgp_import(self):
        engine = (_ROOT / "app" / "wgp.py").read_text(encoding="utf-8")

        guard = engine.index("prepare_optional_flash_attention()")
        mmgp_import = engine.index("from mmgp import")
        self.assertLess(guard, mmgp_import)


class TestSamInstallerCompatibility(unittest.TestCase):
    def test_sam_runtime_stays_on_the_numpy1_compatible_release_lines(self):
        requirements = (
            _ROOT / "app" / "services" / "sam" / "requirements.txt"
        ).read_text(encoding="utf-8")

        self.assertRegex(requirements, r"(?m)^numpy>=1\.26,<2$")
        self.assertRegex(requirements, r"(?m)^opencv-python-headless<4\.12$")
        self.assertRegex(requirements, r"(?m)^scipy<1\.18$")
        self.assertNotRegex(requirements, r"(?m)^numpy>=2$")

    def test_sam_is_resolved_once_then_checked_before_being_marked_ready(self):
        installer = (_ROOT / "sam_install.js").read_text(encoding="utf-8")
        marker = "app/services/sam/env/.maestro-sam-ready"

        self.assertIn(
            "python -m pip install -r app/services/sam/requirements.txt "
            "app/services/sam/sam3",
            installer,
        )
        self.assertNotIn('"pip install app/services/sam/sam3"', installer)
        self.assertIn("python -m pip check", installer)
        self.assertIn("from sam3.model_builder import", installer)
        self.assertIn("assert major == 1", installer)
        self.assertIn('method: "fs.write"', installer)
        self.assertGreaterEqual(installer.count(marker), 2)
        self.assertLess(installer.index("python -m pip check"), installer.rindex(marker))

    def test_sam_menu_and_update_use_the_health_marker_correctly(self):
        menu = (_ROOT / "pinokio.js").read_text(encoding="utf-8")
        updater = (_ROOT / "update.js").read_text(encoding="utf-8")
        marker = "app/services/sam/env/.maestro-sam-ready"

        self.assertIn(f'const samReady = info.exists("{marker}")', menu)
        self.assertIn("text: samReady", menu)
        self.assertIn(f'const samReadyMarker = "{marker}"', updater)
        self.assertIn("!exists('app/services/sam/env')", updater)
        self.assertIn("exists('${samReadyMarker}')", updater)
        self.assertIn("when: \"{{exists('app/services/sam/env')}}\"", updater)


if __name__ == "__main__":
    unittest.main()
