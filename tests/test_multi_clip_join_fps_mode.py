"""The multi-clip join must use FFmpeg's current constant-fps flag.

FFmpeg 9 removed ``-vsync``; the join command has to pass ``-fps_mode cfr``
instead so Director rejoin does not fail with
``Unrecognized option 'vsync'``.
"""
import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1] / 'app'
WGP_PATH = APP_DIR / 'wgp.py'

FFPROBE_STUB = '''#!/usr/bin/env python3
import json
import sys

args = sys.argv[1:]
if any(arg.startswith('stream=width,height') for arg in args):
    print(json.dumps({'streams': [{
        'width': 320, 'height': 240, 'sample_aspect_ratio': '1:1',
    }]}))
elif 'stream=r_frame_rate' in args:
    print('24/1')
'''

FFMPEG_STUB = '''#!/usr/bin/env python3
import os
import sys

record = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ffmpeg-args.txt')
with open(record, 'a', encoding='utf-8') as handle:
    handle.write(' '.join(sys.argv[1:]) + '\\n')
output = sys.argv[-1]
if not output.startswith('-'):
    with open(output, 'wb') as handle:
        handle.write(b'joined')
'''


def _load_concatenate_multi_clip_videos():
    """Compile the real join function without importing wgp's GPU startup."""
    tree = ast.parse(WGP_PATH.read_text(encoding='utf-8'))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == 'concatenate_multi_clip_videos'
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[function], type_ignores=[])
    )
    namespace = {
        'os': os, 'sys': sys, 'subprocess': subprocess,
        'math': math, 'json': json, 'time': time,
    }
    exec(compile(module, '<multi-clip join>', 'exec'), namespace)
    return namespace['concatenate_multi_clip_videos']


class MultiClipJoinFpsModeTests(unittest.TestCase):
    def test_join_uses_fps_mode_instead_of_removed_vsync(self):
        join = _load_concatenate_multi_clip_videos()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ffmpeg_stub = work / 'ffmpeg'
            ffprobe_stub = work / 'ffprobe'
            ffmpeg_stub.write_text(FFMPEG_STUB, encoding='utf-8')
            ffprobe_stub.write_text(FFPROBE_STUB, encoding='utf-8')
            ffmpeg_stub.chmod(0o755)
            ffprobe_stub.chmod(0o755)
            record = work / 'ffmpeg-args.txt'

            clip = work / 'clip1.mp4'
            clip.write_bytes(b'clip')
            audio = work / 'audio.wav'
            audio.write_bytes(b'audio')
            output = work / 'joined.mp4'

            services = ModuleType('services')
            encoding = SimpleNamespace(
                get_video_encoding=lambda codec, container, ffmpeg_bin=None: {
                    'extension': '.mp4',
                    'ffmpeg_args': ['-c:v', 'libx264', '-pix_fmt', 'yuv420p'],
                },
            )
            services.video_encoding = encoding
            with patch.dict(
                sys.modules,
                {'services': services, 'services.video_encoding': encoding},
            ), patch.dict(
                os.environ,
                {
                    'FFMPEG_BINARY': str(ffmpeg_stub),
                    'FFPROBE_BINARY': str(ffprobe_stub),
                },
            ):
                joined = join(
                    [str(clip)], str(output), audio_path=str(audio),
                )

            self.assertTrue(joined)
            args = record.read_text(encoding='utf-8').split()
            self.assertIn('-fps_mode', args)
            self.assertEqual(args[args.index('-fps_mode') + 1], 'cfr')
            self.assertNotIn('-vsync', args)
            self.assertEqual(args[args.index('-r') + 1], '24.0')


if __name__ == '__main__':
    unittest.main()
