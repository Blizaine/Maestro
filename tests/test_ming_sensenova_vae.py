from __future__ import annotations

import sys
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1] / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def test_ming_vae_uses_conservative_tiles_without_upstream_costs(monkeypatch):
    from models.ming_image.vae import MingImageVAE
    from models.qwen.autoencoder_kl_qwenimage import AutoencoderKLQwenImage

    monkeypatch.delattr(AutoencoderKLQwenImage, "COSTS", raising=False)

    assert MingImageVAE.get_VAE_tile_size(0, 24576, False, 1024, 1024) == (True, 512)
    assert MingImageVAE.get_VAE_tile_size(3, 24576, False, 1024, 1024) == (True, 256)
    assert MingImageVAE.get_VAE_tile_size(0, 8192, False, 1024, 1024) == (True, 256)
    assert MingImageVAE.get_VAE_tile_size(0, 24576, False, 256, 256) == (False, 256)


def test_ming_vae_keeps_native_cost_based_tiling_when_available(monkeypatch):
    from models.ming_image.vae import MingImageVAE, tiling
    from models.qwen.autoencoder_kl_qwenimage import AutoencoderKLQwenImage

    costs = {"weights": 0.25, "decode": [(1.0, 0.5)], "encode": [(1.0, 0.5)]}
    calls = []

    def choose_tile(vae_config, capacity, supplied_costs, height, width):
        calls.append((vae_config, capacity, supplied_costs, height, width))
        return 0

    monkeypatch.setattr(AutoencoderKLQwenImage, "COSTS", costs, raising=False)
    monkeypatch.setattr(tiling, "choose_tile", choose_tile)

    assert MingImageVAE.get_VAE_tile_size(1, 24576, False, 1024, 1024) == (False, 256)
    assert calls == [(1, 24576, costs, 1024, 1024)]
