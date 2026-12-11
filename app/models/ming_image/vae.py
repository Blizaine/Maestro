"""Ming Image VAE tiling policy on the shared Qwen Image autoencoder."""

import torch

from models.qwen.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from shared.image_vae import tiling
from shared.utils.phase_progress import check_abort


class MingImageVAE(AutoencoderKLQwenImage):
    @staticmethod
    def get_VAE_tile_size(vae_config, device_mem_capacity, mixed_precision, output_height=None, output_width=None):
        """(tiling, tile size in input / output pixels, for encoding and decoding): the largest tile within the VAE Tiling setting's
        share of the VRAM, no tiling when the whole picture fits (the first Qwen VAE's measured costs)."""
        costs = getattr(AutoencoderKLQwenImage, "COSTS", None)
        if costs is not None:
            tile = tiling.choose_tile(vae_config, device_mem_capacity, costs, output_height, output_width)
            return tile > 0, tile or 256

        # Maestro 4.3's Qwen VAE predates the measured COSTS table used by
        # newer WanGP. Keep the shared measured path when it exists; otherwise
        # cap each decode/encode tile conservatively instead of failing before
        # denoising. Smaller cards and explicit half/third-card budgets use
        # 256px tiles, while >=16 GiB Auto/three-quarter budgets can use 512px.
        if device_mem_capacity >= 16384 and vae_config not in (2, 3):
            tile = 512
        else:
            tile = 256
        if output_height and output_width and output_height <= tile and output_width <= tile:
            return False, 256
        return True, tile

    def configure_tiling(self, tile_setting):
        if tile_setting is None or (isinstance(tile_setting, int) and not isinstance(tile_setting, bool)):
            capacity = (
                torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1048576
                if torch.cuda.is_available() else 0
            )
            enabled, size = self.get_VAE_tile_size(tile_setting or 0, capacity, False)
        elif isinstance(tile_setting, bool):
            enabled, size = tile_setting, 256
        else:
            enabled, size = tile_setting
        self.use_tiling = bool(enabled)
        if enabled:
            self.enable_tiling(
                tile_sample_min_height=size,
                tile_sample_min_width=size,
                tile_sample_stride_height=size * 3 // 4,
                tile_sample_stride_width=size * 3 // 4,
            )

    def encode(self, x, return_dict=True):
        # The shared tiled encoder calls encoder.forward once per tile. Check
        # cancellation there without showing a reference-image progress bar.
        handle = self.encoder.register_forward_pre_hook(lambda *_: check_abort())
        try:
            return super().encode(x, return_dict=return_dict)
        finally:
            handle.remove()
            self.clear_cache()

