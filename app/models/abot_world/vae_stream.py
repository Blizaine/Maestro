"""Causal Wan 2.2 decoder stream adapter for Maestro's non-streaming VAE wrapper."""

from __future__ import annotations

import torch

from models.wan.modules.vae2_2 import unpatchify


class Wan22DecoderStream:
    """Keep Wan 2.2's native convolution history between Iris latent frames."""

    def __init__(self, vae, output_size, tile_size=0):
        self.vae = vae
        self.output_size = tuple(output_size)
        self.tile_size = int(tile_size or 0)
        self.exact = None
        self.vae.model.clear_cache()
        self.cache = self.vae.model._feat_map
        self.first = True
        self.closed = False

    def decode(self, latent):
        if self.closed:
            raise RuntimeError("Iris decoder stream has been closed.")
        if latent.ndim == 4:
            latent = latent.unsqueeze(0)
        if latent.ndim != 5:
            raise ValueError("Iris VAE stream expects [batch, channels, frames, height, width].")
        device = torch.device(self.vae.device)
        z = latent.to(device=device, dtype=self.vae.dtype)
        mean, inverse_std = (value.to(device=device, dtype=z.dtype) for value in self.vae.scale)
        z = z / inverse_std.view(1, -1, 1, 1, 1) + mean.view(1, -1, 1, 1, 1)
        hidden = self.vae.model.conv2(z)
        frames = []
        for index in range(hidden.shape[2]):
            current = self.vae.model.decoder(
                hidden[:, :, index:index + 1],
                feat_cache=self.cache,
                feat_idx=[0],
                first_chunk=self.first,
            )
            self.first = False
            frames.append(current)
        if not frames:
            return hidden.new_empty((hidden.shape[0], 3, 0, self.output_size[0], self.output_size[1]))
        output = unpatchify(torch.cat(frames, dim=2), patch_size=2)
        return output.clamp_(-1, 1).float()

    def close(self):
        if not self.closed:
            self.vae.model.clear_cache()
            self.cache = []
            self.closed = True


def create_decoder_stream(vae, output_size, tile_size=0):
    return Wan22DecoderStream(vae, output_size, tile_size)


def decode_stream(vae, latent, stream):
    return stream.decode(latent)
