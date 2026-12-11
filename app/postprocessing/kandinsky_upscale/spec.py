"""Kandinsky SR 2.0 checkpoints and the files shared by both runtimes."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelBundle:
    name: str
    revision: str
    files: tuple[str, ...]

    @property
    def repo_id(self):
        return f"kandinskylab/{self.name}"

    def is_present(self, folder):
        folder = Path(folder)
        return all((folder / path).is_file() and (folder / path).stat().st_size
                   for path in self.files)


_COMMON_FILES = (
    "model_index.json",
    "transformer/config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)

BUNDLES = {
    "image": ModelBundle(
        "Kandinsky-ImageSR-2.0",
        "7d5b5ed7def0b45b98f398c0b295a6b1658863db",
        _COMMON_FILES + (
            "transformer/diffusion_pytorch_model.safetensors.index.json",
            "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
            "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
            "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
        ),
    ),
    "video": ModelBundle(
        "Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers",
        "97dec7ebe8b617aecbaac1938d265c7b6cdb35a3",
        _COMMON_FILES + (
            "transformer/diffusion_pytorch_model.safetensors",
            "latent_upscaler/config.json",
            "latent_upscaler/diffusion_pytorch_model.safetensors",
            "scheduler/scheduler_config.json",
        ),
    ),
}
