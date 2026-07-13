from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


def _get_torch():
    import torch
    return torch


@dataclass
class Config:
    output_dir: Path = Path("output")
    log_dir: Path = Path("logs")

    device: str = "auto"
    dtype: str = "auto"
    vram_limit_gb: Optional[float] = None

    sd_model_id: str = "runwayml/stable-diffusion-inpainting"
    num_inference_steps: int = 10
    guidance_scale: float = 8.0

    sam_model_type: str = "vit_b"

    clip_model_id: str = "openai/clip-vit-large-patch14"
    target_prompt: str = "scary surreal horror madness, disturbing, nightmarish, twisted, eerie, creepy, grotesque"
    improvement_threshold: float = 0.02
    max_iterations: int = 6

    vlm_model_id: Optional[str] = None
    vlm_question: str = "Rate how surreal, disturbing and mad this image is from 1 to 10. Only output a number."

    seed: Optional[int] = None
    width: int = 512
    height: int = 512

    min_iterations: int = 2
    patience: int = 2

    strategies: list[str] = field(default_factory=lambda: [
        "body_horror",
        "reality_melt",
        "impossible_geometry",
        "surreal_addition",
        "texture_corruption",
        "dreamlike_blend",
    ])

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        torch = _get_torch()
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def resolve_dtype(self):
        if self.dtype != "auto":
            return getattr(_get_torch(), self.dtype)
        dev = self.resolve_device()
        torch = _get_torch()
        if dev == "cuda":
            cap = torch.cuda.get_device_capability()
            if cap[0] >= 8:
                return torch.bfloat16
            return torch.float16
        return torch.float32
