from __future__ import annotations

from PIL import Image
import torch
from diffusers import StableDiffusionInpaintPipeline

from config import Config


class Generator:
    def __init__(self, pipe: StableDiffusionInpaintPipeline, cfg: Config):
        self.pipe = pipe
        self.cfg = cfg
        self.device = cfg.resolve_device()
        self.dtype = cfg.resolve_dtype()

    def generate(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str,
        negative_prompt: str = "",
        control_image: Image.Image | None = None,
        strength: float = 0.85,
        seed: int | None = None,
    ) -> Image.Image:
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"  Generating ({self.cfg.num_inference_steps} steps, {self.device})...")
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            mask_image=mask,
            num_inference_steps=self.cfg.num_inference_steps,
            guidance_scale=self.cfg.guidance_scale,
            strength=strength,
            generator=generator,
            width=self.cfg.width,
            height=self.cfg.height,
        ).images[0]

        return result
