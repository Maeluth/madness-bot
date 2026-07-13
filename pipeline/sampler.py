from __future__ import annotations

import torch
from diffusers import StableDiffusionInpaintPipeline
from transformers import CLIPModel, CLIPProcessor

from config import Config


class ModelSampler:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.resolve_device()
        self.dtype = cfg.resolve_dtype()
        self.pipe = None

    def load_sd_pipeline(self) -> StableDiffusionInpaintPipeline:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self.cfg.sd_model_id,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe = pipe.to(self.device)
        if self.device != "cpu":
            pipe.set_progress_bar_config(disable=True)
        if self.device == "cuda":
            pipe.enable_attention_slicing()
            pipe.enable_model_cpu_offload()
        self.pipe = pipe
        return pipe

    def load_clip(self) -> tuple[CLIPModel, CLIPProcessor]:
        model = CLIPModel.from_pretrained(self.cfg.clip_model_id, torch_dtype=self.dtype)
        processor = CLIPProcessor.from_pretrained(self.cfg.clip_model_id)
        model = model.to(self.device)
        model.eval()
        self.clip_model = model
        self.clip_processor = processor
        return model, processor

    def unload_all(self):
        if self.pipe is not None:
            del self.pipe
        if self.clip_model is not None:
            del self.clip_model
        if self.clip_processor is not None:
            del self.clip_processor
        torch.cuda.empty_cache()
