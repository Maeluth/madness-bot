from __future__ import annotations

from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
from typing import Optional


class Critic:
    def __init__(
        self,
        clip_model: CLIPModel,
        clip_processor: CLIPProcessor,
        target_prompt: str,
        device: str,
        vlm_model=None,
        vlm_processor=None,
        vlm_question: str = "",
    ):
        self.clip_model = clip_model
        self.clip_processor = clip_processor
        self.target_prompt = target_prompt
        self.text_inputs = clip_processor(
            text=[target_prompt],
            return_tensors="pt",
            padding=True,
        ).to(device)
        self.device = device
        self.vlm_model = vlm_model
        self.vlm_processor = vlm_processor
        self.vlm_question = vlm_question

    def score(self, image: Image.Image) -> float:
        inputs = self.clip_processor(
            images=image,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs).pooler_output
            text_features = self.clip_model.get_text_features(**self.text_inputs).pooler_output
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarity = (image_features @ text_features.T).item()
        return similarity

    def vlm_score(self, image: Image.Image) -> Optional[float]:
        if self.vlm_model is None:
            return None
        try:
            inputs = self.vlm_processor(images=image, text=self.vlm_question, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.vlm_model.generate(**inputs, max_new_tokens=10)
            answer = self.vlm_processor.decode(outputs[0], skip_special_tokens=True)
            import re
            nums = re.findall(r"\d+", answer)
            if nums:
                return min(10.0, max(1.0, float(nums[0]))) / 10.0
            return None
        except Exception:
            return None
