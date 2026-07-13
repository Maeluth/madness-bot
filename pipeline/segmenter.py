from __future__ import annotations

import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional

import torch
from segment_anything import sam_model_registry, SamPredictor


SAM_CHECKPOINTS = {
    "vit_h": ("https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth", "sam_vit_h_4b8939.pth"),
    "vit_l": ("https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth", "sam_vit_l_0b3195.pth"),
    "vit_b": ("https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth", "sam_vit_b_01ec64.pth"),
}


def _download_checkpoint(url: str, filename: str, cache_dir: Path) -> Optional[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / filename
    if dest.exists():
        return dest
    try:
        import urllib.request
        import shutil
        print(f"  Downloading SAM checkpoint {filename} (may take a while)...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            with open(dest, "wb") as f:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
        return dest
    except Exception as e:
        print(f"  Failed to download SAM checkpoint: {e}")
        return None


class Segmenter:
    def __init__(self, device: str, model_type: str = "vit_b"):
        self.device = device
        self.model_type = model_type
        self.predictor: Optional[SamPredictor] = None

    def load(self):
        cache_dir = Path.home() / ".cache" / "sam"
        for mt in [self.model_type, "vit_b"]:
            if mt not in SAM_CHECKPOINTS:
                continue
            url, filename = SAM_CHECKPOINTS[mt]
            ckpt_path = _download_checkpoint(url, filename, cache_dir)
            if ckpt_path is None:
                continue
            try:
                sam = sam_model_registry[mt](checkpoint=str(ckpt_path))
                sam.to(device=self.device)
                sam.eval()
                self.predictor = SamPredictor(sam)
                return
            except Exception as e:
                print(f"  SAM {mt} load failed: {e}")
                continue
        raise RuntimeError("Could not load any SAM model. Manual download: https://github.com/facebookresearch/segment-anything")

    def segment_image(self, image: Image.Image) -> list[np.ndarray]:
        img_np = np.array(image.convert("RGB"))
        self.predictor.set_image(img_np)

        h, w = img_np.shape[:2]
        points = []
        for y in np.linspace(h * 0.1, h * 0.9, 5):
            for x in np.linspace(w * 0.1, w * 0.9, 5):
                points.append([x, y])
        points = np.array(points)
        labels = np.ones(len(points))

        masks, scores, _ = self.predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True,
        )
        good = [m for m, s in zip(masks, scores) if s > 0.5]
        if not good:
            return [masks[0]]
        return good

    def get_largest_mask(self, masks: list[np.ndarray]) -> np.ndarray:
        areas = [m.sum() for m in masks]
        return masks[int(np.argmax(areas))]

    def get_face_mask(self, image: Image.Image) -> Optional[np.ndarray]:
        try:
            import cv2
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            mask = np.zeros((image.height, image.width), dtype=np.uint8)
            for (x, y, w, h) in faces:
                mask[y : y + h, x : x + w] = 255
            if mask.sum() == 0:
                return None
            return mask
        except Exception:
            return None

    def mask_to_pil(self, mask: np.ndarray) -> Image.Image:
        return Image.fromarray((mask * 255).astype(np.uint8))
