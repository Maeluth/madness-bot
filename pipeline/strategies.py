from __future__ import annotations

import random
import numpy as np
from PIL import Image
from typing import Callable

from utils import image_utils
from pipeline.segmenter import Segmenter
from pipeline.generator import Generator


class StrategyPack:
    def __init__(self, segmenter, generator: Generator):
        self.seg = segmenter
        self.gen = generator

    def _get_seg_masks(self, image: Image.Image) -> list[np.ndarray] | None:
        if self.seg is None:
            return None
        try:
            return self.seg.segment_image(image)
        except Exception:
            return None

    def _get_face_mask(self, image: Image.Image) -> Image.Image | None:
        if self.seg is None:
            return None
        try:
            face = self.seg.get_face_mask(image)
            if face is not None:
                return self.seg.mask_to_pil(face)
        except Exception:
            pass
        return None

    def body_horror(self, image: Image.Image, seed: int | None) -> dict:
        mask_pil = self._get_face_mask(image)
        mask_type = "face"
        if mask_pil is None:
            mask_pil = image_utils.random_mask(image.size, density=0.15)
            mask_type = "random_face"
        else:
            mask_pil = image_utils.dilate_mask(mask_pil, 10)

        prompt = "rotting flesh, twisted face, gaping wounds, eyes replaced with voids, skin melting, body horror, sinew, exposed muscle, gruesome, detailed, horror art"
        negative = "beautiful, pretty, cute, normal face, clean, symmetrical, perfect skin"
        return dict(prompt=prompt, negative=negative, mask=mask_pil, mask_type=mask_type)

    def reality_melt(self, image: Image.Image, seed: int | None) -> dict:
        masks = self._get_seg_masks(image)
        if masks:
            all_masks = np.zeros((image.height, image.width), dtype=np.uint8)
            for m in masks:
                all_masks |= (m * 255).astype(np.uint8)
            bg_mask = 255 - all_masks
            fg_mask_pil = image_utils.np_to_pil(all_masks)
            fg_dilated = image_utils.dilate_mask(fg_mask_pil, 20)
            fg_dilated_np = np.array(fg_dilated.convert("L"))
            bg_mask = 255 - np.minimum(bg_mask, fg_dilated_np)
            bg_mask = np.clip(bg_mask, 0, 255).astype(np.uint8)
            mask_pil = Image.fromarray(bg_mask)
            mask_type = "background_sam"
        else:
            mask_pil = image_utils.random_mask(image.size, density=0.4)
            mask_type = "background_random"

        prompt = "reality melting like paint, flowing distorted background, surreal dali-esque melting, warped perspective, impossible geometry, viscous liquid, chromatic aberration, glitch art, dreamlike dissolution"
        negative = "sharp, clear, stable, solid, normal, realistic, straight lines"
        return dict(prompt=prompt, negative=negative, mask=mask_pil, mask_type=mask_type)

    def impossible_geometry(self, image: Image.Image, seed: int | None) -> dict:
        mask_pil = image_utils.random_mask(image.size, density=0.25)
        prompt = "impossible geometry, escher style, paradox architecture, infinite stairs, mobius strips, impossible objects, optical illusion, surreal geometry, non-euclidean space, twisted perspective, detailed"
        negative = "normal, realistic, stable, boring, flat, simple, perspective correct"
        return dict(prompt=prompt, negative=negative, mask=mask_pil, mask_type="random_patches")

    def surreal_addition(self, image: Image.Image, seed: int | None) -> dict:
        mask_pil = image_utils.random_mask(image.size, density=0.2)

        objects = [
            "floating eyeballs, giant eyes in the sky",
            "melting clocks draped over objects, dali",
            "floating disembodied mouths whispering",
            "giant hands emerging from surfaces",
            "floating geometric shapes, impossible colors",
            "faceless figures in the background",
            "distorted screaming faces in the texture",
            "floating mirrors reflecting alternate dimensions",
            "giant roots and organic growth covering everything",
            "shadowy figures with elongated limbs",
        ]
        obj = random.choice(objects)
        prompt = f"surreal addition, {obj}, detailed, oil painting, dark fantasy, bizarre, dreamlike, highly detailed"
        negative = "normal, plain, empty, boring, realistic, ordinary"
        return dict(prompt=prompt, negative=negative, mask=mask_pil, mask_type="surreal_add")

    def texture_corruption(self, image: Image.Image, seed: int | None) -> dict:
        masks = self._get_seg_masks(image)
        if masks:
            combined = np.zeros((image.height, image.width), dtype=np.uint8)
            for m in masks:
                combined |= (m * 255).astype(np.uint8)
            mask_pil = Image.fromarray(combined)
            mask_type = "textures_sam"
        else:
            mask_pil = image_utils.random_mask(image.size, density=0.3)
            mask_type = "textures_random"
        mask_pil = image_utils.erode_mask(mask_pil, 5)

        prompt = "texture corruption, rotting decay, glitch art, digital noise, cracked surface, peeling skin, mold, mildew, rust, corrosion, organic decay, veins, creeping rot, highly detailed macro"
        negative = "clean, pristine, smooth, perfect, fresh, new, polished"
        return dict(prompt=prompt, negative=negative, mask=mask_pil, mask_type=mask_type)

    def dreamlike_blend(self, image: Image.Image, seed: int | None) -> dict:
        mask_pil = Image.fromarray(np.ones((image.height, image.width), dtype=np.uint8) * 128)

        prompt = "dreamlike nightmare blend, ethereal horror, oil painting by zdzislaw beksinski, h.r. giger, francis bacon, dark surrealism, atmospheric horror, biopunk, haunting, soul crushing, despair, detailed"
        negative = "photorealistic, normal, bright, cheerful, daytime, happy, simple, cartoon"
        return dict(prompt=prompt, negative=negative, mask=mask_pil, mask_type="full_blend")


StrategyFunc = Callable[[Image.Image, int | None], dict]


def get_strategies(pack: StrategyPack) -> dict[str, StrategyFunc]:
    return {
        "body_horror": pack.body_horror,
        "reality_melt": pack.reality_melt,
        "impossible_geometry": pack.impossible_geometry,
        "surreal_addition": pack.surreal_addition,
        "texture_corruption": pack.texture_corruption,
        "dreamlike_blend": pack.dreamlike_blend,
    }
