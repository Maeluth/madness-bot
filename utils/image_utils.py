from __future__ import annotations

import numpy as np
from PIL import Image
import cv2


def load_image(path: str, size: tuple[int, int] = (512, 512)) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = img.resize(size, Image.LANCZOS)
    return img


def save_image(img: Image.Image, path: str) -> None:
    img.save(path, quality=95)


def pil_to_np(img: Image.Image) -> np.ndarray:
    return np.array(img).astype(np.uint8)


def np_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8))


def overlay_mask(original: Image.Image, mask: Image.Image, color=(255, 0, 0), alpha=0.4) -> Image.Image:
    overlay = original.copy().convert("RGBA")
    mask_np = np.array(mask.convert("L"))
    colored = np.zeros((*mask_np.shape, 4), dtype=np.uint8)
    colored[..., 0] = color[0]
    colored[..., 1] = color[1]
    colored[..., 2] = color[2]
    colored[..., 3] = (mask_np > 0).astype(np.uint8) * int(alpha * 255)
    overlay = Image.alpha_composite(overlay, Image.fromarray(colored))
    return overlay.convert("RGB")


def dilate_mask(mask: Image.Image, kernel_size: int = 15) -> Image.Image:
    arr = np.array(mask.convert("L"))
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(arr, kernel, iterations=1)
    return Image.fromarray(dilated)


def erode_mask(mask: Image.Image, kernel_size: int = 5) -> Image.Image:
    arr = np.array(mask.convert("L"))
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    eroded = cv2.erode(arr, kernel, iterations=1)
    return Image.fromarray(eroded)


def make_binary_mask(mask: Image.Image, threshold: int = 127) -> Image.Image:
    arr = np.array(mask.convert("L"))
    binary = (arr > threshold).astype(np.uint8) * 255
    return Image.fromarray(binary)


def random_mask(size: tuple[int, int], density: float = 0.3) -> Image.Image:
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    num_patches = max(1, int(density * 10))
    for _ in range(num_patches):
        cx = np.random.randint(0, size[0])
        cy = np.random.randint(0, size[1])
        rx = np.random.randint(size[0] // 8, size[0] // 3)
        ry = np.random.randint(size[1] // 8, size[1] // 3)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return Image.fromarray(mask)


def composite_with_mask(original: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    mask_bin = make_binary_mask(mask)
    result = Image.composite(generated, original, mask_bin)
    return result
