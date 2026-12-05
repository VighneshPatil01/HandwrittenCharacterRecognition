"""Image preprocessing and character segmentation utilities for handwritten recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
from scipy import ndimage

ImageInput = Union[Image.Image, np.ndarray, str, Path]

IMAGE_SIZE = 28
INNER_BOX_SIZE = 20


def fix_emnist_orientation(image: np.ndarray) -> np.ndarray:
    """Fix EMNIST raw image orientation by transposing height and width axes.

    EMNIST tensors from NIST/torchvision are stored transposed relative to upright reading order.
    """
    if image.ndim == 2:
        return image.T.copy()
    if image.ndim == 3:
        return np.swapaxes(image, -2, -1).copy()
    raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")


def load_image_to_grayscale(image_source: ImageInput) -> np.ndarray:
    """Load a path, PIL Image, or numpy array into a 2D float32 array in [0.0, 1.0]."""
    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: '{path}'")
        pil_img = Image.open(path)
    elif isinstance(image_source, Image.Image):
        pil_img = image_source
    elif isinstance(image_source, np.ndarray):
        arr = np.asarray(image_source)
        if arr.ndim == 2:
            arr_f = arr.astype(np.float32)
            if arr_f.max() > 1.0:
                arr_f = arr_f / 255.0
            return np.clip(arr_f, 0.0, 1.0)
        if arr.ndim == 3:
            if arr.dtype != np.uint8:
                arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr)
        else:
            raise ValueError(f"Unsupported image array shape: {arr.shape}")
    else:
        raise TypeError(f"Unsupported image input type: {type(image_source)!r}")

    # Composite alpha transparency onto a white background before grayscale conversion
    if pil_img.mode in ("RGBA", "LA") or ("transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil_img = Image.alpha_composite(white_bg, rgba).convert("L")
    else:
        pil_img = pil_img.convert("L")

    gray = np.asarray(pil_img, dtype=np.float32) / 255.0
    return np.clip(gray, 0.0, 1.0)


def auto_invert_to_white_on_black(gray: np.ndarray) -> np.ndarray:
    """Ensure foreground strokes are bright (~1.0) on a dark background (~0.0)."""
    img = gray.astype(np.float32).copy()
    if float(np.median(img)) > 0.5:
        img = 1.0 - img

    # Remove faint paper/compression floor and stretch contrast
    low = float(np.percentile(img, 10))
    img = np.clip(img - low, 0.0, 1.0)
    peak = float(img.max())
    if peak > 1e-5:
        img = img / peak
    return np.clip(img, 0.0, 1.0)


def center_crop_to_28x28(white_on_black_crop: np.ndarray) -> np.ndarray:
    """Resize a foreground crop into a centered 28x28 EMNIST-compatible tile."""
    arr = np.asarray(white_on_black_crop, dtype=np.float32)
    h, w = arr.shape
    if h == 0 or w == 0 or float(arr.max()) < 1e-4:
        raise ValueError("Empty character crop cannot be centered.")

    scale = INNER_BOX_SIZE / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    pil_crop = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
    resized = pil_crop.resize((new_w, new_h), Image.Resampling.BILINEAR)
    resized_arr = np.asarray(resized, dtype=np.float32) / 255.0

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    y_off = (IMAGE_SIZE - new_h) // 2
    x_off = (IMAGE_SIZE - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized_arr

    # Shift foreground center-of-mass toward image center (14, 14) like MNIST/EMNIST
    total_mass = float(canvas.sum())
    if total_mass > 1e-4:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = int(round((IMAGE_SIZE / 2.0) - cy))
        shift_x = int(round((IMAGE_SIZE / 2.0) - cx))
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), mode="constant", cval=0.0)

    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


def preprocess_single_character(image_source: ImageInput) -> np.ndarray:
    """Preprocess an arbitrary handwritten character image into a (28, 28) float32 array in [0, 1]."""
    gray = load_image_to_grayscale(image_source)
    img = auto_invert_to_white_on_black(gray)
    img[img < 0.15] = 0.0

    coords = np.argwhere(img > 0.15)
    if coords.size == 0:
        raise ValueError("No handwritten character strokes detected in image.")

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    crop = img[y_min : y_max + 1, x_min : x_max + 1]
    return center_crop_to_28x28(crop)


def _merge_vertically_aligned_boxes(
    boxes: list[tuple[int, int, int, int]],
    overlap_ratio: float = 0.45,
) -> list[tuple[int, int, int, int]]:
    """Merge vertically disconnected parts of the same character (e.g., dotted 'i' or 'j')."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged: list[tuple[int, int, int, int]] = [boxes[0]]

    for x0, y0, x1, y1 in boxes[1:]:
        px0, py0, px1, py1 = merged[-1]
        inter_w = max(0, min(x1, px1) - max(x0, px0))
        min_w = max(1, min(x1 - x0, px1 - px0))
        if inter_w / min_w >= overlap_ratio:
            merged[-1] = (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1))
        else:
            merged.append((x0, y0, x1, y1))
    return merged


def segment_characters_from_word(
    image_source: ImageInput,
    min_area: int = 12,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Segment a multi-character handwritten word/number image left-to-right into 28x28 glyphs.

    Returns a list of ((x0, y0, x1, y1), tile_28x28) tuples in reading order.
    """
    gray = load_image_to_grayscale(image_source)
    img = auto_invert_to_white_on_black(gray)
    img[img < 0.18] = 0.0

    binary = img > 0.20
    if not np.any(binary):
        raise ValueError("No handwritten strokes detected in word image.")

    labeled, num_features = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))
    raw_boxes: list[tuple[int, int, int, int]] = []

    slices = ndimage.find_objects(labeled)
    for idx in range(num_features):
        sl = slices[idx]
        if sl is None:
            continue
        ys, xs = sl
        region_mask = labeled[ys, xs] == (idx + 1)
        area = int(region_mask.sum())
        height = ys.stop - ys.start
        width = xs.stop - xs.start
        if area >= min_area and (height >= 4 or width >= 4):
            raw_boxes.append((int(xs.start), int(ys.start), int(xs.stop), int(ys.stop)))

    if not raw_boxes:
        raise ValueError("No valid character components found after noise filtering.")

    boxes = _merge_vertically_aligned_boxes(raw_boxes)
    results: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for x0, y0, x1, y1 in boxes:
        crop = img[y0:y1, x0:x1]
        tile = center_crop_to_28x28(crop)
        results.append(((x0, y0, x1, y1), tile))

    return results
