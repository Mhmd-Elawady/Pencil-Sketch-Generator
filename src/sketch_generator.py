"""
sketch_generator.py
-------------------
Pencil-sketch algorithm (no GUI code in this file) and the pipeline that
runs every processing step for one image.
"""

import cv2
import numpy as np

from . import image_processor as ip


def pencil_sketch(gray, sketch_ksize, intensity):
    """Turn a grayscale image into a pencil drawing.

    1. Invert the image and blur the inverted copy (soft "graphite" layer).
    2. Colour-dodge blend: gray / (255 - blurred_inverted).
       Flat areas become white paper, edges stay dark -> natural shading.
    3. Darken the strokes with a gamma curve controlled by `intensity`.
    4. Multiply with a Sobel edge map so the outlines stay clear.
    """
    inverted = 255 - gray
    soft = cv2.GaussianBlur(inverted, (sketch_ksize, sketch_ksize), 0)
    sketch = cv2.divide(gray, 255 - soft, scale=256)          # colour dodge

    # Gamma: intensity 0 -> 0.8 (light), 50 -> 1.9, 100 -> 3.0 (dark strokes)
    gamma = 0.8 + 2.2 * intensity / 100.0
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    sketch = cv2.LUT(sketch, lut)

    # Outlines from Sobel on a lightly blurred image
    gx, gy = ip.sobel_gradients(cv2.GaussianBlur(gray, (3, 3), 0))
    magnitude = ip.sobel_magnitude(gx, gy)
    strength = np.clip(magnitude / (np.percentile(magnitude, 99) + 1e-6), 0, 1)
    weight = 0.2 + 0.5 * intensity / 100.0
    lines = 1.0 - weight * strength                            # 1 = paper, <1 = line
    result = sketch.astype(np.float32) * lines.astype(np.float32)
    return np.clip(result, 0, 255).astype(np.uint8)


def run_pipeline(bgr, params):
    """Run every step and return a dict of result images (all uint8).

    Keys: gray, blurred, sobel_x, sobel_y, sobel_combined, canny, sketch
    """
    params.validate()
    gray = ip.to_grayscale(bgr)
    blurred = ip.gaussian_blur(gray, params.blur_ksize)
    sobel_x, sobel_y, sobel_combined = ip.sobel_all(blurred)
    canny = ip.canny_edges(blurred, params.canny_low, params.canny_high)
    sketch = pencil_sketch(gray, params.sketch_ksize, params.intensity)
    return {"gray": gray, "blurred": blurred, "sobel_x": sobel_x,
            "sobel_y": sobel_y, "sobel_combined": sobel_combined,
            "canny": canny, "sketch": sketch}


def full_resolution_sketch(original_bgr, params, scale):
    """Sketch of the ORIGINAL (full-size) image for export.
    `scale` = working_size / original_size, so kernels are enlarged to match."""
    params.validate()
    gray = ip.to_grayscale(original_bgr)
    adjusted = params.scaled(1.0 / scale)
    return pencil_sketch(gray, adjusted.sketch_ksize, adjusted.intensity)