"""
image_processor.py
------------------
Core Computer Vision operations (no GUI code in this file).

Required techniques implemented here:
    1. Grayscale conversion
    2. Gaussian Blur
    3. Sobel edge detection (Sobel X, Sobel Y, Combined Sobel)
    4. Canny edge detection
"""

import os
from dataclasses import dataclass, replace

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")
MAX_WORKING_SIDE = 1000      # longest side (px) of the copy used for live previews
MIN_KERNEL, MAX_KERNEL = 3, 51


# ----------------------------------------------------------------------
# Custom errors: the GUI catches SketchError and shows a friendly message
# ----------------------------------------------------------------------
class SketchError(Exception):
    """Base class for all expected application errors."""


class ImageLoadError(SketchError):
    """The image could not be opened (missing, wrong format, corrupt)."""


class ImageSaveError(SketchError):
    """The result could not be written to disk."""


class InvalidParameterError(SketchError):
    """A processing parameter is outside its allowed range."""


# ----------------------------------------------------------------------
# Processing parameters
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class SketchParams:
    """All user-adjustable settings in one place."""
    blur_ksize: int = 5        # Gaussian blur used by the Blur / Sobel / Canny steps
    canny_low: int = 50        # Canny minimum threshold
    canny_high: int = 150      # Canny maximum threshold
    sketch_ksize: int = 21     # Blur used inside the pencil-sketch algorithm
    intensity: int = 50        # Sketch intensity, 0 (light) .. 100 (dark)

    def validate(self):
        """Raise InvalidParameterError if any value is not usable."""
        for name in ("blur_ksize", "sketch_ksize"):
            value = getattr(self, name)
            if not isinstance(value, int) or not MIN_KERNEL <= value <= MAX_KERNEL:
                raise InvalidParameterError(
                    f"{name} must be a whole number between {MIN_KERNEL} and {MAX_KERNEL}.")
            if value % 2 == 0:
                raise InvalidParameterError(f"{name} must be odd (got {value}).")
        if not (0 <= self.canny_low < self.canny_high <= 255):
            raise InvalidParameterError(
                "Canny thresholds must satisfy 0 <= minimum < maximum <= 255 "
                f"(got {self.canny_low} and {self.canny_high}).")
        if not 0 <= self.intensity <= 100:
            raise InvalidParameterError("Sketch intensity must be between 0 and 100.")

    def scaled(self, factor):
        """Copy of the parameters with kernels scaled for a bigger/smaller image,
        so the full-resolution result looks like the preview."""
        def scale(k):
            k = int(round(k * factor))
            k += 1 - k % 2                      # force odd
            return min(max(k, MIN_KERNEL), 2 * MAX_KERNEL + 1)
        return replace(self, blur_ksize=scale(self.blur_ksize),
                       sketch_ksize=scale(self.sketch_ksize))


# ----------------------------------------------------------------------
# Loading / saving
# ----------------------------------------------------------------------
def load_image(path):
    """Read a JPG/JPEG/PNG file and return a BGR uint8 array."""
    if not path:
        raise ImageLoadError("No image selected.")
    if not os.path.isfile(path):
        raise ImageLoadError(f"File not found:\n{path}")
    if os.path.splitext(path)[1].lower() not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError("Invalid image format. Please choose a JPG, JPEG or PNG file.")
    try:
        # np.fromfile + imdecode also works with non-ASCII paths (cv2.imread does not on Windows)
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError as exc:
        raise ImageLoadError(f"Could not read the file:\n{exc}") from exc
    if image is None:
        raise ImageLoadError("The file is not a valid image or is corrupted.")
    return image


def make_working_copy(image, max_side=MAX_WORKING_SIDE):
    """Return (smaller_copy, scale). Big photos are shrunk so the GUI stays fast."""
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image, 1.0
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def save_image(path, image):
    """Write PNG (lossless) or JPG (quality 95) to the chosen location."""
    if not path:
        raise ImageSaveError("No output file was chosen.")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ImageSaveError("Please save as .png, .jpg or .jpeg.")
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        raise ImageSaveError(f"The folder does not exist:\n{folder}")
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext != ".png" else [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buffer = cv2.imencode(ext, image, params)
    if not ok:
        raise ImageSaveError("The image could not be encoded.")
    try:
        buffer.tofile(path)
    except OSError as exc:
        raise ImageSaveError(f"Could not write the file:\n{exc}") from exc


# ----------------------------------------------------------------------
# The required Computer Vision techniques
# ----------------------------------------------------------------------
def to_grayscale(bgr):
    """Grayscale: keeps only brightness (one channel instead of three).
    Edges and shading depend on brightness, so every later step starts here."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def gaussian_blur(gray, ksize):
    """Gaussian Blur: replaces each pixel by a weighted average of its neighbours.
    Removes noise so that edge detectors do not react to tiny details."""
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def _to_uint8(array):
    """Stretch any array to the 0..255 range so weak edges stay visible."""
    return cv2.normalize(array, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def sobel_gradients(gray):
    """Sobel operator: estimates the brightness gradient (rate of change).
    Returns the raw float gradients (gx, gy). CV_64F keeps negative values."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)   # changes left->right: vertical edges
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)   # changes top->bottom: horizontal edges
    return gx, gy


def sobel_magnitude(gx, gy):
    """Edge strength = sqrt(gx^2 + gy^2) (float result)."""
    return cv2.magnitude(gx, gy)


def sobel_all(gray):
    """Return (Sobel X, Sobel Y, Combined Sobel) as displayable uint8 images."""
    gx, gy = sobel_gradients(gray)
    return (_to_uint8(np.abs(gx)),
            _to_uint8(np.abs(gy)),
            _to_uint8(sobel_magnitude(gx, gy)))


def canny_edges(gray, low, high):
    """Canny edge detector: gradient + thin edges + two thresholds.
    Pixels above `high` are strong edges; pixels between `low` and `high`
    are kept only when connected to a strong edge."""
    return cv2.Canny(gray, low, high)