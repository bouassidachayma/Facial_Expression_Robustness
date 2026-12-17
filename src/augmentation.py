import cv2
import numpy as np


def change_brightness(image, factor):
    """
    Change image brightness.

    factor < 1: darker image
    factor > 1: brighter image
    """

    image = image.astype(np.float32)
    image = image * factor

    return np.clip(image, 0, 255).astype(np.uint8)


def apply_blur(image, kernel_size=5):
    """Apply Gaussian blur."""

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )


def reduce_resolution(image, scale=0.5):
    """Reduce resolution, then resize to original dimensions."""

    height, width = image.shape[:2]

    small_image = cv2.resize(
        image,
        (int(width * scale), int(height * scale))
    )

    return cv2.resize(
        small_image,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )


def apply_transformations(image):
    """Generate altered versions of an image."""

    return {
        "original": image,
        "low_brightness": change_brightness(image, 0.5),
        "high_brightness": change_brightness(image, 1.5),
        "blur": apply_blur(image),
        "low_resolution": reduce_resolution(image)
    }