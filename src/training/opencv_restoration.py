"""Classical heuristic rain masks and OpenCV inpainting baselines."""
import cv2
import numpy as np


def create_rain_mask(image):
    """V1: brightness and low-saturation heuristic mask."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    bright = cv2.threshold(value, 190, 255, cv2.THRESH_BINARY)[1]
    low_saturation = cv2.threshold(
        saturation, 100, 255, cv2.THRESH_BINARY_INV
    )[1]
    mask = cv2.bitwise_and(bright, low_saturation)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.dilate(mask, kernel, iterations=1)


def create_rain_mask_v2(image):
    """V2: adaptive local-brightness heuristic, not a learned segmenter."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    background = cv2.GaussianBlur(value, (31, 31), 0)
    local_difference = cv2.subtract(value, background)
    local_bright = cv2.threshold(
        local_difference, 12, 255, cv2.THRESH_BINARY
    )[1]
    sufficiently_bright = cv2.threshold(
        value, 120, 255, cv2.THRESH_BINARY
    )[1]
    low_saturation = cv2.threshold(
        saturation, 180, 255, cv2.THRESH_BINARY_INV
    )[1]

    mask = cv2.bitwise_and(local_bright, sufficiently_bright)
    mask = cv2.bitwise_and(mask, low_saturation)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    filtered = np.zeros_like(mask)

    for i in range(1, count):
        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        aspect_ratio = width / (height + 1e-8)
        if area < 8 or area > 2000:
            continue
        if aspect_ratio > 5.0 or aspect_ratio < 0.2:
            continue
        filtered[labels == i] = 255

    return cv2.dilate(filtered, kernel, iterations=1)


def restore_image(image, mask, method="telea", radius=3):
    algorithm = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(image, mask, radius, algorithm)
