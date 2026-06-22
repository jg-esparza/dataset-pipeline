import cv2
import numpy as np

def resize_image(image: np.ndarray, size: tuple, keep_aspect: bool = True) -> np.ndarray:
    """
    Resize image using aspect ratio preservation and padding.

    :param image: Image to be resized.
    :param size: Size of the new image.
    :param keep_aspect: Whether to keep aspect ratio.
    :return: Resized image.
    """
    H, W = size
    h, w = image.shape[:2]

    if not keep_aspect:
        return cv2.resize(image, (W, H))

    scale = min(W / w, H / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))
    pad_top = (H - new_h) // 2
    pad_bottom = H - new_h - pad_top
    pad_left = (W - new_w) // 2
    pad_right = W - new_w - pad_left

    if len(image.shape) == 3:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=[0,0,0]
        )
    else:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=0
        )
    return padded
