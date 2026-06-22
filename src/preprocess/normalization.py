import numpy as np

def normalize_image(img: np.ndarray, method: str = "zscore") -> np.ndarray:
    """
    Normalize pixel values.

    :param img: Image to be normalized.
    :param method: Method used to normalize pixel values. Defaults to "zscore".
    :return: Normalized image.
    """
    img = img.astype("float32")

    if method == "minmax":
        mn, mx = img.min(), img.max()
        return (img - mn) / (mx - mn + 1e-8)

    elif method == "zscore":
        return (img - img.mean()) / (img.std() + 1e-8)
    else:
        raise ValueError(f"Method {method} not supported.")
