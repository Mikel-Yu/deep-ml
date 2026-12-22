import numpy as np

def rgb_to_grayscale(image):
    """
    Convert an RGB image to grayscale using luminosity method.
    
    Args:
        image: RGB image as list or numpy array of shape (H, W, 3)
               with values in range [0, 255]
    
    Returns:
        Grayscale image as 2D list with integer values,
        or -1 if input is invalid
    """
    # Write your code here
    try:
        arr = np.asarray(image)
    except Exception:
        return -1
    
    # check if 3D with 3 channels and non-zero H, W
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return -1
    # Reject booleans, complex numbers, strings, or non-finite floats
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.complexfloating):
        return -1
    if not np.issubdtype(arr.dtype, np.number):
        return -1
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        return -1

    # Check value range [0, 255]
    if np.any(arr < 0) or np.any(arr > 255):
        return -1

    weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    gray = arr.astype(np.float64) @ weights
    gray_rounded = np.rint(gray).astype(int)

    return gray_rounded