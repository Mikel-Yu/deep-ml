import numpy as np

def zero_pad_image(img, pad_width):
    """
    Add zero padding around a grayscale image.
    
    Args:
        img: 2D list or numpy array of pixel values
        pad_width: integer number of pixels to pad on each side
    
    Returns:
        Padded image as 2D list with integer values,
        or -1 if input is invalid
    """
    # Write your code here
    # 1. Check pad_width
    if not isinstance(pad_width, int) or isinstance(pad_width, bool) or pad_width < 0:
        return -1
    # 2. Check img type
    if not isinstance(img, (list, np.ndarray)):
        return -1
    # 3. Convert to np array
    try:
        arr = np.asarray(img)
    except ValueError:
        return -1
    # 4. Check dimensions, check non-empty, and check numeric values
    if arr.ndim != 2 or arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
        return -1
        
    # 5. Pad with zeros, cast to integer, and convert back to a 2D Python list
    padded = np.pad(arr, pad_width=pad_width, mode='constant', constant_values=0)
    return padded.astype(int).tolist()