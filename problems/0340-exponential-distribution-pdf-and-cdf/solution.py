import numpy as np

def exponential_distribution(x: list, lam: float) -> dict:
    """
    Compute exponential distribution properties.
    
    Args:
        x: Points at which to evaluate PDF and CDF
        lam: Rate parameter (lambda) of the distribution
        
    Returns:
        Dictionary with 'pdf', 'cdf', 'mean', and 'variance' keys
    """
    # Your code here
    if lam <= 0:
        return {
            "pdf": None,
            "cdf": None,
            "mean": None,
            "variance": None,
        }
    
    x_arr = np.asarray(x, dtype=float)
    non_negative = x_arr >= 0

    pdf = np.where(non_negative, lam * np.exp(-lam * x_arr), 0.0)
    cdf = np.where(non_negative, 1.0 - np.exp(-lam * x_arr), 0.0)

    mean = 1.0 / lam
    variance = 1.0 / (lam ** 2)

    return {
        "pdf": np.round(pdf, 4).tolist(),
        "cdf": np.round(cdf, 4).tolist(),
        "mean": round(float(mean), 4),
        "variance": round(float(variance), 4),
    }