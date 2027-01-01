import numpy as np

def xavier_init(fan_in: int, fan_out: int, mode: str = 'uniform', seed: int = 42) -> dict:
    """
    Perform Xavier/Glorot weight initialization.

    Args:
        fan_in (int): Number of input units.
        fan_out (int): Number of output units.
        mode (str): 'uniform' or 'normal'.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: Contains 'weights' (nested list), 'shape' (list), and 'param' (float).
    """
    # Your code here
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError("fan_in and fan_out must be positive integers.")
    
    rng = np.random.default_rng(seed)
    denom = fan_in + fan_out

    if mode == 'uniform':
        limit = np.sqrt(6.0 / denom)
        weights = rng.uniform(low=-limit, high=limit, size=(fan_in, fan_out))
        param = limit
    elif mode == 'normal':
        std = np.sqrt(2.0 / denom)
        weights = rng.normal(loc=0.0, scale=std, size=(fan_in, fan_out))
        param = std
    else:
        raise ValueError("mode must be 'uniform' or 'normal'")
    
    return {
        'weights': np.round(weights, 4).tolist(),
        'shape': [fan_in, fan_out],
        'param': float(np.round(param, 4)),
    }