import numpy as np

def is_linearly_independent(vectors: list[list[float]]) -> bool:
    """
    Check if a set of vectors is linearly independent.
    
    Args:
        vectors: List of vectors, where each vector is a list of floats.
                 All vectors must have the same dimension.
        
    Returns:
        True if vectors are linearly independent, False otherwise.
    """
    # Your code here
    k = len(vectors)
    if k == 0:
        return True
    
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("All vectors must be 1D and have the same dimension.")
    _, d = mat.shape

    if k > d:
        return False  # Pigeonhole principle

    rank = np.linalg.matrix_rank(mat)
    return bool(rank == k)