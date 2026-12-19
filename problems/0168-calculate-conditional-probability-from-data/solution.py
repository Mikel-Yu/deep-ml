from collections import Counter

def conditional_probability(data, x, y):
    """
    Returns the probability P(Y=y|X=x) from list of (X, Y) pairs.
    Args:
      data: List of (X, Y) tuples
      x: value of X to condition on
      y: value of Y to check
    Returns:
      float: conditional probability, rounded to 4 decimal places
    """
    # Your code here
    counts = Counter(pair for pair in data if pair[0] == x)
    total_x = sum(counts.values())
    if total_x == 0:
        return 0.0
    return round(counts[(x, y)] / total_x, 4)