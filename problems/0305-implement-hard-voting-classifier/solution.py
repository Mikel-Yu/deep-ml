from collections import Counter

def hard_voting_classifier(predictions: list[list[int]]) -> list[int]:
    """
    Implement a hard voting classifier using majority vote.
    
    Args:
        predictions: 2D list where predictions[i][j] is classifier i's prediction for sample j
        
    Returns:
        List of final predictions using majority vote
    """
    results = [
    min(Counter(col).items(), key=lambda item: (-item[1], item[0]))[0]
    for col in zip(*predictions)
]
    return results