import string
import re

def _normalize(text: str) -> str:
    # Lowercase, strip punctuation, remove articles, collapse whitespace
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def exact_match_score(predictions: list[str], references: list[str]) -> float:
    """
    Calculate the exact match score between predictions and references.
    
    Args:
        predictions: List of predicted strings
        references: List of reference (ground truth) strings
    
    Returns:
        Exact match score as a float between 0 and 1
    """
    # Your code here
    if len(predictions) != len(references):
        raise ValueError("predictions and references must be of equal length.")
    if not predictions:
        return 0.0

    matches = sum(
        _normalize(pred) == _normalize(ref)
        for pred, ref in zip(predictions, references)
    )
    return matches / len(predictions)