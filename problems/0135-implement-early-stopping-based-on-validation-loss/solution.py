import torch
from typing import Tuple

def early_stopping(val_losses: torch.Tensor, patience: int, min_delta: float) -> Tuple[int, int]:
    """
    Determine when to stop training early based on validation losses.
    
    Args:
        val_losses: A 1D tensor of validation losses for each epoch
        patience: Number of epochs without improvement before stopping
        min_delta: Minimum decrease in loss to qualify as an improvement
    
    Returns:
        Tuple of (stop_epoch, best_epoch)
    """
    best_loss = float('inf')
    best_epoch = 0
    counter = 0

    for epoch, loss in enumerate(val_losses):
        loss = loss.item()
        if loss < best_loss - min_delta:
            best_loss = loss
            best_epoch = epoch
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                return (epoch, best_epoch)
    return (len(val_losses) - 1, best_epoch)