import torch

def dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    # TODO: implement inverted dropout
    if training and p != 0:
        x[torch.rand_like(x) < p] = 0
        x = x / (1 - p)
    return x
    


