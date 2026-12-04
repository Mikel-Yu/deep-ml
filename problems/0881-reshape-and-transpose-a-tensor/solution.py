import torch

def flatten_then_reshape(x: torch.Tensor, new_shape) -> torch.Tensor:
    # TODO: flatten x to 1-D, then rearrange into new_shape
    x = torch.flatten(x)
    return x.reshape(new_shape)

def transpose_last_two(x: torch.Tensor) -> torch.Tensor:
    # TODO: swap the last two dimensions of x
    dims = list(range(x.dim()-2)) + [x.dim()-1, x.dim()-2]
    return x.permute(*dims)
