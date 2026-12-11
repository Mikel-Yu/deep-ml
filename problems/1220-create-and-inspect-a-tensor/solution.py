import torch

def make_tensor():
    """Return a 2x3 float32 tensor [[1, 2, 3], [4, 5, 6]]."""
    # TODO
    a = [[1, 2, 3],
         [4, 5, 6]]
    a = torch.tensor(a, dtype=torch.float32)
    return a
