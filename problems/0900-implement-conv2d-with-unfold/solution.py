import torch
import torch.nn.functional as F

def conv2d_via_unfold(x, W, b, stride=1, padding=0):
    # TODO: implement conv2d using F.unfold + matmul
    c_out, c_in, kH, kW = W.shape
    stride_h, stride_w = (stride, stride) if isinstance(stride, int) else stride
    pad_h, pad_w = (padding, padding) if isinstance(padding, int) else padding

    # 1. Extract sliding-window columns: (N, C_in * kH * kW, L)
    cols = F.unfold(x, kernel_size=(kH, kW), padding=padding, stride=stride)

    # 2. Flatten weights to (C_out, C_in * kH * kW) and multiply across batch
    w_mat = W.reshape(c_out, -1)  # (C_out, C_in * kH * kW)
    out = w_mat @ cols  # (N, C_out, L) via batched broadcasting

    # 3. Compute output spatial dimensions and reshape back to (N, C_out, H_out, W_out)
    _, _, H, W_in = x.shape
    H_out = (H + 2 * pad_h - kH) // stride_h + 1
    W_out = (W_in + 2 * pad_w - kW) // stride_w + 1
    out = out.reshape(x.shape[0], c_out, H_out, W_out)

    # 4. Add bias with shape (C_out,) -> broadcast as (1, C_out, 1, 1)
    if b is not None:
        out = out + b.view(1, c_out, 1, 1)

    return out
