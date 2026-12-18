import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        # TODO: store d_head, create q/k/v/out projections (all bias=False)
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        

    def forward(self, x, mask=None):
        # x: (B, T, d_model); mask: (T, T) of 0 and -inf, or None
        # TODO: project, reshape into heads, scaled dot-product, mask, softmax, combine, reshape back, out_proj
        B, T, _ = x.shape

        # # 1. Project x to Q, K, V: each (B, T, d_model)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Reshape into heads: (B, num_heads, T, d_head)
        q = q.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_head).transpose(1, 2)

        # 3. Scaled dot-product attention scores: (B, num_heads, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # 4. Apply mask before softmax (broadcasts (T, T) over (B, num_heads, T, T))
        if mask is not None:
            scores = scores + mask

        # 5. Softmax along the key dimension
        attn_weights = F.softmax(scores, dim=-1)

        # 6. Combine heads and reshape back to (B, T, d_model)
        attn_output = torch.matmul(attn_weights, v)  # (B, num_heads, T, d_head)
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(B, T, self.d_model)
        )

        # 7. Final output projection
        return self.out_proj(attn_output)
