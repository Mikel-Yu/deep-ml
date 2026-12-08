import io
import torch
import torch.nn as nn

def copy_weights(src: nn.Module, dst: nn.Module) -> nn.Module:
    # TODO: serialize src's state dict into a buffer, rewind, then load it into dst
    buffer = io.BytesIO()

    # Save src weights to buffer
    torch.save(src.state_dict(), buffer)

    # Rewind buffer before reading
    buffer.seek(0)

    # Load weights and copy into dst
    dst.load_state_dict(torch.load(buffer))

    return dst


