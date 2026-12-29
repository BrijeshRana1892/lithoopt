"""Step 5d: a small U-Net that maps a target pattern to a mask (logits).

Encoder: conv blocks + 2x downsampling (learns context: what is near each pixel).
Decoder: 2x upsampling + conv blocks. Skip links copy encoder features to the decoder at
the same scale, so fine edges are not lost on the way down and up.
"""

import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, base: int = 16, depth: int = 4):
        super().__init__()
        chans = [base * 2 ** i for i in range(depth + 1)]  # e.g. 16, 32, 64, 128, 256
        self.depth = depth
        self.enc = nn.ModuleList([conv_block(1, chans[0])] +
                                 [conv_block(chans[i], chans[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2)
                                 for i in reversed(range(depth))])
        self.dec = nn.ModuleList([conv_block(2 * chans[i], chans[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chans[0], 1, 1)
        self.config = {"base": base, "depth": depth}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, H, W) target in 0/1, H and W divisible by 2**depth. Returns logits."""
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < self.depth:
                skips.append(x)
                x = self.pool(x)
        for up, block in zip(self.up, self.dec):
            x = up(x)
            x = block(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)


def save_unet(model: UNet, path: str, extra: dict | None = None) -> None:
    torch.save({"config": model.config, "state": model.state_dict(), **(extra or {})}, path)


def load_unet(path: str, device: torch.device | str = "cpu") -> UNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = UNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval()


def predict(model: UNet, targets: torch.Tensor) -> torch.Tensor:
    """Mask probabilities (B, H, W) for targets (B, H, W)."""
    device = next(model.parameters()).device
    with torch.no_grad():
        return torch.sigmoid(model(targets.to(device, torch.float32).unsqueeze(1))).squeeze(1)
