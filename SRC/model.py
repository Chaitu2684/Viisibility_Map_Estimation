"""
model.py  -  Convolutional autoencoder for image -> distortion map.

Input : (B, 3, H, W) image in [0, 1]       (H and W divisible by 2**depth = 16)
Output: (B, 1, H, W) distortion map in [0, 1]

use_skips=True   -> U-Net style (encoder features are concatenated into the decoder;
                    keeps fine spatial detail, usually gives sharper maps)
use_skips=False  -> plain convolutional autoencoder (no skip connections);
                    useful as an ablation baseline for your report

Check it with:   python SRC/model.py
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """(Conv3x3 -> BatchNorm -> ReLU) x 2"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MapCAE(nn.Module):
    def __init__(self, in_ch=3, base=32, depth=4, use_skips=True):
        super().__init__()
        self.depth = depth
        self.use_skips = use_skips
        chs = [base * 2 ** i for i in range(depth)]          # e.g. 32, 64, 128, 256

        # ---- encoder: ConvBlock then 2x downsample, repeated `depth` times ----
        self.encoders = nn.ModuleList()
        prev = in_ch
        for c in chs:
            self.encoders.append(ConvBlock(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)

        # ---- bottleneck (most compressed representation) ----
        self.bottleneck = ConvBlock(chs[-1], chs[-1] * 2)

        # ---- decoder: 2x upsample, (optional skip concat), ConvBlock ----
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        prev = chs[-1] * 2
        for c in reversed(chs):
            self.upconvs.append(nn.ConvTranspose2d(prev, c, kernel_size=2, stride=2))
            self.decoders.append(ConvBlock(c * 2 if use_skips else c, c))
            prev = c

        # ---- head: 1x1 conv to a single-channel map, sigmoid keeps it in [0, 1] ----
        self.head = nn.Conv2d(prev, 1, kernel_size=1)

    def forward(self, x):
        factor = 2 ** self.depth
        if x.shape[-1] % factor or x.shape[-2] % factor:
            raise ValueError(
                f"Input height and width must be divisible by {factor}, got {tuple(x.shape[-2:])}")

        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = up(x)
            if self.use_skips:
                x = torch.cat([x, skip], dim=1)
            x = dec(x)

        return torch.sigmoid(self.head(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for skips in (True, False):
        model = MapCAE(use_skips=skips).eval()
        print(f"\nuse_skips={skips}  parameters: {count_params(model):,}")
        with torch.no_grad():
            for shape in [(2, 3, 128, 128), (1, 3, 384, 512)]:
                out = model(torch.rand(*shape))
                print(f"  input {shape} -> output {tuple(out.shape)}  "
                      f"range [{out.min():.3f}, {out.max():.3f}]")