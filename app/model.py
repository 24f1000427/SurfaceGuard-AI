"""U-Net segmentation architectures matching the Kaggle training notebook."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


class ConvBlock(nn.Module):
    """Double 3x3 Conv with BatchNorm, SiLU activation, and a residual skip connection."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip = (
            nn.Identity()
            if cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class UpBlock(nn.Module):
    """Bilinear upsampling followed by skip concatenation and residual convolution."""

    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.conv = ConvBlock(cin + cskip, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


def to_one_channel(conv: nn.Conv2d) -> nn.Conv2d:
    """Converts a 3-channel input conv to 1-channel by summing RGB filter weights."""
    new = nn.Conv2d(
        1,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        bias=False,
    )
    with torch.no_grad():
        new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
    return new


def load_backbone(builder, weights, name: str, pretrained: bool):
    if not pretrained:
        return builder(weights=None)
    try:
        return builder(weights=weights.DEFAULT)
    except Exception as exc:
        raise RuntimeError(f"Could not load ImageNet weights for {name}: {exc}") from exc


def final_head(cin: int, n_cls: int) -> nn.Sequential:
    """Last 2x upsampling layer restoring original image resolution followed by 1x1 classifier."""
    return nn.Sequential(
        nn.ConvTranspose2d(cin, 32, 2, stride=2),
        ConvBlock(32, 32),
        nn.Conv2d(32, n_cls, 1),
    )


class ScratchUNet(nn.Module):
    """Residual U-Net trained from scratch."""

    def __init__(self, n_cls: int, base: int = 16) -> None:
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.e1 = ConvBlock(1, c[0])
        self.e2 = ConvBlock(c[0], c[1])
        self.e3 = ConvBlock(c[1], c[2])
        self.e4 = ConvBlock(c[2], c[3])
        self.pool = nn.MaxPool2d(2)
        self.mid = ConvBlock(c[3], c[4])
        self.d4 = UpBlock(c[4], c[3], c[3])
        self.d3 = UpBlock(c[3], c[2], c[2])
        self.d2 = UpBlock(c[2], c[1], c[1])
        self.d1 = UpBlock(c[1], c[0], c[0])
        self.head = nn.Conv2d(c[0], n_cls, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        x = self.mid(self.pool(s4))
        return self.head(self.d1(self.d2(self.d3(self.d4(x, s4), s3), s2), s1))


class ResNet34UNet(nn.Module):
    """ResNet-34 encoder + U-Net decoder."""

    def __init__(self, n_cls: int, pretrained: bool = False) -> None:
        super().__init__()
        r = load_backbone(tvm.resnet34, tvm.ResNet34_Weights, "ResNet34", pretrained)
        self.stem = nn.Sequential(to_one_channel(r.conv1), r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.d4 = UpBlock(512, 256, 256)
        self.d3 = UpBlock(256, 128, 128)
        self.d2 = UpBlock(128, 64, 64)
        self.d1 = UpBlock(64, 64, 64)
        self.head = final_head(64, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        return self.head(self.d1(self.d2(self.d3(self.d4(s4, s3), s2), s1), s0))


EFF_SPEC = {
    "b0": dict(
        builder=tvm.efficientnet_b0,
        weights=tvm.EfficientNet_B0_Weights,
        ch=(16, 24, 40, 112, 320),
        dec=(128, 64, 32, 32),
    ),
    "b3": dict(
        builder=tvm.efficientnet_b3,
        weights=tvm.EfficientNet_B3_Weights,
        ch=(24, 32, 48, 136, 384),
        dec=(160, 80, 48, 32),
    ),
}


class EffNetUNet(nn.Module):
    """EfficientNet (B0 or B3) encoder + U-Net decoder."""

    def __init__(self, n_cls: int, variant: str = "b3", pretrained: bool = False) -> None:
        super().__init__()
        sp = EFF_SPEC[variant]
        e = load_backbone(
            sp["builder"],
            sp["weights"],
            f"EfficientNet-{variant.upper()}",
            pretrained,
        )
        e.features[0][0] = to_one_channel(e.features[0][0])
        f = e.features
        self.s0, self.s1, self.s2, self.s3, self.s4 = f[0:2], f[2], f[3], f[4:6], f[6:8]
        c0, c1, c2, c3, c4 = sp["ch"]
        d4, d3, d2, d1 = sp["dec"]
        self.d4 = UpBlock(c4, c3, d4)
        self.d3 = UpBlock(d4, c2, d3)
        self.d2 = UpBlock(d3, c1, d2)
        self.d1 = UpBlock(d2, c0, d1)
        self.head = final_head(d1, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.s0(x)
        s1 = self.s1(s0)
        s2 = self.s2(s1)
        s3 = self.s3(s2)
        s4 = self.s4(s3)
        return self.head(self.d1(self.d2(self.d3(self.d4(s4, s3), s2), s1), s0))


SUPPORTED_MODELS = ("scratch_unet", "resnet34_unet", "effnet_b0_unet", "effnet_b3_unet")


def build_model(name: str, n_cls: int = 4, pretrained: bool = False) -> nn.Module:
    """Instantiate one of the supported segmentation models."""
    builders = {
        "scratch_unet": lambda: ScratchUNet(n_cls),
        "resnet34_unet": lambda: ResNet34UNet(n_cls, pretrained=pretrained),
        "effnet_b0_unet": lambda: EffNetUNet(n_cls, variant="b0", pretrained=pretrained),
        "effnet_b3_unet": lambda: EffNetUNet(n_cls, variant="b3", pretrained=pretrained),
    }
    if name not in builders:
        raise ValueError(f"Unknown model '{name}'. Expected one of {SUPPORTED_MODELS}.")
    return builders[name]()
