from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 2, 3, 1)
        y = F.layer_norm(y, (x.shape[1],), self.weight, self.bias, self.eps)
        return y.permute(0, 3, 1, 2).contiguous()


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, heads: int, bias: bool = False) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError(f"channels={channels} must be divisible by heads={heads}")
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.qkv_dw = nn.Conv2d(
            channels * 3,
            channels * 3,
            kernel_size=3,
            padding=1,
            groups=channels * 3,
            bias=bias,
        )
        self.project = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        head_dim = c // self.heads

        q = q.reshape(b, self.heads, head_dim, h * w)
        k = k.reshape(b, self.heads, head_dim, h * w)
        v = v.reshape(b, self.heads, head_dim, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, v).reshape(b, c, h, w)
        return self.project(out)


class GatedDepthwiseFFN(nn.Module):
    def __init__(
        self,
        channels: int,
        expansion: float = 2.66,
        bias: bool = False,
    ) -> None:
        super().__init__()
        hidden = int(channels * expansion)
        self.project_in = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=bias)
        self.depthwise = nn.Conv2d(
            hidden * 2,
            hidden * 2,
            kernel_size=3,
            padding=1,
            groups=hidden * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden, channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.depthwise(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(a) * b)


class RestorationBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        heads: int,
        ffn_expansion: float = 2.66,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.attn = ChannelAttention(channels, heads=heads, bias=bias)
        self.norm2 = LayerNorm2d(channels)
        self.ffn = GatedDepthwiseFFN(channels, expansion=ffn_expansion, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class PromptAdapter(nn.Module):
    def __init__(
        self,
        channels: int,
        num_prompts: int = 8,
        prompt_size: int = 16,
    ) -> None:
        super().__init__()
        self.prompts = nn.Parameter(
            torch.randn(num_prompts, channels, prompt_size, prompt_size) * 0.02
        )
        self.selector = nn.Linear(channels, num_prompts)
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)
        weights = self.selector(pooled).softmax(dim=-1)
        prompt = torch.einsum("bp,pchw->bchw", weights, self.prompts)
        prompt = F.interpolate(prompt, size=(h, w), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, prompt], dim=1))


def _make_stage(
    channels: int,
    depth: int,
    heads: int,
    ffn_expansion: float,
    bias: bool,
) -> nn.Sequential:
    return nn.Sequential(
        *[
            RestorationBlock(
                channels=channels,
                heads=heads,
                ffn_expansion=ffn_expansion,
                bias=bias,
            )
            for _ in range(depth)
        ]
    )


class PromptRestorationNet(nn.Module):
    """Hierarchical residual restorer with channel attention and adaptive prompts."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        depths: tuple[int, int, int, int] = (2, 2, 4, 4),
        heads: tuple[int, int, int, int] = (1, 2, 4, 8),
        ffn_expansion: float = 2.66,
        num_prompts: int = 8,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.config = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "dim": dim,
            "depths": tuple(depths),
            "heads": tuple(heads),
            "ffn_expansion": ffn_expansion,
            "num_prompts": num_prompts,
            "bias": bias,
        }

        c1, c2, c3, c4 = dim, dim * 2, dim * 4, dim * 8

        self.patch_embed = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=bias)

        self.enc1 = _make_stage(c1, depths[0], heads[0], ffn_expansion, bias)
        self.down1 = Downsample(c1)
        self.enc2 = _make_stage(c2, depths[1], heads[1], ffn_expansion, bias)
        self.down2 = Downsample(c2)
        self.enc3 = _make_stage(c3, depths[2], heads[2], ffn_expansion, bias)
        self.down3 = Downsample(c3)

        self.latent = _make_stage(c4, depths[3], heads[3], ffn_expansion, bias)
        self.prompt = PromptAdapter(c4, num_prompts=num_prompts)

        self.up3 = Upsample(c4)
        self.reduce3 = nn.Conv2d(c3 * 2, c3, kernel_size=1, bias=bias)
        self.dec3 = _make_stage(c3, depths[2], heads[2], ffn_expansion, bias)

        self.up2 = Upsample(c3)
        self.reduce2 = nn.Conv2d(c2 * 2, c2, kernel_size=1, bias=bias)
        self.dec2 = _make_stage(c2, depths[1], heads[1], ffn_expansion, bias)

        self.up1 = Upsample(c2)
        self.reduce1 = nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=bias)
        self.dec1 = _make_stage(c1, depths[0], heads[0], ffn_expansion, bias)

        self.refine = _make_stage(c1, 2, heads[0], ffn_expansion, bias)
        self.output = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat1 = self.enc1(self.patch_embed(x))
        feat2 = self.enc2(self.down1(feat1))
        feat3 = self.enc3(self.down2(feat2))
        latent = self.prompt(self.latent(self.down3(feat3)))

        out = self.up3(latent)
        out = self.dec3(self.reduce3(torch.cat([out, feat3], dim=1)))
        out = self.up2(out)
        out = self.dec2(self.reduce2(torch.cat([out, feat2], dim=1)))
        out = self.up1(out)
        out = self.dec1(self.reduce1(torch.cat([out, feat1], dim=1)))
        out = self.output(self.refine(out))
        return x + out


MODEL_PRESETS = {
    "tiny": {"dim": 24, "depths": (1, 1, 2, 2), "heads": (1, 2, 4, 4), "num_prompts": 4},
    "small": {"dim": 32, "depths": (1, 2, 2, 4), "heads": (1, 2, 4, 8), "num_prompts": 6},
    "base": {"dim": 48, "depths": (2, 2, 4, 4), "heads": (1, 2, 4, 8), "num_prompts": 8},
}


def build_model(size: str = "base", **overrides) -> PromptRestorationNet:
    if size not in MODEL_PRESETS:
        raise ValueError(f"Unknown model size {size!r}; choose from {sorted(MODEL_PRESETS)}")
    config = dict(MODEL_PRESETS[size])
    config.update(overrides)
    return PromptRestorationNet(**config)
