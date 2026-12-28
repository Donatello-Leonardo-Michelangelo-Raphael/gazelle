"""UniGaze ViT-B/16 gaze network, in plain PyTorch (no timm).

Source: UniGaze (Qin et al., 2025), https://github.com/ut-vision/UniGaze; weights
https://huggingface.co/UniGaze/UniGaze-models (unigaze_b16_joint). Licence: UniGaze's own,
non-commercial use only (see the model card). The network is a standard MAE-style ViT-B/16
(timm VisionTransformer layout, cls-token output after the final LayerNorm) plus a 2-unit linear
head giving (pitch, yaw) in radians in the *normalised* camera frame (backends/face_normalize.py).

This re-implementation keeps timm's parameter names (patch_embed.proj, cls_token, pos_embed,
blocks.N.{norm1,attn.qkv,attn.proj,norm2,mlp.fc1,mlp.fc2}, norm), so the published safetensors load
as-is; the unused ImageNet head ("vit.head.*") is skipped. Checked against the timm-based original on
the same input (tests/unit/test_unigaze.py documents the reference numbers).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _PatchEmbed(nn.Module):
    def __init__(self, patch: int, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)          # (B, N, dim)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _ViT(nn.Module):
    def __init__(self, patch: int = 16, dim: int = 768, depth: int = 12, heads: int = 12, img: int = INPUT_SIZE):
        super().__init__()
        self.patch_embed = _PatchEmbed(patch, dim)
        n = (img // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]


class UniGaze(nn.Module):
    """ViT-B/16 → (pitch, yaw) radians in the normalised camera frame."""

    def __init__(self):
        super().__init__()
        self.vit = _ViT()
        self.gaze_fc = nn.Linear(768, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gaze_fc(self.vit(x))


def load_unigaze(weights_path: str, device: torch.device, half: bool | None = None) -> UniGaze:
    from safetensors.torch import load_file
    state = {k: v for k, v in load_file(weights_path).items() if not k.startswith("vit.head.")}
    model = UniGaze()
    model.load_state_dict(state, strict=True)
    if half is None:
        half = device.type == "cuda"
    model = model.to(device).eval()
    return model.half() if half else model
