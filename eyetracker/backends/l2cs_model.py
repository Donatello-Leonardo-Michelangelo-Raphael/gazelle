"""L2CS-Net network definition (vendored, MIT licence).

Source: https://github.com/Ahmednull/L2CS-Net (l2cs/model.py), Abdelrahman et al., 2022.
A ResNet-50 backbone with two 90-bin classification heads (yaw, pitch). The expected
angle is softmax(logits) · bin_index · 4 − 180 (degrees), for weights trained on Gaze360.

Only imported inside the GPU child process (see backends/remote.py), never by the main app.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.resnet import Bottleneck

NUM_BINS = 90
INPUT_SIZE = 448
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class L2CS(nn.Module):
    def __init__(self, block=Bottleneck, layers=(3, 4, 6, 3), num_bins: int = NUM_BINS):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_yaw_gaze = nn.Linear(512 * block.expansion, num_bins)
        self.fc_pitch_gaze = nn.Linear(512 * block.expansion, num_bins)
        self.fc_finetune = nn.Linear(512 * block.expansion + 3, 3)   # unused; present in the checkpoint

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        layers += [block(self.inplanes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)


def bins_to_degrees(logits: torch.Tensor) -> torch.Tensor:
    """Expected angle (degrees) from 90-bin logits: Σ softmax · idx · 4 − 180."""
    idx = torch.arange(logits.shape[1], dtype=logits.dtype, device=logits.device)
    return (torch.softmax(logits, dim=1) * idx).sum(dim=1) * 4.0 - 180.0


def load_l2cs(weights_path: str, device: torch.device) -> L2CS:
    """Build the network WITHOUT random initialisation (meta device) and load the weights straight
    onto `device`: ~0.6 s instead of ~5 s (random-init of ResNet-50 + CPU→GPU copy)."""
    dev = str(device)
    if str(weights_path).endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(weights_path, device=dev)          # plain tensors, no code execution
    else:
        state = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    with torch.device("meta"):
        model = L2CS()
    missing, _unexpected = model.load_state_dict(state, strict=False, assign=True)
    essential = [k for k in missing if not k.startswith("fc_finetune")]
    if essential:
        raise RuntimeError(f"L2CS weights don't match the network (missing {essential[:5]}…)")
    if missing:   # only the unused fc_finetune head: give it real (empty) storage so .to()/eval work
        model.fc_finetune = nn.Linear(model.fc_finetune.in_features, model.fc_finetune.out_features, device=device)
    return model.to(device).eval()
