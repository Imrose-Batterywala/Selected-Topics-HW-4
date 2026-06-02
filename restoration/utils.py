from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def amp_is_enabled(device: torch.device, requested: bool) -> bool:
    return requested and device.type == "cuda"


def make_grad_scaler(device: torch.device, enabled: bool) -> torch.amp.GradScaler:
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except TypeError:
        return torch.amp.GradScaler(enabled=enabled)


def pad_to_multiple(
    x: torch.Tensor,
    multiple: int = 8,
) -> tuple[torch.Tensor, tuple[int, int]]:
    height, width = x.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (height, width)
    mode = "reflect" if height > 1 and width > 1 else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=mode), (height, width)


def crop_to_hw(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    height, width = hw
    return x[..., :height, :width]


def cosine_warmup_factor(
    epoch_index: int,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> float:
    if warmup_epochs > 0 and epoch_index < warmup_epochs:
        return float(epoch_index + 1) / float(warmup_epochs)
    cosine_epochs = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, float(epoch_index - warmup_epochs + 1) / float(cosine_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def write_history(history: list[dict[str, Any]], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "history.json"
    csv_path = output_dir / "history.csv"
    json_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    if not history:
        return
    keys = sorted({key for row in history for key in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def serializable_args(args: Any) -> dict[str, Any]:
    output = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            output[key] = str(value)
        else:
            output[key] = value
    return output


def load_checkpoint_file(path: str | Path, map_location: torch.device | str) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)
