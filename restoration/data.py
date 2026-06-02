from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def natural_key(path: str | Path) -> tuple:
    name = Path(path).name
    parts = re.split(r"(\d+)", name)
    key = []
    for part in parts:
        key.append(int(part) if part.isdigit() else part)
    return tuple(key)


def list_image_files(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES],
        key=natural_key,
    )


def clean_name_for(degraded_name: str | Path) -> str:
    stem = Path(degraded_name).stem
    if stem.startswith("rain-"):
        return f"rain_clean-{stem.split('-', 1)[1]}.png"
    if stem.startswith("snow-"):
        return f"snow_clean-{stem.split('-', 1)[1]}.png"
    raise ValueError(f"Cannot infer clean filename for {degraded_name!s}")


def degradation_type(filename: str | Path) -> str:
    name = Path(filename).name
    if name.startswith("rain-"):
        return "rain"
    if name.startswith("snow-"):
        return "snow"
    return "unknown"


def read_rgb_tensor(path: str | Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def tensor_to_uint8_chw(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().float().clamp(0.0, 1.0).cpu()
    array = tensor.mul(255.0).round().byte().numpy()
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError(f"Expected CHW RGB tensor, got shape {array.shape}")
    return array


def uint8_chw_to_hwc(array: np.ndarray) -> np.ndarray:
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError(f"Expected CHW RGB array, got shape {array.shape}")
    return np.transpose(array, (1, 2, 0))


def save_chw_png(array: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(uint8_chw_to_hwc(array)).save(path)


def make_train_val_split(
    files: Iterable[Path],
    val_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    files_by_type: dict[str, list[Path]] = {}
    for path in files:
        files_by_type.setdefault(degradation_type(path.name), []).append(path)

    rng = random.Random(seed)
    train_files: list[Path] = []
    val_files: list[Path] = []

    for _, group in sorted(files_by_type.items()):
        group = list(group)
        rng.shuffle(group)
        if val_ratio <= 0:
            split = 0
        else:
            split = max(1, int(round(len(group) * val_ratio)))
        val_files.extend(group[:split])
        train_files.extend(group[split:])

    return sorted(train_files, key=natural_key), sorted(val_files, key=natural_key)


class PairedRestorationDataset(Dataset):
    def __init__(
        self,
        degraded_dir: str | Path,
        clean_dir: str | Path,
        files: Iterable[str | Path] | None = None,
        crop_size: int | None = None,
        training: bool = False,
        use_hflip: bool = True,
        use_vflip: bool = True,
        use_rot90: bool = True,
    ) -> None:
        self.degraded_dir = Path(degraded_dir)
        self.clean_dir = Path(clean_dir)
        self.crop_size = crop_size
        self.training = training
        self.use_hflip = use_hflip
        self.use_vflip = use_vflip
        self.use_rot90 = use_rot90

        if files is None:
            self.files = list_image_files(self.degraded_dir)
        else:
            self.files = [Path(p) for p in files]

        if not self.files:
            raise ValueError(f"No images found in {self.degraded_dir}")

        missing = []
        for file_path in self.files:
            clean_path = self.clean_dir / clean_name_for(file_path.name)
            if not clean_path.exists():
                missing.append(clean_path.name)
        if missing:
            preview = ", ".join(missing[:5])
            raise FileNotFoundError(f"Missing {len(missing)} clean targets, e.g. {preview}")

    def __len__(self) -> int:
        return len(self.files)

    def _random_crop_pair(
        self,
        degraded: torch.Tensor,
        clean: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.crop_size is None:
            return degraded, clean

        _, height, width = degraded.shape
        crop = self.crop_size
        if crop > height or crop > width:
            raise ValueError(
                f"crop_size={crop} is larger than image size {(height, width)}"
            )
        if crop == height and crop == width:
            return degraded, clean

        top = random.randint(0, height - crop)
        left = random.randint(0, width - crop)
        degraded = degraded[:, top : top + crop, left : left + crop]
        clean = clean[:, top : top + crop, left : left + crop]
        return degraded, clean

    def _augment_pair(
        self,
        degraded: torch.Tensor,
        clean: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_hflip and random.random() < 0.5:
            degraded = torch.flip(degraded, dims=[2])
            clean = torch.flip(clean, dims=[2])
        if self.use_vflip and random.random() < 0.5:
            degraded = torch.flip(degraded, dims=[1])
            clean = torch.flip(clean, dims=[1])
        if self.use_rot90:
            k = random.randint(0, 3)
            if k:
                degraded = torch.rot90(degraded, k=k, dims=[1, 2])
                clean = torch.rot90(clean, k=k, dims=[1, 2])
        return degraded.contiguous(), clean.contiguous()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        file_path = self.files[index]
        degraded = read_rgb_tensor(self.degraded_dir / file_path.name)
        clean = read_rgb_tensor(self.clean_dir / clean_name_for(file_path.name))

        if self.training:
            degraded, clean = self._random_crop_pair(degraded, clean)
            degraded, clean = self._augment_pair(degraded, clean)

        return {
            "degraded": degraded,
            "clean": clean,
            "filename": file_path.name,
            "degradation": degradation_type(file_path.name),
        }
