from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from restoration.data import (
    list_image_files,
    read_rgb_tensor,
    save_chw_png,
    tensor_to_uint8_chw,
)
from restoration.model import PromptRestorationNet, build_model
from restoration.utils import amp_is_enabled, crop_to_hw, load_checkpoint_file, pad_to_multiple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate HW4 pred.npz from degraded test images.")
    parser.add_argument("--test-dir", type=Path, default=Path("hw4_realse_dataset/test/degraded"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pth"))
    parser.add_argument("--output", type=Path, default=Path("pred.npz"))
    parser.add_argument("--save-images-dir", type=Path, default=None)
    parser.add_argument("--model-size", choices=["tiny", "small", "base"], default="base")
    parser.add_argument("--tta", choices=["none", "fast", "full"], default="full")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    return parser.parse_args()


def load_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    checkpoint = load_checkpoint_file(args.checkpoint, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model_config = checkpoint.get("model_config")

    if isinstance(model_config, dict):
        model = PromptRestorationNet(**model_config)
    else:
        model = build_model(args.model_size)

    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    print(f"Loaded checkpoint: {args.checkpoint}")
    if isinstance(checkpoint, dict):
        print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"Best validation PSNR: {checkpoint.get('best_psnr', 'unknown')}")
    return model


def tta_modes(mode: str) -> list[str]:
    if mode == "none":
        return ["identity"]
    if mode == "fast":
        return ["identity", "hflip", "vflip"]
    return ["identity", "hflip", "vflip", "rot90", "rot180", "rot270"]


def apply_transform(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "identity":
        return x
    if mode == "hflip":
        return torch.flip(x, dims=[-1])
    if mode == "vflip":
        return torch.flip(x, dims=[-2])
    if mode == "rot90":
        return torch.rot90(x, k=1, dims=[-2, -1])
    if mode == "rot180":
        return torch.rot90(x, k=2, dims=[-2, -1])
    if mode == "rot270":
        return torch.rot90(x, k=3, dims=[-2, -1])
    raise ValueError(f"Unknown TTA mode: {mode}")


def invert_transform(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode in {"identity", "hflip", "vflip", "rot180"}:
        return apply_transform(x, mode)
    if mode == "rot90":
        return torch.rot90(x, k=3, dims=[-2, -1])
    if mode == "rot270":
        return torch.rot90(x, k=1, dims=[-2, -1])
    raise ValueError(f"Unknown TTA mode: {mode}")


@torch.no_grad()
def restore_tensor(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> torch.Tensor:
    tensor = tensor.unsqueeze(0).to(device)
    tensor, original_hw = pad_to_multiple(tensor, multiple=8)
    amp_enabled = amp_is_enabled(device, args.amp)
    outputs = []

    for mode in tta_modes(args.tta):
        transformed = apply_transform(tensor, mode)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            restored = model(transformed)
        outputs.append(invert_transform(restored, mode).float())

    restored = torch.stack(outputs, dim=0).mean(dim=0)
    restored = crop_to_hw(restored, original_hw)
    return restored.squeeze(0).clamp(0.0, 1.0)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"AMP: {amp_is_enabled(device, args.amp)}")
    print(f"TTA: {args.tta}")

    model = load_model(args, device)
    files = list_image_files(args.test_dir)
    if args.max_images is not None:
        files = files[: args.max_images]
    if not files:
        raise ValueError(f"No test images found in {args.test_dir}")

    predictions: dict[str, np.ndarray] = {}
    for image_path in tqdm(files, desc="restore"):
        degraded = read_rgb_tensor(image_path)
        restored = restore_tensor(model, degraded, device, args)
        chw = tensor_to_uint8_chw(restored)
        predictions[image_path.name] = chw
        if args.save_images_dir is not None:
            save_chw_png(chw, args.save_images_dir / image_path.name)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **predictions)
    print(f"Saved {len(predictions)} restored images to {args.output}")
    print("Submission arrays are uint8 with shape (3, H, W).")


if __name__ == "__main__":
    main()
