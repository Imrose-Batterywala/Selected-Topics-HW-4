from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from restoration.data import (
    PairedRestorationDataset,
    list_image_files,
    make_train_val_split,
)
from restoration.metrics import psnr
from restoration.model import PromptRestorationNet, build_model
from restoration.utils import (
    amp_is_enabled,
    cosine_warmup_factor,
    count_parameters,
    make_grad_scaler,
    load_checkpoint_file,
    serializable_args,
    set_seed,
    write_history,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an HW4 image restoration model.")
    parser.add_argument("--data-root", type=Path, default=Path("hw4_realse_dataset"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--model-size", choices=["tiny", "small", "base"], default="base")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--crop-size", type=int, default=192)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=["l1", "charbonnier", "charbonnier_grad_fft"], default="charbonnier_grad_fft")
    parser.add_argument("--charbonnier-eps", type=float, default=1e-3)
    parser.add_argument("--gradient-weight", type=float, default=0.01)
    parser.add_argument("--fft-weight", type=float, default=0.001)
    parser.add_argument("--rain-weight", type=float, default=1.25)
    parser.add_argument("--snow-weight", type=float, default=1.0)
    parser.add_argument("--no-balanced-loss", action="store_true")
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    return parser.parse_args()


def reduce_per_sample(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1).mean(dim=1)


def charbonnier_per_sample(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return reduce_per_sample(torch.sqrt((pred - target) ** 2 + eps * eps))


def gradient_l1_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return reduce_per_sample(torch.abs(pred_dx - target_dx)) + reduce_per_sample(
        torch.abs(pred_dy - target_dy)
    )


def fft_l1_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_fft = torch.fft.rfft2(pred.float(), norm="ortho")
    target_fft = torch.fft.rfft2(target.float(), norm="ortho")
    return reduce_per_sample(torch.abs(pred_fft - target_fft))


def restoration_loss_per_sample(
    pred: torch.Tensor,
    target: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    if args.loss == "l1":
        return reduce_per_sample(torch.abs(pred - target))

    base = charbonnier_per_sample(pred, target, args.charbonnier_eps)
    if args.loss == "charbonnier":
        return base

    grad = gradient_l1_per_sample(pred, target)
    freq = fft_l1_per_sample(pred, target)
    return base + args.gradient_weight * grad + args.fft_weight * freq


def weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    degradation: list[str],
    args: argparse.Namespace,
) -> torch.Tensor:
    losses = restoration_loss_per_sample(pred, target, args)
    if args.no_balanced_loss:
        return losses.mean()
    weights = [
        args.rain_weight if item == "rain" else args.snow_weight
        for item in degradation
    ]
    weight_tensor = torch.tensor(weights, dtype=losses.dtype, device=losses.device)
    return (losses * weight_tensor).mean()


def build_loaders(args: argparse.Namespace, device: torch.device) -> tuple[DataLoader, DataLoader]:
    degraded_dir = args.data_root / "train" / "degraded"
    clean_dir = args.data_root / "train" / "clean"
    files = list_image_files(degraded_dir)
    train_files, val_files = make_train_val_split(files, args.val_ratio, args.seed)
    if args.max_train_samples is not None:
        train_files = train_files[: args.max_train_samples]
    if args.max_val_samples is not None:
        val_files = val_files[: args.max_val_samples]

    train_dataset = PairedRestorationDataset(
        degraded_dir,
        clean_dir,
        train_files,
        crop_size=args.crop_size,
        training=True,
    )
    val_dataset = PairedRestorationDataset(
        degraded_dir,
        clean_dir,
        val_files,
        crop_size=None,
        training=False,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )
    print(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")
    return train_loader, val_loader


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float]:
    model.train()
    amp_enabled = amp_is_enabled(device, args.amp)
    loss_total = 0.0
    psnr_total = 0.0
    count = 0

    progress = tqdm(loader, desc=f"train {epoch:03d}", leave=False)
    for batch in progress:
        degraded = batch["degraded"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)
        degradation = list(batch["degradation"])

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            restored = model(degraded)
            loss = weighted_loss(restored, clean, degradation, args)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            batch_psnr = psnr(restored, clean).mean().item()
        batch_size = degraded.size(0)
        loss_total += loss.item() * batch_size
        psnr_total += batch_psnr * batch_size
        count += batch_size
        progress.set_postfix(loss=f"{loss_total / count:.5f}", psnr=f"{psnr_total / count:.2f}")

    return {"train_loss": loss_total / count, "train_psnr": psnr_total / count}


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float]:
    model.eval()
    amp_enabled = amp_is_enabled(device, args.amp)
    all_psnr: list[float] = []
    input_psnr: list[float] = []
    rain_psnr: list[float] = []
    snow_psnr: list[float] = []
    loss_total = 0.0

    progress = tqdm(loader, desc=f"val {epoch:03d}", leave=False)
    for batch in progress:
        degraded = batch["degraded"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)
        degradation = list(batch["degradation"])

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            restored = model(degraded)
            loss = weighted_loss(restored, clean, degradation, args)

        values = psnr(restored, clean).detach().cpu().tolist()
        inputs = psnr(degraded, clean).detach().cpu().tolist()
        all_psnr.extend(values)
        input_psnr.extend(inputs)
        loss_total += loss.item() * degraded.size(0)
        for value, kind in zip(values, degradation):
            if kind == "rain":
                rain_psnr.append(value)
            elif kind == "snow":
                snow_psnr.append(value)
        progress.set_postfix(psnr=f"{sum(all_psnr) / len(all_psnr):.2f}")

    def mean(items: list[float]) -> float:
        return sum(items) / len(items) if items else 0.0

    return {
        "val_loss": loss_total / max(1, len(loader.dataset)),
        "val_psnr": mean(all_psnr),
        "val_input_psnr": mean(input_psnr),
        "val_gain": mean(all_psnr) - mean(input_psnr),
        "val_rain_psnr": mean(rain_psnr),
        "val_snow_psnr": mean(snow_psnr),
    }


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_psnr: float,
    history: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_psnr": best_psnr,
            "history": history,
            "model_config": model.config,
            "args": serializable_args(args),
        },
        path,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"AMP: {amp_is_enabled(device, args.amp)}")

    train_loader, val_loader = build_loaders(args, device)
    resume_checkpoint = None
    if args.resume is not None:
        resume_checkpoint = load_checkpoint_file(args.resume, map_location=device)

    if isinstance(resume_checkpoint, dict) and isinstance(resume_checkpoint.get("model_config"), dict):
        model = PromptRestorationNet(**resume_checkpoint["model_config"]).to(device)
    else:
        model = build_model(args.model_size).to(device)
    print(f"Model: {model.__class__.__name__} ({args.model_size})")
    print(f"Trainable parameters: {count_parameters(model) / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    min_lr_ratio = args.min_lr / args.lr
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: cosine_warmup_factor(
            epoch, args.epochs, args.warmup_epochs, min_lr_ratio
        ),
    )
    scaler = make_grad_scaler(device, amp_is_enabled(device, args.amp))

    start_epoch = 1
    best_psnr = -1.0
    history: list[dict[str, Any]] = []

    if args.resume is not None:
        checkpoint = resume_checkpoint
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_psnr = float(checkpoint.get("best_psnr", best_psnr))
        history = list(checkpoint.get("history", history))
        print(f"Resumed {args.resume} from epoch {start_epoch - 1}; best PSNR {best_psnr:.4f}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, scaler, device, args, epoch)
        scheduler.step()

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **train_metrics,
        }

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_metrics = validate(model, val_loader, device, args, epoch)
            row.update(val_metrics)
            is_best = val_metrics["val_psnr"] > best_psnr
            if is_best:
                best_psnr = val_metrics["val_psnr"]
                save_checkpoint(
                    args.checkpoint_dir / "best.pth",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best_psnr,
                    history + [row],
                    args,
                )
                print(f"Epoch {epoch}: new best PSNR {best_psnr:.4f} dB")

            print(
                "Epoch {epoch:03d} | loss {train_loss:.5f} | train PSNR {train_psnr:.2f} | "
                "val PSNR {val_psnr:.2f} | rain {val_rain_psnr:.2f} | snow {val_snow_psnr:.2f} | "
                "gain {val_gain:.2f} | lr {lr:.2e}".format(**row)
            )
        else:
            print(
                "Epoch {epoch:03d} | loss {train_loss:.5f} | train PSNR {train_psnr:.2f} | lr {lr:.2e}".format(
                    **row
                )
            )

        history.append(row)
        save_checkpoint(
            args.checkpoint_dir / "last.pth",
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_psnr,
            history,
            args,
        )
        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(
                args.checkpoint_dir / f"epoch_{epoch:03d}.pth",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_psnr,
                history,
                args,
            )
        write_history(history, args.checkpoint_dir)

    print(f"Training finished. Best validation PSNR: {best_psnr:.4f} dB")


if __name__ == "__main__":
    main()
