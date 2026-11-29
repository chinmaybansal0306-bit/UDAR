"""Train UDARNet on paired rainy/clean images. Run from project root."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from models.udar.network import UDARNet
from src.preprocessing.dataset_loader import get_image_pairs

ROOT = Path(__file__).resolve().parents[2]


class PairedRainDataset(Dataset):
    def __init__(self, split="train", size=256):
        self.pairs = get_image_pairs(split)
        self.size = size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        rainy = cv2.imread(str(pair["rain"]))
        clean = cv2.imread(str(pair["clean"]))
        if rainy is None or clean is None:
            raise RuntimeError(f"Unreadable pair: {pair['id']}")
        if rainy.shape[:2] != clean.shape[:2]:
            raise RuntimeError(f"Size mismatch: {pair['id']}")
        rainy = cv2.cvtColor(
            cv2.resize(rainy, (self.size, self.size)), cv2.COLOR_BGR2RGB
        )
        clean = cv2.cvtColor(
            cv2.resize(clean, (self.size, self.size)), cv2.COLOR_BGR2RGB
        )
        x = torch.from_numpy(rainy.copy()).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(clean.copy()).permute(2, 0, 1).float() / 255.0
        return x, y


def choose_device(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-train", type=int, default=0)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = choose_device(args.device)
    print("Training device:", device)

    dataset = PairedRainDataset("train", args.size)
    if args.max_train:
        dataset.pairs = dataset.pairs[:args.max_train]
    if not len(dataset):
        raise RuntimeError("No training pairs found.")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type in ("cuda", "xpu"))
    )
    model = UDARNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    output = ROOT / "outputs" / "training"
    output.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred, logvar = model(x)
            error = torch.abs(pred - y).mean(1, keepdim=True)
            loss = (torch.exp(-logvar) * error + logvar).mean()
            loss = loss + 0.1 * nn.functional.l1_loss(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)

        average = running / len(dataset)
        history.append({"epoch": epoch, "loss": average})
        print(f"Epoch {epoch:03d}/{args.epochs} loss={average:.5f}", flush=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "width": 32,
            "loss": average,
            "config": vars(args),
        }, output / "udar_latest.pt")
        (output / "training_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )

    print("Training complete:", output / "udar_latest.pt")


if __name__ == "__main__":
    main()
