"""Evaluate UDARNet with paired PSNR/SSIM on Test A and Test B."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from models.udar.network import UDARNet
from src.preprocessing.dataset_loader import get_image_pairs

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "outputs" / "training" / "udar_latest.pt"
OUT = ROOT / "outputs" / "evaluation" / "udar"
IMAGE_SIZE = 256
SPLITS = ("test_a", "test_b")


def choose_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prep(image):
    resized = cv2.resize(
        image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA
    )
    tensor = torch.from_numpy(resized.copy()).permute(2, 0, 1).float()
    return tensor.div(255.0).unsqueeze(0), resized.astype(np.float32) / 255.0


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Checkpoint missing: {CHECKPOINT}. Train UDARNet first."
        )
    device = choose_device()
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = UDARNet(width=int(ckpt.get("width", 32)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    records = []

    for split in SPLITS:
        pairs = get_image_pairs(split)
        for index, pair in enumerate(pairs, 1):
            rainy_orig = read_rgb(pair["rain"])
            clean_orig = read_rgb(pair["clean"])
            if rainy_orig.shape[:2] != clean_orig.shape[:2]:
                print("Skipping dimension mismatch:", split, pair["id"])
                continue
            x, rainy = prep(rainy_orig)
            _, clean = prep(clean_orig)
            with torch.inference_mode():
                restored_t, logvar_t = model(x.to(device))
            restored = restored_t.squeeze(0).cpu().permute(1, 2, 0).numpy()
            logvar = logvar_t.squeeze().cpu().numpy()
            rain_psnr = peak_signal_noise_ratio(clean, rainy, data_range=1.0)
            udar_psnr = peak_signal_noise_ratio(clean, restored, data_range=1.0)
            rain_ssim = structural_similarity(
                clean, rainy, channel_axis=2, data_range=1.0
            )
            udar_ssim = structural_similarity(
                clean, restored, channel_axis=2, data_range=1.0
            )
            records.append({
                "split": split,
                "image_id": pair["id"],
                "rainy_psnr": rain_psnr,
                "udar_psnr": udar_psnr,
                "psnr_change": udar_psnr - rain_psnr,
                "rainy_ssim": rain_ssim,
                "udar_ssim": udar_ssim,
                "ssim_change": udar_ssim - rain_ssim,
                "mean_predicted_laplace_scale": float(np.exp(logvar).mean()),
            })
            if index % 25 == 0 or index == len(pairs):
                print(f"{split}: {index}/{len(pairs)}", flush=True)

    if not records:
        raise RuntimeError("No paired images evaluated.")
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "udar_test_metrics.csv", index=False)
    summary = frame.groupby("split").agg(
        images=("image_id", "count"),
        rainy_psnr_mean=("rainy_psnr", "mean"),
        udar_psnr_mean=("udar_psnr", "mean"),
        psnr_change_mean=("psnr_change", "mean"),
        rainy_ssim_mean=("rainy_ssim", "mean"),
        udar_ssim_mean=("udar_ssim", "mean"),
        ssim_change_mean=("ssim_change", "mean"),
        mean_predicted_laplace_scale=("mean_predicted_laplace_scale", "mean"),
    ).round(4)
    summary.to_csv(OUT / "udar_test_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
