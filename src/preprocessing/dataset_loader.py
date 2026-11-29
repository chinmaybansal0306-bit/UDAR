"""Load rainy/clean pairs from the Qian Raindrop dataset."""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "raindrop"
SPLITS = ["train", "test_a", "test_b"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def get_image_pairs(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")

    split_path = ROOT / split
    rain_dir = split_path / "data"
    clean_dir = split_path / "gt"

    if not rain_dir.exists() or not clean_dir.exists():
        raise FileNotFoundError(
            f"Missing folders for {split}. Expected {rain_dir} and {clean_dir}"
        )

    rain_files = {
        p.stem.replace("_rain", ""): p
        for p in rain_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    clean_files = {
        p.stem.replace("_clean", ""): p
        for p in clean_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    common = sorted(set(rain_files) & set(clean_files))
    missing_clean = sorted(set(rain_files) - set(clean_files))
    missing_rain = sorted(set(clean_files) - set(rain_files))

    pairs = []
    for key in common:
        rain_path = rain_files[key]
        clean_path = clean_files[key]
        with Image.open(rain_path) as rain_img:
            rain_size = rain_img.size
        with Image.open(clean_path) as clean_img:
            clean_size = clean_img.size
        pairs.append({
            "id": key,
            "rain": rain_path,
            "clean": clean_path,
            "rain_size": rain_size,
            "clean_size": clean_size,
            "aligned_size": rain_size == clean_size,
        })

    print(f"\n{split.upper()}")
    print("Matched pairs:", len(pairs))
    print("Missing clean:", len(missing_clean))
    print("Missing rainy:", len(missing_rain))
    print("Dimension mismatches:", sum(not p["aligned_size"] for p in pairs))
    return pairs
