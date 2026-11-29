"""Check exact rainy/clean file pairing and dimensions."""
from src.preprocessing.dataset_loader import get_image_pairs

EXPECTED = {"train": 861, "test_a": 58, "test_b": 249}


def main():
    total = 0
    for split, expected in EXPECTED.items():
        pairs = get_image_pairs(split)
        mismatches = [p["id"] for p in pairs if not p["aligned_size"]]
        if len(pairs) != expected:
            raise SystemExit(
                f"{split}: expected {expected} pairs; found {len(pairs)}"
            )
        if mismatches:
            raise SystemExit(f"{split}: dimension mismatches: {mismatches[:10]}")
        total += len(pairs)
    print(f"Dataset integrity check passed: {total} matched pairs.")


if __name__ == "__main__":
    main()
