"""Evaluate detector consistency of rainy, classical, and UDARNet images.
Clean-frame YOLO detections are pseudo-reference detections, not human labels.
"""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from models.udar.network import UDARNet
from src.preprocessing.dataset_loader import get_image_pairs
from src.training.opencv_restoration import create_rain_mask, create_rain_mask_v2

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "udar_yolo_evaluation"
CHECKPOINT = ROOT / "outputs" / "training" / "udar_latest.pt"
YOLO_WEIGHTS = ROOT / "yolo11n.pt"
SPLITS = ("test_a", "test_b")
YOLO_DEVICE = "cpu"
YOLO_SIZE = 640
CONFIDENCE = 0.25
YOLO_IOU = 0.70
MATCH_IOU = 0.50
UDAR_SIZE = 256


def torch_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / (aa + bb - inter + 1e-8)


def match_metrics(reference, predictions):
    candidates = []
    for i, a in enumerate(reference):
        for j, b in enumerate(predictions):
            if a["cls"] == b["cls"]:
                overlap = box_iou(a["box"], b["box"])
                if overlap >= MATCH_IOU:
                    candidates.append((overlap, i, j))
    candidates.sort(reverse=True)
    used_ref, used_pred, overlaps = set(), set(), []
    for overlap, i, j in candidates:
        if i not in used_ref and j not in used_pred:
            used_ref.add(i)
            used_pred.add(j)
            overlaps.append(overlap)

    matched = len(overlaps)
    precision = matched / max(len(predictions), 1)
    recall = matched / max(len(reference), 1)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {
        "reference_detections": len(reference),
        "predicted_detections": len(predictions),
        "matched_detections": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": float(np.mean(overlaps)) if overlaps else 0.0,
        "mean_confidence": float(np.mean([d["conf"] for d in predictions]))
        if predictions else 0.0,
    }


def micro_summary(frame):
    rows = []
    for name, group in frame.groupby("method"):
        ref = int(group.reference_detections.sum())
        pred = int(group.predicted_detections.sum())
        matched = int(group.matched_detections.sum())
        precision = matched / pred if pred else 0.0
        recall = matched / ref if ref else 0.0
        rows.append({
            "method": name,
            "images": int(group.image_id.nunique()),
            "reference_detections": ref,
            "predicted_detections": pred,
            "matched_detections": matched,
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": 2*precision*recall/(precision+recall+1e-8),
            "mean_image_f1": group.f1.mean(),
        })
    return pd.DataFrame(rows).round(4)


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"UDAR checkpoint missing: {CHECKPOINT}")
    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(
            f"YOLO weights missing: {YOLO_WEIGHTS}. Obtain YOLO11n weights separately."
        )

    device = torch_device()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = UDARNet(width=int(checkpoint.get("width", 32)))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    detector = YOLO(str(YOLO_WEIGHTS))
    OUT.mkdir(parents=True, exist_ok=True)

    def detect(source):
        result = detector.predict(
            source=source, imgsz=YOLO_SIZE, conf=CONFIDENCE,
            iou=YOLO_IOU, device=YOLO_DEVICE, verbose=False
        )[0]
        items = []
        if result.boxes is not None:
            for box in result.boxes:
                items.append({
                    "cls": int(box.cls[0].item()),
                    "conf": float(box.conf[0].item()),
                    "box": box.xyxy[0].cpu().numpy(),
                })
        return items

    def restore_udar(bgr):
        h, w = bgr.shape[:2]
        small = cv2.resize(
            bgr, (UDAR_SIZE, UDAR_SIZE), interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb.copy()).permute(2,0,1).float()
        tensor = (tensor / 255.0).unsqueeze(0).to(device)
        with torch.inference_mode():
            pred, _ = model(tensor)
        pred = pred.clamp(0,1)[0].permute(1,2,0).cpu().numpy()
        pred = cv2.cvtColor(
            np.uint8(np.clip(pred*255,0,255)), cv2.COLOR_RGB2BGR
        )
        return cv2.resize(pred, (w,h), interpolation=cv2.INTER_LINEAR)

    rows = []
    for split in SPLITS:
        pairs = get_image_pairs(split)
        for index, pair in enumerate(pairs, 1):
            rainy = cv2.imread(str(pair["rain"]))
            clean = cv2.imread(str(pair["clean"]))
            if rainy is None or clean is None or rainy.shape != clean.shape:
                print("Skipping invalid pair:", split, pair["id"])
                continue

            mask1 = create_rain_mask(rainy)
            mask2 = create_rain_mask_v2(rainy)
            variants = {
                "V1_Telea": cv2.inpaint(rainy, mask1, 3, cv2.INPAINT_TELEA),
                "V1_NS": cv2.inpaint(rainy, mask1, 3, cv2.INPAINT_NS),
                "V2_Telea": cv2.inpaint(rainy, mask2, 3, cv2.INPAINT_TELEA),
                "V2_NS": cv2.inpaint(rainy, mask2, 3, cv2.INPAINT_NS),
                "UDARNet": restore_udar(rainy),
            }
            reference = detect(str(pair["clean"]))
            candidates = {"Rainy_Baseline": detect(rainy)}
            for name, image in variants.items():
                candidates[name] = detect(image)

            for name, detections in candidates.items():
                rows.append({
                    "split": split,
                    "image_id": pair["id"],
                    "method": name,
                    **match_metrics(reference, detections),
                })
            if index % 10 == 0 or index == len(pairs):
                print(f"{split}: {index}/{len(pairs)}", flush=True)

    if not rows:
        raise RuntimeError("No valid test pairs were evaluated.")
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "all_test_detections.csv", index=False)
    micro_summary(frame).to_csv(OUT / "all_test_summary.csv", index=False)
    split_tables = []
    for split, group in frame.groupby("split"):
        table = micro_summary(group)
        table.insert(0, "split", split)
        split_tables.append(table)
    pd.concat(split_tables, ignore_index=True).to_csv(
        OUT / "split_method_comparison.csv", index=False
    )
    print(micro_summary(frame).to_string(index=False))
    print("Saved detector-consistency evaluation to:", OUT)


if __name__ == "__main__":
    main()
