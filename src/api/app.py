"""UDAR API: UDARNet inference and classical restoration baselines."""
from pathlib import Path
import base64
import sys

import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.udar.network import UDARNet
from src.training.opencv_restoration import create_rain_mask, create_rain_mask_v2

CHECKPOINT = ROOT / "outputs" / "training" / "udar_latest.pt"
app = FastAPI(title="UDAR Restoration API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def choose_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = choose_device()
MODEL = None


def load_udar_model():
    global MODEL
    if not CHECKPOINT.exists():
        raise RuntimeError(f"UDARNet checkpoint not found: {CHECKPOINT}")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = UDARNet(width=int(checkpoint.get("width", 32)))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    MODEL = model
    print("UDARNet loaded:", CHECKPOINT, "| epoch:", checkpoint.get("epoch"), "| device:", DEVICE)


@app.on_event("startup")
def startup():
    try:
        load_udar_model()
    except Exception as error:
        print("UDARNet loading failed:", error)


def image_to_base64(image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Could not encode output image")
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def run_udar(image):
    if MODEL is None:
        raise RuntimeError("UDARNet is not loaded. Check the backend terminal.")

    original_height, original_width = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Match the recorded 128x128 training resize used by this checkpoint.
    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(small.copy()).permute(2, 0, 1).float()
    tensor = (tensor / 255.0).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        restored, log_var = MODEL(tensor)

    restored = restored.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    uncertainty = torch.exp(
        log_var.squeeze(0).squeeze(0)
    ).clamp(0, 1).cpu().numpy()

    restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
    restored = cv2.resize(
        restored, (original_width, original_height),
        interpolation=cv2.INTER_CUBIC
    )
    restored = cv2.cvtColor(restored, cv2.COLOR_RGB2BGR)

    uncertainty = cv2.resize(
        uncertainty, (original_width, original_height),
        interpolation=cv2.INTER_LINEAR
    )
    uncertainty = np.clip(uncertainty * 255, 0, 255).astype(np.uint8)
    uncertainty = cv2.applyColorMap(uncertainty, cv2.COLORMAP_INFERNO)
    return restored, uncertainty


def run_classical(image, method):
    mask = create_rain_mask(image) if method.startswith("v1") else create_rain_mask_v2(image)
    algorithm = cv2.INPAINT_NS if method.endswith("ns") else cv2.INPAINT_TELEA
    return cv2.inpaint(image, mask, 3, algorithm), None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "project": "UDAR",
        "device": str(DEVICE),
        "udar_loaded": MODEL is not None,
        "checkpoint_exists": CHECKPOINT.exists(),
    }


@app.post("/restore")
async def restore(
    file: UploadFile = File(...),
    method: str = Form("udar"),
    run_detection: bool = Form(False),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty upload")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Invalid image file")

    try:
        if method == "udar":
            restored, uncertainty = run_udar(image)
        elif method in ("v1_telea", "v1_ns", "v2_telea", "v2_ns"):
            restored, uncertainty = run_classical(image, method)
        else:
            raise HTTPException(400, f"Unknown restoration method: {method}")

        return {
            "restored": "data:image/png;base64," + image_to_base64(restored),
            "uncertainty": (
                "data:image/png;base64," + image_to_base64(uncertainty)
                if uncertainty is not None else None
            ),
            "method": method,
            "device": str(DEVICE),
            "detection": None,
        }
    except HTTPException:
        raise
    except Exception as error:
        print("Restoration error:", repr(error))
        raise HTTPException(500, str(error))
