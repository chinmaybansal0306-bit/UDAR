# UDAR: Uncertainty-Aware Degradation Analysis and Restoration

**UCS532 · Problem P04**  
**Team:** Shikha Khurana (1024031081), Chinmay Bansal (1024031022)

## Problem
Raindrops on a camera lens can refract, blur, and occlude scene content. This project explores paired-image restoration and assesses whether restoration baselines preserve detections produced on the corresponding clean images.

## Dataset and splits
The paired Raindrop dataset is expected at:
`data/raw/raindrop/{train,test_a,test_b}/{data,gt}/`.

The checked dataset loader reported:
- Train: 861 paired images
- Test A: 58 paired images
- Test B: 249 paired images
- Total: 1,168 matched pairs; zero missing rainy/clean counterparts and zero dimension mismatches.

Dataset files are **not included** in this repository. Obtain the dataset from its original source and comply with its licence and terms.

## Implemented methods
- Classical heuristic rain masks (V1/V2) with OpenCV Telea and Navier–Stokes inpainting.
- UDARNet: compact U-Net with RGB restoration and pixelwise log-variance heads.
- FastAPI backend and React/Vite frontend.
- Paired PSNR/SSIM evaluation and YOLO-derived detector-consistency evaluation.

## Recorded experimental results

### UDARNet pixel metrics

| Split | N | Rain PSNR | UDAR PSNR | Δ PSNR | Rain SSIM | UDAR SSIM | Δ SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Test A | 58 | 24.3032 | 25.1905 | +0.8873 dB | 0.8468 | 0.8312 | -0.0157 |
| Test B | 249 | 23.5076 | 23.8224 | +0.3148 dB | 0.8262 | 0.8081 | -0.0181 |

PSNR improved modestly while SSIM decreased on both splits. This is mixed evidence, not an unqualified restoration gain. Visual checks showed residual droplets and blur; 128×128 inference suppressed some droplets but lost detail after upscaling.

### Classical detector consistency (307 paired images)

| Method | Micro-F1 |
|---|---:|
| Rainy baseline | 0.7409 |
| V1 + Telea | 0.6142 |
| V2 + Navier–Stokes | 0.6010 |
| V2 + Telea | 0.5919 |
| V1 + Navier–Stokes | 0.5878 |

The clean-frame YOLO detections are pseudo-reference labels, **not human annotations** and not absolute mAP. The rainy baseline scored higher than all tested classical inpainting variants. The supplied results do not contain a UDARNet detector-consistency row; no UDARNet detector score is claimed.

## Training configuration
Recorded UDARNet run: 10 epochs, batch size 2, 128×128 resize, learning rate 0.0001, AdamW, automatic device selection, 861 training pairs. The working environment was Windows with Intel Arc GPU through PyTorch XPU (torch 2.15.0+xpu). Exact wall-clock runtime was not recorded.

## Setup
Install dependencies from requirements.txt. Install a platform-appropriate PyTorch build separately; Intel Arc users need a compatible PyTorch XPU build.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

Place the separately obtained dataset in the folder layout above. Place the trained checkpoint at `outputs/training/udar_latest.pt` to run the trained model. YOLO consistency evaluation additionally requires YOLO11n weights, obtained separately.

## Reproduction entry point
Run from the repository root:

```bash
bash run_all.sh
```

The script runs the dataset integrity gate, retrains UDARNet with the recorded 10-epoch configuration, computes paired PSNR/SSIM, and runs detector-consistency evaluation. It writes a combined execution log to `outputs/logs/run_all.log` and result tables under `outputs/`. The script requires the dataset in the specified folder layout; Ultralytics downloads `yolo11n.pt` if it is not already present. Re-running can produce small numerical differences due to hardware and library versions. A fresh-clone run was not performed as part of this submission, so fresh-clone reproducibility is not claimed.

Recorded training command:

```bash
python -m src.training.train_udar --epochs 10 --batch-size 2 --size 128 --lr 0.0001 --device auto
```

The paired PSNR/SSIM evaluator uses 256×256 resized test images, matching the recorded evaluation script. The browser demo uses the 128×128 inference path to reproduce the stronger droplet-suppression behavior observed in the visual check; that setting also produces visible blur and should not be confused with the 256×256 reported pixel-metric evaluation.

## Changes from the proposal
The final implementation is narrower than the proposal. The Raindrop paired dataset, classical V1/V2 baselines, compact UDARNet, PSNR/SSIM, and YOLO-derived consistency results were completed. The planned Raindrop Clarity day/night severity grid, severity transplantation, full Attentive GAN reproduction, multi-detector controls, hallucination-rate analysis, full UDARNet component ablation, and latency/cost study were not completed.

## Failure analysis and limitations
- Residual droplets remain; stronger suppression at 128×128 comes with blur and detail loss.
- PSNR and SSIM move in different directions.
- Classical inpainting variants reduced detector consistency against the rainy baseline.
- YOLO clean-frame detections are an imperfect proxy and not human ground truth.
- Dimension matching does not prove exact pixel alignment.
- Full UDARNet component ablation and complete proposal-scale experiments remain future work.

## Credits
- Qian et al., *Attentive Generative Adversarial Network for Raindrop Removal from a Single Image*, CVPR 2018 (problem/dataset context).
- OpenCV inpainting implementations (Telea and Navier–Stokes).
- Ultralytics YOLO11n pretrained COCO detector (detector-derived reference).
- PyTorch, OpenCV, NumPy, scikit-image, FastAPI, React, and Vite.

## AI assistance declaration
Generative AI was used to assist with code debugging and drafting documentation/report/presentation material. The team is responsible for validating, understanding, and explaining all submitted code and results. Amend this declaration if it does not accurately represent the team's use.
