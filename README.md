# QB Vision — PyTorch Player-Attention Transformer & Broadcast AR for NFL Film

A real-time **NFL Quarterback Decision-Support & Broadcast AR** engine built in **~407 lines of Python** using a **4-Head PyTorch Player-Attention Transformer**, **50-Rollout Monte Carlo trajectory simulation**, **Situational Expected EPA**, and a **Frosted-Glass Full-HD Broadcast HUD**.

![QB Vision Flagship Demo](output/ar_58491_000084_HD.webp)

---

## Benchmarks (Held-Out 4-Week Temporal Validation: Weeks 15–18)
Trained on **79,320 mirrored multi-frame NFL plays across 3 seasons (2023–2025)** + official **40-yard dash speeds (`combine_results.csv`)** on a single **NVIDIA RTX 5060 Ti (8 GB)**:

| Model Size | Parameters | 6-Class Coverage Acc (`Cover 0–6`) | Learned Sack/Pressure AUC | Completion ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Small (`d=64, 2L`) | `83K` | `85.2%` | — | `0.717` |
| **Base (`d=128, 3L`)** *(Default)* | **`458K`** | **`86.5%`** | **`0.983`** | **`0.719`** |
| Large (`d=256, 6L`) | `3.4M` | `85.8%` | — | **`0.726`** |
| XL (`d=512, 12L`) | `26.2M` | `58.1%` *(overfits)* | — | `0.674` |

---

## Architecture (4 Compact Files)
- **`qb_vision/model.py`** (62 lines) — 4-Head PyTorch `QBTransformer` (`coverage_head`, `outcome_head`, `epa_head`, `pressure_head`), 22-player token encoder (with 40-yd dash), and situational EPA reward (down, distance, TD, clock/score aggression, tight-coverage INT calibration).
- **`train.py`** (79 lines) — GPU training with strict temporal split, horizontal field mirroring, and multi-frame sampling (`models/qb_transformer.pt`, ~1.8 MB).
- **`run_ar.py`** (265 lines) — 100% PyTorch Transformer inference + 50-rollout Monte Carlo + blitz/free-rusher/disguise/scramble/nobody-open logic + Full-HD `1280×820` Frosted-Glass Broadcast AR + Post-Play `QB GRADE`.
- **`train_cv.py` & `run_video.py`** *(Experimental Raw-Video CV Front-End)* — Custom fine-tuned YOLO11 (`0.863 mAP50` / `90.6% Recall` on on-field players) + ByteTrack + Uniform-Color KMeans/Linear SVM + OL/DL trench snap detection.

---

## Quick Start
```bash
pip install -r requirements.txt

# 1. Render Full-HD Broadcast AR on any Kaggle NFL Player Contact Detection All-22 play
python run_ar.py --data-dir /path/to/nfl-player-contact-detection --game-play 58491_000084

# 2. Simulate any game situation (e.g., 3rd & 7, 45s left, trailing by 4)
python run_ar.py --data-dir /path/to/nfl-player-contact-detection --game-play 58564_000126 --down 3 --ytg 7 --clock 45 --score-diff -4

# 3. Retrain the 4-Head PyTorch QBTransformer on GPU
python train.py --data-dir /path/to/nfl-big-data-bowl-2026-analytics --train-weeks 14 --epochs 18
```

## Roadmap (Roboflow Integration)
To bring the experimental zero-CSV raw-video pipeline (`run_video.py`) up to full tracking-level accuracy:
1. Replace `yolo11n` with a larger **RF-DETR** player/QB/football detector trained on 3,000+ All-22 frames.
2. Swap HSV KMeans for **SigLIP + UMAP + KMeans** team clustering (`roboflow/sports` style).
3. Add a **field-keypoint homography** (`ViewTransformer`) for exact pixel-to-yard projection on panning cameras.
