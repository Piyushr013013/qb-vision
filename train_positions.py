"""Extract & train Model A (15-class specialized positions) and Model B (5-class merged defense/oline/qb/ref/skill)."""
import shutil
import zipfile
from pathlib import Path
from ultralytics import YOLO

DL = Path(r"C:\Users\User\Downloads")
ROOT = Path(r"C:\Users\User\.gemini\antigravity\scratch\qb-vision")
DATA = ROOT / "data"

Z12 = DL / "Football Players.v12i.yolov11.zip"
Z9 = DL / "Football Presnap Tracker.v9i.yolov11.zip"
Z15 = DL / "Football Players.v15i.yolov11.zip"

# Unified 5-class mapping: 0=defense, 1=oline, 2=qb, 3=ref, 4=skill
# v12 names: ['C', 'DB', 'DE', 'DT', 'FB', 'LB', 'OG', 'OT', 'QB', 'RB', 'REF', 'S', 'TE', 'WING', 'WR']
MAP_12 = {0: 1, 1: 0, 2: 0, 3: 0, 4: 4, 5: 0, 6: 1, 7: 1, 8: 2, 9: 4, 10: 3, 11: 0, 12: 4, 13: 4, 14: 4}
# v9 names: ['defense', 'oline', 'qb', 'ref', 'skill']
MAP_9 = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
# v15 names: ['C', 'DB', 'LB', 'QB', 'SKILL']
MAP_15 = {0: 1, 1: 0, 2: 0, 3: 2, 4: 4}


def extract_if_needed(zp: Path, dst: Path):
    if (dst / "train" / "images").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zp.name}...", flush=True)
    with zipfile.ZipFile(zp) as z:
        z.extractall(dst)


def build_merged_5class(d12: Path, d9: Path, d15: Path, out: Path):
    for sp in ("train", "valid"):
        (out / sp / "images").mkdir(parents=True, exist_ok=True)
        (out / sp / "labels").mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "valid": 0}
    for prefix, src, cmap in [("v9", d9, MAP_9), ("v12", d12, MAP_12), ("v15", d15, MAP_15)]:
        for sp in ("train", "valid"):
            ldir = src / sp / "labels"
            idir = src / sp / "images"
            if not ldir.exists():
                continue
            for lp in ldir.glob("*.txt"):
                ip = idir / (lp.stem + ".jpg")
                if not ip.exists():
                    ip = idir / (lp.stem + ".png")
                if not ip.exists():
                    continue
                new_lines = []
                for line in lp.read_text().strip().splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    c = int(parts[0])
                    if c in cmap:
                        new_lines.append(f"{cmap[c]} " + " ".join(parts[1:]))
                if not new_lines:
                    continue
                shutil.copy2(ip, out / sp / "images" / f"{prefix}_{ip.name}")
                (out / sp / "labels" / f"{prefix}_{lp.name}").write_text("\n".join(new_lines) + "\n")
                counts[sp] += 1

    yaml_p = out / "data.yaml"
    yaml_p.write_text(
        f"path: {out.as_posix()}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"nc: 5\n"
        f"names: [defense, oline, qb, ref, skill]\n"
    )
    print(f"Merged 5-class dataset ready: train={counts['train']}, valid={counts['valid']}", flush=True)
    return yaml_p


if __name__ == "__main__":
    d12, d9, d15 = DATA / "pos_15class", DATA / "presnap_5class", DATA / "pos_v15"
    extract_if_needed(Z12, d12)
    extract_if_needed(Z9, d9)
    extract_if_needed(Z15, d15)

    # Fix data_abs.yaml for 15-class specialized model
    y15 = d12 / "data_abs.yaml"
    y15.write_text(
        f"path: {d12.as_posix()}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"nc: 15\n"
        f"names: [C, DB, DE, DT, FB, LB, OG, OT, QB, RB, REF, S, TE, WING, WR]\n"
    )

    # Build merged 5-class dataset (~7,080 train / 625 val)
    y5 = build_merged_5class(d12, d9, d15, DATA / "merged_5class")

    print("\n=== TRAINING MODEL A: 15-CLASS SPECIALIZED POSITIONS ===", flush=True)
    m15 = YOLO("yolo11s.pt")
    m15.train(
        data=str(y15),
        epochs=25,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        project=str(ROOT / "runs"),
        name="yolo11s_15class_pos",
        exist_ok=True,
        amp=True,
        patience=8,
    )
    b15 = ROOT / "runs" / "yolo11s_15class_pos" / "weights" / "best.pt"
    if b15.exists():
        shutil.copy2(b15, ROOT / "models" / "football_yolo11s_15class.pt")
        print("SAVED_15CLASS:", ROOT / "models" / "football_yolo11s_15class.pt", flush=True)

    print("\n=== TRAINING MODEL B: 5-CLASS MERGED (defense/oline/qb/ref/skill) ===", flush=True)
    m5 = YOLO("yolo11s.pt")
    m5.train(
        data=str(y5),
        epochs=25,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        project=str(ROOT / "runs"),
        name="yolo11s_5class_merged",
        exist_ok=True,
        amp=True,
        patience=8,
    )
    b5 = ROOT / "runs" / "yolo11s_5class_merged" / "weights" / "best.pt"
    if b5.exists():
        shutil.copy2(b5, ROOT / "models" / "football_yolo11s_5class.pt")
        print("SAVED_5CLASS:", ROOT / "models" / "football_yolo11s_5class.pt", flush=True)
