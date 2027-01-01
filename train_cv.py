"""Auto-build a custom All-22 Football Player/QB YOLO dataset from Kaggle videos & fine-tune YOLO11 on GPU.

Classes:
  0: player (on-field Offense/Defense player — zero refs, zero crowd, zero sideline!)
  1: qb     (exact Quarterback)
"""
from pathlib import Path
import shutil, cv2, pandas as pd
from ultralytics import YOLO


def build_yolo_dataset(data_dir: Path, out_dir: Path, n_plays: int = 40, frames_per_play: int = 12):
    if (out_dir / "data.yaml").exists():
        print(f"Dataset already exists at {out_dir}")
        return out_dir / "data.yaml"

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(data_dir / "train_player_tracking.csv", usecols=["game_play", "nfl_player_id", "position"]).drop_duplicates(["game_play", "nfl_player_id"])
    qb_pairs = set(zip(tr[tr["position"] == "QB"]["game_play"], tr[tr["position"] == "QB"]["nfl_player_id"]))
    valid_gps = sorted(tr[tr["position"] == "QB"]["game_play"].unique())[:n_plays]

    hl = pd.concat([
        ch[(ch["view"] == "Sideline") & (ch["game_play"].isin(valid_gps))]
        for ch in pd.read_csv(data_dir / "train_baseline_helmets.csv", chunksize=500_000)
    ], ignore_index=True)

    saved = 0
    for idx, gp in enumerate(valid_gps):
        vpath = data_dir / "train" / f"{gp}_Sideline.mp4"
        if not vpath.exists(): continue
        gh = hl[hl["game_play"] == gp]
        fnums = sorted(f for f in gh["frame"].unique() if 295 <= f <= 480)
        if len(fnums) < frames_per_play: continue
        step = max(1, len(fnums) // frames_per_play)
        picks = fnums[::step][:frames_per_play]
        split = "val" if idx >= int(n_plays * 0.85) else "train"

        cap = cv2.VideoCapture(str(vpath))
        vw, vh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        for fn in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn))
            ok, img = cap.read()
            if not ok: continue
            sub = gh[gh["frame"] == fn]
            lines = []
            for _, r in sub.iterrows():
                l, t, w, h = float(r["left"]), float(r["top"]), float(r["width"]), float(r["height"])
                # Expand helmet box to full player body
                x1, y1 = max(0.0, l - 4), max(0.0, t - 2)
                x2, y2 = min(vw, l + w + 4), min(vh, t + h * 2.5)
                cx, cy, bw, bh = ((x1 + x2) / 2) / vw, ((y1 + y2) / 2) / vh, (x2 - x1) / vw, (y2 - y1) / vh
                if bw <= 0 or bh <= 0: continue
                cls = 1 if (gp, int(r["nfl_player_id"])) in qb_pairs else 0
                lines.append(f"{cls} {cx:.5f} {cy:.5f} {bw:.5f} {bh:.5f}")
            if lines:
                stem = f"{gp}_f{int(fn)}"
                cv2.imwrite(str(out_dir / "images" / split / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
                saved += 1
        cap.release()

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(f"path: {out_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n  1: qb\n")
    print(f"Exported {saved} labeled All-22 frames (0: player, 1: qb — zero refs/crowd!) -> {yaml_path}")
    return yaml_path


def main():
    ddir = Path(r"c:\Users\User\Downloads\nfl-player-contact-detection")
    ds_dir = Path("datasets/football_yolo")
    yaml_path = build_yolo_dataset(ddir, ds_dir, n_plays=40, frames_per_play=12)

    model = YOLO("yolo11n.pt")
    model.train(data=str(yaml_path), epochs=12, imgsz=960, batch=16, device=0, project="runs_cv", name="football_yolo11", exist_ok=True, workers=0)
    best_pt = Path("runs_cv/football_yolo11/weights/best.pt")
    Path("models").mkdir(exist_ok=True)
    shutil.copy2(best_pt, "models/football_yolo11.pt")
    print("Saved custom Football YOLO11 weights -> models/football_yolo11.pt")


if __name__ == "__main__":
    main()
