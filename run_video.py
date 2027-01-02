"""QB Vision — Compact Raw MP4 Mode (ZERO CSVs!): Custom YOLO11 + ByteTrack + Uniform-Color SVM + QBTransformer."""
import argparse
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC
from ultralytics import YOLO

from qb_vision.model import COV_CLASSES, QBTransformer
from run_ar import BGR, F_MD, F_SM, F_XS, _brackets, _glass, analyze_step


def _field_y(img):
    h = img.shape[0]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gr = ((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 40)).mean(1)
    wh = ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 185)).mean(1)
    rows = np.where(gr >= 0.35)[0]
    if len(rows) < 20: return int(0.14 * h), int(0.88 * h)
    yt, yb = int(rows[0]), int(rows[-1])
    tw, bw = np.where(wh[yt:min(h, yt + int(0.18 * h))] >= 0.12)[0], np.where(wh[max(0, yb - int(0.18 * h)):yb + 1] >= 0.12)[0]
    return max(int(0.1 * h), yt + (int(tw[-1]) + 4 if len(tw) else 0)), min(int(0.92 * h), (max(0, yb - int(0.18 * h)) + int(bw[0]) - 4) if len(bw) else yb)


def _valid_player(img, b, yt, yb):
    h, w = img.shape[:2]; x1, y1, x2, y2 = [int(v) for v in b]
    if not (yt <= y2 <= yb) or (y2 - y1) >= 0.26 * h: return False
    ft = img[max(0, y2 - 6):min(h, y2 + 10), max(0, x1 - 4):min(w, x2 + 4)]
    tr = img[max(0, y1 + int((y2 - y1) * 0.2)):max(1, y1 + int((y2 - y1) * 0.65)), max(0, x1 + int((x2 - x1) * 0.15)):max(1, x2 - int((x2 - x1) * 0.15))]
    if ft.size == 0 or tr.size == 0: return False
    fh, th = cv2.cvtColor(ft, cv2.COLOR_BGR2HSV), cv2.cvtColor(tr, cv2.COLOR_BGR2HSV)
    on_turf = ((fh[:, :, 0] >= 28) & (fh[:, :, 0] <= 90) & (fh[:, :, 1] >= 35) & (fh[:, :, 2] >= 40)).mean() >= 0.28
    is_ref = (th[:, :, 1] < 45).mean() > 0.72 and (th[:, :, 2] > 180).mean() > 0.18 and (th[:, :, 2] < 75).mean() > 0.18
    return bool(on_turf and not is_ref)


def _hsv(img, b):
    x1, y1, x2, y2 = [int(v) for v in b]; h, w = y2 - y1, x2 - x1
    c = img[max(0, y1 + int(h * 0.25)):max(1, y1 + int(h * 0.65)), max(0, x1 + int(w * 0.2)):max(1, x2 - int(w * 0.2))]
    return cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).mean(0).astype(np.float32) / 255.0 if c.size else np.zeros(3, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--weights", default="models/qb_transformer.pt")
    ap.add_argument("--out-dir", default="output"); ap.add_argument("--start-sec", type=float, default=0.0); ap.add_argument("--duration", type=float, default=6.0)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QBTransformer().to(dev); model.load_state_dict(torch.load(args.weights, map_location=dev, weights_only=False)["state_dict"]); model.eval()
    use_15c = Path("models/football_yolo11s_15class.pt").exists()
    use_3c = Path("models/football_yolo11s_qb_ref.pt").exists()
    use_ref = Path("models/football_yolo11s_ref.pt").exists()
    det = YOLO("models/football_yolo11s_15class.pt" if use_15c else ("models/football_yolo11s_qb_ref.pt" if use_3c else ("models/football_yolo11s_ref.pt" if use_ref else ("models/football_yolo11.pt" if Path("models/football_yolo11.pt").exists() else "yolo11n.pt"))))
    POS15 = {0: "C", 1: "CB", 2: "DE", 3: "DT", 4: "FB", 5: "LB", 6: "OG", 7: "OT", 8: "QB", 9: "RB", 10: "REF", 11: "FS", 12: "TE", 13: "WR", 14: "WR"}
    DEF15 = {1, 2, 3, 5, 11}

    cap = cv2.VideoCapture(args.video)
    fps, vw, vh = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(3)), int(cap.get(4))
    step_f = max(1, int(round(fps / 20.0))); n_f, dt = int(round(args.duration * fps / step_f)), step_f / fps
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(args.start_sec * fps)))

    svm, prev_xy, sm_box, ema_cov, ema_epa, locked, best, frames = None, {}, {}, None, {}, None, None, []
    qb_tid, qb_px, los_x, off_left, snap_i, snap_n, off_t, def_t, qb_votes = None, None, 50.0, True, None, 0, set(), set(), {}

    for idx in range(n_f):
        ok, img = cap.read()
        if not ok: break
        for _ in range(step_f - 1): cap.grab()

        det_cls = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14] if use_15c else ([0, 1] if use_3c else ([0] if use_ref else [0, 1]))
        res = det.track(img, classes=det_cls, conf=0.22 if (use_15c or use_3c or use_ref) else 0.14, imgsz=960, persist=True, verbose=False, device=0 if dev.type == "cuda" else "cpu")[0]
        boxes = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and res.boxes.id is not None) else np.empty((0, 4))
        tids = res.boxes.id.int().cpu().numpy() if (res.boxes is not None and res.boxes.id is not None) else np.empty((0,), int)
        clss = res.boxes.cls.int().cpu().numpy() if (res.boxes is not None and res.boxes.id is not None) else np.empty((0,), int)
        confs = res.boxes.conf.cpu().numpy() if (res.boxes is not None and res.boxes.id is not None) else np.empty((0,), float)
        yt, yb = _field_y(img); keep = [i for i, b in enumerate(boxes) if _valid_player(img, b, yt, yb)]
        boxes, tids, clss, confs = boxes[keep], tids[keep], clss[keep], confs[keep]
        if use_15c and len(boxes):
            # Accumulate positive QB confidence per track ID (never bury QB from early pre-snap RB frames)
            for i in range(len(boxes)):
                t_i = int(tids[i])
                if clss[i] == 8 and confs[i] >= 0.25:
                    qb_votes[t_i] = qb_votes.get(t_i, 0.0) + float(confs[i])
            active_qb = [(t, qb_votes.get(int(t), 0.0)) for t in tids if qb_votes.get(int(t), 0.0) > 0.25]
            if active_qb:
                qb_tid = int(max(active_qb, key=lambda x: x[1])[0])
            # Use detected Center (cls == 0) + OL to set exact pre-snap LOS
            if snap_i is None:
                c_hits = [i for i in range(len(boxes)) if clss[i] in (0, 6, 7)]
                d_hits = [i for i in range(len(boxes)) if clss[i] in DEF15]
                if c_hits and d_hits:
                    ox = float(np.median([(boxes[i][0] + boxes[i][2]) / 2 for i in c_hits]))
                    dx = float(np.median([(boxes[i][0] + boxes[i][2]) / 2 for i in d_hits]))
                    off_left = bool(ox < dx)
                    los_x = 20 + (ox / vw if off_left else 1 - ox / vw) * 60
        # Lock QB pre-snap as the offensive player directly behind the middle LOS bundle (fallback when not using 15-class)
        if not use_15c and svm is None and len(boxes) >= 10:
            cxs, cys, hsvs = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2, np.stack([_hsv(img, b) for b in boxes])
            km = KMeans(2, n_init=10, random_state=42).fit(hsvs)
            c0, c1 = cxs[km.labels_ == 0], cxs[km.labels_ == 1]
            yl = (km.labels_ == (0 if len(c0) >= 3 and len(c1) >= 3 and np.std(c0) < np.std(c1) else 1)).astype(int)
            off_left = bool(np.mean(cxs[yl == 1]) < np.mean(cxs[yl == 0]))
            mx = float((np.mean(cxs[yl == 1]) + np.mean(cxs[yl == 0])) / 2)
            svm = LinearSVC(C=1.0, max_iter=2000).fit(hsvs, yl)
            los_x = 20 + (mx / vw if off_left else 1 - mx / vw) * 60
            # Find the dense middle bundle (OL/DL cluster near LOS)
            bundle = [i for i in range(len(boxes)) if abs(cxs[i] - mx) <= 0.14 * vw]
            by = float(np.median(cys[bundle])) if len(bundle) >= 4 else float(np.median(cys))
            bx = float(np.median(cxs[bundle])) if len(bundle) >= 4 else mx
            # Candidates: offensive players strictly behind the middle bundle
            oi = [i for i in range(len(boxes)) if yl[i] == 1 and ((cxs[i] < bx - 0.015 * vw) if off_left else (cxs[i] > bx + 0.015 * vw))]
            if not oi:
                oi = [i for i in range(len(boxes)) if yl[i] == 1]
            if oi:
                # Score: strongly prefer closest to bundle's vertical center (by), right behind the bundle (not way out wide or deep RB)
                def _qb_score(i):
                    dy = abs(cys[i] - by) / vh
                    dx = abs(cxs[i] - bx) / vw
                    bonus = -0.06 if (use_3c and clss[i] == 1 and confs[i] >= 0.30) else 0.0
                    return 3.5 * dy + abs(dx - 0.06) + bonus
                qi = min(oi, key=_qb_score)
                qb_tid, qb_px = int(tids[qi]), (float(cxs[qi]), float(cys[qi]))

        rows, bmap, vx_map = [], {}, {}
        for b, tid, c_id in zip(boxes, tids, clss):
            tid, c_id = int(tid), int(c_id); sm_box[tid] = 0.55 * b + 0.45 * sm_box.get(tid, b)
            x1, y1, x2, y2 = [int(v) for v in sm_box[tid]]; bmap[tid] = (x1, y1, x2 - x1, y2 - y1)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            fx, fy = 20 + (cx / vw if off_left else 1 - cx / vw) * 60, (1 - cy / vh) * 53.3
            px0, py0 = prev_xy.get(tid, (fx, fy)); vx, vy = (fx - px0) / dt, (fy - py0) / dt; prev_xy[tid] = (fx, fy); vx_map[tid] = vx
            spd, ang = float(np.clip(np.hypot(vx, vy), 0, 10.5)), float((np.rad2deg(np.arctan2(vx, vy)) + 360) % 360) if np.hypot(vx, vy) > 0.3 else 90.0
            if use_15c:
                club = "Offense" if (tid == qb_tid or c_id not in DEF15) else "Defense"
                pos = "QB" if tid == qb_tid else POS15.get(c_id, "WR" if club == "Offense" else "LB")
            else:
                club = "Offense" if (tid == qb_tid or tid in off_t) else ("Defense" if tid in def_t else ("Offense" if (svm and int(svm.predict(_hsv(img, b).reshape(1, -1))[0]) == 1) else "Defense"))
                if svm and tid != qb_tid: (off_t if club == "Offense" else def_t).add(tid)
                pos = "QB" if tid == qb_tid else (("OL" if abs(fx - los_x) <= 3.5 and abs(fy - 26.65) <= 4 and spd < 3 else "WR") if club == "Offense" else ("CB" if abs(fy - 26.65) >= 7.5 or fx > los_x + 6 else "LB"))
            rows.append(dict(nflId=tid, club=club, position=pos, jerseyNumber=(tid % 99) + 1, x=fx, y=fy, s=spd, a=0.0, dir=ang))

        if sum(r["club"] == "Offense" for r in rows) < 3 and len(rows) >= 6:
            mfx = float(np.median([r["x"] for r in rows]))
            for r in rows: r["club"], r["position"] = ("Offense", "WR") if r["x"] <= mfx else ("Defense", "LB")
            qb_r = min((r for r in rows if r["club"] == "Offense"), key=lambda r: r["x"]); qb_r["position"], qb_tid = "QB", qb_r["nflId"]

        fdf = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["nflId", "club", "position", "jerseyNumber", "x", "y", "s", "a", "dir"])
        if snap_i is None and len(rows) >= 8:
            ra = np.deg2rad(fdf["dir"].to_numpy(float)); vxs, vys = fdf["s"].to_numpy(float) * np.sin(ra), fdf["s"].to_numpy(float) * np.cos(ra)
            snap_n = snap_n + 1 if int(((np.hypot(vxs - np.median(vxs), vys - np.median(vys)) >= 2.8) & (np.abs(fdf["x"].to_numpy(float) - los_x) <= 6)).sum()) >= 4 else 0
            if snap_n >= 2: snap_i = idx
        post = snap_i is not None; el = max(0.0, (idx - snap_i) * dt) if post else 0.0
        # Post-snap dropback check (fallback only when not using 15-class)
        if not use_15c and post and el <= 1.2 and len(rows) and qb_tid is not None:
            cur_qb = next((r for r in rows if r["nflId"] == qb_tid), None)
            if cur_qb and (vx_map.get(qb_tid, 0.0) > 1.2 or cur_qb["x"] > los_x - 1.5):
                dropbacks = [r for r in rows if r["club"] == "Offense" and r["nflId"] != qb_tid and r["x"] < los_x - 2.0 and (vx_map.get(r["nflId"], 0.0) < -0.8 or r["x"] < cur_qb["x"] - 1.5)]
                if dropbacks:
                    best_qb = min(dropbacks, key=lambda r: r["x"] + 0.5 * vx_map.get(r["nflId"], 0.0))
                    qb_tid = best_qb["nflId"]
                    fdf.loc[fdf["position"] == "QB", "position"] = "WR"
                    fdf.loc[fdf["nflId"] == qb_tid, "position"] = "QB"
        pk, cp, recs = analyze_step(fdf, los_x, el, model, dev) if len(rows) >= 6 else (dict(qb_id=-1, rusher_id=None, t_left=3.5, sack_p=0.0, level="CLEAN", blitz="", slipped=False, ball_out=False, no_open=""), np.ones(6) / 6, [])
        ema_cov = cp if ema_cov is None else 0.3 * cp + 0.7 * ema_cov; ci = int(np.argmax(ema_cov)); cov = (COV_CLASSES[ci].replace("_", " "), float(ema_cov[ci]))

        if post:
            for r in recs: ema_epa[r["id"]] = r["epa"] = 0.4 * r["epa"] + 0.6 * ema_epa.get(r["id"], r["epa"])
            recs.sort(key=lambda x: x["epa"], reverse=True)
            if recs:
                if locked is None or next((r["epa"] for r in recs if r["id"] == locked), -9) + 0.12 < recs[0]["epa"]: locked = recs[0]["id"]
                else: lr = next(r for r in recs if r["id"] == locked); recs.remove(lr); recs.insert(0, lr)
                if el >= 0.6 and pk["t_left"] > 0.5 and pk["sack_p"] < 0.7:
                    cnd = next((r for r in recs if r["c"] >= 0.5 and r["sep"] >= 1.8), recs[0])
                    if best is None or cnd["epa"] > best[0]: best = (cnd["epa"], el, cnd)

        off_ids = set(fdf[fdf["club"] == "Offense"]["nflId"].astype(int)) if not fdf.empty else set()
        if qb_tid not in bmap and off_ids:
            av = [p for p in off_ids if p in bmap]
            if av: qb_tid = min(av, key=lambda p: np.hypot(bmap[p][0] - qb_px[0], bmap[p][1] - qb_px[1])) if qb_px else av[0]
        for pid, (l, t, w, h) in bmap.items():
            _brackets(img, l, t, l + w, t + h, (60, 70, 255) if (post and pid == pk.get("rusher_id") and pk.get("slipped")) else ((245, 195, 85) if pid in off_ids else (115, 120, 240)), th=2 if pid == qb_tid else 1)

        qb_pt = (bmap[qb_tid][0] + bmap[qb_tid][2] // 2, bmap[qb_tid][1] + bmap[qb_tid][3] // 2) if qb_tid in bmap else None
        if qb_pt: qb_px = (float(qb_pt[0]), float(qb_pt[1])); cv2.circle(img, qb_pt, 20, (255, 205, 80), 2, cv2.LINE_AA)
        top_info = None
        if post:
            for i, r in enumerate(recs):
                if r["id"] not in bmap: continue
                rl, rt, rw, rh = bmap[r["id"]]; cx, cy, sc = rl + rw // 2, rt + rh // 2, BGR[r["status"]]
                if i == 0:
                    if qb_pt: ov = img.copy(); cv2.line(ov, qb_pt, (cx, cy), sc, 6, cv2.LINE_AA); cv2.addWeighted(ov, 0.22, img, 0.78, 0, img); cv2.line(img, qb_pt, (cx, cy), sc, 2, cv2.LINE_AA)
                    cv2.circle(img, (cx, cy), 22, sc, 2, cv2.LINE_AA); top_info = (cx, cy, r, (sc[2], sc[1], sc[0], 255))
                else: cv2.circle(img, (cx, cy), 14, sc, 1, cv2.LINE_AA)

        hh = 100; pil = Image.new("RGBA", (vw, vh + hh), (11, 14, 22, 255)); pil.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA"), (0, hh))
        if top_info:
            cx, cy, r, col = top_info; txt = f"ID #{r['jersey']} {r['pos']} • {r['ttype']} • {int(r['c']*100)}% • EPA {r['epa']:+.2f}"
            pw = min(vw - 28, max(280, len(txt) * 8 + 20)); px, py = max(14, min(vw - pw - 14, cx - pw // 2)), max(hh + 8, cy + hh - 54)
            _glass(pil, (px, py, px + pw, py + 30), 15, (12, 18, 28, 185), (*col[:3], 180)); ImageDraw.Draw(pil).text((px + 14, py + 6), txt, font=F_SM, fill=col)

        _glass(pil, (16, 10, 360, 90), 16, bdr=(110, 210, 255, 120)); d = ImageDraw.Draw(pil); d.text((32, 18), "QB VISION • RAW VIDEO (YOLO + TRANSFORMER)", font=F_XS, fill=(160, 180, 210, 230))
        d.text((32, 36), f"{cov[0]} ({cov[1]*100:.0f}%)", font=F_MD, fill=(115, 225, 255, 255)); d.text((32, 64), f"{len(rows)} Players • T+{el:.1f}s", font=F_XS, fill=(170, 190, 215, 220))
        pc = (115, 225, 255) if (not post or pk["ball_out"]) else ((110, 245, 145) if pk["level"] == "CLEAN" else ((255, 210, 75) if pk["level"] == "CLOSING" else (255, 95, 105)))
        _glass(pil, (376, 10, 730, 90), 16, bdr=(*pc, 130)); d = ImageDraw.Draw(pil)
        d.text((394, 18), "PRE-SNAP • POCKET READY" if not post else ("BALL RELEASED • SACK RISK 0%" if pk["ball_out"] else f"POCKET {el:.1f}s • SACK RISK {pk['sack_p']*100:.0f}%"), font=F_SM, fill=(*pc, 255))
        d.rounded_rectangle((394, 44, 710, 56), 6, fill=(255, 255, 255, 32)); d.rounded_rectangle((394, 44, 394 + max(12, int(316 * np.clip(pk["t_left"] / 3.5, 0, 1))), 56), 6, fill=(*pc, 235))
        d.text((394, 64), pk.get("no_open") or f"Est. Time Left: {pk['t_left']:.1f}s • {pk['level']}", font=F_XS, fill=(195, 210, 225, 225))
        _glass(pil, (746, 10, vw - 16, 90), 16); d = ImageDraw.Draw(pil); d.text((764, 16), "BEST TARGETS (CATCH % • VALUE • CALL)" if post else "PRE-SNAP • WAITING FOR SNAP...", font=F_XS, fill=(160, 180, 210, 230))
        if post:
            for i, r in enumerate(recs[:3]):
                sc, yr = BGR[r["status"]], 35 + i * 17; d.ellipse((764, yr + 4, 772, yr + 12), fill=(sc[2], sc[1], sc[0], 255))
                d.text((780, yr), f"ID #{r['jersey']:<2d} {r['pos']:<2s} • {int(r['c']*100):2d}% • {r['epa']:+.2f} EPA • {r['act'] or r['ttype']}", font=F_XS, fill=(240, 246, 255, 245) if i == 0 else (190, 205, 220, 220))
        frames.append(pil)

    cap.release()
    if best and frames:
        b_epa, b_t, b_r = best; vtxt = f"QB GRADE: {'A+' if b_epa >= 0.4 else 'A'} • BEST READ: {b_r['ttype']} TO ID #{b_r['jersey']} AT T+{b_t:.1f}s (EPA {b_epa:+.2f})"
        for k in range(max(0, len(frames) - 25), len(frames)):
            _glass(frames[k], (16, vh + hh - 64, vw - 16, vh + hh - 14), 18, (12, 46, 30, 205), (110, 245, 145, 200))
            ImageDraw.Draw(frames[k]).text((36, vh + hh - 50), vtxt, font=F_MD, fill=(135, 255, 170, 255))

    out = Path(args.out_dir) / f"raw_{Path(args.video).stem}_HD.webp"; Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    [f.convert("RGB") for f in frames][0].save(out, save_all=True, append_images=[f.convert("RGB") for f in frames[1:]], duration=int(round(1000 * args.duration / max(1, len(frames)))), loop=0, quality=88, method=4)
    print(f"Saved: {out.resolve()} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
