"""QB Vision — Ultra-Compact Full-HD Frosted-Glass AR powered by PyTorch QBTransformer & Monte Carlo."""
import argparse
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from qb_vision.model import COV_CLASSES, ELIG_POS, QBTransformer, encode_frame_tokens, situational_epa
from qb_vision.coach_fsm import CoachFSM

BGR = {"OPEN": (110, 245, 145), "WINDOW": (65, 215, 255), "COVERED": (95, 105, 250)}


def _font(sz, bold=False):
    p = Path("C:/Windows/Fonts/bahnschrift.ttf")
    if not p.exists(): return ImageFont.load_default()
    f = ImageFont.truetype(str(p), sz)
    try: f.set_variation_by_axes([700 if bold else 400, 100])
    except Exception: pass
    return f


F_XS, F_SM, F_MD = _font(12), _font(14, True), _font(18, True)


def _glass(img, box, r=16, tint=(20, 26, 40, 210), bdr=(255, 255, 255, 80)):
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0: return
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    d.rounded_rectangle((0, 0, w - 1, h - 1), r, fill=tint)
    d.rounded_rectangle((1, 1, w - 2, max(10, h // 3)), r, fill=(255, 255, 255, 16))
    d.rounded_rectangle((0, 0, w - 1, h - 1), r, outline=bdr, width=1)
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255)
    img.paste(Image.alpha_composite(img.crop(box).filter(ImageFilter.GaussianBlur(14)), ov), (x1, y1), m)


def _brackets(img, x1, y1, x2, y2, col, th=1, cl=7):
    for a, b in [((x1, y1), (x1 + cl, y1)), ((x1, y1), (x1, y1 + cl)), ((x2, y1), (x2 - cl, y1)), ((x2, y1), (x2, y1 + cl)),
                 ((x1, y2), (x1 + cl, y2)), ((x1, y2), (x1, y2 - cl)), ((x2, y2), (x2 - cl, y2)), ((x2, y2), (x2, y2 - cl))]:
        cv2.line(img, a, b, col, th, cv2.LINE_AA)


def _curved_pass_arc(img, p0, p2, col, throw_type="BULLET"):
    """Glowing quadratic Bezier pass arc (high for LOB, smooth for TOUCH, laser for BULLET)."""
    dist = float(np.hypot(p2[0] - p0[0], p2[1] - p0[1]))
    if dist < 10: return
    lift = dist * (0.30 if throw_type == "LOB" else (0.18 if throw_type == "TOUCH" else 0.08))
    p1 = ((p0[0] + p2[0]) / 2.0, min(p0[1], p2[1]) - lift)
    ts = np.linspace(0.0, 1.0, 28)
    pts = np.array([[(1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0],
                     (1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]] for t in ts], dtype=np.int32)
    ov = img.copy()
    cv2.polylines(ov, [pts], False, col, 7, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.25, img, 0.75, 0, img)
    for k in range(0, len(pts) - 1, 2):
        cv2.line(img, tuple(pts[k]), tuple(pts[k + 1]), col, 2, cv2.LINE_AA)


def analyze_step(fdf, los, elapsed, model, dev, down=1, ytg=10.0, clock=600.0, sdiff=0):
    off, dfn = fdf[fdf["club"] == "Offense"], fdf[fdf["club"] != "Offense"]
    qb = off[off["position"] == "QB"]
    qx, qy, qid = (float(qb.iloc[0]["x"]), float(qb.iloc[0]["y"]), int(qb.iloc[0]["nflId"])) if not qb.empty else (los - 5, 26.65, -1)
    qs, qa, qrad = (float(qb.iloc[0]["s"]), float(qb.iloc[0]["a"]), np.deg2rad(float(qb.iloc[0]["dir"]))) if not qb.empty else (0, 0, 0)
    qvx, qvy = qs * np.sin(qrad), qs * np.cos(qrad)

    blk_df = off[off["position"].isin({"T", "G", "C", "OT", "OG", "OL"}) | ((off["position"].isin({"TE", "RB", "FB"})) & (off["x"] <= los + 1.5))]
    blk_xy = blk_df[["x", "y"]].to_numpy(np.float64) if not blk_df.empty else np.empty((0, 2))
    n_blk = len(blk_df)
    n_rush, db_y, min_d, max_cls, rush_id, unblocked_id = 0, None, 99.0, 0.0, None, None
    for _, d in dfn.iterrows():
        dx, dy, ds, dd = float(d["x"]), float(d["y"]), float(d["s"]), np.deg2rad(float(d["dir"]))
        dist = float(np.hypot(dx - qx, dy - qy))
        cls = max(0.0, ((ds * np.sin(dd) - qvx) * (qx - dx) + (ds * np.cos(dd) - qvy) * (qy - dy)) / max(dist, 1e-6))
        if dist < min_d: min_d, max_cls, rush_id = dist, cls, int(d["nflId"])
        if dist <= 9.0 and (dx <= los + 2.5 or cls >= 2.0):
            n_rush += 1
            if str(d["position"]) in {"CB", "FS", "SS", "DB"} and (dx <= los + 3.0 or cls >= 3.0): db_y = dy
            # Check if ANY offensive lineman/blocker is within 2.3 yd of this rusher
            if dist <= 6.5 and cls >= 1.8 and (len(blk_xy) == 0 or float(np.min(np.hypot(blk_xy[:, 0] - dx, blk_xy[:, 1] - dy))) > 2.3):
                unblocked_id = int(d["nflId"])

    blitz = f"UNBLOCKED EDGE!" if unblocked_id is not None else (f"ALL-OUT BLITZ ({n_rush}v{n_blk})" if n_rush >= 6 else (f"CB/DB BLITZ ({n_rush}v{n_blk})" if db_y else (f"FREE RUSHER ({n_rush}v{n_blk})" if n_rush > n_blk else (f"BLITZ ({n_rush})" if n_rush >= 5 else ""))))
    t_left = float(np.clip((min_d - 1.2) / max(max_cls, 3.5), 0, 5))
    sack_p = float(1 / (1 + np.exp(-(-2.2 + 1.15 * max(0, 4.5 - min_d) + 0.35 * max_cls + 0.25 * max(0, elapsed - 2) + 0.85 * max(0, n_rush - n_blk) + (1.1 if unblocked_id else 0.0)))))
    ball_out = bool(elapsed >= 3.4 and qs <= 1.0 and min_d > 3.0)
    if ball_out: sack_p, plevel, blitz, unblocked_id = 0.0, "BALL OUT", "", None
    else: plevel = "COLLAPSING" if (min_d <= 2 or t_left <= 0.6 or unblocked_id) else ("CLOSING" if (min_d <= 4 or t_left <= 1.5) else "CLEAN")

    d_arr = dfn[["x", "y", "s"]].to_numpy(np.float64) if not dfn.empty else np.empty((0, 3))
    qburst, best_scr = float(np.clip(max(qs, 5.5) + 0.35 * max(0, qa), 5.5, 9.2)), (0.0, 0.0, None)
    for ang in (-45, -22, 0, 22, 45):
        vx, vy, tx, ty, yds = qburst * np.cos(np.deg2rad(ang)), qburst * np.sin(np.deg2rad(ang)), qx, qy, 0.0
        for t in (0.4, 0.8, 1.2, 1.6):
            nx, ny = float(np.clip(qx + vx * t, 0, 118)), float(np.clip(qy + vy * t, 2, 51.3))
            if len(d_arr) and np.any(np.hypot(d_arr[:, 0] - nx, d_arr[:, 1] - ny) < np.maximum(d_arr[:, 2], 5.5) * t * 0.65 + 1.8): break
            tx, ty, yds = nx, ny, max(0.0, nx - los)
        if yds >= 4 and (0.08 + 0.075 * yds + (0.55 if tx >= min(110, los + ytg) else 0)) > best_scr[0]:
            best_scr = (0.08 + 0.075 * yds + (0.55 if tx >= min(110, los + ytg) else 0), yds, (tx, ty))

    rbs = off[off["position"].isin({"RB", "FB"}) & (off["s"] >= 4) & (np.hypot(off["x"] - qx, off["y"] - qy) <= 2.2) & (off["x"] <= los + 1.5)]
    run_info = None
    if elapsed >= 0.6 and (qx > los + 0.8 or (not rbs.empty and qs <= 2.8)):
        car = qb.iloc[0] if qx > los + 0.8 else rbs.sort_values("s", ascending=False).iloc[0]
        run_info = dict(id=int(car["nflId"]), jersey=int(car["jerseyNumber"]), pos=str(car["position"]), speed=float(car["s"]), pred_gain=round(max(0, float(car["x"]) - los + float(car["s"]) * 0.5), 1))

    pk = dict(qb_id=qid, qb_x=qx, qb_y=qy, rusher_id=unblocked_id or rush_id, elapsed=elapsed, t_left=t_left, sack_p=sack_p, level=plevel, blitz=blitz,
              slipped=(not ball_out and (unblocked_id is not None or (min_d <= 3.5 and max_cls >= 2.2))), scr_epa=best_scr[0], scr_yds=best_scr[1], scr_xy=best_scr[2], run_info=run_info, ball_out=ball_out)

    elig = off[off["position"].isin(ELIG_POS)]
    if elig.empty: return pk, np.ones(6) / 6, []
    toks, masks, tidxs = zip(*(encode_frame_tokens(fdf, los, down, ytg, int(r["nflId"])) for _, r in elig.iterrows()))
    with torch.no_grad():
        cl, ol, _, pl = model(torch.tensor(np.stack(toks), device=dev), torch.tensor(np.stack(masks), device=dev), torch.tensor(tidxs, dtype=torch.long, device=dev))
        cov_p, out_p = torch.softmax(cl[0], -1).cpu().numpy(), torch.softmax(ol, -1).cpu().numpy()
        # Learned PyTorch Transformer Sack/Pressure Risk (replaces hand-written formula!)
        if not ball_out:
            pk["sack_p"] = float(torch.sigmoid(pl[0]).item())
            pk["level"] = "COLLAPSING" if pk["sack_p"] >= 0.65 else ("CLOSING" if pk["sack_p"] >= 0.35 else "CLEAN")

    dfull, rng, recs = (dfn[["x", "y", "s", "dir"]].to_numpy(np.float64) if not dfn.empty else np.empty((0, 4))), np.random.default_rng(42), []
    for i, (_, r) in enumerate(elig.iterrows()):
        rx, ry, rs, rd = float(r["x"]), float(r["y"]), float(r["s"]), np.deg2rad(float(r["dir"]))
        rvx, rvy = rs * np.sin(rd), rs * np.cos(rd)
        if len(dfull):
            ds = np.hypot(dfull[:, 0] - rx, dfull[:, 1] - ry); j = int(np.argmin(ds))
            sep, dx1, dy1, ds1, dd1 = float(ds[j]), dfull[j, 0], dfull[j, 1], dfull[j, 2], np.deg2rad(dfull[j, 3])
            ft = float(np.clip(np.hypot(rx - qx, ry - qy) / 22, 0.35, 1.15))
            mc = np.hypot((rx + (rvx + rng.normal(0, 1.1, 2000)) * ft) - (dx1 + (ds1 * np.sin(dd1) + rng.normal(0, 1.3, 2000)) * ft),
                          (ry + (rvy + rng.normal(0, 1.1, 2000)) * ft) - (dy1 + (ds1 * np.cos(dd1) + rng.normal(0, 1.3, 2000)) * ft))
            psep, mc_open, sadv = float(np.mean(mc)), float(np.mean(mc >= 2.2)), rs - ds1
        else:
            sep, psep, mc_open, sadv = 10.0, 10.0, 1.0, 0.0
        bp = out_p[i].copy(); bp[0] = 0.65 * bp[0] + 0.35 * mc_open
        epa, c, inc, inter = situational_epa(rx, ry, los, psep, bp, down, ytg, clock, sdiff)
        epa -= 0.08 * max(0, elapsed - 2) if (sep >= 2.2 and c >= 0.55) else 0
        air = max(0.0, rx - los)
        ttype = "LOB" if (air >= 18 or (air >= 12 and sadv >= 1)) else ("BULLET" if (sep < 2.8 or air <= 12 or blitz) else "TOUCH")
        act = "HOT ROUTE!" if (db_y and abs(ry - db_y) <= 12 and air <= 14) else ("QUICK THROW!" if (blitz and air <= 10 and sep >= 2) else ("HOLD FOR DEEP!" if (not blitz and t_left >= 1.5 and rvx >= 5.5 and sadv >= 1.2 and psep >= 2.8) else ""))
        epa += {"HOT ROUTE!": 0.55, "QUICK THROW!": 0.40, "HOLD FOR DEEP!": 0.35}.get(act, 0.0)
        recs.append(dict(id=int(r["nflId"]), jersey=int(r["jerseyNumber"]), pos=str(r["position"]), sep=sep, mph=round(rs * 2.045, 1), status="OPEN" if psep >= 3 else ("WINDOW" if psep >= 1.5 else "COVERED"), epa=epa, c=c, act=act, ttype=ttype))
    recs.sort(key=lambda x: x["epa"], reverse=True)
    pk["no_open"] = (f"SCRAMBLE (+{pk['scr_yds']:.1f}yd)" if pk["scr_xy"] else ("THROW IT AWAY!" if sack_p >= 0.5 or t_left <= 1.3 else "EXTEND PLAY")) if (elapsed >= 2 and not ball_out and not any(r["sep"] >= 2.2 and r["c"] >= 0.55 for r in recs)) else ""
    return pk, cov_p, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"c:\Users\User\Downloads\nfl-player-contact-detection")
    ap.add_argument("--game-play", default="58491_000084")
    ap.add_argument("--weights", default="models/qb_transformer.pt")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--max-steps", type=int, default=55)
    ap.add_argument("--down", type=int, default=1); ap.add_argument("--ytg", type=float, default=10.0)
    ap.add_argument("--clock", type=float, default=600.0); ap.add_argument("--score-diff", type=int, default=0)
    args = ap.parse_args()

    ddir, dev = Path(args.data_dir), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QBTransformer().to(dev); model.load_state_dict(torch.load(args.weights, map_location=dev, weights_only=False)["state_dict"]); model.eval()

    tr = pd.concat([c[c["game_play"] == args.game_play] for c in pd.read_csv(ddir / "train_player_tracking.csv", chunksize=300_000)])
    hl = pd.concat([c[(c["game_play"] == args.game_play) & (c["view"] == "Sideline")] for c in pd.read_csv(ddir / "train_baseline_helmets.csv", chunksize=400_000)])
    tr = tr.rename(columns={"nfl_player_id": "nflId", "team": "club", "x_position": "x", "y_position": "y", "speed": "s", "direction": "dir", "acceleration": "a", "jersey_number": "jerseyNumber"})
    tr["frameId"] = tr["step"].astype(int); off_t = str(tr[tr["position"] == "QB"]["club"].iloc[0])
    tr["club"] = np.where(tr["club"] == off_t, "Offense", "Defense")
    if float(tr[(tr["frameId"] == 0) & (tr["club"] == "Defense")]["x"].mean()) < float(tr[(tr["frameId"] == 0) & (tr["position"] == "QB")]["x"].mean()):
        tr["x"], tr["y"], tr["dir"] = 120 - tr["x"], 53.3 - tr["y"], (tr["dir"] + 180) % 360
    los, steps = float(tr[(tr["frameId"] == 0) & (tr["club"] == "Offense")]["x"].max()), sorted(s for s in tr["frameId"].unique() if 0 <= s <= args.max_steps)
    h_by_f = {int(f): g for f, g in hl.groupby("frame")}

    cache, ema, locked, best, pre_cov, ema_cov, run_n, is_run, fsm = {}, {}, None, None, None, None, 0, False, CoachFSM()
    for st in steps:
        sf = tr[tr["frameId"] == st]
        if st == 0:
            ps = fsm.lock_presnap(sf, los)
            print(f"[PHASE 1 PRE-SNAP] {ps['width']} | {ps['shell']} (Box:{ps['box']}, {ps['box_matchup']}) | {ps['perim']} | Front: {ps['front']} | Vuln: {ps['vuln']}")
        pk, cp, recs = analyze_step(sf, los, st / 10, model, dev, args.down, args.ytg, args.clock, args.score_diff)
        if 1 <= st <= 18: fsm.update_trenches(sf, los, st / 10)
        if st >= 6: fsm.update_progression(sf, los, recs)
        ema_cov = cp if ema_cov is None else 0.3 * cp + 0.7 * ema_cov
        ci = int(np.argmax(ema_cov)); cov = (COV_CLASSES[ci].replace("_", " "), float(ema_cov[ci]))
        if st == 0: pre_cov = cov; print(f"[PRE-SNAP] {cov[0]} ({cov[1]*100:.0f}%)")
        pk["disguise"] = f"DISGUISE: {pre_cov[0].split()[1]}->{cov[0].split()[1]}" if (pre_cov and st >= 8 and cov[0] != pre_cov[0] and cov[1] >= 0.6) else ""
        run_n = run_n + 1 if pk["run_info"] else (run_n if is_run else 0); is_run = is_run or run_n >= 3; pk["is_run"] = is_run
        for r in recs: ema[r["id"]] = r["epa"] = 0.4 * r["epa"] + 0.6 * ema.get(r["id"], r["epa"])
        recs.sort(key=lambda x: x["epa"], reverse=True)
        if recs and not is_run:
            if locked is None or next((r["epa"] for r in recs if r["id"] == locked), -9) + 0.12 < recs[0]["epa"]: locked = recs[0]["id"]
            else: lr = next(r for r in recs if r["id"] == locked); recs.remove(lr); recs.insert(0, lr)
            if st >= (4 if pk["blitz"] else 6) and pk["t_left"] > 0.5 and pk["sack_p"] < 0.7:
                cand = next((r for r in recs if r["c"] >= 0.5 and r["sep"] >= 1.8), recs[0])
                if best is None or cand["epa"] > best[0]: best = (cand["epa"], st, cand)
        cache[st] = (pk, cov, recs)

    qb_grade, qb_ok = "", True
    if best and not is_run:
        lt = tr[tr["frameId"] == steps[-1]]; lo, ld = lt[(lt["club"] == "Offense") & (lt["position"].isin(ELIG_POS))], lt[lt["club"] != "Offense"]
        dxy = ld[["x", "y"]].to_numpy(np.float64) if not ld.empty else np.empty((0, 2))
        sc = sorted([(int((np.hypot(dxy[:, 0] - r["x"], dxy[:, 1] - r["y"]) <= 4.5).sum()), int(r["nflId"]), int(r["jerseyNumber"]), str(r["position"])) for _, r in lo.iterrows()], reverse=True)
        act = sc[0] if (sc and sc[0][0] >= 1) else None
        b_epa, b_st, b_r = best; waited = (next((s for s in steps if s >= 15 and cache[s][0]["ball_out"]), steps[-1]) - b_st) / 10
        if act and act[1] == b_r["id"]:
            qb_grade = f"QB GRADE: {'A- (HELD TOO LONG)' if waited >= 0.8 else 'A+ (RIGHT CALL & TIMING!)'}  •  #{b_r['jersey']} {b_r['pos']} (EPA {b_epa:+.2f})"
        elif act:
            diff = max(0, b_epa - next((r["epa"] for r in cache[b_st][2] if r["id"] == act[1]), b_epa - 0.4))
            g = "A" if diff < 0.15 else ("B+" if diff < 0.35 else ("C+" if diff < 0.65 else "D"))
            qb_grade, qb_ok = f"QB GRADE: {g} (-{diff:.2f} EPA)  •  Threw #{act[2]} {act[3]} instead of #{b_r['jersey']} {b_r['pos']}", diff < 0.25
        print(f"  -> {qb_grade}")
    attr = fsm.finalize_attribution(cache[steps[-1]][0], cache[best[1]][2] if best else [])
    t, p = fsm.trenches, fsm.progression
    cdef = f"#{p['conflict_def']['jersey']} {p['conflict_def']['pos']}" if p.get("conflict_def") else "None"
    print(f"[PHASE 2 TRENCHES] {t.get('ol_action','?')} | Rushers:{t.get('n_rush',0)} | {t.get('sim_pressure') or ('STUNT/TWIST' if t.get('stunt') else (t.get('lane') or '1-on-1'))}")
    print(f"[PHASE 3 CONCEPT ] {p.get('concept','?')} | Conflict Defender: {cdef} | {p.get('wrinkle') or 'Standard'}")
    print(f"[PHASE 4 VERDICT ] {attr}")

    cap = cv2.VideoCapture(str(ddir / "train" / f"{args.game_play}_Sideline.mp4"))
    vfs = list(range(300, int(round(300 + args.max_steps * 5.994)) + 1, 2))
    best_vf = min(vfs, key=lambda v: abs(v - int(round(300 + (best[1] if best else 15) * 5.994))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 300); cur, sm_box, trails, frames = 300, {}, {}, []

    for vf in vfs:
        while cur < vf: cap.grab(); cur += 1
        ok, img = cap.read(); cur += 1
        if not ok: break
        st = min(steps, key=lambda s: abs(s - int(round((vf - 300) / 5.994)))); pk, cov, recs = cache[st]
        off_ids = set(tr[(tr["frameId"] == st) & (tr["club"] == "Offense")]["nflId"].astype(int))
        hdf = next((h_by_f[vf + o] for o in (0, 1, -1, 2, -2) if (vf + o) in h_by_f), None)
        bmap = {}
        if hdf is not None:
            for _, hr in hdf.iterrows():
                pid, raw = int(hr["nfl_player_id"]), np.array([float(hr["left"]), float(hr["top"]), float(hr["width"]), float(hr["height"])])
                sm_box[pid] = 0.55 * raw + 0.45 * sm_box.get(pid, raw); bmap[pid] = tuple(int(v) for v in sm_box[pid])

        fr_pos = None
        for pid, (l, t, w, h) in bmap.items():
            x1, y1, x2, y2 = l - 5, t - 3, l + w + 5, t + int(h * 2.5)
            if pid == pk["rusher_id"] and pk["slipped"]: _brackets(img, x1, y1, x2, y2, (60, 70, 255), 3, 10); fr_pos = (x1, y1)
            else: _brackets(img, x1, y1, x2, y2, (245, 195, 85) if pid in off_ids else (115, 120, 240))

        qb_pt = (bmap[pk["qb_id"]][0] + bmap[pk["qb_id"]][2] // 2, bmap[pk["qb_id"]][1] + bmap[pk["qb_id"]][3] // 2) if pk["qb_id"] in bmap else None
        if qb_pt:
            cv2.circle(img, qb_pt, 20, (255, 205, 80), 2, cv2.LINE_AA)
            if pk["slipped"] and pk["rusher_id"] in bmap:
                rl, rt, rw, rh = bmap[pk["rusher_id"]]; cv2.arrowedLine(img, (rl + rw // 2, rt + rh // 2), qb_pt, (60, 70, 255), 3, cv2.LINE_AA, tipLength=0.22)

        top_info = None
        if pk["is_run"] and pk["run_info"] and pk["run_info"]["id"] in bmap:
            rl, rt, rw, rh = bmap[pk["run_info"]["id"]]; cv2.circle(img, (rl + rw // 2, rt + rh // 2), 22, (65, 215, 255), 3, cv2.LINE_AA)
        elif not pk["is_run"]:
            for i, r in enumerate(recs):
                if r["id"] not in bmap: continue
                rl, rt, rw, rh = bmap[r["id"]]; cx, cy, sc = rl + rw // 2, rt + rh // 2, BGR[r["status"]]
                if i == 0:
                    if qb_pt: _curved_pass_arc(img, qb_pt, (cx, cy), sc, r["ttype"])
                    cv2.circle(img, (cx, cy), 22, sc, 2, cv2.LINE_AA); top_info = (cx, cy, r, (sc[2], sc[1], sc[0], 255))
                else: cv2.circle(img, (cx, cy), 14, sc, 1, cv2.LINE_AA)

        vh, vw, hh = img.shape[0], img.shape[1], 100
        pil = Image.new("RGBA", (vw, vh + hh), (11, 14, 22, 255))
        pil.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA"), (0, hh))

        if top_info:
            cx, cy, r, col = top_info; txt = f"#{r['jersey']} {r['pos']} • {r['ttype']} • {int(r['c']*100)}% • EPA {r['epa']:+.2f}" + (f" • {r['act']}" if r["act"] else "")
            pw = min(vw - 28, max(280, len(txt) * 8 + 20)); px, py = max(14, min(vw - pw - 14, cx - pw // 2)), max(hh + 8, cy + hh - 54)
            _glass(pil, (px, py, px + pw, py + 30), 15, (12, 18, 28, 185), (*col[:3], 180)); ImageDraw.Draw(pil).text((px + 14, py + 6), txt, font=F_SM, fill=col)
        if fr_pos:
            fx, fy = fr_pos[0], fr_pos[1] + hh
            _glass(pil, (max(8, fx - 10), max(hh + 4, fy - 28), min(vw - 8, fx + 115), max(hh + 28, fy - 4)), 10, (160, 20, 35, 200), (255, 110, 120, 220))
            ImageDraw.Draw(pil).text((max(14, fx - 2), max(hh + 8, fy - 24)), "FREE RUSHER!", font=F_XS, fill=(255, 255, 255, 255))

        # 3 Glass Header Cards
        _glass(pil, (16, 10, 360, 90), 16, bdr=(110, 210, 255, 120)); d = ImageDraw.Draw(pil); d.text((32, 18), "QB VISION  •  PYTORCH TRANSFORMER", font=F_XS, fill=(160, 180, 210, 230))
        title = f"PRE-SNAP: {pre_cov[0]}" if (st <= 4 and pre_cov) else (f"RUN PLAY • +{pk['run_info']['pred_gain']} YDS" if (pk["is_run"] and pk["run_info"]) else (pk["blitz"] or pk["disguise"] or f"{cov[0]} ({cov[1]*100:.0f}%)"))
        tcol = (255, 95, 110, 255) if pk["blitz"] else ((255, 200, 75, 255) if (pk["is_run"] or pk["disguise"]) else (115, 225, 255, 255))
        d.text((32, 36), title, font=F_MD, fill=tcol); d.text((32, 64), f"{cov[0]} ({cov[1]*100:.0f}%)  •  T+{st/10:.1f}s", font=F_XS, fill=(170, 190, 215, 220))

        pc = (115, 225, 255) if pk["ball_out"] else ((110, 245, 145) if pk["level"] == "CLEAN" else ((255, 210, 75) if pk["level"] == "CLOSING" else (255, 95, 105)))
        _glass(pil, (376, 10, 730, 90), 16, bdr=(*pc, 130)); d = ImageDraw.Draw(pil)
        d.text((394, 18), "BALL RELEASED • SACK RISK 0%" if pk["ball_out"] else f"POCKET {pk['elapsed']:.1f}s • SACK RISK {pk['sack_p']*100:.0f}%", font=F_SM, fill=(*pc, 255))
        d.rounded_rectangle((394, 44, 710, 56), 6, fill=(255, 255, 255, 32)); d.rounded_rectangle((394, 44, 394 + max(12, int(316 * np.clip(pk["t_left"] / 3.5, 0, 1))), 56), 6, fill=(*pc, 235))
        d.text((394, 64), pk["no_open"] or (f"ALERT: {pk['blitz']}" if pk["blitz"] else f"Est. Time Left: {pk['t_left']:.1f}s • {pk['level']}"), font=F_XS, fill=(255, 110, 120, 255) if (pk["blitz"] or pk["no_open"]) else (195, 210, 225, 225))

        _glass(pil, (746, 10, vw - 16, 90), 16); d = ImageDraw.Draw(pil); d.text((764, 16), "BEST TARGETS  (CATCH % • VALUE • CALL)", font=F_XS, fill=(160, 180, 210, 230))
        for i, r in enumerate(recs[:3]):
            sc, yr = BGR[r["status"]], 35 + i * 17; d.ellipse((764, yr + 4, 772, yr + 12), fill=(sc[2], sc[1], sc[0], 255))
            d.text((780, yr), f"#{r['jersey']:<2d} {r['pos']:<2s} • {int(r['c']*100):2d}% Catch • {r['epa']:+.2f} EPA • {r['act'] or r['ttype']}", font=F_XS, fill=(240, 246, 255, 245) if i == 0 else (190, 205, 220, 220))

        if vf == best_vf and best and not pk["is_run"]:
            bp, (b_epa, b_st, b_r) = pil.copy(), best
            _glass(bp, (16, vh + hh - 64, vw - 16, vh + hh - 14), 18, (12, 42, 28, 195), (110, 245, 145, 190))
            ImageDraw.Draw(bp).text((36, vh + hh - 50), f"OPTIMAL THROW (T+{b_st/10:.1f}s) • {b_r['ttype']} TO #{b_r['jersey']} {b_r['pos']} • EPA {b_epa:+.2f} • {int(b_r['c']*100)}% CATCH", font=F_MD, fill=(130, 255, 165, 255))
            Path(args.out_dir).mkdir(parents=True, exist_ok=True); bp.convert("RGB").save(str(Path(args.out_dir) / f"ar_{args.game_play}_best_throw.png"))
        if qb_grade and vf >= vfs[-min(len(vfs), 35)]:
            _glass(pil, (16, vh + hh - 64, vw - 16, vh + hh - 14), 18, (12, 46, 30, 205) if qb_ok else (56, 20, 24, 205), (110, 245, 145, 200) if qb_ok else (255, 105, 115, 200))
            ImageDraw.Draw(pil).text((36, vh + hh - 50), qb_grade, font=F_MD, fill=(135, 255, 170, 255) if qb_ok else (255, 130, 140, 255))
        frames.append(pil.convert("RGB"))

    cap.release()
    out = Path(args.out_dir) / f"ar_{args.game_play}_HD.webp"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=34, loop=0, quality=88, method=4)
    print(f"Saved Full-HD: {out.resolve()} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
