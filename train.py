"""Train PyTorch QBTransformer on GPU with temporal split, field mirroring, & 40-yd dash."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from qb_vision.model import COV_CLASSES, OUT_CLASSES, QBTransformer, encode_frame_tokens

COV_IDX, OUT_IDX = {c: i for i, c in enumerate(COV_CLASSES)}, {c: i for i, c in enumerate(OUT_CLASSES)}


def load_weeks(ddir, files, forty_map=None, augment=False):
    supp = pd.read_csv(ddir / "supplementary_data.csv", low_memory=False).set_index(["game_id", "play_id"])
    X, M, T, YC, YO, YE, YP = [], [], [], [], [], [], []
    for wf in files:
        df = pd.read_csv(wf).rename(columns={"frame_id": "frameId", "nfl_id": "nflId", "player_position": "position", "player_side": "club"})
        l = df["play_direction"].astype(str).str.lower() == "left"
        df.loc[l, "x"], df.loc[l, "y"], df.loc[l, "dir"], df.loc[l, "absolute_yardline_number"] = 120 - df.loc[l, "x"], 53.3 - df.loc[l, "y"], (df.loc[l, "dir"] + 180) % 360, 120 - df.loc[l, "absolute_yardline_number"]
        for (gid, pid), g in df.groupby(["game_id", "play_id"], sort=False):
            if (gid, pid) not in supp.index: continue
            s = supp.loc[(gid, pid)]; s = s.iloc[0] if isinstance(s, pd.DataFrame) else s
            ct, pr = str(s.get("team_coverage_type", "")), str(s.get("pass_result", ""))
            if ct not in COV_IDX or pr not in OUT_IDX: continue
            los, dn, ytg = float(g["absolute_yardline_number"].iloc[0]), int(s["down"]) if pd.notna(s.get("down")) else 1, float(s["yards_to_go"]) if pd.notna(s.get("yards_to_go")) else 10.0
            epa = float(np.clip(s["expected_points_added"], -5, 5)) if pd.notna(s.get("expected_points_added")) else 0.0
            fids = sorted(g["frameId"].unique())
            for fid in ([fids[len(fids)//2], fids[int(len(fids)*0.75)], fids[-1]] if augment and len(fids) >= 4 else [fids[-1]]):
                fdf = g[g["frameId"] == fid]; tgt = fdf[fdf["player_role"] == "Targeted Receiver"]
                if tgt.empty: continue
                qb_r = fdf[(fdf["club"] == "Offense") & (fdf["position"] == "QB")]
                dfn_r = fdf[fdf["club"] != "Offense"]
                # Ground-truth pocket pressure label: defender within 3.0 yd of QB = high pressure/sack threat
                if not qb_r.empty and not dfn_r.empty:
                    md = float(np.min(np.hypot(dfn_r["x"].to_numpy(float) - float(qb_r.iloc[0]["x"]), dfn_r["y"].to_numpy(float) - float(qb_r.iloc[0]["y"]))))
                    p_lbl = 1.0 if md <= 3.2 else 0.0
                else:
                    p_lbl = 0.0
                tok, msk, tidx = encode_frame_tokens(fdf, los, dn, ytg, int(tgt.iloc[0]["nflId"]), forty_map)
                for tk in ([tok, np.column_stack([tok[:, 0], -tok[:, 1], tok[:, 2], -tok[:, 3], tok[:, 4:]])] if augment else [tok]):
                    X.append(tk.astype(np.float32)); M.append(msk); T.append(tidx); YC.append(COV_IDX[ct]); YO.append(OUT_IDX[pr]); YE.append(epa); YP.append(p_lbl)
    return np.stack(X), np.stack(M), np.array(T), np.array(YC), np.array(YO), np.array(YE, np.float32), np.array(YP, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"c:\Users\User\Downloads\nfl-big-data-bowl-2026-analytics\114239_nfl_competition_files_published_analytics_final")
    ap.add_argument("--combine", default=r"c:\Users\User\Downloads\combine_results.csv")
    ap.add_argument("--train-weeks", type=int, default=14)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--out", default="models/qb_transformer.pt")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fmap = dict(zip(*pd.read_csv(args.combine)[["nfl_id", "forty"]].dropna().values.T)) if Path(args.combine).exists() else {}
    ws = sorted((Path(args.data_dir) / "train").glob("input_2023_w*.csv"))
    tl = DataLoader(TensorDataset(*(torch.tensor(a) for a in load_weeks(Path(args.data_dir), ws[:args.train_weeks], fmap, True))), 128, shuffle=True)
    vl = DataLoader(TensorDataset(*(torch.tensor(a) for a in load_weeks(Path(args.data_dir), ws[args.train_weeks:], fmap, False))), 128)

    m = QBTransformer().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    cl, ol, el, pl = nn.CrossEntropyLoss(), nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.5, 4.0], device=dev)), nn.SmoothL1Loss(), nn.BCEWithLogitsLoss()

    for ep in range(1, args.epochs + 1):
        m.train()
        for bx, bm, bt, bc, bo, be, bp in tl:
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                c_l, o_l, e_p, p_l = m(bx.to(dev), bm.to(dev), bt.to(dev))
                loss = cl(c_l, bc.to(dev)) + ol(o_l, bo.to(dev)) + 0.35 * el(e_p, be.to(dev)) + 0.8 * pl(p_l, bp.to(dev))
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step()
        if ep in (6, 12, args.epochs):
            m.eval(); cp, ct, op, ot, pr, pp_list, pt_list = [], [], [], [], [], [], []
            with torch.no_grad():
                for bx, bm, bt, bc, bo, _, bp in vl:
                    c_l, o_l, _, p_l = m(bx.to(dev), bm.to(dev), bt.to(dev))
                    p = torch.softmax(o_l, -1).cpu().numpy()
                    cp.extend(c_l.argmax(-1).cpu().numpy()); ct.extend(bc.numpy()); op.extend(p.argmax(-1)); ot.extend(bo.numpy()); pr.extend(p[:, 0])
                    pp_list.extend(torch.sigmoid(p_l).cpu().numpy()); pt_list.extend(bp.numpy())
            print(f"Ep {ep:2d}/{args.epochs} | Cov: {accuracy_score(ct, cp):.3f} | Out: {accuracy_score(ot, op):.3f} | AUC: {roc_auc_score((np.array(ot)==0).astype(int), pr):.3f} | Sack/Press AUC: {roc_auc_score(pt_list, pp_list):.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": m.state_dict()}, args.out)


if __name__ == "__main__":
    main()
