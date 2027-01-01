"""Compact PyTorch QBTransformer, 22-player token encoder (with 40-yd dash), & situational EPA."""
import numpy as np, pandas as pd, torch, torch.nn as nn

MAX_P, FEAT_DIM = 22, 16
COV_CLASSES = ["COVER_0_MAN", "COVER_1_MAN", "COVER_2_ZONE", "COVER_3_ZONE", "COVER_4_ZONE", "COVER_6_ZONE"]
OUT_CLASSES, ELIG_POS = ["C", "I", "IN"], {"WR", "TE", "RB", "FB"}


class QBTransformer(nn.Module):
    def __init__(self, in_dim=FEAT_DIM, d_model=128, nhead=4, num_layers=3):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, 0.15, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.coverage_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(0.15), nn.Linear(d_model // 2, 6))
        self.outcome_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(0.15), nn.Linear(d_model, 3))
        self.epa_head = nn.Sequential(nn.Linear(d_model * 2, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.pressure_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(0.15), nn.Linear(d_model // 2, 1))

    def forward(self, x, pad_mask, target_idx):
        h = self.encoder(self.input_proj(x), src_key_padding_mask=pad_mask)
        v = (~pad_mask).unsqueeze(-1).float()
        ctx = (h * v).sum(1) / v.sum(1).clamp(min=1.0)
        joint = torch.cat([h[torch.arange(x.size(0), device=x.device), target_idx], ctx], -1)
        return self.coverage_head(ctx), self.outcome_head(joint), self.epa_head(joint).squeeze(-1), self.pressure_head(ctx).squeeze(-1)


def encode_frame_tokens(fdf, los, down, ytg, target_id, forty_map=None):
    tok, msk = np.zeros((MAX_P, FEAT_DIM), np.float32), np.ones((MAX_P,), bool)
    ps = fdf[fdf["club"].str.lower() != "football"].head(MAX_P)
    qb = ps[(ps["club"] == "Offense") & (ps["position"] == "QB")]
    qx, qy = (float(qb.iloc[0]["x"]), float(qb.iloc[0]["y"])) if not qb.empty else (los - 5.0, 26.65)
    fd_x, tidx = min(110.0, los + ytg), 0
    for i, (_, r) in enumerate(ps.iterrows()):
        px, py, s, a, rad = float(r["x"]), float(r["y"]), float(r.get("s", 0)), float(r.get("a", 0)), np.deg2rad(float(r.get("dir", 0)))
        pos, nid = str(r.get("position", "")), int(r["nflId"])
        is_t = float(nid == target_id)
        if is_t: tidx = i
        forty = float(forty_map.get(nid, 4.55)) if forty_map else 4.55
        tok[i] = [(px - los) / 20, (py - 26.65) / 26.65, s * np.sin(rad) / 10, s * np.cos(rad) / 10, s / 10, a / 10,
                  float(r["club"] == "Offense"), float(pos == "QB"), float(pos in ELIG_POS), float(pos in {"CB", "FS", "SS", "DB"}),
                  is_t, np.hypot(px - qx, py - qy) / 30, (px - fd_x) / 20, down / 4, ytg / 15, 4.55 - forty]
        msk[i] = False
    return tok, msk, tidx


def situational_epa(rx, ry, los, sep, probs, down=1, ytg=10.0, clock=600.0, score_diff=0):
    c, inc, inter = float(probs[0]), float(probs[1]), float(probs[2])
    air = max(0.0, rx - los)
    if sep < 2.2 and air >= 6.0:
        t = (2.2 - sep) / 2.2
        inter, c = min(0.45, inter + 0.14 * t * min(1.5, air / 15)), max(0.05, c * (1 - 0.35 * t))
        inc = max(0.05, 1 - c - inter); s = c + inc + inter; c, inc, inter = c / s, inc / s, inter / s
    trail, lead = (clock <= 120 and score_diff < 0), (clock <= 180 and score_diff > 0)
    need_td = (clock <= 60 and -8 <= score_diff <= -4)  # FG won't tie/win -> MUST score a TD!
    agg = 1.65 if need_td else (1.35 if trail else (0.75 if lead else 1.0))
    r_c = (4.8 + (2.5 if need_td else 0.0) + min(1.5, (110 - los) * 0.02)) if rx >= 110 else (
        0.08 + 0.065 * (rx - los) * agg + 0.45 * max(0, (20 - max(0, 110 - rx)) / 20)
        + ({1: 0.55, 2: 0.85, 3: 1.55, 4: 2.2}.get(down, 0.85) if rx >= min(110, los + ytg) else 0)
        + ((0.35 if min(ry, 53.3 - ry) <= 6 and air >= 4 else (-0.65 if need_td else (-0.45 if air < 5 else 0))) if trail else 0)
    )
    r_i = {1: -0.35, 2: -0.55, 3: -1.25, 4: -2.4}.get(down, -0.5)
    r_int = (-5.3 if los < 50 else -4.5) * (1.35 if lead else 1.0)
    return float(c * r_c + inc * r_i + inter * r_int), c, inc, inter
