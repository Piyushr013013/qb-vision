"""4-Phase NFL Coaches State Machine (Pre-Snap -> Trenches -> Progression/Conflict -> Attribution)."""
import numpy as np

OL_POS = {"C", "G", "T", "OG", "OT", "OL"}
SKILL_POS = {"WR", "TE", "RB", "FB"}


class CoachFSM:
    def __init__(self):
        self.presnap = None
        self.trenches = {}
        self.progression = {}
        self.attribution = None
        self._init_rush_y = {}

    def lock_presnap(self, fdf, los):
        if self.presnap is not None or fdf.empty:
            return self.presnap
        off, dfn = fdf[fdf["club"] == "Offense"], fdf[fdf["club"] != "Offense"]
        ol = off[off["position"].isin(OL_POS)]
        sk = off[off["position"].isin(SKILL_POS)]
        cy = float(ol["y"].median()) if not ol.empty else 26.65

        # 1. Offensive width (Condensed vs Spread)
        ys = sk["y"].to_numpy(float) if not sk.empty else np.array([26.65])
        spread = float(ys.max() - ys.min()) if len(ys) >= 2 else 0.0
        in_core = int((np.abs(ys - cy) <= 8.5).sum())
        width = "CONDENSED" if (spread < 24.0 or in_core >= 3) else "SPREAD"

        # 2. Defensive safety shell & box count
        dx, dy = dfn["x"].to_numpy(float), dfn["y"].to_numpy(float)
        deep = int((dx >= los + 10.0).sum())
        box = int(((dx <= los + 6.0) & (np.abs(dy - cy) <= 7.5)).sum())
        shell = "2-HIGH" if deep >= 2 else ("1-HIGH" if deep == 1 else "0-HIGH")
        vuln = "FLATS/UNDER" if deep >= 2 else "DEEP/STRESS"

        # 3. Box & Perimeter numbers
        n_blk = len(ol) + int(((sk["x"] <= los + 1.5) & (np.abs(sk["y"] - cy) <= 7.5)).sum()) if not sk.empty else len(ol)
        n_threat = int(((dx <= los + 4.5) & (np.abs(dy - cy) <= 8.0)).sum())
        left_w, right_w = int((ys > cy + 7.5).sum()), int((ys < cy - 7.5).sum())
        left_d, right_d = int((dy > cy + 7.5).sum()), int((dy < cy - 7.5).sum())
        perim = f"L:{left_w}v{left_d} R:{right_w}v{right_d}"

        # 4. Defensive front strength (left vs right of center near LOS)
        near = dfn[dfn["x"] <= los + 5.0]
        fl, fr = int((near["y"] > cy + 0.8).sum()), int((near["y"] < cy - 0.8).sum())
        front = "OVERLOAD L" if fl - fr >= 2 else ("OVERLOAD R" if fr - fl >= 2 else "BALANCED")

        # Save initial y of box defenders for stunt/twist detection
        for _, d in near.iterrows():
            self._init_rush_y[int(d["nflId"])] = float(d["y"])

        self.presnap = dict(
            width=width, shell=shell, vuln=vuln, box=box,
            box_matchup=f"{n_blk}v{n_threat}", n_threat=n_threat,
            perim=perim, front=front, cy=cy,
        )
        return self.presnap

    def update_trenches(self, fdf, los, elapsed):
        if self.presnap is None or elapsed > 1.8 or fdf.empty:
            return self.trenches
        off, dfn = fdf[fdf["club"] == "Offense"], fdf[fdf["club"] != "Offense"]
        ol = off[off["position"].isin(OL_POS)]
        cy = self.presnap["cy"]

        # 1. Run vs Pass from O-line step direction (vx < 0 = pass_set, vx > 0 = run_block)
        if not ol.empty:
            rad = np.deg2rad(ol["dir"].to_numpy(float))
            ol_vx = float(np.mean(ol["s"].to_numpy(float) * np.sin(rad)))
            ol_action = "PASS_SET" if ol_vx <= -0.25 else ("RUN_BLOCK" if ol_vx >= 0.55 else "HOLD")
        else:
            ol_action = "PASS_SET"

        # 2. Actual rushers vs pre-snap threats (Simulated Pressure)
        rush = dfn[(dfn["x"] <= los + 2.5) & (np.abs(dfn["y"] - cy) <= 9.0)]
        n_rush = len(rush)
        sim_p = f"SIM PRESS ({self.presnap['n_threat']}->{n_rush})" if (ol_action == "PASS_SET" and self.presnap["n_threat"] >= 5 and n_rush <= 4) else ""

        # 3. Stunt / Twist detection (two rushers swap y-order)
        stunt = False
        r_ids = [int(r["nflId"]) for _, r in rush.iterrows() if int(r["nflId"]) in self._init_rush_y]
        cur_y = {int(r["nflId"]): float(r["y"]) for _, r in rush.iterrows()}
        for i in range(len(r_ids)):
            for j in range(i + 1, len(r_ids)):
                a, b = r_ids[i], r_ids[j]
                if (self._init_rush_y[a] - self._init_rush_y[b]) * (cur_y[a] - cur_y[b]) < -0.5:
                    stunt = True

        # 4. Run lane creation if RUN_BLOCK
        lane = ""
        if ol_action == "RUN_BLOCK":
            in_alley = int(((dfn["x"] >= los - 1) & (dfn["x"] <= los + 4) & (np.abs(dfn["y"] - cy) <= 3.5)).sum())
            lane = "CLEAN ALLEY" if in_alley <= 1 else "CONGESTED"

        self.trenches = dict(ol_action=ol_action, n_rush=n_rush, sim_pressure=sim_p, stunt=stunt, lane=lane)
        return self.trenches

    def update_progression(self, fdf, los, recs):
        if fdf.empty or not recs:
            return self.progression
        off, dfn = fdf[fdf["club"] == "Offense"], fdf[fdf["club"] != "Offense"]
        el = off[off["position"].isin(SKILL_POS)]
        if el.empty:
            return self.progression

        # 1. Route family / concept from receiver depth & side
        depths = (el["x"] - los).to_numpy(float)
        ys = el["y"].to_numpy(float)
        n_deep = int((depths >= 12.0).sum())
        n_mid = int(((depths >= 5.0) & (depths < 12.0)).sum())
        n_flat = int((depths < 5.0).sum())
        same_side_hl = any(
            abs(ys[i] - ys[j]) <= 10.0 and abs(depths[i] - depths[j]) >= 7.0
            for i in range(len(ys)) for j in range(i + 1, len(ys))
        )
        if n_deep >= 3:
            concept = "FOUR VERTS"
        elif same_side_hl and n_deep >= 1 and n_flat >= 1:
            concept = "SMASH / FLOOD"
        elif n_mid >= 1 and n_flat >= 1:
            concept = "DRIVE / HI-LO"
        elif n_deep >= 2:
            concept = "SCISSORS / DEEP"
        else:
            concept = "QUICK GAME"

        # 2. Single conflict defender (defender caught between 2 offensive routes)
        conflict_def = None
        if len(el) >= 2 and not dfn.empty:
            exy = el[["x", "y"]].to_numpy(float)
            best_d2, best_row = 99.0, None
            for _, d in dfn.iterrows():
                ds = np.sort(np.hypot(exy[:, 0] - float(d["x"]), exy[:, 1] - float(d["y"])))
                if ds[1] < best_d2 and ds[0] <= 7.5 and ds[1] <= 9.5:
                    best_d2, best_row = float(ds[1]), d
            if best_row is not None:
                conflict_def = dict(id=int(best_row["nflId"]), jersey=int(best_row["jerseyNumber"]), pos=str(best_row["position"]))

        # 3. Clear-out / wrinkle check
        wrinkle = "CLEAR-OUT" if (n_deep >= 1 and recs and recs[0]["sep"] >= 2.8) else ""

        self.progression = dict(concept=concept, conflict_def=conflict_def, wrinkle=wrinkle)
        return self.progression

    def finalize_attribution(self, pk, recs):
        t = self.trenches
        p = self.progression
        if t.get("lane") == "CLEAN ALLEY" or t.get("sim_pressure") or t.get("stunt") or (p.get("conflict_def") and recs and recs[0]["sep"] >= 3.0):
            tag = "SCHEME WIN"
        elif (recs and recs[0]["sep"] < 2.0 and recs[0]["epa"] > 0.5) or (pk.get("level") == "CLEAN" and recs and recs[0]["epa"] > 0.8):
            tag = "PLAYER WIN"
        else:
            tag = "NEUTRAL / BUSTED"
        self.attribution = tag
        return tag
