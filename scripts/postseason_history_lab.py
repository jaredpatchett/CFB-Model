#!/usr/bin/env python3
"""
Postseason history lab (12/19/2026, Rod): simple spread/total rules that need
no model, tested on every FBS bowl and playoff game 2014-25 (CFBD lines,
closing line, -110). Rules and pass bar written before results.

PASS = DEV 2014-22: 75+ plays, ROI above 0, up in 5+ of 9 seasons,
       then HOLD 2023-25: still ROI above 0.
Also shown: CFP only, and the coin-flip pass rate on the same games.
Writes docs/data/postseason_history_lab.json / _detail.csv only.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import numpy as np
import pandas as pd
from src.analysis import game_profile as gp
from src.data import cfbd_client as cfbd

YEARS = list(range(2014, 2026))
DEV, HOLD = list(range(2014, 2023)), [2023, 2024, 2025]
U = {"W": 100 / 110, "L": -1.0, "P": 0.0}
OUT = "docs/data/postseason_history_lab"
S = np.sign


def season(y, st):
    g = cfbd.get_games(y, season_type=st)
    if "homeClassification" in g.columns:
        g = g[(g.homeClassification == "fbs") & (g.awayClassification == "fbs")]
    g = g[g.completed == True].copy()  # noqa: E712
    l = cfbd.historical_lines_to_dataframe(cfbd.get_historical_lines(y, season_type=st))
    keep = [c for c in ("id", "market_spread_home", "market_over_under") if c in l.columns]
    g = g.merge(l[keep], on="id", how="left")
    g["season"], g["st"] = y, st
    return g


def ap_final(y):
    polls = cfbd._get("/rankings", {"year": y, "seasonType": "regular"})
    if not polls:
        return {}
    last = max(polls, key=lambda w: int(w["week"]))
    for p in last.get("polls", []):
        if p.get("poll") == "AP Top 25":
            return {r["school"]: int(r["rank"]) for r in p.get("ranks", [])}
    return {}


def bets(a, side, total=False):
    d = a.assign(side=side)
    col = "market_over_under" if total else "market_spread_home"
    d = d[d.side.fillna(0).ne(0) & d[col].notna()].copy()
    c = ((d.total - d[col]) if total else (d.margin + d[col])) * d.side
    d["result"] = np.where(c == 0, "P", np.where(c > 0, "W", "L"))
    d["units"] = d.result.map(U)
    return d


def judge(d):
    dev, hold = d[d.season.isin(DEV)], d[d.season.isin(HOLD)]
    ok = len(dev) >= 75 and dev.units.sum() > 0 and (dev.groupby("season").units.sum() > 0).sum() >= 5
    return bool(ok), bool(len(hold) and hold.units.sum() > 0)


def luck(d, n=5000):
    dev = d[d.season.isin(DEV)]
    if len(dev) < 75:
        return 0.0
    rng = np.random.default_rng(1)
    live = (dev.result != "P").values
    codes, _ = pd.factorize(dev.season)
    u = np.where(rng.random((n, len(dev))) < .5, U["W"], -1.0) * live
    seas = np.stack([u[:, codes == k].sum(1) for k in range(codes.max() + 1)], 1)
    return round(float(((u.sum(1) > 0) & ((seas > 0).sum(1) >= 5)).mean()), 3)


def main():
    reg, post, ap = [], [], {}
    for y in YEARS:
        reg.append(season(y, "regular")); post.append(season(y, "postseason")); ap[y] = ap_final(y)
        print(y, len(post[-1]), "postseason games,", int(post[-1].market_spread_home.notna().sum()), "with a spread", flush=True)
    reg, a = pd.concat(reg, ignore_index=True), pd.concat(post, ignore_index=True)
    for d in (reg, a):
        for c in ("homePoints", "awayPoints", "market_spread_home", "market_over_under"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d["margin"], d["total"] = d.homePoints - d.awayPoints, d.homePoints + d.awayPoints
    notes = a.notes.fillna("").astype(str) if "notes" in a.columns else pd.Series("", index=a.index)
    a["playoff"] = notes.str.contains("playoff|semifinal|national championship|quarterfinal|CFP", case=False)
    # last regular-season game ATS
    r = reg.dropna(subset=["market_spread_home", "margin"]).copy()
    r["t"] = pd.to_datetime(r.startDate, utc=True)
    r["cover"] = r.margin + r.market_spread_home
    long = pd.concat([r[["season", "t", "homeTeam", "cover"]].rename(columns={"homeTeam": "team"}),
                      r[["season", "t", "awayTeam", "cover"]].rename(columns={"awayTeam": "team"}).assign(cover=-r["cover"].values)])
    last = long.sort_values("t").groupby(["season", "team"])["cover"].last().to_dict()
    for sd, tc in (("h", "homeTeam"), ("a", "awayTeam")):
        a[sd + "_ats"] = [last.get((s, t), np.nan) for s, t in zip(a.season, a[tc])]
        a[sd + "_ap"] = [ap.get(s, {}).get(t, np.nan) for s, t in zip(a.season, a[tc])]
    sp = a.market_spread_home
    fav = -S(sp).where(sp != 0)
    ranked = a.h_ap.notna() & a.a_ap.notna()
    fade_hot = (a.a_ats >= 14).astype(int) - (a.h_ats >= 14).astype(int)
    back_cold = (a.h_ats <= -14).astype(int) - (a.a_ats <= -14).astype(int)
    fav_rank = np.where(fav == 1, a.h_ap, np.where(fav == -1, a.a_ap, np.nan))
    dog_rank = np.where(fav == 1, a.a_ap, np.where(fav == -1, a.h_ap, np.nan))
    under = pd.Series(-1, index=a.index)
    R = {
        "every favorite": bets(a, fav),
        "every underdog": bets(a, -fav),
        "favorite of 7+": bets(a, fav.where(sp.abs() >= 7)),
        "underdog of 7+": bets(a, -fav.where(sp.abs() >= 7)),
        "favorite of 14+": bets(a, fav.where(sp.abs() >= 14)),
        "underdog getting under 3.5": bets(a, -fav.where(sp.abs() < 3.5)),
        "favorite, both teams ranked": bets(a, fav.where(ranked)),
        "underdog, both teams ranked": bets(a, -fav.where(ranked)),
        "ranked team favored over unranked": bets(a, fav.where(pd.notna(fav_rank) & pd.isna(dog_rank))),
        "unranked dog vs ranked favorite": bets(a, -fav.where(pd.notna(fav_rank) & pd.isna(dog_rank))),
        "fade a team off a 14+ ATS cover": bets(a, S(fade_hot).where(fade_hot != 0)),
        "back a team off a 14+ ATS loss": bets(a, S(back_cold).where(back_cold != 0)),
        "fade a favored top-10 team": bets(a, (-fav).where(pd.Series(fav_rank, index=a.index) <= 10)),
        "CFP: every favorite": bets(a, fav.where(a.playoff)),
        "CFP: every underdog": bets(a, (-fav).where(a.playoff)),
        "every under": bets(a, under, True),
        "under, both teams ranked": bets(a, under.where(ranked), True),
        "under, total 60+": bets(a, under.where(a.market_over_under >= 60), True),
        "over, total under 45": bets(a, (-under).where(a.market_over_under < 45), True),
        "CFP: every under": bets(a, under.where(a.playoff), True),
    }
    out = {"games": len(a), "cfp_games": int(a.playoff.sum()),
           "with_spread_by_season": {str(k): int(v) for k, v in a.groupby("season").market_spread_home.count().items()},
           "cfp_by_season": {str(k): int(v) for k, v in a[a.playoff].groupby("season").size().items()}, "rules": {}}
    det = []
    for k, d in R.items():
        ok_dev, ok_hold = judge(d)
        out["rules"][k] = {"all": {**gp.summarize(d, k), "seasons_up": int((d.groupby("season").units.sum() > 0).sum()), "seasons": int(d.season.nunique())},
                           "dev_2014_22": gp.summarize(d[d.season.isin(DEV)], "dev"), "hold_2023_25": gp.summarize(d[d.season.isin(HOLD)], "hold"),
                           "cfp": gp.summarize(d[d.playoff], "CFP"), "pass_dev": ok_dev, "pass_hold": ok_hold, "PASS": ok_dev and ok_hold, "luck": luck(d)}
        det.append(d.assign(rule=k)[["rule", "season", "id", "homeTeam", "awayTeam", "playoff", "market_spread_home", "market_over_under", "side", "result", "units"]])
    out["expected_dev_passes_by_luck"] = round(sum(v["luck"] for v in out["rules"].values()), 1)
    out["full_passes"] = [k for k, v in out["rules"].items() if v["PASS"]]
    json.dump(out, open(OUT + ".json", "w"), indent=1, default=str)
    pd.concat(det).to_csv(OUT + "_detail.csv", index=False)
    gp.print_rows("BOWLS + CFP 2014-25", [{**v["all"], "group": k} for k, v in out["rules"].items()])
    gp.print_rows("CFP ONLY", [{**v["cfp"], "group": k} for k, v in out["rules"].items()])
    print("\nDEV passes:", [k for k, v in out["rules"].items() if v["pass_dev"]], "expected by luck:", out["expected_dev_passes_by_luck"])
    print("FULL passes:", out["full_passes"])


if __name__ == "__main__":
    main()
