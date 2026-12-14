#!/usr/bin/env python3
"""
Big-games lab (12/14/2026, Rod): is there an edge in playoff-type games?

Only ~26 CFP games exist since 2021 -- too few to test anything on. So this
tests on "big games", which play like playoff games:
  * regular season games with BOTH teams in that week's AP top 25
  * conference championship games
  * College Football Playoff games
Seasons 2021-25, walk-forward (each season scored by models trained only on
earlier seasons), flat 1 unit at -110, CLOSING line.

THE RULES BELOW WERE WRITTEN AND COMMITTED BEFORE ANY RESULT WAS SEEN.
Only these four are bet rules; everything else in the output is description.
  1 model       the live spread model's play: 1.9+ off the line, spread under 20
  2 underdog    back the underdog in every big game (public money is thought to
                go to favorites in big TV games)
  3 totals      the live official totals rules
  4 under       the under in every big game

PASS = 75+ plays, ROI above 0, profitable in at least 4 of 5 seasons.
HOLDS FOR PLAYOFF = a passing rule that is not losing units on the CFP games
alone. (That subset is tiny; this is a "not obviously broken" check only.)
Also shown: how often coin-flip picks on the same games would pass.

Plus the accuracy check: how far the model and the closing line miss the
final margin in big games, other games, and CFP games.

Writes docs/data/big_games_lab.json only. Touches nothing live.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd

import bowl_lab as bl
from src.analysis import game_profile as gp
from src.analysis import totals_live as tl
from src.data import cfbd_client as cfbd
from src.features.player_features import pivot_player_game_stats
from src.features.team_features import build_game_team_features, build_pace_returning_features
from src.features.team_features_v2 import FEATURE_COLUMNS_V2, build_v2_features
from src.models.game_model import GameMarginModel
from src.models.totals_model import TotalsModel

YEARS, TEST = list(range(2019, 2026)), list(range(2021, 2026))
OUT = "docs/data/big_games_lab.json"
U = {"W": 100 / 110, "L": -1.0, "P": 0.0}
MIN_EDGE, BIG = 1.9, 20


def build():
    """Same inputs as bowl_lab.main."""
    rg = bl.raw("games", YEARS)
    if "seasonType" in rg.columns:
        rg = rg[rg["seasonType"].fillna("regular") == "regular"]
    pg, pl, pwx, padv, pps = bl.postseason(YEARS)
    games = pd.concat([rg, pg], ignore_index=True)
    for c in ("homePoints", "awayPoints"):
        games[c] = pd.to_numeric(games[c], errors="coerce")
    lines = pd.concat([bl.raw("lines", YEARS), pl], ignore_index=True).drop_duplicates("id", keep="last")
    wx = pd.concat([pwx, bl.raw("weather", YEARS)], ignore_index=True).drop_duplicates("id")
    adv = pd.concat([bl.raw("game_advanced", YEARS), padv], ignore_index=True).drop_duplicates(["gameId", "team"])
    ps = pd.concat([bl.raw("player_game_stats", YEARS), pps], ignore_index=True)
    ps["athleteId"] = ps["athleteId"].astype(str).str.replace(r"\.0$", "", regex=True)
    ps["gameId"] = pd.to_numeric(ps["gameId"])
    sp = bl.raw("sp_ratings", YEARS)
    pr = build_pace_returning_features(bl.raw("adv_stats", YEARS), bl.raw("returning_production", YEARS))
    f = build_game_team_features(games, sp, pr, core_ratings=bl.raw("core_ratings", YEARS), weather=wx)
    f = build_v2_features(f, games, adv, sp, pivot_player_game_stats(ps, games))
    f["total"] = f["homePoints"] + f["awayPoints"]
    f["post"] = f["id"].isin(set(pg["id"]))
    notes = f["notes"].fillna("").astype(str) if "notes" in f.columns else pd.Series("", index=f.index)
    f["playoff"] = f.post & notes.str.contains("playoff|semifinal|national championship|quarterfinal|CFP", case=False)
    f["conf_champ"] = ~f.post & notes.str.contains("championship", case=False)
    for c, v in bl.NEUTRAL_WX.items():
        f.loc[f.post, c] = f.loc[f.post, c].fillna(v)
    f = f.drop_duplicates("id")
    keep = ["id", "market_spread_home", "market_over_under"]
    for c in keep[1:]:
        lines[c] = pd.to_numeric(lines[c], errors="coerce")
    return f, lines[keep]


def ap_ranks():
    """(season, week, school) -> AP rank in the poll heading into that week."""
    out = {}
    for y in TEST:
        for w in cfbd._get("/rankings", {"year": y, "seasonType": "regular"}):
            for p in w.get("polls", []):
                if p.get("poll") == "AP Top 25":
                    for r in p.get("ranks", []):
                        out[(y, int(w["week"]), r["school"])] = int(r["rank"])
    return out


def score(f, lines):
    parts = []
    for s in TEST:
        tr = f[(f.season < s) & ~f.post]
        te = f[f.season == s].merge(lines, on="id").copy()
        m = GameMarginModel(); m.feature_columns = list(FEATURE_COLUMNS_V2); m.fit(tr, verbose=False)
        X = te.copy(); X[["home_qb_out", "away_qb_out"]] = 0.0
        ok = X[m.feature_columns].notna().all(axis=1)
        te["m"] = np.nan; te.loc[ok, "m"] = m.predict_margin(X[ok])
        te["pt"] = TotalsModel().fit(tr).predict(X)
        parts.append(te)
        print(f"  {s}: trained on {len(tr)}, scored {int(ok.sum())} of {len(te)} games", flush=True)
    return pd.concat(parts, ignore_index=True)


def spread_bets(a, side, col="market_spread_home"):
    d = a.assign(side=side)
    d = d[d.side.fillna(0).ne(0) & d[col].notna() & d.margin.notna()].copy()
    c = (d.margin + d[col]) * d.side
    d["result"] = np.where(c == 0, "P", np.where(c > 0, "W", "L"))
    d["units"] = d.result.map(U)
    return d


def total_bets(a, side):
    return spread_bets(a.assign(margin=a.total, neg=-a.market_over_under), side, "neg")


def totals_side(a):
    out = []
    for _, r in a.iterrows():
        if pd.isna(r.market_over_under) or pd.isna(r.pt):
            out.append(0); continue
        wxr = {"game_indoors": bool(r.game_indoors), "wind_speed": r.wind_speed, "temperature": r.temperature, "precipitation": r.precipitation}
        sd, _, off, _ = tl.evaluate(r.pt, float(r.market_over_under), wxr)
        out.append((1 if sd == "over" else -1) if off else 0)
    return pd.Series(out, index=a.index)


def passes(d):
    return bool(len(d) >= 75 and d.units.sum() > 0 and (d.groupby("season").units.sum() > 0).sum() >= 4)


def luck(d, n=5000):
    if len(d) < 75:
        return 0.0
    rng = np.random.default_rng(1)
    live = (d.result != "P").values
    codes, _ = pd.factorize(d.season)
    u = np.where(rng.random((n, len(d))) < .5, U["W"], -1.0) * live
    seas = np.stack([u[:, codes == k].sum(1) for k in range(codes.max() + 1)], 1)
    return round(float(((u.sum(1) > 0) & ((seas > 0).sum(1) >= 4)).mean()), 3)


def accuracy(d):
    d = d.dropna(subset=["m", "market_spread_home", "margin"])
    return {"games": len(d), "model_avg_miss": round(float((d.m - d.margin).abs().mean()), 2),
            "line_avg_miss": round(float((d.market_spread_home + d.margin).abs().mean()), 2)}


def main():
    f, lines = build()
    a = score(f, lines)
    rk = ap_ranks()
    hr = [rk.get((int(s), int(w), t)) for s, w, t in zip(a.season, a.week, a.homeTeam)]
    ar = [rk.get((int(s), int(w), t)) for s, w, t in zip(a.season, a.week, a.awayTeam)]
    a["h_rank"], a["a_rank"] = pd.Series(hr, index=a.index, dtype=float), pd.Series(ar, index=a.index, dtype=float)
    a["ranked_pair"] = ~a.post & a.h_rank.notna() & a.a_rank.notna()
    a["big"] = a.ranked_pair | a.conf_champ | a.playoff
    big = a[a.big].copy()
    print(f"big games: {len(big)} ({int(a.ranked_pair.sum())} ranked vs ranked, {int(a.conf_champ.sum())} conf title, {int(a.playoff.sum())} CFP)", flush=True)

    edge = big.m + big.market_spread_home
    R = {
        "1 model": spread_bets(big, np.sign(edge).where((edge.abs() >= MIN_EDGE) & (big.market_spread_home.abs() < BIG))),
        "2 underdog": spread_bets(big, np.sign(big.market_spread_home)),
        "3 totals": total_bets(big, totals_side(big)),
        "4 under": total_bets(big, pd.Series(-1, index=big.index)),
    }
    out = {"games": {"big": len(big), "ranked_pair": int(a.ranked_pair.sum()), "conf_champ": int(a.conf_champ.sum()), "playoff": int(a.playoff.sum())},
           "accuracy": {"big": accuracy(big), "cfp": accuracy(big[big.playoff]), "conf_champ": accuracy(big[big.conf_champ]),
                        "ranked_pair": accuracy(big[big.ranked_pair]),
                        "other_regular_week5plus": accuracy(a[~a.big & ~a.post & (a.week >= 5)])},
           "rules": {}}
    for k, d in R.items():
        p = passes(d)
        cfp = d[d.playoff]
        out["rules"][k] = {
            "all": {**gp.summarize(d, k), "seasons_up": int((d.groupby("season").units.sum() > 0).sum())},
            "pass": p, "luck_pass_rate": luck(d),
            "cfp": gp.summarize(cfp, "CFP"), "holds_for_playoff": bool(p and cfp.units.sum() >= 0),
            # description only, not tests
            "ranked_pair": gp.summarize(d[d.ranked_pair], "ranked vs ranked"),
            "conf_champ": gp.summarize(d[d.conf_champ], "conf title"),
            "both_top10": gp.summarize(d[(d.h_rank <= 10) & (d.a_rank <= 10)], "both top 10"),
        }
    json.dump(out, open(OUT, "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
