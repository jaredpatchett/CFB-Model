#!/usr/bin/env python3
"""
Bowl lab (12/7/2026): does the model's edge carry over to bowls and the playoff?

Every earlier backtest used regular-season games. This one grades the live
spread model (upgraded inputs) and the live totals rules on past POSTSEASON
games, walk-forward: each season's bowls are scored by a model trained only on
regular-season games from earlier seasons. -110, closing and opening lines.

The model's only "who is missing" input is the starting QB. Scored two ways:
  qb_known  the model is told when the leading passer sat out (box score:
            the best case, what a perfect QB check would give)
  qb_blind  it assumes both starters play (what a stale injury report gives)
Games with no weather on file get the same neutral day the live run uses.

Does NOT touch the live model or the dashboard. Player props are not tested
(no bowl prop lines on file).
Outputs docs/data/bowl_lab.json, docs/data/bowl_lab_detail.csv.

Usage (after fetch_historical_data.py for the same years):
  python scripts/bowl_lab.py --years 2019 2020 2021 2022 2023 2024 2025
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from scipy.stats import norm

import config
from src.analysis import game_profile as gp
from src.analysis import totals_live as tl
from src.data import cfbd_client as cfbd
from src.features.player_features import pivot_player_game_stats
from src.features.team_features import build_game_team_features, build_pace_returning_features
from src.features.team_features_v2 import FEATURE_COLUMNS_V2, build_v2_features
from src.models.game_model import GameMarginModel
from src.models.totals_model import TotalsModel

OUT_JSON, OUT_CSV = "docs/data/bowl_lab.json", "docs/data/bowl_lab_detail.csv"
MIN_EDGE, BIG = 1.9, 20
NEUTRAL_WX = {"temperature": 65.0, "wind_speed": 6.0, "precipitation": 0.0, "game_indoors": 0.0}


def raw(name, years):
    fs = [f"{config.DATA_RAW_DIR}/{name}_{y}.csv" for y in years]
    fs = [pd.read_csv(f, low_memory=False) for f in fs if os.path.exists(f)]
    return pd.concat(fs, ignore_index=True) if fs else pd.DataFrame()


def postseason(years):
    games, lines, wx, adv, ps = [], [], [], [], []
    for y in years:
        g = cfbd.get_games(y, season_type="postseason")
        if "homeClassification" in g.columns:
            g = g[(g["homeClassification"] == "fbs") & (g["awayClassification"] == "fbs")]
        g = g[g["completed"] == True].copy()  # noqa: E712
        # CFBD calls every bowl "week 1": order them after the regular season,
        # by date, or a bowl would read as the team's season opener.
        start = pd.to_datetime(g["startDate"], utc=True)
        g["cfbd_week"] = g["week"]
        g["week"] = 30 + (start - start.min()).dt.days
        games.append(g)
        lines.append(cfbd.historical_lines_to_dataframe(cfbd.get_historical_lines(y, season_type="postseason")))
        for lst, fn in ((wx, cfbd.get_weather), (adv, cfbd.get_game_advanced_stats)):
            try:
                lst.append(fn(y, season_type="postseason"))
            except Exception as e:
                print(f"  [warn] {y} {fn.__name__}: {e}")
        for w in sorted(g["cfbd_week"].unique()):
            try:
                ps.append(cfbd.get_player_game_stats(y, int(w), "postseason"))
            except Exception as e:
                print(f"  [warn] {y} postseason box scores: {e}")
        print(f"  {y}: {len(g)} postseason games")
    cat = lambda x: pd.concat([d for d in x if d is not None and not d.empty], ignore_index=True) if x else pd.DataFrame()
    return cat(games), cat(lines), cat(wx), cat(adv), cat(ps)


def grade_spread(d, mcol, sd, line):
    d = d.dropna(subset=[mcol, line]).copy()
    d["edge"] = d[mcol] + d[line]
    d = d[(d["edge"].abs() >= MIN_EDGE) & (d[line].abs() < BIG)]
    cov = d["margin"] + d[line]
    d["result"] = ["P" if c == 0 else ("W" if (c > 0) == (e > 0) else "L") for c, e in zip(cov, d["edge"])]
    d["units"] = d["result"].map({"W": 100 / 110, "L": -1.0, "P": 0.0})
    d["prob"] = norm.cdf(d["edge"].abs() / d[sd])
    d["qb_any"] = (d["home_qb_out"].fillna(0) + d["away_qb_out"].fillna(0)) > 0
    return d


def cut(d):
    e = d["edge"].abs()
    S = gp.summarize
    out = {"all": S(d, "all flagged"), "edge_1.9_5": S(d[e < 5], "1.9-5"), "edge_5_10": S(d[(e >= 5) & (e < 10)], "5-10"),
           "edge_10_plus": S(d[e >= 10], "10+"), "playoff": S(d[d.playoff], "playoff"), "other_bowls": S(d[~d.playoff], "other bowls"),
           "both_qbs_played": S(d[~d.qb_any], "both QBs played"), "a_qb_out": S(d[d.qb_any], "a starting QB sat"),
           "favorites": S(d[d.fav], "model on favorite"), "underdogs": S(d[~d.fav], "model on underdog")}
    out["by_season"] = {str(int(s)): S(g, str(int(s))) for s, g in d.groupby("season")}
    if len(d):
        out["avg_claimed_cover"] = round(float(d["prob"].mean()), 3)
    return out


def main(years):
    print("Loading regular seasons and pulling postseason games...")
    rg = raw("games", years)
    if "seasonType" in rg.columns:
        rg = rg[rg["seasonType"].fillna("regular") == "regular"]
    pg, pl, pwx, padv, pps = postseason(years)
    games = pd.concat([rg, pg], ignore_index=True)
    games["homePoints"] = pd.to_numeric(games["homePoints"], errors="coerce")
    games["awayPoints"] = pd.to_numeric(games["awayPoints"], errors="coerce")
    lines = pd.concat([raw("lines", years), pl], ignore_index=True).drop_duplicates("id", keep="last")
    wx = pd.concat([pwx, raw("weather", years)], ignore_index=True).drop_duplicates("id")
    adv = pd.concat([raw("game_advanced", years), padv], ignore_index=True).drop_duplicates(["gameId", "team"])
    ps = pd.concat([raw("player_game_stats", years), pps], ignore_index=True)
    # Saved files hold ids as numbers, the API as text: without this no QB matches.
    ps["athleteId"] = ps["athleteId"].astype(str).str.replace(r"\.0$", "", regex=True)
    ps["gameId"] = pd.to_numeric(ps["gameId"])
    sp = raw("sp_ratings", years)
    pr = build_pace_returning_features(raw("adv_stats", years), raw("returning_production", years))
    f = build_game_team_features(games, sp, pr, core_ratings=raw("core_ratings", years), weather=wx)
    f = build_v2_features(f, games, adv, sp, pivot_player_game_stats(ps, games))
    f["total"] = f["homePoints"] + f["awayPoints"]
    f["post"] = f["id"].isin(set(pg["id"]))
    notes = f["notes"].fillna("").astype(str) if "notes" in f.columns else pd.Series("", index=f.index)
    f["playoff"] = notes.str.contains("playoff|semifinal|national championship|quarterfinal|CFP", case=False)
    n0 = int(f.loc[f.post, "temperature"].isna().sum())
    for c, v in NEUTRAL_WX.items():
        f.loc[f.post, c] = f.loc[f.post, c].fillna(v)
    f = f.drop_duplicates("id")
    keep = ["id", "market_spread_home", "market_spread_open_home", "market_over_under", "market_over_under_open"]
    for c in keep[1:]:
        lines[c] = pd.to_numeric(lines[c], errors="coerce")
    print(f"  {int(f.post.sum())} postseason games, {n0} with no weather (neutral day used)")

    parts = []
    for s in years[2:]:          # year 1 has no prior-season ratings, year 2 is the first to train on
        tr = f[(f.season < s) & ~f.post]
        te = f[(f.season == s) & f.post].merge(lines[keep], on="id", how="inner").copy()
        # reference: the same model's late regular season, same year
        rf = f[(f.season == s) & ~f.post & (f.home_games_played_prior >= 8) & (f.away_games_played_prior >= 8)].merge(lines[keep], on="id").copy()
        m = GameMarginModel()
        m.feature_columns = list(FEATURE_COLUMNS_V2)
        try:
            m.fit(tr, verbose=False)
        except Exception as e:
            print(f"  {s}: could not train ({e})")
            continue
        t = TotalsModel().fit(tr)
        for d, post in ((te, True), (rf, False)):
            d["post"] = post
            X = d.copy()
            X[["home_qb_out", "away_qb_out"]] = X[["home_qb_out", "away_qb_out"]].fillna(0.0)
            for tag in ("qb_known", "qb_blind"):
                if tag == "qb_blind":
                    X[["home_qb_out", "away_qb_out"]] = 0.0
                ok = X[m.feature_columns].notna().all(axis=1)
                d[f"m_{tag}"] = np.nan
                if ok.any():
                    d.loc[ok, f"m_{tag}"] = m.predict_margin(X[ok])
            d["sd"] = m.residual_std
            d["p_total"] = t.predict(X)        # qb_blind, like an un-updated report
            parts.append(d)
        print(f"  {s}: trained on {len(tr)}, {int(te.m_qb_known.notna().sum())} of {len(te)} bowls scored; inputs {len(m.feature_columns)}")
    a = pd.concat(parts, ignore_index=True)
    res = {}
    for seg, d in (("bowls", a[a.post]), ("late_regular", a[~a.post])):
        res[seg] = {"games": int(d.m_qb_known.notna().sum()),
                    "model_avg_miss": round(float((d.m_qb_known - d.margin).abs().mean()), 2),
                    "model_avg_miss_blind": round(float((d.m_qb_blind - d.margin).abs().mean()), 2),
                    "line_avg_miss": round(float((d.market_spread_home + d.margin).abs().mean()), 2),
                    "games_with_qb_out": int(((d.home_qb_out.fillna(0) + d.away_qb_out.fillna(0)) > 0).sum())}
        for tag in ("qb_known", "qb_blind"):
            for ln, col in (("close", "market_spread_home"), ("open", "market_spread_open_home")):
                g = grade_spread(d, f"m_{tag}", "sd", col)
                g["fav"] = np.sign(g["edge"]) == -np.sign(g[col])
                res[seg][f"spread_{tag}_{ln}"] = cut(g)
        for ln, col in (("close", "market_over_under"), ("open", "market_over_under_open")):
            rows = []
            for _, r in d.dropna(subset=[col, "p_total"]).iterrows():
                wxr = {"game_indoors": bool(r.game_indoors), "wind_speed": r.wind_speed, "temperature": r.temperature, "precipitation": r.precipitation}
                side, edge, off, _ = tl.evaluate(r.p_total, float(r[col]), wxr)
                if not off:
                    continue
                gr, _mv = tl.grade(side, edge, wxr, float(r[col]), float(r[col]))
                diff = r.total - r[col]
                x = "P" if diff == 0 else ("W" if (diff > 0) == (side == "over") else "L")
                rows.append({"season": r.season, "side": side, "grade": gr, "result": x, "units": {"W": 100 / 110, "L": -1.0, "P": 0.0}[x]})
            q = pd.DataFrame(rows, columns=["season", "side", "grade", "result", "units"])
            res[seg][f"totals_{ln}"] = {"all": gp.summarize(q, "official"), "A": gp.summarize(q[q.grade == "A"], "A"),
                                       "unders": gp.summarize(q[q.side == "under"], "unders"), "overs": gp.summarize(q[q.side == "over"], "overs"),
                                       "by_season": {str(int(s)): gp.summarize(z, str(s)) for s, z in q.groupby("season")}}
    cols = [c for c in ["season", "startDate", "notes", "awayTeam", "homeTeam", "neutralSite", "playoff", "market_spread_open_home", "market_spread_home",
                        "m_qb_known", "m_qb_blind", "margin", "home_qb_out", "away_qb_out", "market_over_under_open", "market_over_under",
                        "p_total", "total", "wind_speed"] if c in a.columns]
    a[a.post][cols].round(2).to_csv(OUT_CSV, index=False)
    json.dump({"generated_at": datetime.now(timezone.utc).isoformat(), "seasons": sorted(int(x) for x in a.season.unique()),
               "neutral_weather_games": n0, "results": res}, open(OUT_JSON, "w"), indent=1, default=str)
    for seg in res:
        print("\n", seg.upper(), {k: v for k, v in res[seg].items() if not isinstance(v, dict)})
        for k, v in res[seg].items():
            if isinstance(v, dict):
                print("  ", k, v.get("avg_claimed_cover", ""))
                for kk, r in list(v.items()) + [("  " + a_, b_) for a_, b_ in (v.get("by_season") or {}).items()]:
                    if isinstance(r, dict) and r.get("n"):
                        print(f"      {kk:<18} {r['record']:>10}  {r['roi'] * 100:+.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2019, 2026)))
    main(sorted(ap.parse_args().years))
