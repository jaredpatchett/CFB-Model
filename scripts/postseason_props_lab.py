#!/usr/bin/env python3
"""
Postseason props lab (12/19/2026, Rod): do the three official prop rules make
money on bowls and playoff games?

Lines: data/props_history/{rush_yds,receptions,rec_yds}_<season>.csv rows that
kick off Dec 14 or later (pull_props_history.py --postseason), read 2h before
kickoff, best-EV book per player like the live board.

Model: the box-score PlayerStatModel for each stat, trained only on seasons
before the one graded (regular season + earlier postseasons). The live
receiving models also use PFF routes; this lab does not, so it is the
"box-only" version of each rule.

RULES (written before results; the live official rules):
  rush yds under    edge 0%+ vs a tough run defense (official); also shown: any run D
  receptions under  edge 30%+
  rec yds over      edge 15-30% on a line of 25.5+
Each rule is also shown at every edge (0%+) for context. Grading: real stat,
0 if no box-score line (player may not have played -- noted, can't void here).
Writes docs/data/postseason_props_lab.json / _detail.csv only.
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
import backtest_props_live as bpl
import props_lab as lab
from src.features.live_player_features import _normalize_name, MIN_GAMES_FOR_PROP_MODEL
from src.features.player_features import pivot_player_game_stats, add_usage_features, attach_game_environment, build_rolling_player_features
from src.features.run_defense import run_defense, bucket as matchup_bucket
from src.models import fair_odds as fo
from src.models.props_model import PlayerStatModel

HIST = "data/props_history"
YEARS = [2022, 2023, 2024, 2025]
OUT = "docs/data/postseason_props_lab"
STATS = {"rush_yds": "under", "receptions": "under", "rec_yds": "over"}


def ints(df):
    for c in ("athleteId", "gameId", "season", "week"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["athleteId", "gameId"])
    df["athleteId"], df["gameId"] = df.athleteId.astype("int64"), df.gameId.astype("int64")
    return df


def frames():
    g, s, l = lab.load_history(YEARS)
    if "seasonType" in g.columns:
        g = g[g.seasonType.fillna("regular") == "regular"]
    pg, pl, _, _, pps = bl.postseason(YEARS)
    games = pd.concat([g, pg], ignore_index=True)
    games["id"] = pd.to_numeric(games["id"], errors="coerce")
    games = games.dropna(subset=["id"]).drop_duplicates("id")
    games["id"] = games["id"].astype("int64")
    lines = pd.concat([l, pl], ignore_index=True)
    lines["id"] = pd.to_numeric(lines["id"], errors="coerce")
    lines = lines.dropna(subset=["id"]).drop_duplicates("id", keep="last")
    lines["id"] = lines["id"].astype("int64")
    wide = ints(pd.concat([pivot_player_game_stats(s, g), pivot_player_game_stats(pps, pg)], ignore_index=True))
    wide = wide.sort_values(["athleteId", "season", "week"])
    f = build_rolling_player_features(attach_game_environment(add_usage_features(wide), lines)).reset_index(drop=True)
    f["start"] = f["gameId"].map(games.set_index("id")["startDate"])
    f["post"] = f["gameId"].isin(set(pg["id"].astype("int64")))
    for st in STATS:
        f[st] = pd.to_numeric(f[st], errors="coerce").fillna(0.0)
    return f, wide


def ev(res, price, side):
    if res is None or price is None or pd.isna(price):
        return None
    p_win = res.get(f"{side}_probability")
    p_lose = res.get("under_probability" if side == "over" else "over_probability")
    if p_win is None or p_lose is None:
        return None
    return (p_win * (fo.american_to_decimal(float(price)) - 1) - p_lose) * 100


def rows_for(stat, side, model, feats, raw, season):
    cur = feats[feats.season == season]
    idx = {}
    for i, st, p, t in zip(cur.index, cur.start, cur.player, cur.team):
        try:
            ts = bpl._ts(st) if pd.notna(st) else None
        except Exception:
            ts = None
        idx.setdefault(_normalize_name(p), []).append({"team": t, "start": ts, "idx": i})
    out, skip = [], {"no_match": 0, "few_games": 0, "other_side": 0}
    for (_, player), g in raw.groupby(["event_id", "player"]):
        m = bpl.match_actual({"player": player, "start_time": g.commence_time.iloc[0]}, idx)
        if m is None:
            skip["no_match"] += 1; continue
        row = feats.loc[m["idx"]]
        if int(row.games_played_prior) < MIN_GAMES_FOR_PROP_MODEL:
            skip["few_games"] += 1; continue
        x = row[model.feature_columns]
        if x.isna().any():
            skip["no_match"] += 1; continue
        best = None
        for r in g.itertuples():
            try:
                res = model.predict_and_compare(x, float(r.line))
            except Exception:
                continue
            if res.get("lean") != side:
                continue
            price = r.over if side == "over" else r.under
            e = ev(res, price, side)
            if e is not None and (best is None or e > best["ev"]):
                best = {"ev": e, "line": float(r.line), "price": float(price), "pred": res["predicted_value"]}
        if best is None:
            skip["other_side"] += 1; continue
        a = float(row[stat])
        resl = "P" if a == best["line"] else ("W" if (a > best["line"]) == (side == "over") else "L")
        u = fo.american_to_decimal(best["price"]) - 1 if resl == "W" else (-1.0 if resl == "L" else 0.0)
        out.append({"stat": stat, "side": side, "season": season, "player": player, "team": row.team, "opponent": row.get("opponent"),
                    "week": row.week, "line": best["line"], "price": best["price"], "pred": round(best["pred"], 1),
                    "ev": round(best["ev"], 1), "actual": a, "result": resl, "units": round(u, 4)})
    return out, skip


def rec(d):
    if d.empty:
        return {"n": 0}
    w, l, p = (int((d.result == x).sum()) for x in "WLP")
    u = float(d.units.sum())
    return {"n": len(d), "record": f"{w}-{l}-{p}", "units": round(u, 2), "roi": round(u / len(d) * 100, 1)}


def main():
    feats, wide = frames()
    rd = run_defense(wide)
    rows, notes = [], {}
    for stat, side in STATS.items():
        for s in (2024, 2025):
            path = f"{HIST}/{stat}_{s}.csv"
            if not os.path.exists(path):
                continue
            raw = pd.read_csv(path).dropna(subset=["event_id", "player", "line", "commence_time"])
            raw = raw[pd.to_datetime(raw.commence_time, utc=True) >= pd.Timestamp(s, 12, 14, 10, tz="UTC")]
            if raw.empty:
                continue
            m = PlayerStatModel(stat); m.fit(feats[feats.season < s], verbose=False)
            r, sk = rows_for(stat, side, m, feats, raw, s)
            notes[f"{stat} {s}"] = {"postseason_games_with_lines": int(raw.event_id.nunique()), "players": int(raw.groupby(["event_id", "player"]).ngroups), "skipped": sk}
            rows += r
            print(f"  {stat} {s}: {raw.event_id.nunique()} games, {len(r)} priced on the {side}, skipped {sk}", flush=True)
    det = pd.DataFrame(rows)
    if det.empty:
        raise SystemExit("No postseason prop lines matched.")
    det["week"] = pd.to_numeric(det.week, errors="coerce")
    det = det.merge(rd, on=["season", "week", "opponent"], how="left")
    det["run_def"] = det.run_def_tough.map(matchup_bucket)
    R = {}
    ru, re, ry = (det[det.stat == k] for k in STATS)
    R["rush yds under, edge 0%+, tough run D (OFFICIAL)"] = ru[(ru.ev >= 0) & (ru.run_def == "tough")]
    R["rush yds under, edge 0%+, any run D"] = ru[ru.ev >= 0]
    R["receptions under, edge 30%+ (OFFICIAL)"] = re[re.ev >= 30]
    R["receptions under, edge 0%+"] = re[re.ev >= 0]
    R["rec yds over, edge 15-30%, line 25.5+ (OFFICIAL)"] = ry[(ry.ev >= 15) & (ry.ev < 30) & (ry.line >= 25.5)]
    R["rec yds over, edge 0%+"] = ry[ry.ev >= 0]
    off = pd.concat([v for k, v in R.items() if "OFFICIAL" in k])
    R["ALL THREE OFFICIAL RULES"] = off
    out = {"notes": notes, "rules": {k: {"all": rec(v), "by_season": {int(s): rec(x) for s, x in v.groupby("season")}} for k, v in R.items()},
           "run_def_buckets": det[det.stat == "rush_yds"].run_def.value_counts(dropna=False).to_dict()}
    json.dump(out, open(OUT + ".json", "w"), indent=1, default=str)
    det.to_csv(OUT + "_detail.csv", index=False)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
