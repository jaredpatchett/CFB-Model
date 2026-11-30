#!/usr/bin/env python3
"""
Contrarian lab (11/30/2026): do "fade the public" angles add edge on top of
the model?

The books have the same data we do, so information alone isn't an edge. What
can be one is where the line is shaded toward public money. This lab tests
four public-bias angles on their own (every game) and against the Bet Card.

Spread angles (each gives a side to bet):
  fade_hot      bet AGAINST a team that covered its last game by 14+
  back_cold     bet ON a team that failed to cover its last game by 14+
  brand_tax     bet AGAINST a favored AP top-10 or blue-blood team
                (also split: primetime / not)
  letdown       bet AGAINST a team that won outright last week as a 7+ dog
  lookahead     bet AGAINST a team whose NEXT opponent is AP top-15 while
                this week's opponent is unranked
If both sides of a game qualify for the same angle, the game is skipped.

Totals angles (bet the under):
  under_primetime  kickoff 7pm ET or later
  under_high       opening total 60+
  under_ranked     both teams AP-ranked

Each angle is graded at -110 at the OPEN and the CLOSE, overall and by season.
Bet Card plays (walk-forward upgraded model, flagged vs the opener 1.9+,
spreads under 20, top 10 a week -- same as the move lab) are then split by
whether any surviving-style angle agrees, disagrees or is silent.

CLV: for Bet Card plays, points gained from the flag (open) to the close.

Does NOT touch the live model, the dashboard or the Bet Card.
Outputs: docs/data/contrarian_lab.json, docs/data/contrarian_lab_detail.csv
Usage: python scripts/contrarian_lab.py --years 2022 2023 2024 2025 2026
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from scipy.stats import norm

import config
import run_backtest as rb
from src.data import cfbd_client as cfbd
from src.features.team_features_v2 import FEATURE_COLUMNS_V2
from src.models.game_model import GameMarginModel

OUT_JSON = "docs/data/contrarian_lab.json"
OUT_CSV = "docs/data/contrarian_lab_detail.csv"
MIN_EDGE = 1.9
BIG = 20
WIN = 100 / 110
BLUE_BLOODS = {"Alabama", "Ohio State", "Georgia", "Michigan", "Notre Dame", "Texas", "USC", "Oklahoma", "LSU",
               "Florida", "Penn State", "Clemson", "Tennessee", "Oregon", "Florida State", "Auburn", "Nebraska",
               "Miami", "Texas A&M"}
SPREAD_ANGLES = ["fade_hot", "back_cold", "brand_tax", "letdown", "lookahead"]


# ---------- grading helpers ----------
def grade(cover):
    """cover = picked side's margin + picked side's spread."""
    return np.where(cover == 0, "P", np.where(cover > 0, "W", "L"))


def rec(r):
    r = pd.Series(r)
    r = r[r.isin(["W", "L", "P"])]  # drop games with no line at that point (e.g. no opener)
    if len(r) == 0:
        return {"n": 0}
    w, l, p = int((r == "W").sum()), int((r == "L").sum()), int((r == "P").sum())
    u = w * WIN - l
    return {"n": int(len(r)), "record": f"{w}-{l}" + (f"-{p}" if p else ""), "units": round(u, 1),
            "roi": round(u / len(r) * 100, 1)}


def block(g):
    out = {"at_open": rec(g["r_open"]), "at_close": rec(g["r_close"])}
    out["by_season_open"] = {str(int(s)): rec(x["r_open"]) for s, x in g.groupby("season")}
    out["by_season_close"] = {str(int(s)): rec(x["r_close"]) for s, x in g.groupby("season")}
    return out


def survives(b):
    o, c = b["at_open"], b["at_close"]
    seas = [v.get("roi", -1) for v in b["by_season_close"].values() if v.get("n", 0) >= 10]
    return bool(c.get("n", 0) >= 75 and o.get("roi", -1) > 0 and c.get("roi", -1) > 0
                and len(seas) >= 2 and sum(r > 0 for r in seas) >= max(2, len(seas) - 1))


# ---------- data ----------
def load_games(years):
    frames = []
    for y in years:
        p = f"{config.DATA_RAW_DIR}/games_{y}.csv"
        if os.path.exists(p):
            frames.append(pd.read_csv(p, low_memory=False))
    g = pd.concat(frames, ignore_index=True)
    if "seasonType" in g.columns:
        g = g[g["seasonType"].fillna("regular") == "regular"]
    g = g.dropna(subset=["homePoints", "awayPoints"])
    return g


def load_ap(years):
    """{(season, week): {team: rank}} -- the AP poll entering that week."""
    out = {}
    for y in years:
        try:
            raw = cfbd._get("/rankings", {"year": y, "seasonType": "regular"})
        except Exception as e:  # noqa: BLE001
            print(f"  rankings {y}: failed ({e}) -- rank-based angles will be thin for {y}")
            continue
        for wk in raw:
            for poll in wk.get("polls", []):
                if poll.get("poll") == "AP Top 25":
                    out[(y, int(wk["week"]))] = {r["school"]: int(r["rank"]) for r in poll.get("ranks", [])}
    return out


def rank_of(ap, season, week, team):
    """Poll published for this week, else the latest earlier one."""
    for w in range(int(week), 0, -1):
        if (season, w) in ap:
            return ap[(season, w)].get(team)
    return None


def build_games(years):
    g = load_games(years)
    lines = rb.load_historical_lines()
    keep = ["id", "market_spread_home", "market_spread_open_home", "market_over_under", "market_over_under_open"]
    lines = lines[[c for c in keep if c in lines.columns]].drop_duplicates("id")
    g = g.merge(lines, on="id", how="inner")
    g["margin"] = g["homePoints"] - g["awayPoints"]
    g["total"] = g["homePoints"] + g["awayPoints"]
    kick = pd.to_datetime(g.get("startDate"), utc=True, errors="coerce")
    hr = kick.dt.hour
    g["primetime"] = (hr >= 23) | (hr < 6)
    return g


def team_log(g):
    """One row per team-game with its last-game ATS result and next opponent."""
    rows = []
    for _, r in g.iterrows():
        for home in (True, False):
            sp = r["market_spread_home"] if home else -r["market_spread_home"]
            m = r["margin"] if home else -r["margin"]
            rows.append({"id": r["id"], "season": r["season"], "week": r["week"],
                         "team": r["homeTeam"] if home else r["awayTeam"],
                         "opp": r["awayTeam"] if home else r["homeTeam"],
                         "ats": m + sp if pd.notna(sp) else np.nan,
                         "upset_win": bool(pd.notna(sp) and sp >= 7 and m > 0)})
    t = pd.DataFrame(rows).sort_values(["season", "team", "week"])
    gp = t.groupby(["season", "team"])
    t["prev_ats"] = gp["ats"].shift(1)
    t["prev_upset_win"] = gp["upset_win"].shift(1).fillna(False).astype(bool)
    t["next_opp"] = gp["opp"].shift(-1)
    t["next_week"] = gp["week"].shift(-1)
    return t


def spread_bets(g, t, ap):
    """Long table: one row per (game, angle) with the side to bet (True = home)."""
    ti = t.drop_duplicates(["id", "team"]).set_index(["id", "team"])
    bets = []
    for _, r in g.iterrows():
        if pd.isna(r["market_spread_home"]):
            continue
        s, w = int(r["season"]), int(r["week"])
        h, a = r["homeTeam"], r["awayTeam"]
        if (r["id"], h) not in ti.index or (r["id"], a) not in ti.index:
            continue
        th, ta = ti.loc[(r["id"], h)], ti.loc[(r["id"], a)]
        rk = {h: rank_of(ap, s, w, h), a: rank_of(ap, s, w, a)}
        fav = h if r["market_spread_home"] < 0 else (a if r["market_spread_home"] > 0 else None)

        def nxt_ranked(x):
            if pd.isna(x["next_opp"]):
                return False
            nr = rank_of(ap, s, int(x["next_week"]), x["next_opp"])
            return nr is not None and nr <= 15

        flags = {
            # angle: (home qualifies -> bet away, away qualifies -> bet home)
            "fade_hot": (th["prev_ats"] >= 14, ta["prev_ats"] >= 14, "against"),
            "back_cold": (th["prev_ats"] <= -14, ta["prev_ats"] <= -14, "on"),
            "brand_tax": (fav == h and ((rk[h] or 99) <= 10 or h in BLUE_BLOODS),
                          fav == a and ((rk[a] or 99) <= 10 or a in BLUE_BLOODS), "against"),
            "letdown": (bool(th["prev_upset_win"]), bool(ta["prev_upset_win"]), "against"),
            "lookahead": (nxt_ranked(th) and rk[a] is None, nxt_ranked(ta) and rk[h] is None, "against"),
        }
        for ang, (fh, fa, mode) in flags.items():
            fh, fa = bool(fh), bool(fa)
            if fh == fa:  # neither, or both (cancels)
                continue
            team_home = fh
            pick_home = team_home if mode == "on" else not team_home
            bets.append({"id": r["id"], "season": s, "week": w, "homeTeam": h, "awayTeam": a, "angle": ang,
                         "pick_home": pick_home, "primetime": bool(r["primetime"]),
                         "spread_open_home": r["market_spread_open_home"], "spread_home": r["market_spread_home"],
                         "margin": r["margin"]})
    b = pd.DataFrame(bets)
    sg = np.where(b["pick_home"], 1, -1)
    b["r_open"] = grade(sg * b["margin"] + sg * b["spread_open_home"])
    b["r_close"] = grade(sg * b["margin"] + sg * b["spread_home"])
    b.loc[b["spread_open_home"].isna(), "r_open"] = None
    return b


def totals_bets(g, ap):
    rows = []
    for _, r in g.iterrows():
        if pd.isna(r.get("market_over_under")):
            continue
        s, w = int(r["season"]), int(r["week"])
        both_ranked = rank_of(ap, s, w, r["homeTeam"]) is not None and rank_of(ap, s, w, r["awayTeam"]) is not None
        o = r.get("market_over_under_open")
        for ang, ok in (("under_primetime", bool(r["primetime"])), ("under_high", pd.notna(o) and o >= 60),
                        ("under_ranked", both_ranked)):
            if ok:
                rows.append({"id": r["id"], "season": s, "week": w, "angle": ang, "total": r["total"],
                             "line_open": o, "line_close": r["market_over_under"]})
    b = pd.DataFrame(rows)
    b["r_open"] = grade(b["line_open"] - b["total"])
    b["r_close"] = grade(b["line_close"] - b["total"])
    b.loc[b["line_open"].isna(), "r_open"] = None
    return b


def bet_card(years):
    """Walk-forward Bet Card exactly as in move_lab.py."""
    feats = pd.read_csv(f"{config.DATA_PROCESSED_DIR}/team_game_features.csv")
    joined, _ = rb.join_features_to_lines(feats, rb.load_historical_lines())
    has_sp = feats["sp_rating_diff"].notna()
    seasons = sorted(int(x) for x in feats.loc[has_sp, "season"].dropna().unique() if int(x) in years)
    feats = feats[feats["season"].isin(seasons)]
    parts = []
    for s in seasons[1:]:
        train = feats[(feats["season"] < s) & feats["margin"].notna()]
        test = joined[(joined["season"] == s) & joined["margin"].notna()].copy()
        gh = test.get("home_games_played_prior", pd.Series(0, index=test.index)).fillna(0)
        ga = test.get("away_games_played_prior", pd.Series(0, index=test.index)).fillna(0)
        test = test[(gh >= 2) & (ga >= 2)]
        m = GameMarginModel()
        m.feature_columns = list(FEATURE_COLUMNS_V2)
        m.fit(train, verbose=False)
        test = test[test[m.feature_columns].notna().all(axis=1)].copy()
        test["m"] = m.predict_margin(test[m.feature_columns])
        test["sd"] = m.residual_std
        parts.append(test)
        print(f"  Bet Card {s}: {len(test)} games scored")
    d = pd.concat(parts, ignore_index=True).dropna(subset=["market_spread_open_home", "market_spread_home"])
    o = d["market_spread_open_home"].astype(float)
    d["edge_open"] = d["m"] + o
    d = d[(d.edge_open.abs() >= MIN_EDGE) & (o.abs() < BIG)].copy()
    d["pick_home"] = d["edge_open"] > 0
    d["cover_prob"] = norm.cdf(d["edge_open"].abs() / d["sd"])
    d["rank"] = d.groupby(["season", "week"])["cover_prob"].rank(ascending=False, method="first")
    card = d[d["rank"] <= 10].copy()
    sg = np.where(card["pick_home"], 1, -1)
    card["r_open"] = grade(sg * card["margin"] + sg * card["market_spread_open_home"])
    card["r_close"] = grade(sg * card["margin"] + sg * card["market_spread_home"])
    card["clv"] = sg * card["market_spread_open_home"] - sg * card["market_spread_home"]  # + = beat the close
    return card[["id", "season", "week", "homeTeam", "awayTeam", "pick_home", "market_spread_open_home",
                 "market_spread_home", "margin", "edge_open", "r_open", "r_close", "clv"]]


def clv_block(c):
    return {"n": int(len(c)), "avg_clv_pts": round(float(c["clv"].mean()), 2),
            "pct_beat_close": round(float((c["clv"] > 0).mean() * 100), 1),
            "pct_same": round(float((c["clv"] == 0).mean() * 100), 1),
            "pct_worse": round(float((c["clv"] < 0).mean() * 100), 1)}


def main(years):
    t0 = time.time()
    g = build_games(years)
    print(f"Games with lines: {len(g)} ({sorted(g.season.unique())})")
    ap = load_ap(years)
    print(f"AP polls loaded: {len(ap)} weeks")
    t = team_log(g)
    sb = spread_bets(g, t, ap)
    tb = totals_bets(g, ap)

    res = {"spread_angles": {}, "totals_angles": {}}
    for ang in SPREAD_ANGLES:
        x = sb[sb.angle == ang]
        b = block(x)
        b["survives"] = survives(b)
        if ang == "brand_tax":
            b["primetime"] = block(x[x.primetime])
            b["not_primetime"] = block(x[~x.primetime])
        res["spread_angles"][ang] = b
    for ang in ("under_primetime", "under_high", "under_ranked"):
        b = block(tb[tb.angle == ang])
        b["survives"] = survives(b)
        res["totals_angles"][ang] = b

    # ---- Bet Card crossed with angles ----
    card = bet_card(years)
    agree, against = [], []
    for _, r in card.iterrows():
        x = sb[sb["id"] == r["id"]]
        agree.append(",".join(sorted(x.loc[x.pick_home == r["pick_home"], "angle"])))
        against.append(",".join(sorted(x.loc[x.pick_home != r["pick_home"], "angle"])))
    card["angles_agree"], card["angles_against"] = agree, against
    card["tag"] = np.where((card.angles_agree != "") & (card.angles_against == ""), "agree",
                           np.where((card.angles_against != "") & (card.angles_agree == ""), "against",
                                    np.where(card.angles_agree != "", "mixed", "none")))
    cross = {"all": block(card)}
    for tg in ("agree", "against", "none", "mixed"):
        cross[tg] = block(card[card.tag == tg])
    per_angle = {}
    for ang in SPREAD_ANGLES:
        per_angle[ang] = {"agree": block(card[card.angles_agree.str.contains(ang)]),
                          "against": block(card[card.angles_against.str.contains(ang)])}
    res["bet_card_cross"] = cross
    res["bet_card_by_angle"] = per_angle

    # ---- CLV ----
    res["clv_bet_card"] = {"all": clv_block(card),
                           "by_season": {str(int(s)): clv_block(x) for s, x in card.groupby("season")},
                           "beat_close": block(card[card.clv > 0]), "same": block(card[card.clv == 0]),
                           "worse": block(card[card.clv < 0])}
    try:
        live = json.load(open("docs/data/clv_results.json"))
        res["clv_live_2026"] = {k: live.get(k) for k in ("n_games", "avg_clv_points", "median_clv_points",
                                                         "pct_positive_clv", "generated_at")}
    except Exception:  # noqa: BLE001
        pass

    out = {"generated_at": datetime.now(timezone.utc).isoformat(), "years": sorted(int(s) for s in g.season.unique()),
           "method": "angles: every FBS game with lines, -110, at open and close. Bet Card: walk-forward upgraded "
                     "model, flagged vs opener 1.9+, under 20, top 10/week. Survive = 75+ bets, + at open and close, "
                     "+ in most seasons.", "results": res}
    os.makedirs("docs/data", exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2, default=str)
    card.round(3).to_csv(OUT_CSV, index=False)

    def line(k, b):
        o, c = b["at_open"], b["at_close"]
        print(f"  {k:18s} n={o.get('n', 0):5d} open {o.get('record', '-'):>11s} {o.get('roi', 0):+6.1f}% | "
              f"close {c.get('record', '-'):>11s} {c.get('roi', 0):+6.1f}%  "
              f"seasons(close) {[(k, v.get('roi')) for k, v in b['by_season_close'].items()]} {'SURVIVES' if b.get('survives') else ''}")
    print("\n== Spread angles (all games) ==")
    for k, b in res["spread_angles"].items():
        line(k, b)
        if k == "brand_tax":
            line("  primetime", b["primetime"])
            line("  not primetime", b["not_primetime"])
    print("\n== Totals angles ==")
    for k, b in res["totals_angles"].items():
        line(k, b)
    print("\n== Bet Card x angles ==")
    for k, b in cross.items():
        line(k, b)
    for ang, v in per_angle.items():
        line(f"{ang} agree", v["agree"])
        line(f"{ang} against", v["against"])
    print("\n== CLV (Bet Card, open->close) ==")
    print(json.dumps(res["clv_bet_card"]["all"]), json.dumps(res["clv_bet_card"]["by_season"]))
    for k in ("beat_close", "same", "worse"):
        line(k, res["clv_bet_card"][k])
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--years", type=int, nargs="+", default=[2022, 2023, 2024, 2025, 2026])
    main(ap_.parse_args().years)
