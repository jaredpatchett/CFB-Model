#!/usr/bin/env python3
"""
Preseason-weight lab (added 11/30/2026): how much should last season's
ratings count late in the season?

The live spread model uses the prior season's final SP+ (sp_rating_diff),
prior-season CORE (core_overall_diff) and returning production as inputs,
and gives SP+ about 21% of its weight in every week. That is how Indiana -13.5
vs UCLA in the 2026 Big Ten title game priced at Indiana by 37: UCLA's 2025
rating is -8.7, while 2026 form has Indiana about 10-12 points better.

Versions tested, each trained walk-forward (only on seasons before the one
graded), all on the live (upgraded) feature set:
  live        every input (what the dashboard uses now)
  no_sp       SP+ removed
  no_prior    SP+, CORE and returning production removed (in-season form only)
  blend       average of live and no_prior
  late_model  every input, but trained only on games where both teams have
              8+ games played, so it learns its own late-season weights

Graded on late-season games (both teams 8+ games played, i.e. about week 10
on), against closing and opening spreads at -110, plus:
  - margin error (MAE) vs the real result
  - flagged plays (model 1.9+ pts off the line) and a top-10-per-week card
    with 20+ point spreads faded (live rule)
  - "disagree" games, where live and no_prior are 5+ pts apart (the UCLA
    case): which version was right
  - title-week neutral-site games (small sample, shown for reference)
  - CLV: share of flagged plays where the line moved toward the model's side

Does NOT touch the live model, the dashboard or the Bet Card.
Outputs: docs/data/preseason_lab.json, docs/data/preseason_lab_detail.csv

Usage (after fetch_historical_data.py and build_features.py):
  python scripts/preseason_lab.py --years 2022 2023 2024 2025 2026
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
from src.analysis import game_profile as gp
from src.features.team_features_v2 import FEATURE_COLUMNS_V2
from src.models.game_model import GameMarginModel

OUT_JSON = "docs/data/preseason_lab.json"
OUT_CSV = "docs/data/preseason_lab_detail.csv"
MIN_EDGE = 1.9
BIG = 20
LATE_GAMES = 8
DISAGREE = 5.0
PRIOR_COLS = ["sp_rating_diff", "core_overall_diff", "returning_production_diff"]
VERSIONS = ["live", "no_sp", "no_prior", "blend", "late_model"]


def feature_sets():
    live = list(FEATURE_COLUMNS_V2)
    return {"live": live,
            "no_sp": [c for c in live if c != "sp_rating_diff"],
            "no_prior": [c for c in live if c not in PRIOR_COLS],
            "late_model": live}


def grade(d, mcol, sdcol, line_col):
    d = d.dropna(subset=[mcol, line_col]).copy()
    d["edge"] = d[mcol] + d[line_col]
    d = d[d["edge"] != 0]
    cover = d["margin"] + d[line_col]
    d["result"] = ["P" if c == 0 else ("W" if (c > 0) == (e > 0) else "L") for c, e in zip(cover, d["edge"])]
    d["units"] = d["result"].map({"W": 100 / 110, "L": -1.0, "P": 0.0})
    d["line_size"] = d[line_col].abs()
    d["cover_prob"] = norm.cdf(d["edge"].abs() / d[sdcol])
    return d


def card(flagged):
    """Top 10 per week by cover probability, 20+ spreads faded (live rule)."""
    f = flagged[flagged["line_size"] < BIG].copy()
    f["rank"] = f.groupby(["season", "week"])["cover_prob"].rank(ascending=False, method="first")
    return f[f["rank"] <= 10]


def clv(flagged):
    if "market_spread_open_home" not in flagged.columns or "market_spread_home" not in flagged.columns:
        return None
    mv = (flagged["market_spread_open_home"] - flagged["market_spread_home"]) * np.sign(flagged["edge"])
    mv = mv.dropna()
    moved = mv[mv != 0]
    return {"moved_toward_model": round(float((moved > 0).mean()), 3) if len(moved) else None,
            "lines_moved": int(len(moved)), "avg_pts_toward_model": round(float(mv.mean()), 2) if len(mv) else None}


def evaluate(df, name):
    mcol, sdcol = f"m_{name}", f"sd_{name}"
    d0 = df.dropna(subset=[mcol])
    out = {"games": int(len(d0)),
           "mae": round(float((d0[mcol] - d0["margin"]).abs().mean()), 2) if len(d0) else None}
    for line_name, col in (("closing", "market_spread_home"), ("opening", "market_spread_open_home")):
        if col not in df.columns:
            continue
        d = grade(df, mcol, sdcol, col)
        flagged = d[d["edge"].abs() >= MIN_EDGE]
        e = flagged["edge"].abs()
        out[line_name] = {
            "every_game": gp.summarize(d, f"{name}: every game, model side"),
            "flagged": gp.summarize(flagged, f"{name}: flagged 1.9+"),
            "edge_1.9_5": gp.summarize(flagged[e < 5], f"{name}: edge 1.9-5"),
            "edge_5_10": gp.summarize(flagged[(e >= 5) & (e < 10)], f"{name}: edge 5-10"),
            "edge_10_plus": gp.summarize(flagged[e >= 10], f"{name}: edge 10+"),
            "bet_card": gp.summarize(card(flagged), f"{name}: Bet Card (top 10/wk)"),
            "cover_prob_avg_flagged": round(float(flagged["cover_prob"].mean()), 3) if len(flagged) else None,
        }
        if line_name == "opening":
            out[line_name]["clv"] = clv(flagged)
    return out


def main(years):
    t0 = time.time()
    fpath = f"{config.DATA_PROCESSED_DIR}/team_game_features.csv"
    if not os.path.exists(fpath):
        raise SystemExit("Run scripts/build_features.py first.")
    feats = pd.read_csv(fpath)
    lines = rb.load_historical_lines()
    if lines.empty:
        raise SystemExit("No historical lines in data/raw -- run scripts/fetch_historical_data.py first.")
    joined, strategy = rb.join_features_to_lines(feats, lines)
    has_sp = feats["sp_rating_diff"].notna()
    seasons = sorted(int(x) for x in feats.loc[has_sp, "season"].dropna().unique() if int(x) in years)
    feats = feats[feats["season"].isin(seasons)]
    print(f"Seasons with SP+ on file: {seasons}; grading {seasons[1:]} walk-forward (join: {strategy})")

    sets = feature_sets()
    importances = {}
    parts = []
    for test_season in seasons[1:]:
        train = feats[(feats["season"] < test_season) & feats["margin"].notna()]
        test = joined[(joined["season"] == test_season) & joined["margin"].notna()].copy()
        if test.empty:
            print(f"  {test_season}: no completed games with a line, skipped")
            continue
        for name, cols in sets.items():
            tr = train
            if name == "late_model":
                tr = train[(train["home_games_played_prior"] >= LATE_GAMES) & (train["away_games_played_prior"] >= LATE_GAMES)]
            m = GameMarginModel()
            m.feature_columns = list(cols)
            try:
                m.fit(tr, verbose=False)
            except Exception as e:
                print(f"  {test_season} {name}: could not train ({e})")
                test[f"m_{name}"], test[f"sd_{name}"] = np.nan, np.nan
                continue
            ok = test[m.feature_columns].notna().all(axis=1)
            test[f"m_{name}"] = np.nan
            if ok.any():
                test.loc[ok, f"m_{name}"] = m.predict_margin(test[ok])
            test[f"sd_{name}"] = m.residual_std
            imp = dict(zip(m.feature_columns, m.model.feature_importances_.tolist()))
            importances.setdefault(name, {})[str(test_season)] = {
                k: round(v, 3) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:6]}
        test["m_blend"] = (test["m_live"] + test["m_no_prior"]) / 2
        test["sd_blend"] = (test["sd_live"] + test["sd_no_prior"]) / 2
        parts.append(test)
        print(f"  {test_season}: {len(test)} games scored")
    if not parts:
        raise SystemExit("No season could be graded.")
    scored = pd.concat(parts, ignore_index=True).dropna(subset=["market_spread_home"])
    # Same games for every version: all five must have a number.
    scored = scored.dropna(subset=[f"m_{v}" for v in VERSIONS])
    gh = scored["home_games_played_prior"].fillna(0)
    ga = scored["away_games_played_prior"].fillna(0)
    late = scored[(gh >= LATE_GAMES) & (ga >= LATE_GAMES)].copy()
    mid = scored[(gh >= 2) & (ga >= 2) & ~((gh >= LATE_GAMES) & (ga >= LATE_GAMES))].copy()
    disagree = late[(late["m_live"] - late["m_no_prior"]).abs() >= DISAGREE]
    title = late[(late.get("home_field", pd.Series(1, index=late.index)) == 0) & (late["week"] >= 14)]

    results = {}
    for name in VERSIONS:
        results[name] = {
            "late_season": evaluate(late, name),
            "late_by_season": {str(int(s)): evaluate(g, name)["closing"]["bet_card"] for s, g in late.groupby("season")},
            "weeks_before_late": evaluate(mid, name),
            "disagree_games": evaluate(disagree, name),
            "title_week_neutral": evaluate(title, name),
        }
    # In disagreement games: was the real margin closer to live or to no_prior?
    dg = disagree.copy()
    closer_live = int(((dg["m_live"] - dg["margin"]).abs() < (dg["m_no_prior"] - dg["margin"]).abs()).sum())

    keep = [c for c in ["season", "week", "awayTeam", "homeTeam", "home_field", "home_games_played_prior",
                        "away_games_played_prior", "sp_rating_diff", "market_spread_open_home", "market_spread_home",
                        "m_live", "m_no_sp", "m_no_prior", "m_blend", "m_late_model", "margin"] if c in late.columns]
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    late[keep].round(2).sort_values(["season", "week"]).to_csv(OUT_CSV, index=False)

    out = {"generated_at": datetime.now(timezone.utc).isoformat(),
           "seasons_graded": sorted(int(s) for s in scored.season.unique()),
           "late_games": int(len(late)), "mid_games": int(len(mid)), "disagree_games": int(len(disagree)),
           "title_week_games": int(len(title)),
           "disagree_closer_to": {"live": closer_live, "no_prior": int(len(dg) - closer_live)},
           "late_cutoff_games_played": LATE_GAMES, "min_edge": MIN_EDGE, "join_strategy": strategy,
           "top_importances": importances, "results": results,
           "method": "walk-forward: each season graded by models trained only on earlier seasons; -110 pricing; "
                     "flagged = model side 1.9+ pts off the line; same games for every version"}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2, default=str)
    report(out)
    print(f"\nSaved {OUT_JSON} and {OUT_CSV} in {time.time() - t0:.0f}s")


def report(out):
    cell = lambda r: f"{r['record']:>12} {r['roi'] * 100:+6.1f}%" if r and r.get("n") else f"{'-':>20}"
    print(f"\nPRESEASON LAB -- seasons {out['seasons_graded']}, late games {out['late_games']}, "
          f"disagree {out['disagree_games']} (closer: {out['disagree_closer_to']})")
    for seg in ("late_season", "weeks_before_late", "disagree_games", "title_week_neutral"):
        print(f"\n  {seg.upper()}")
        for name, r in out["results"].items():
            x = r[seg]
            c = x.get("closing", {})
            o = x.get("opening", {})
            print(f"    {name:<11} MAE {x['mae']}  flagged {cell(c.get('flagged'))}  card {cell(c.get('bet_card'))}"
                  f"  card@open {cell(o.get('bet_card'))}  CLV {o.get('clv')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2022, 2023, 2024, 2025, 2026])
    main(sorted(ap.parse_args().years))
