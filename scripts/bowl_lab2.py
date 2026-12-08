#!/usr/bin/env python3
"""
Bowl lab 2 (12/8/2026): the final bowl test. Are there bowl-specific edges?

THE RULES BELOW WERE WRITTEN AND COMMITTED BEFORE ANY RESULT WAS SEEN.
Bowls and playoff games 2021-25, flat 1 unit at -110, CLOSING line (opening
lines exist for too few bowls; shown for reference only).

  1 optouts         back the fuller roster. Missing share = non-QB snaps over a
                    team's last 6 games that belong to players active in one of
                    its last 2 games who took no snap in the bowl. Bet the
                    top third of games by gap between the teams.
  2 model_optouts   the live model's play (1.9+, under 20), only when its side
                    is no more depleted than the other.
  3 coach           fade a team whose head coach changed, against one that kept
                    its coach. Non-playoff only (some changes come after it).
  4 motivation      fade a preseason AP top 15 team that missed the playoff,
                    against a team unranked in preseason.
  5 bowl_formula    ridge on cover margin: model edge, missing-share gap, QB-out
                    gap, coach gap, rest gap, travel gap. Learns how far to
                    trust the market. Trained on earlier seasons' bowls only, so
                    2022-25. Bet when it is 1.9+ points off the line.
  6 rest            back the team with 6+ more days off.
  7 travel          back the team 500+ miles closer to home.
  8 totals_bowl     the live totals rules, with the totals model trained on late
                    regular season games and bowls from earlier seasons only.
  9 totals_optouts  under, top third by combined missing share on offense.
  ref_*             yesterday's tests, for comparison. Cannot pass.

PASS = 30+ plays, ROI above 0, and profitable in at least 3 seasons.
Also shown: how often a coin flip would pass the same bar.

CAVEAT: who sat comes from the snap counts, so a late scratch counts as known.
That flatters rules 1, 2, 5 and 9. If they fail anyway, they fail.

PFF data stays outside the repo; only results are written.
Outputs docs/data/bowl_lab2.json
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd

import bowl_lab as bl
import spread_lab as sl
import config
from src.analysis import game_profile as gp, totals_live as tl
from src.data import cfbd_client as cfbd, pff_client as pff
from src.features.player_features import pivot_player_game_stats
from src.features.team_features import build_game_team_features, build_pace_returning_features
from src.features.team_features_v2 import FEATURE_COLUMNS_V2, build_v2_features
from src.models.game_model import GameMarginModel
from src.models.totals_model import TotalsModel

YEARS, TEST = list(range(2019, 2026)), list(range(2021, 2026))
PFF_DIR = os.environ.get("PFF_DIR", "/tmp/pff_bowl")
U = {"W": 100 / 110, "L": -1.0, "P": 0.0}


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
    notes = f["notes"].fillna("").astype(str)
    f["playoff"] = notes.str.contains("playoff|semifinal|national championship|quarterfinal|CFP", case=False)
    for c, v in bl.NEUTRAL_WX.items():
        f.loc[f.post, c] = f.loc[f.post, c].fillna(v)
    f = f.drop_duplicates("id")
    keep = ["id", "market_spread_home", "market_spread_open_home", "market_over_under", "market_over_under_open"]
    for c in keep[1:]:
        lines[c] = pd.to_numeric(lines[c], errors="coerce")
    return f, games, ps, lines[keep]


def score(f, lines):
    parts = []
    for s in TEST:
        tr = f[(f.season < s) & ~f.post]
        te = f[(f.season == s) & f.post].merge(lines, on="id").copy()
        m = GameMarginModel(); m.feature_columns = list(FEATURE_COLUMNS_V2); m.fit(tr, verbose=False)
        X = te.copy(); X[["home_qb_out", "away_qb_out"]] = 0.0
        ok = X[m.feature_columns].notna().all(axis=1)
        te["m"] = np.nan; te.loc[ok, "m"] = m.predict_margin(X[ok])
        te["pt_live"] = TotalsModel().fit(tr).predict(X)
        late = (f.home_games_played_prior >= 8) & (f.away_games_played_prior >= 8)
        te["pt_bowl"] = TotalsModel().fit(f[(f.season < s) & (f.post | late)]).predict(X)
        parts.append(te)
    return pd.concat(parts, ignore_index=True)


def missing(a, games, ps):
    """(game id, team) -> share of recent non-QB snaps missing: all, offense."""
    os.makedirs(PFF_DIR, exist_ok=True)
    res, log = {}, {}
    for s in TEST:
        gs, off, deff = [], [], []
        for w in range(0, 34):
            try:
                g = pff.get_games(s, w)
            except pff.PFFError as e:
                if e.status in (401, 403): raise
                g = pd.DataFrame()
            if g.empty: continue
            gs.append(g)
            off.append(sl._pull("/v1/facet/offense/summary", s, w))
            deff.append(sl._pull("/v1/facet/defense/summary", s, w))
        if not gs or not off:
            log[s] = "no PFF data"; continue
        g, o, d = (pd.concat([x for x in z if not x.empty], ignore_index=True) for z in (gs, off, deff))
        fmap = sl.franchise_to_school(o, ps, games[games.season == s])
        fid = dict(zip(fmap.team, fmap.franchise_id))
        kick = pd.concat([g[["week", x, "start"]].rename(columns={x: "franchise_id"}) for x in ("home_franchise_id", "away_franchise_id")])
        kick["kick"] = pd.to_datetime(kick["start"], utc=True, errors="coerce")
        kick = kick.dropna().drop_duplicates(["week", "franchise_id"])
        sc = "snap_counts_total" if "snap_counts_total" in o.columns else "snap_counts_offense"
        sn = []
        for unit, t, c in (("off", o, sc), ("def", d, "snap_counts_defense")):
            x = t[["week", "franchise_id", "player_id", "position"]].copy()
            x["snaps"] = pd.to_numeric(t[c], errors="coerce").fillna(0); x["unit"] = unit
            sn.append(x[x.snaps > 0])
        sn = pd.concat(sn)
        sn = sn[~((sn.unit == "off") & (sn.position.astype(str).str.upper() == "QB"))]
        have = 0
        for r in a[a.season == s].itertuples():
            k0 = pd.to_datetime(r.startDate, utc=True)
            for team in (r.homeTeam, r.awayTeam):
                tk = kick[kick.franchise_id == fid.get(team)]
                cur = tk[(tk.kick - k0).abs() <= pd.Timedelta(hours=48)]
                prev = tk[tk.kick < k0 - pd.Timedelta(hours=48)].sort_values("kick").week.tolist()
                if cur.empty or len(prev) < 6: continue
                t = sn[sn.franchise_id == fid[team]]
                now = t[t.week == cur.week.iloc[0]]
                if len(now) < 30: continue
                rec, active = t[t.week.isin(prev[-6:])], set(t[t.week.isin(prev[-2:])].player_id)
                gone = active - set(now.player_id)
                gm = rec.player_id.isin(gone); of = rec.unit == "off"
                res[(r.id, team)] = (100 * rec.snaps[gm].sum() / rec.snaps.sum(), 100 * rec.snaps[gm & of].sum() / rec.snaps[of].sum())
                have += 1
        log[s] = f"{have} of {2 * (a.season == s).sum()} teams"
        print("  PFF", s, log[s], flush=True)
    return res, log


def coaches():
    """(season, school) -> True if the head coach changed (or an interim coached)."""
    rows = []
    for y in range(2021, 2027):
        for c in cfbd._get("/coaches", {"year": y}):
            for z in c.get("seasons") or []:
                if int(z["year"]) == y:
                    rows.append((y, z["school"], f"{c.get('firstName')} {c.get('lastName')}", z.get("games") or 0))
    d = pd.DataFrame(rows, columns=["y", "school", "coach", "games"]).drop_duplicates(["y", "school", "coach"])
    by = {k: set(v.coach) for k, v in d.groupby(["y", "school"])}
    main = {k: v.sort_values("games").coach.iloc[-1] for k, v in d.groupby(["y", "school"])}
    out = {}
    for (y, t), names in by.items():
        nxt = by.get((y + 1, t))
        out[(y, t)] = True if len(names) > 1 else (None if not nxt else main[(y, t)] not in nxt)
    return out


def preseason():
    out = {}
    for y in TEST:
        for w in cfbd._get("/rankings", {"year": y, "seasonType": "regular", "week": 1}):
            for p in w.get("polls", []):
                if p["poll"] == "AP Top 25":
                    out[y] = {r["school"]: r["rank"] for r in p["ranks"]}
    return out


def miles(la1, lo1, la2, lo2):
    p = np.radians([la1, lo1, la2, lo2]).astype(float)
    h = np.sin((p[2] - p[0]) / 2) ** 2 + np.cos(p[0]) * np.cos(p[2]) * np.sin((p[3] - p[1]) / 2) ** 2
    return 3959 * 2 * np.arcsin(np.sqrt(h))


def spread_bets(a, side, col="market_spread_home"):
    d = a.assign(side=side)
    d = d[d.side.fillna(0).ne(0) & d[col].notna()].copy()
    c = (d.margin + d[col]) * d.side
    d["result"] = np.where(c == 0, "P", np.where(c > 0, "W", "L"))
    d["units"] = d.result.map(U)
    return d


def total_bets(a, side, col="market_over_under"):
    return spread_bets(a.assign(margin=a.total, neg=-a[col]), side, "neg")


def totals_side(a, pcol, col="market_over_under"):
    out = []
    for _, r in a.iterrows():
        if pd.isna(r[col]): out.append(0); continue
        wxr = {"game_indoors": bool(r.game_indoors), "wind_speed": r.wind_speed, "temperature": r.temperature, "precipitation": r.precipitation}
        sd, _, off, _ = tl.evaluate(r[pcol], float(r[col]), wxr)
        out.append((1 if sd == "over" else -1) if off else 0)
    return pd.Series(out, index=a.index)


def passes(d):
    return bool(len(d) >= 30 and d.units.sum() > 0 and (d.groupby("season").units.sum() > 0).sum() >= 3)


def luck(d, n=5000):
    """How often coin-flip picks on the same games would pass."""
    if len(d) < 30: return 0.0
    rng = np.random.default_rng(1)
    live = (d.result != "P").values
    codes, _ = pd.factorize(d.season)
    u = np.where(rng.random((n, len(d))) < .5, U["W"], -1.0) * live
    seas = np.stack([u[:, codes == k].sum(1) for k in range(codes.max() + 1)], 1)
    return round(float(((u.sum(1) > 0) & ((seas > 0).sum(1) >= 3)).mean()), 3)


def top_third(x):
    return x >= x.quantile(2 / 3)


def main():
    f, games, ps, lines = build()
    a = score(f, lines)
    print(len(a), "bowls", flush=True)
    miss, plog = missing(a, games, ps)
    co, pre = coaches(), preseason()
    loc = {}
    for y in TEST:
        t = cfbd.get_fbs_teams(y)
        loc.update({r["school"]: (r["location.latitude"], r["location.longitude"]) for _, r in t.iterrows()})
    ven = {v["id"]: (v.get("latitude"), v.get("longitude")) for v in cfbd._get("/venues")}

    def dist(r, team):
        h, v = loc.get(team), ven.get(r.venueId)
        return miles(*h, *v) if h and v and not pd.isna([*h, *v]).any() else np.nan
    for sd, tc in (("h", "homeTeam"), ("a", "awayTeam")):
        a[sd + "_miss"] = [miss.get((i, t), (np.nan, np.nan))[0] for i, t in zip(a.id, a[tc])]
        a[sd + "_moff"] = [miss.get((i, t), (np.nan, np.nan))[1] for i, t in zip(a.id, a[tc])]
        a[sd + "_coach"] = [{True: 1.0, False: 0.0}.get(co.get((int(s), t)), np.nan) for s, t in zip(a.season, a[tc])]
        a[sd + "_pre"] = [pre.get(int(s), {}).get(t, 99) if pre.get(int(s)) else np.nan for s, t in zip(a.season, a[tc])]
        a[sd + "_mi"] = [dist(r, getattr(r, tc)) for r in a.itertuples()]
    # gaps: positive favors the home team
    a["g_miss"], a["g_mi"] = a.a_miss - a.h_miss, a.a_mi - a.h_mi
    a["g_coach"] = a.a_coach - a.h_coach
    a["g_qb"] = a.away_qb_out.fillna(0) - a.home_qb_out.fillna(0)
    a["edge"] = a.m + a.market_spread_home
    ec = a.market_spread_home
    S = np.sign
    R = {}
    R["1 optouts"] = spread_bets(a, S(a.g_miss).where(top_third(a.g_miss.abs())))
    model = S(a.edge).where((a.edge.abs() >= 1.9) & (ec.abs() < 20))
    R["2 model_optouts"] = spread_bets(a, model.where(a.g_miss * S(a.edge) >= 0))
    R["3 coach"] = spread_bets(a[~a.playoff], S(a.g_coach))
    hd, ad = (a.h_pre <= 15) & (a.a_pre > 25), (a.a_pre <= 15) & (a.h_pre > 25)
    R["4 motivation"] = spread_bets(a[~a.playoff], ad.astype(int) - hd.astype(int))
    X = pd.DataFrame({"edge": a.edge, "miss": a.g_miss, "qb": a.g_qb, "coach": a.g_coach,
                      "rest": a.rest_diff, "mi": a.g_mi / 100}).astype(float)
    y = a.margin + a.market_spread_home
    from sklearn.linear_model import Ridge
    pred, coefs = pd.Series(np.nan, index=a.index), {}
    for s in TEST[1:]:
        tr, te = (a.season < s) & y.notna() & a.edge.notna(), (a.season == s) & a.edge.notna()
        sdv = X[tr].std().replace(0, 1).fillna(1)
        Z = (X / sdv).fillna(0.0)           # gaps are centered on 0 by design; no intercept (home is arbitrary)
        rr = Ridge(alpha=50, fit_intercept=False).fit(Z[tr], y[tr])
        pred[te] = rr.predict(Z[te]); coefs[s] = dict(zip(X.columns, rr.coef_.round(2).tolist()))
    R["5 bowl_formula"] = spread_bets(a, S(pred).where(pred.abs() >= 1.9))
    R["6 rest"] = spread_bets(a, S(a.rest_diff).where(a.rest_diff.abs() >= 6))
    R["7 travel"] = spread_bets(a, S(a.g_mi).where(a.g_mi.abs() >= 500))
    R["8 totals_bowl"] = total_bets(a, totals_side(a, "pt_bowl"))
    mo = a.h_moff + a.a_moff
    R["9 totals_optouts"] = total_bets(a, pd.Series(np.where(top_third(mo), -1, 0), index=a.index))
    R["ref_model"] = spread_bets(a, model)
    R["ref_totals_live"] = total_bets(a, totals_side(a, "pt_live"))

    cov = {c: int(a[c].notna().sum()) for c in ("m", "g_miss", "g_coach", "h_pre", "g_mi", "rest_diff", "market_spread_home", "market_over_under")}
    out = {"games": len(a), "coverage": cov, "pff": plog, "coach_changes": int(a.h_coach.sum() + a.a_coach.sum()),
           "median_missing": round(float(pd.concat([a.h_miss, a.a_miss]).median()), 1),
           "optout_cut": round(float(a.g_miss.abs().quantile(2 / 3)), 1),
           "miss_corr_cover": round(float(a.g_miss.corr(y)), 3), "coefs": coefs, "rules": {}}
    for k, d in R.items():
        out["rules"][k] = {**gp.summarize(d, k), "seasons_up": int((d.groupby("season").units.sum() > 0).sum()),
                           "pass": passes(d) and not k.startswith("ref"), "luck_pass_rate": luck(d)}
    json.dump(out, open("docs/data/bowl_lab2.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
