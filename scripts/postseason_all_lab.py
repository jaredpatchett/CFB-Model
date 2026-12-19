#!/usr/bin/env python3
"""
Postseason "every formula" lab (12/19/2026, Rod): run every spread and totals
formula we have on bowls and playoff games, 2021-25, and see if any of them
make money. Props are graded separately (postseason_props_lab.py).

Walk-forward: each season's games are scored by models trained only on earlier
regular seasons. Flat 1 unit at -110. Graded at the CLOSE and, where CFBD has
one, the OPEN.

THE RULES AND THE PASS BAR BELOW WERE WRITTEN AND COMMITTED BEFORE ANY RESULT.

Because ~40 rules are tried at once, some will pass by luck. So the bar has two
parts:
  DEV  (2021-24): 30+ plays, ROI above 0, up in 3 of 4 seasons
                  (opener rules: 30+ plays 2021-25 and up in most seasons with plays)
  HOLD (2025):    still ROI above 0 in 2025, which the DEV step never looks at
Every rule also shows its CFP-only record and how often coin flips on the
same games would pass the DEV step ("luck").

Writes docs/data/postseason_all_lab.json and _detail.csv only. Touches nothing live.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import bowl_lab2 as b
from src.analysis import game_profile as gp
from src.analysis import totals_live as tl
from src.data import cfbd_client as cfbd

pff, sl = b.pff, b.sl
TEST, DEV, HOLD = b.TEST, [2021, 2022, 2023, 2024], 2025
U = b.U
S = np.sign
OUT = "docs/data/postseason_all_lab"


# ---------- inputs ----------
def call(fn):
    for i in range(4):
        try:
            return fn()
        except pff.PFFError as e:
            if e.status in (401, 403) or i == 3:
                raise


def facet(path, s, w):
    return pd.DataFrame(pff._rows(call(lambda: pff._get(path, {"league": pff.LEAGUE, "season": s, "week": w}))))


def regulars_out(a, games, ps):
    """(game id, team) -> regulars who sat (same definition as bowl_lab3 / the live tracker)."""
    res = {}
    for s in TEST:
        try:
            with ThreadPoolExecutor(4) as ex:
                gs = {w: g for w, g in zip(range(7, 34), ex.map(lambda w: call(lambda: pff.get_games(s, w)), range(7, 34))) if not g.empty}
                O = dict(zip(gs, ex.map(lambda w: facet("/v1/facet/offense/summary", s, w), gs)))
                D = dict(zip(gs, ex.map(lambda w: facet("/v1/facet/defense/summary", s, w), gs)))
        except Exception as e:
            print("  PFF", s, "failed:", e, flush=True)
            continue
        tag = lambda z: pd.concat([x.assign(week=w, season=s) for w, x in z.items() if len(x)], ignore_index=True)
        g, o, d = pd.concat(gs.values()), tag(O), tag(D)
        fid = {t: i for i, t in sl.franchise_to_school(o, ps, games[games.season == s])[["franchise_id", "team"]].values}
        kick = pd.concat([g[["week", x, "start"]].rename(columns={x: "fr"}) for x in ("home_franchise_id", "away_franchise_id")])
        kick["kick"] = pd.to_datetime(kick.start, utc=True, errors="coerce")
        kick = kick.dropna().drop_duplicates(["week", "fr"])
        sn = []
        for unit, t, c in (("off", o, "snap_counts_total" if "snap_counts_total" in o else "snap_counts_offense"), ("def", d, "snap_counts_defense")):
            sn.append(pd.DataFrame({"week": t.week, "fr": t.franchise_id, "pid": t.player_id, "pos": t.position.astype(str).str.upper(),
                                    "snaps": pd.to_numeric(t[c], errors="coerce").fillna(0), "unit": unit}))
        sn = pd.concat(sn); sn = sn[sn.snaps > 0]
        for r in a[a.season == s].itertuples():
            k0 = pd.to_datetime(r.startDate, utc=True)
            for team in (r.homeTeam, r.awayTeam):
                tk = kick[kick.fr == fid.get(team)]
                cur = tk[(tk.kick - k0).abs() <= pd.Timedelta(hours=48)]
                prev = tk[tk.kick < k0 - pd.Timedelta(hours=48)].sort_values("kick").week.tolist()[-6:]
                if cur.empty or len(prev) < 4:
                    continue
                t = sn[sn.fr == fid[team]]; now = t[t.week == cur.week.iloc[0]]
                if now.groupby("unit").size().min() < 11 or now.unit.nunique() < 2:
                    continue
                n, active = 0, set(t[t.week.isin(prev[-2:])].pid)
                for unit in ("off", "def"):
                    rec = t[t.week.isin(prev) & (t.unit == unit)]
                    share = rec.groupby("pid").snaps.sum() / (rec.snaps.sum() / 11)
                    qb = set(rec[rec.pos == "QB"].pid) if unit == "off" else set()
                    n += sum(1 for p, v in share.items() if v >= .5 and p in active and p not in set(now.pid) and p not in qb)
                res[(r.id, team)] = n
        print("  regulars", s, sum(1 for k in res if k[0] in set(a[a.season == s].id)), "teams", flush=True)
    return res


def final_ap():
    """(season, school) -> rank in the last regular-season AP poll."""
    out = {}
    for y in TEST:
        polls = [w for w in cfbd._get("/rankings", {"year": y, "seasonType": "regular"})]
        if not polls:
            continue
        last = max(polls, key=lambda w: int(w["week"]))
        for p in last.get("polls", []):
            if p.get("poll") == "AP Top 25":
                out.update({(y, r["school"]): int(r["rank"]) for r in p.get("ranks", [])})
    return out


def last_ats(f, lines):
    """(game id, team) -> that team's cover margin in its last regular-season game."""
    g = f[~f.post].merge(lines[["id", "market_spread_home"]], on="id", how="inner").dropna(subset=["market_spread_home", "margin"])
    rows = []
    for r in g.itertuples():
        c = r.margin + r.market_spread_home
        rows += [(r.season, r.startDate, r.homeTeam, c), (r.season, r.startDate, r.awayTeam, -c)]
    t = pd.DataFrame(rows, columns=["season", "start", "team", "cover"])
    t["start"] = pd.to_datetime(t.start, utc=True)
    return t.sort_values("start").groupby(["season", "team"]).cover.last().to_dict()


# ---------- grading ----------
def spread_bets(a, side, col):
    return b.spread_bets(a, side, col)


def total_bets(a, side, col):
    return b.total_bets(a, side, col)


def totals_side(a, pcol, col):
    return b.totals_side(a, pcol, col)


def judge(d, opener=False):
    dev, hold = d[d.season.isin(DEV)], d[d.season == HOLD]
    if opener:
        seas = d.groupby("season").units.sum()
        ok_dev = bool(len(d) >= 30 and d.units.sum() > 0 and (seas > 0).sum() > len(seas) / 2)
    else:
        ok_dev = bool(len(dev) >= 30 and dev.units.sum() > 0 and (dev.groupby("season").units.sum() > 0).sum() >= 3)
    ok_hold = bool(len(hold) > 0 and hold.units.sum() > 0)
    return ok_dev, ok_hold


def luck(d, n=5000):
    dev = d[d.season.isin(DEV)]
    if len(dev) < 30:
        return 0.0
    rng = np.random.default_rng(1)
    live = (dev.result != "P").values
    codes, _ = pd.factorize(dev.season)
    u = np.where(rng.random((n, len(dev))) < .5, U["W"], -1.0) * live
    seas = np.stack([u[:, codes == k].sum(1) for k in range(codes.max() + 1)], 1)
    return round(float(((u.sum(1) > 0) & ((seas > 0).sum(1) >= 3)).mean()), 3)


def main():
    f, games, ps, lines = b.build()
    a = b.score(f, lines)
    a = a.drop_duplicates("id")
    print(len(a), "postseason games scored", flush=True)

    # side inputs
    reg = regulars_out(a, games, ps)
    ap = final_ap()
    ats = last_ats(f, lines)
    co, pre = b.coaches(), b.preseason()
    for sd, tc in (("h", "homeTeam"), ("a", "awayTeam")):
        a[sd + "_reg"] = [reg.get((i, t), np.nan) for i, t in zip(a.id, a[tc])]
        a[sd + "_ap"] = [ap.get((int(s), t), np.nan) for s, t in zip(a.season, a[tc])]
        a[sd + "_ats"] = [ats.get((int(s), t), np.nan) for s, t in zip(a.season, a[tc])]
        a[sd + "_coach"] = [{True: 1.0, False: 0.0}.get(co.get((int(s), t)), np.nan) for s, t in zip(a.season, a[tc])]
        a[sd + "_pre"] = [pre.get(int(s), {}).get(t, 99) if pre.get(int(s)) else np.nan for s, t in zip(a.season, a[tc])]
    a["g_reg"] = a.a_reg - a.h_reg                                   # + favors home (home missing fewer)
    a["g_coach"] = (a.a_coach - a.h_coach).where(~a.playoff, 0)
    a["qb_gap"] = a.away_qb_out.fillna(0) - a.home_qb_out.fillna(0)  # box score: who actually started
    both_ranked = a.h_ap.notna() & a.a_ap.notna()

    C, O = "market_spread_home", "market_spread_open_home"
    TC, TO = "market_over_under", "market_over_under_open"
    a["edge_c"] = a.m + a[C]
    a["edge_o"] = a.m + a[O]
    model_c = S(a.edge_c).where((a.edge_c.abs() >= 1.9) & (a[C].abs() < 20))
    model_o = S(a.edge_o).where((a.edge_o.abs() >= 1.9) & (a[O].abs() < 20))
    moved = (a[O] - a[C]) * model_o                                   # + = line moved toward the model's side
    fav_c = -S(a[C])                                                  # +1 = home is the favorite

    def top10(edge, side):
        keep = pd.Series(False, index=a.index)
        for s in TEST:
            m = (a.season == s) & side.notna()
            keep[edge[m].abs().sort_values(ascending=False).index[:10]] = True
        return side.where(keep)

    gap3 = S(a.g_reg).where(a.g_reg.abs() >= 3)
    # contrarian: the team that covered its last game by 14+ gets faded; the team that missed by 14+ gets backed
    fade_hot = (a.h_ats >= 14).astype(int) * -1 + (a.a_ats >= 14).astype(int)
    back_cold = (a.h_ats <= -14).astype(int) - (a.a_ats <= -14).astype(int)
    fade_top10_fav = pd.Series(np.where((fav_c == 1) & (a.h_ap <= 10), -1, np.where((fav_c == -1) & (a.a_ap <= 10), 1, 0)), index=a.index)
    hd, ad = (a.h_pre <= 15) & (a.a_pre > 25), (a.a_pre <= 15) & (a.h_pre > 25)

    R = {}  # name -> (bets, opener?)
    # --- spreads: the live model and its card rules
    R["S01 model 1.9+ (close)"] = (spread_bets(a, model_c, C), False)
    R["S02 model 1.9+ (open)"] = (spread_bets(a, model_o, O), True)
    R["S03 card: top 10 edges per postseason (open)"] = (spread_bets(a, top10(a.edge_o, model_o), O), True)
    R["S04 model at open, pass if line moved away"] = (spread_bets(a, model_o.where(moved >= 0), O), True)
    R["S05 model edge 1.9-5 (close)"] = (spread_bets(a, model_c.where(a.edge_c.abs() < 5), C), False)
    R["S06 model edge 5-10 (close)"] = (spread_bets(a, model_c.where((a.edge_c.abs() >= 5) & (a.edge_c.abs() < 10)), C), False)
    R["S07 model edge 10+ (close)"] = (spread_bets(a, model_c.where(a.edge_c.abs() >= 10), C), False)
    R["S08 fade the model 1.9+ (close)"] = (spread_bets(a, -model_c, C), False)
    R["S09 model on the favorite (close)"] = (spread_bets(a, model_c.where(model_c == fav_c), C), False)
    R["S10 model on the underdog (close)"] = (spread_bets(a, model_c.where(model_c == -fav_c), C), False)
    R["S11 big-dog watch: model on a 28-34.5 dog"] = (spread_bets(a, model_c.where((a[C].abs() >= 28) & (a[C].abs() <= 34.5) & (model_c == -fav_c)), C), False)
    q = a.edge_c.abs() >= 1.9
    R["S12 model, both QBs started (close)"] = (spread_bets(a, S(a.edge_c).where(q & (a[C].abs() < 20) & (a.qb_gap == 0) & (a.home_qb_out.fillna(0) + a.away_qb_out.fillna(0) == 0)), C), False)
    # --- spreads: situational
    R["S13 every favorite (close)"] = (spread_bets(a, fav_c, C), False)
    R["S14 every underdog (close)"] = (spread_bets(a, -fav_c, C), False)
    R["S15 favorite, both teams ranked (close)"] = (spread_bets(a, fav_c.where(both_ranked), C), False)
    R["S16 starter gap 3+ (close)"] = (spread_bets(a, gap3, C), False)
    R["S17 starter gap 3+ (open)"] = (spread_bets(a, gap3, O), True)
    R["S18 starter gap 3+ and model agrees"] = (spread_bets(a, gap3.where(S(a.edge_c) == gap3), C), False)
    R["S19 starter gap 2+ (close)"] = (spread_bets(a, S(a.g_reg).where(a.g_reg.abs() >= 2), C), False)
    R["S20 back the team whose QB started vs one whose QB sat"] = (spread_bets(a, S(a.qb_gap).where(a.qb_gap != 0), C), False)
    R["S21 fade a coaching change (non-playoff)"] = (spread_bets(a, S(a.g_coach).where(a.g_coach != 0), C), False)
    R["S22 fade preseason top-15 vs unranked (non-playoff)"] = (spread_bets(a[~a.playoff], (ad.astype(int) - hd.astype(int))[~a.playoff], C), False)
    R["S23 fade a team off a 14+ ATS cover"] = (spread_bets(a, S(fade_hot).where(fade_hot != 0), C), False)
    R["S24 back a team off a 14+ ATS loss"] = (spread_bets(a, S(back_cold).where(back_cold != 0), C), False)
    R["S25 fade a favored top-10 team"] = (spread_bets(a, fade_top10_fav.where(fade_top10_fav != 0), C), False)
    R["S26 rest edge 6+ days"] = (spread_bets(a, S(a.rest_diff).where(a.rest_diff.abs() >= 6), C), False)
    R["S27 model + contrarian agree"] = (spread_bets(a, model_c.where((model_c == S(fade_hot + back_cold + fade_top10_fav)) & ((fade_hot + back_cold + fade_top10_fav) != 0)), C), False)

    # --- totals
    tl_c = totals_side(a, "pt_live", TC)
    tl_o = totals_side(a, "pt_live", TO)
    tedge = a.pt_live - a[TC]
    wind = a.wind_speed.fillna(0)
    a_grade = (tl_c == -1) & ((-tedge >= 7) | ((-tedge >= 5) & (wind >= tl.WIND_GRADE_MPH)))
    R["T01 live totals rules (close)"] = (total_bets(a, tl_c, TC), False)
    R["T02 live totals rules (open)"] = (total_bets(a, tl_o, TO), True)
    R["T03 live totals: unders only"] = (total_bets(a, tl_c.where(tl_c == -1), TC), False)
    R["T04 live totals: overs only"] = (total_bets(a, tl_c.where(tl_c == 1), TC), False)
    R["T05 live totals: A-grade unders"] = (total_bets(a, tl_c.where(a_grade), TC), False)
    R["T06 bowl-trained totals model"] = (total_bets(a, totals_side(a, "pt_bowl", TC), TC), False)
    R["T07 every under"] = (total_bets(a, pd.Series(-1, index=a.index), TC), False)
    R["T08 under, both teams ranked"] = (total_bets(a, pd.Series(-1, index=a.index).where(both_ranked), TC), False)
    R["T09 under, total 60+"] = (total_bets(a, pd.Series(-1, index=a.index).where(a[TC] >= 60), TC), False)
    R["T10 over, indoor game"] = (total_bets(a, pd.Series(1, index=a.index).where(a.game_indoors.fillna(0) > 0), TC), False)
    R["T11 under, 3+ regulars out on offense+defense combined (6+)"] = (total_bets(a, pd.Series(-1, index=a.index).where((a.h_reg + a.a_reg) >= 6), TC), False)
    R["T12 under, a starting QB sat"] = (total_bets(a, pd.Series(-1, index=a.index).where((a.home_qb_out.fillna(0) + a.away_qb_out.fillna(0)) > 0), TC), False)

    out = {"games": len(a), "cfp_games": int(a.playoff.sum()),
           "coverage": {c: int(a[c].notna().sum()) for c in ("m", C, O, TC, TO, "h_reg", "h_ap", "h_ats")},
           "openers_by_season": {str(k): int(v) for k, v in a.groupby("season")[O].count().items()},
           "rules": {}}
    detail = []
    for k, (d, opener) in R.items():
        ok_dev, ok_hold = judge(d, opener)
        out["rules"][k] = {
            "all": {**gp.summarize(d, k), "seasons_up": int((d.groupby("season").units.sum() > 0).sum())},
            "dev_2021_24": gp.summarize(d[d.season.isin(DEV)], "dev"),
            "hold_2025": gp.summarize(d[d.season == HOLD], "2025"),
            "cfp": gp.summarize(d[d.playoff], "CFP"),
            "opener_rule": opener, "pass_dev": ok_dev, "pass_hold": ok_hold, "PASS": ok_dev and ok_hold,
            "luck_dev_pass_rate": luck(d) if not opener else None,
        }
        detail.append(d.assign(rule=k)[["rule", "season", "id", "homeTeam", "awayTeam", "playoff", "side", "result", "units"]])
    lucks = [v["luck_dev_pass_rate"] for v in out["rules"].values() if v["luck_dev_pass_rate"] is not None]
    out["expected_dev_passes_by_luck"] = round(float(sum(lucks)), 1)
    out["dev_passes"] = [k for k, v in out["rules"].items() if v["pass_dev"]]
    out["full_passes"] = [k for k, v in out["rules"].items() if v["PASS"]]
    json.dump(out, open(OUT + ".json", "w"), indent=1, default=str)
    pd.concat(detail).to_csv(OUT + "_detail.csv", index=False)
    rows = [{**v["all"], "group": k} for k, v in out["rules"].items()]
    gp.print_rows("ALL POSTSEASON 2021-25", rows)
    print("\nDEV passes:", out["dev_passes"])
    print("FULL passes (DEV + 2025 holdout):", out["full_passes"])
    print("Expected DEV passes from luck alone:", out["expected_dev_passes_by_luck"])


if __name__ == "__main__":
    main()
