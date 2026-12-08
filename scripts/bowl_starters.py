#!/usr/bin/env python3
"""
Bowl starters-out tracker (12/8/2026, Rod).

Backtest (docs: bowl-final-test-2026-12-08): back the team missing fewer
regulars. Gap of 3+: 50-26-3, +24.6% at the close, 2021-25 bowls. Tracked
here on its own; never part of the official record.

REGULAR  same as the backtest: not a QB, 50%+ of his unit's snaps over the
         team's last 6 games, played in one of the last 2. So a player lost
         weeks ago isn't a regular: the line already knows.
OUT      listed out in config/bowl_out.csv (status out), or Out / Doubtful on
         the injury report, if reported Nov 28 or later.
LIKELY   in the transfer portal (CFBD), or status likely in the CSV. Shown, but
         not counted in the gap.
         CSV status "playing" overrides everything.

Public repo: PFF snap numbers are never written, only names and positions.
Lives in scripts/, not src/, so an edit here doesn't retrain the models.
Reads docs/data/latest.json, writes docs/data/bowl_starters.json.
"""
import csv, json, os, sys
from collections import Counter
from datetime import datetime, timezone
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import pandas as pd

from src.analysis import bowls
from src.data import cfbd_client as cfbd, pff_client as pff
from src.data.injury_report import _initial_last
from src.features.pff_features import norm_name

OUT, LATEST, CSV = "docs/data/bowl_starters.json", "docs/data/latest.json", "config/bowl_out.csv"
GAP = 3
SEASON = 2026
ALIAS = {"Appalachian State Mountaineers": "App State", "North Dakota State Bison": "North Dakota State"}
BLOCK = {"Out", "Out For Season", "IR", "Doubtful"}


def facet(path, season, week):
    return pd.DataFrame(pff._rows(pff._get(path, {"league": pff.LEAGUE, "season": season, "week": week})))


def regulars(season, schools, now):
    """school -> [{player, pos, unit}]. Raises if any week fails: half a pull
    would quietly drop real starters."""
    parts, kicks = [], []
    for w in range(7, 34):
        g = pff.get_games(season, w)
        if g.empty:
            continue
        g["kick"] = pd.to_datetime(g["start"], utc=True, errors="coerce")
        g = g[g.kick < now - pd.Timedelta(hours=18)]
        if g.empty:
            continue
        for unit, path, cols in (("off", "/v1/facet/offense/summary", ("snap_counts_total", "snap_counts_offense")),
                                 ("def", "/v1/facet/defense/summary", ("snap_counts_defense",))):
            t = facet(path, season, w)
            if t.empty:
                continue
            c = next(x for x in cols if x in t.columns)
            parts.append(pd.DataFrame({"week": w, "fr": t.franchise_id, "pid": t.player_id, "player": t.player, "unit": unit,
                                       "pos": t.position.astype(str).str.upper(), "snaps": pd.to_numeric(t[c], errors="coerce").fillna(0)}))
        kicks += [pd.DataFrame({"week": w, "fr": g[x], "kick": g.kick}) for x in ("home_franchise_id", "away_franchise_id")]
    sn, kk = pd.concat(parts), pd.concat(kicks).dropna().drop_duplicates(["week", "fr"])
    sn = sn[sn.snaps > 0].merge(kk, on=["week", "fr"])
    # PFF franchise -> school: majority vote of names on CFBD's rosters
    ro = cfbd.get_roster(season)
    ro["n"] = [norm_name(f"{a} {b}") for a, b in zip(ro.firstName, ro.lastName)]
    ro = ro[ro.groupby("n").team.transform("nunique") == 1].drop_duplicates("n")
    name_team = dict(zip(ro.n, ro.team))
    best = {}
    for fr, t in sn.groupby("fr"):
        v = Counter(name_team.get(norm_name(p)) for p in t.player.unique())
        v.pop(None, None)
        if v:
            team, n = v.most_common(1)[0]
            if n >= 10 and n / sum(v.values()) >= .6 and n > best.get(team, (0, 0))[1]:
                best[team] = (fr, n)
    out = {}
    for s in schools:
        if s not in best:
            continue
        t = sn[sn.fr == best[s][0]]
        wk = t.drop_duplicates("week").sort_values("kick").week.tolist()[-6:]
        if len(wk) < 4:
            continue
        active, rows = set(t[t.week.isin(wk[-2:])].pid), []
        for unit in ("off", "def"):
            r = t[t.week.isin(wk) & (t.unit == unit)]
            share = r.groupby("pid").snaps.sum() / (r.snaps.sum() / 11)
            info = r.sort_values("kick").drop_duplicates("pid", keep="last").set_index("pid")
            rows += [{"player": info.player[p], "pos": info.pos[p], "unit": unit} for p in share.sort_values(ascending=False).index
                     if share[p] >= .5 and p in active and not (unit == "off" and info.pos[p] == "QB")]
        out[s] = rows
    return out


def news(school, injuries, portal):
    """norm name -> (status, why, date); plus Covers' initial + last names."""
    full, short = {}, {}
    for i in injuries:
        if i["school"] == school and i["status"] in BLOCK:
            # Only reports from after the regular season ended: an old "Out" on
            # a player who has since played would count a healthy starter as missing.
            d = pd.to_datetime(f"{str(i.get('reported')).split(',')[-1].strip()} {SEASON}", errors="coerce")
            k = _initial_last(i["player"])
            if k and pd.notna(d) and (d.month == 12 or d.month == 1 or (d.month == 11 and d.day >= 28)):
                short[k] = ("out", f"{i['status']}: {i.get('injury') or 'undisclosed'}", i.get("reported"))
    for p in portal:
        if p["origin"] == school:
            full[p["n"]] = ("likely", "Transfer portal", p["date"])
    with open(CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["school"].strip() == school:
                full[norm_name(r["player"])] = (r["status"].strip(), r["note"].strip(), r["as_of"].strip())
    return full, short


def mark(rows, full, short):
    n_short = Counter(_initial_last(r["player"]) for r in rows)
    used, out = set(), []
    for r in rows:
        n, k = norm_name(r["player"]), _initial_last(r["player"])
        hit = full.get(n) or (short.get(k) if n_short[k] == 1 else None)
        if n in full:
            used.add(n)
        out.append({**r, "status": hit[0] if hit and hit[0] in ("out", "likely") else "in",
                    "why": hit[1] if hit else None, "as_of": hit[2] if hit else None})
    return out, used


def get_portal(season):
    rows = []
    try:
        for p in cfbd._get("/player/portal", {"year": season + 1}):
            d = str(p.get("transferDate") or "")[:10]
            if d >= f"{season}-11-01":
                rows.append({"origin": p.get("origin"), "n": norm_name(f"{p.get('firstName')} {p.get('lastName')}"), "date": d})
    except Exception as e:
        print(f"  [warn] no portal list ({type(e).__name__})")
        return rows, False
    return rows, True


def main():
    data = json.load(open(LATEST))
    season = int(data.get("current_season_year") or 2026)
    now = pd.Timestamp.now(tz="UTC")
    try:
        old = json.load(open(OUT))
    except Exception:
        old = {}
    for g in data["games"]:
        for s in ("home", "away"):
            x = g.get(f"{s}_school") or g[f"{s}_team"]
            g[s] = ALIAS.get(x, x)
    games = [g for g in data["games"] if bowls.is_postseason(g["commence_time"]) and pd.to_datetime(g["commence_time"], utc=True) > now]
    schools = {g[s] for g in games for s in ("home", "away")}
    regs, regs_at = old.get("regulars") or {}, old.get("regulars_at")
    if schools:
        try:
            regs = {**regs, **regulars(season, schools, now)}
            regs_at = now.isoformat()
        except Exception as e:
            print(f"  [warn] PFF starters not refreshed ({type(e).__name__}: {e}); using the last list")
    print(f"  regulars for {len(schools & set(regs))} of {len(schools)} bowl teams; missing {sorted(schools - set(regs))}")
    portal, portal_ok = get_portal(season)
    print(f"  portal: {len(portal)} entries since Nov 1")
    plays, rows, unmatched = old.get("plays") or {}, [], []
    for g in games:
        t = {}
        for s in ("home", "away"):
            full, short = news(g[s], data.get("injuries") or [], portal)
            lst, used = mark(regs.get(g[s]) or [], full, short)
            unmatched += [f"{g[s]}: {n}" for n, v in full.items() if n not in used and v[1] != "Transfer portal"]
            t[s] = {"school": g[s], "known": bool(lst), "starters": lst, "out": sum(x["status"] == "out" for x in lst),
                    "likely": sum(x["status"] == "likely" for x in lst)}
        both = t["home"]["known"] and t["away"]["known"]
        gap = t["away"]["out"] - t["home"]["out"] if both else None
        side = None if not gap else ("home" if gap > 0 else "away")
        line = g.get("spread_home")
        r = {"kickoff": g["commence_time"], "bowl": g.get("bowl"), "home": t["home"], "away": t["away"], "gap": abs(gap) if both else None,
             "side": side, "line": None if side is None or line is None else (line if side == "home" else -line), "qualifies": bool(both and abs(gap) >= GAP)}
        pg = (t["away"]["out"] + t["away"]["likely"] - t["home"]["out"] - t["home"]["likely"]) if both else 0
        # could reach the gap if everyone listed as likely really sits
        r["possible"] = abs(pg) if abs(pg) >= GAP and not r["qualifies"] else None
        rows.append(r)
        key = f"{g['home']}|{g['away']}|{g['commence_time'][:10]}"
        # Followed to kickoff and graded at the last line seen (the backtest is at the close).
        if r["qualifies"] and r["line"] is not None:
            plays[key] = {**plays.get(key, {"first_at": now.isoformat(), "first_line": r["line"]}), "home": g["home"], "away": g["away"],
                          "kickoff": r["kickoff"], "side": side, "line": r["line"], "gap": r["gap"], "live": True}
        elif key in plays:
            plays[key]["live"] = False
    try:
        done = cfbd.get_games(season, season_type="postseason").dropna(subset=["homePoints", "awayPoints"])
    except Exception:
        done = pd.DataFrame()
    for p in plays.values():
        if p.get("result") or not p.get("live"):
            continue
        for _, x in done.iterrows():
            if {x.homeTeam, x.awayTeam} == {p["home"], p["away"]} and abs(pd.to_datetime(x.startDate, utc=True) - pd.to_datetime(p["kickoff"], utc=True)) < pd.Timedelta(days=2):
                team = p[p["side"]]
                c = (x.homePoints - x.awayPoints) * (1 if x.homeTeam == team else -1) + p["line"]
                p["result"] = "P" if c == 0 else ("W" if c > 0 else "L")
    rows.sort(key=lambda r: (not r["qualifies"], -(r["possible"] or 0), -(r["gap"] or 0), r["kickoff"]))
    res = Counter(p.get("result") for p in plays.values())
    json.dump({"updated": datetime.now(timezone.utc).isoformat(), "regulars_at": regs_at, "portal_ok": portal_ok, "gap_needed": GAP, "games": rows,
               "record": {k.lower(): res.get(k, 0) for k in "WLP"}, "plays": plays, "regulars": regs, "not_regulars": unmatched}, open(OUT, "w"), indent=1)
    print("  news on players who aren't regulars:", unmatched)
    for r in rows:
        if r["gap"] or r["possible"]:
            print(f"  gap {r['gap']}  {r['away']['school']} ({r['away']['out']}+{r['away']['likely']}) at {r['home']['school']} ({r['home']['out']}+{r['home']['likely']})")


if __name__ == "__main__":
    main()
