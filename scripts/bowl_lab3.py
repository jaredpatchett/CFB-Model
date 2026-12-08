#!/usr/bin/env python3
"""
Bowl lab 3 (12/8/2026): is bowl_lab2's opt-out result real or a blowout artifact?
In a blowout the winner's backups play, so fewer of them look "missing". Here
only REGULARS count: 50%+ of the unit's snaps in the last 6 games (by the 11-man
count), active in the last 2. They start, so the score can't change whether they
took a snap. Same bet (top third by gap, fuller team, closing line).
Also: coach rule split by whether the opt-out rule agrees. Writes results only.
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import bowl_lab2 as b
from src.analysis import game_profile as gp
pff, sl = b.pff, b.sl


def call(fn):
    for i in range(4):
        try:
            return fn()
        except pff.PFFError as e:
            if e.status in (401, 403) or i == 3: raise


def facet(path, s, w):
    return pd.DataFrame(pff._rows(call(lambda: pff._get(path, {"league": pff.LEAGUE, "season": s, "week": w}))))


f, games, ps, lines = b.build()
a = f[f.post & f.season.isin(b.TEST)].merge(lines, on="id").copy()
res, fails = {}, 0
for s in b.TEST:
    with ThreadPoolExecutor(4) as ex:
        gs = {w: g for w, g in zip(range(7, 34), ex.map(lambda w: call(lambda: pff.get_games(s, w)), range(7, 34))) if not g.empty}
        O = dict(zip(gs, ex.map(lambda w: facet("/v1/facet/offense/summary", s, w), gs)))
        D = dict(zip(gs, ex.map(lambda w: facet("/v1/facet/defense/summary", s, w), gs)))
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
            if cur.empty or len(prev) < 4: continue
            t = sn[sn.fr == fid[team]]; now = t[t.week == cur.week.iloc[0]]
            if now.groupby("unit").size().min() < 11 or now.unit.nunique() < 2: continue
            n = 0
            active = set(t[t.week.isin(prev[-2:])].pid)
            for unit in ("off", "def"):
                rec = t[t.week.isin(prev) & (t.unit == unit)]
                share = rec.groupby("pid").snaps.sum() / (rec.snaps.sum() / 11)
                qb = set(rec[rec.pos == "QB"].pid) if unit == "off" else set()
                n += sum(1 for p, v in share.items() if v >= .5 and p in active and p not in set(now.pid) and p not in qb)
            res[(r.id, team)] = n
    print(s, sum(1 for k in res if k[0] in set(a[a.season == s].id)), "teams", flush=True)
h = pd.Series([res.get((i, t), np.nan) for i, t in zip(a.id, a.homeTeam)], a.index)
w = pd.Series([res.get((i, t), np.nan) for i, t in zip(a.id, a.awayTeam)], a.index)
gap = w - h; S = np.sign(gap); y = a.margin + a.market_spread_home
co = b.coaches()
cg = pd.Series([float(co.get((int(s), x)) or 0) - float(co.get((int(s), z)) or 0) for s, x, z in zip(a.season, a.awayTeam, a.homeTeam)], a.index)
cg = cg.where(~a.playoff, 0)
R = {f"regulars gap {k}+": b.spread_bets(a, S.where(gap.abs() >= k)) for k in (1, 2, 3, 4, 5)}
R["PRIMARY top third"] = b.spread_bets(a, S.where(b.top_third(gap.abs())))
R["coach only, no 2+ starter gap agreeing"] = b.spread_bets(a, np.sign(cg).where(gap * np.sign(cg) < 2))
R["coach and 2+ starter gap agree"] = b.spread_bets(a, np.sign(cg).where(gap * np.sign(cg) >= 2))
top = R["PRIMARY top third"]
R["primary vs the open"] = b.spread_bets(a, S.where(b.top_third(gap.abs())), "market_spread_open_home")
mv = ((a.market_spread_open_home - a.market_spread_home) * S)[gap.abs() >= 2].dropna()
out = {"teams": len(res), "top_third_cut": float(gap.abs().quantile(2/3)), "corr": round(float(gap.corr(y)), 3),
       "avg_missing": round(float(pd.concat([h, w]).mean()), 2), "line_move_toward_fuller": [len(mv), round(float(mv.mean()), 2) if len(mv) else None],
       "luck": b.luck(top), "rules": {k: {**gp.summarize(v, k), "pass": b.passes(v)} for k, v in R.items()}}
json.dump(out, open("docs/data/bowl_lab3.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
