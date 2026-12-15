"""College Football Playoff bracket (12/2026, Rod) -- for fun only.

Prices every possible matchup between the 12 playoff teams with the same
model that prices the real games, so the dashboard's CFP Bracket tab can
simulate the bracket and let you click winners in. Never touches the Bet
Card, bowl watch or any graded record.

  * First round: on the higher seed's campus (home field counts).
  * Quarterfinals, semifinals and the title game: neutral site.
  * Finished playoff games (from CFBD's postseason schedule) lock in the winner.

Layout (fixed by the 12-team format):
  R1:  g1 = 12 @ 5,  g2 = 9 @ 8,  g3 = 11 @ 6,  g4 = 10 @ 7
  QF:  q1 = 4 v g1,  q2 = 1 v g2,  q3 = 3 v g3,  q4 = 2 v g4
  SF:  s1 = q1 v q2, s2 = q3 v q4
  F:   f  = s1 v s2
"""
import json
import os
from itertools import combinations

import pandas as pd

BRACKET_PATH = "config/cfp_bracket.json"
FIRST_ROUND = [(12, 5), (9, 8), (11, 6), (10, 7)]   # (away/lower seed, home/higher seed)


def load_bracket(path: str = BRACKET_PATH):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        b = json.load(f)
    seeds = {int(k): v for k, v in (b.get("seeds") or {}).items()}
    if sorted(seeds) != list(range(1, 13)):
        raise ValueError(f"{path} needs seeds 1-12, got {sorted(seeds)}")
    return {"season": b.get("season"), "seeds": seeds}


def _results(post_df, schools, norm):
    """Finished games between two playoff teams -> {frozenset: winner school}."""
    out = {}
    if post_df is None or post_df.empty or "homePoints" not in post_df.columns:
        return out
    by_norm = {norm(s): s for s in schools}
    for _, r in post_df.iterrows():
        h, a = by_norm.get(norm(str(r.get("homeTeam")))), by_norm.get(norm(str(r.get("awayTeam"))))
        if not h or not a:
            continue
        hp, ap = r.get("homePoints"), r.get("awayPoints")
        if pd.isna(hp) or pd.isna(ap) or hp == ap:
            continue
        if "completed" in r and r.get("completed") is False:
            continue
        out[frozenset({h, a})] = {"winner": h if hp > ap else a,
                                  "score": f"{int(max(hp, ap))}-{int(min(hp, ap))}",
                                  "start": str(r.get("startDate") or "")}
    return out


def build(bracket, score_fn, team_meta, post_df=None, norm=lambda s: s, games_out=None):
    """score_fn(home, away, neutral) -> (home_margin, sigma, source) or None.
    team_meta(school) -> {'logo','color','abbr'}.
    games_out: the dashboard's priced games -- a first-round game that is
    already on the board uses the board's exact number so the two never
    disagree."""
    seeds = bracket["seeds"]
    schools = [seeds[s] for s in range(1, 13)]
    from scipy.stats import norm as _n

    board = {}
    for g in games_out or []:
        if g.get("has_model_line") and g.get("model_predicted_margin") is not None:
            board[(g.get("home_school"), g.get("away_school"))] = g

    pairs, missing = {}, []
    for a, b in combinations(schools, 2):
        r = score_fn(a, b, True)
        if r is None:
            missing.append(f"{a}-{b}")
            continue
        m, sd, src = r
        pairs[f"{a}|{b}"] = {"m": round(float(m), 2), "p": round(float(_n.cdf(m / sd)), 4), "src": src}

    first = {}
    for lo, hi in FIRST_ROUND:
        home, away = seeds[hi], seeds[lo]
        g = board.get((home, away))
        if g is not None:
            m, p, src = g["model_predicted_margin"], g["model_home_win_prob"], g.get("model_source")
        else:
            r = score_fn(home, away, False)
            if r is None:
                continue
            m, sd, src = r
            p = float(_n.cdf(m / sd))
        first[f"{away}|{home}"] = {"m": round(float(m), 2), "p": round(float(p), 4), "src": src,
                                    "spread_home": (g or {}).get("spread_home"),
                                    "kickoff": (g or {}).get("commence_time")}

    teams = []
    for s in range(1, 13):
        meta = team_meta(seeds[s]) or {}
        teams.append({"seed": s, "school": seeds[s], "abbr": meta.get("abbr"),
                      "logo": meta.get("logo"), "color": meta.get("color")})

    res = _results(post_df, schools, norm)
    return {
        "season": bracket.get("season"),
        "teams": teams,
        "pairs": pairs,          # "A|B" -> neutral-site margin for A (first-listed) and A's win chance
        "first_round": first,    # "away|home" -> home margin and home win chance, on campus
        "results": [{"teams": sorted(k), **v} for k, v in res.items()],
        "missing": missing,
    }
