"""
Bowl season (12/7/2026, Rod).

* Bowls and playoff games are WATCH ONLY while config.BOWL_BETS_LIVE is False:
  every play is logged and graded, none count as official. Even when it's on,
  a spread or total can't be official until BOTH starting QBs are confirmed in
  config/bowl_qb_status.csv:
      status  playing  the season's starter is confirmed to play
              out      confirmed out (the model is told)
              unclear  reported leaving / not settled -> stays on hold
* A bowl has no forecast until about a week out, and the spread model can't
  score without one, so it gets a neutral day until the forecast posts.
* Possible playoff matchups that aren't set yet are left off the board.
"""
import csv
import json
import os

import pandas as pd

import config

QB_PATH = "config/bowl_qb_status.csv"
LOG_PATH = "docs/data/bowl_watch.json"
NEUTRAL_WEATHER = {"temperature": 65.0, "wind_speed": 6.0, "precipitation": 0.0, "game_indoors": False}
MIN_EDGE, BIG_SPREAD = 1.9, 20


def is_postseason(kickoff) -> bool:
    """By date, so it still works if CFBD's bowl schedule is down. Army-Navy
    (Dec 12, 2026) is the last regular-season game."""
    k = pd.to_datetime(kickoff, utc=True, errors="coerce")
    if pd.isna(k):
        return False
    return k.month == 1 or (k.month == 12 and k.day >= 14)


def held(kickoff) -> bool:
    return is_postseason(kickoff) and not getattr(config, "BOWL_BETS_LIVE", False)


def load_qb_status(path=QB_PATH) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["school"].strip(): {k: (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f) if r.get("school")}


def hold_reason(home, away, kickoff, qb) -> str:
    """Why this game's plays aren't official, or None."""
    if not is_postseason(kickoff):
        return None
    bits = []
    for s in (home, away):
        r = qb.get(s) or {}
        if r.get("status") in ("playing", "out"):
            continue
        bits.append(f"{s}: {r.get('qb')} {r.get('status')} ({r.get('note')})" if r else f"{s} QB not confirmed")
    if held(kickoff):
        bits.insert(0, "bowls are watch only")
    return "; ".join(bits) or None


def drop_unset_playoff_games(lines, matches_cfbd):
    """Books post every possible quarterfinal. A postseason game that isn't on
    CFBD's schedule, with a team that has another postseason game posted, is
    one of those -- not a set matchup."""
    if lines is None or lines.empty:
        return lines, 0
    post = lines["commence_time"].map(is_postseason)
    n = pd.concat([lines.loc[post, "home_team"], lines.loc[post, "away_team"]]).value_counts()
    drop = [bool(p) and not matches_cfbd(g) and (n.get(g["home_team"], 0) > 1 or n.get(g["away_team"], 0) > 1)
            for p, (_, g) in zip(post, lines.iterrows())]
    return lines[[not d for d in drop]].reset_index(drop=True), sum(drop)


def with_postseason(schedule_df, post_df):
    """Regular season + postseason. CFBD numbers every bowl 'week 1', so they
    are renumbered by date to sort after the regular season."""
    if post_df is None or post_df.empty:
        return schedule_df
    p = post_df.copy()
    start = pd.to_datetime(p["startDate"], utc=True, errors="coerce")
    p["week"] = 30 + (start - start.min()).dt.days.fillna(0).astype(int)
    p = p[p["homeTeam"].notna() & p["awayTeam"].notna()]
    return p if schedule_df is None or schedule_df.empty else pd.concat([schedule_df, p], ignore_index=True)


def upcoming_only(sched, now=None):
    """Rows to look a team's next opponent up in."""
    if sched is None or sched.empty or "startDate" not in sched.columns:
        return sched
    now = now or pd.Timestamp.now(tz="UTC")
    start = pd.to_datetime(sched["startDate"], utc=True, errors="coerce")
    return sched[start.isna() | (start > now - pd.Timedelta(hours=12))]


# ------------------------------------------------------------ spread watch log

def update_log(games, sched, normalize, now_iso, path=LOG_PATH):
    """Log every postseason spread the model would have flagged, at the line
    it was first flagged at, and grade the finished ones at that line."""
    try:
        log = json.load(open(path))
    except Exception:
        log = {"plays": {}}
    plays = log["plays"]
    now = pd.to_datetime(now_iso, utc=True)
    for g in games:
        k = pd.to_datetime(g.get("commence_time"), utc=True, errors="coerce")
        if not is_postseason(k) or k <= now or g.get("model_source") != "trained_model":
            continue
        line, m = g.get("spread_home"), g.get("model_predicted_margin")
        if line is None or pd.isna(line) or m is None:
            continue
        edge = m + line
        key = f"{g['home_team']}|{g['away_team']}|{g['commence_time']}"
        flagged = abs(edge) >= MIN_EDGE and abs(line) < BIG_SPREAD
        if key not in plays:
            if not flagged:
                continue
            plays[key] = {"home": g["home_team"], "away": g["away_team"], "home_school": g.get("home_school"), "away_school": g.get("away_school"),
                          "kickoff": g["commence_time"], "bowl": g.get("bowl"), "side": "home" if edge > 0 else "away",
                          "first_at": now_iso, "line_home": line, "margin": m}
        plays[key].update({"last_at": now_iso, "last_line_home": line, "last_margin": m, "hold": g.get("bowl_hold"), "still_flagged": bool(flagged)})
    s = sched if sched is not None else pd.DataFrame()
    if not s.empty and "homePoints" in s.columns:
        s = s.dropna(subset=["homePoints", "awayPoints"])
        start = pd.to_datetime(s["startDate"], utc=True, errors="coerce")
        for p in plays.values():
            if p.get("result"):
                continue
            k = pd.to_datetime(p["kickoff"], utc=True)
            h, a = normalize(str(p["home_school"])), normalize(str(p["away_school"]))
            for (_, r), st in zip(s.iterrows(), start):
                rh, ra = normalize(str(r["homeTeam"])), normalize(str(r["awayTeam"]))
                if {rh, ra} != {h, a} or pd.isna(st) or abs((st - k).total_seconds()) > 2 * 86400:
                    continue
                mar = float(r["homePoints"] - r["awayPoints"]) * (1 if rh == h else -1)
                c = (mar + float(p["line_home"])) * (1 if p["side"] == "home" else -1)
                p["result"] = "P" if c == 0 else ("W" if c > 0 else "L")
                p["units"] = {"P": 0.0, "W": round(100 / 110, 4), "L": -1.0}[p["result"]]
                break
    log["updated"] = now_iso
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(log, open(path, "w"), indent=1, default=str)
    return log


def record(plays) -> dict:
    d = [p for p in plays if p.get("result")]
    return {"w": sum(p["result"] == "W" for p in d), "l": sum(p["result"] == "L" for p in d),
            "p": sum(p["result"] == "P" for p in d), "units": round(sum(float(p.get("units") or 0) for p in d), 2)}
