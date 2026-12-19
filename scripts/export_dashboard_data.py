#!/usr/bin/env python3
"""
Build one consolidated, dashboard-ready JSON file from everything the
pipeline has already fetched: current game lines, current player props, and
team metadata (logos, colors, conference) from CFBD.

Written to docs/data/latest.json — deliberately OUTSIDE the gitignored
data/ directories, since this file (unlike raw pulls) is meant to be
committed to the repo so it can be read without needing GitHub API/artifact
access.

Usage:
  python scripts/export_dashboard_data.py --year 2025
"""
import argparse
import json
import math
import os
import re
import sys
import unicodedata
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from src.data import cfbd_client as cfbd
from src.data import odds_api_client
from src.data.injury_overrides import load_injury_overrides, get_team_override
from src.data.injury_report import (
    fetch_injuries, build_injury_index, match_player, team_injury_summary,
    BLOCKING_STATUSES, WARNING_STATUSES, fetched_at as injuries_fetched_at,
    load_status_overrides, apply_status_overrides,
)
from src.features.live_features import (
    build_current_season_form, score_with_trained_model, build_current_pace_returning,
    build_current_core_ratings, MIN_GAMES_FOR_TRAINED_MODEL, build_current_v2,
)
from src.features.live_player_features import (
    build_current_player_form, score_prop, MIN_GAMES_FOR_PROP_MODEL,
    project_player_fantasy, MIN_GAMES_FOR_FANTASY, build_current_defense_allowed,
    market_name_to_stat, _normalize_name, add_live_absences,
)
from src.features.player_features import STAT_MAP, pivot_player_game_stats
from src.features import pff_features
try:
    from src.features import matchup as matchup_features
except Exception:                  # the matchup labels are an extra; a run must never depend on them
    matchup_features = None
try:
    from src.features import defense_grades
except Exception:                  # matchup grades are an extra too
    defense_grades = None
from src.models import fair_odds as fo
from src.models.game_model import GameMarginModel
from src.models.props_model import PlayerStatModel
from src.analysis import clv as clv_tracking


def _normalize_team_name(name: str) -> str:
    """Best-effort normalization so 'Ohio State Buckeyes' (Odds API style)
    can match 'Ohio State' (CFBD 'school' field). Strips accents (e.g. CFBD's
    'San José State' -> 'san jose state') before stripping punctuation/case,
    then relies on substring/alias matching in build_team_lookup below."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", ascii_name.lower()).strip()


# Hand-maintained aliases for cases where Odds API and CFBD naming diverge
# enough that substring matching won't catch it. Add to this as mismatches
# are found in real data. Keys are normalized Odds API names.
TEAM_ALIASES = {
    "ole miss rebels": "ole miss",
    "usc trojans": "usc",
    "smu mustangs": "smu",
    "ucf knights": "ucf",
    "lsu tigers": "lsu",
    "byu cougars": "byu",
    "tcu horned frogs": "tcu",
    "unlv rebels": "unlv",
    "umass minutemen": "massachusetts",
}


def build_team_lookup(teams_df: pd.DataFrame) -> dict:
    """normalized CFBD school name -> {logo, color, alt_color, conference,
    mascot, abbreviation}. Indexed under BOTH the school-only form ('ohio
    state') and the school+mascot form ('ohio state buckeyes'), since the
    Odds API sends team names with the mascot attached but CFBD's 'school'
    field doesn't include it. See the note on match_team/match_sp_rating
    below for why this replaced substring matching."""
    lookup = {}
    for _, row in teams_df.iterrows():
        school = row.get("school")
        if not school:
            continue
        logos = row.get("logos")
        logo_url = None
        if isinstance(logos, list) and logos:
            logo_url = logos[0]
        mascot = row.get("mascot")
        record = {
            "school": school,
            "logo": logo_url,
            "color": row.get("color"),
            "alt_color": row.get("alt_color"),
            "conference": row.get("conference"),
            "mascot": mascot,
            "abbreviation": row.get("abbreviation"),
        }
        lookup[_normalize_team_name(school)] = record
        if mascot:
            lookup[_normalize_team_name(f"{school} {mascot}")] = record
    return lookup


def match_team(name: str, lookup: dict) -> dict:
    """EXACT match only (after normalizing + applying TEAM_ALIASES) against
    a lookup already indexed under both 'school' and 'school mascot' forms.

    History: an earlier version fell back to substring matching ('key in
    norm or norm in key') when an exact match failed, on the theory that it
    would only ever catch legitimate mascot-suffix mismatches (e.g. 'Ohio
    State Buckeyes' vs CFBD's 'Ohio State'). In real data it did much worse
    than that: 'houston' (Houston Cougars, FBS) is a substring of 'houston
    baptist huskies' (a different, non-FBS school); 'georgia' is a substring
    of 'west georgia wolves' (D-II, not FBS); 'north carolina' is a
    substring of 'north carolina at aggies' (NC A&T, FCS). Substring
    matching silently attached the wrong (unrelated) school's real data to
    each of these, which for the SP+ rating case (see match_sp_rating)
    produced wildly wrong model probabilities on exactly the long-shot lines
    where it's easiest to not notice. There is no reliable way to
    distinguish a legitimate mascot suffix from an unrelated school that
    happens to share a leading word using string heuristics alone — so
    instead of guessing, this only trusts an exact match against the known
    school/mascot forms (or a hand-verified TEAM_ALIASES entry). A team not
    found under either form is reported as unmatched, which is correct: if
    it's not FBS or CFBD spells it differently, we don't actually know its
    data and shouldn't fabricate a match."""
    if not name:
        return {}
    norm = _normalize_team_name(name)
    if norm in TEAM_ALIASES:
        norm = TEAM_ALIASES[norm]
    if norm in lookup:
        return lookup[norm]
    return {"school": name, "logo": None, "color": None, "alt_color": None,
            "conference": None, "mascot": None, "unmatched": True}


def build_sp_lookup(sp_df: pd.DataFrame, team_lookup: dict = None) -> dict:
    """normalized team name -> SP+ rating, for the fair-odds/EV preseason
    estimate. Indexed under both 'school' and 'school mascot' forms (using
    team_lookup's mascot data, since CFBD's SP+ endpoint returns bare school
    names with no mascot) so exact matching works the same way as
    build_team_lookup — see match_team's docstring for why this replaced
    substring matching."""
    lookup = {}
    if sp_df is None or sp_df.empty or "team" not in sp_df.columns:
        return lookup
    for _, row in sp_df.iterrows():
        team = row.get("team")
        rating = row.get("rating")
        if not team or pd.isna(rating):
            continue
        norm_school = _normalize_team_name(team)
        lookup[norm_school] = float(rating)
        if team_lookup is not None:
            meta = team_lookup.get(norm_school)
            mascot = meta.get("mascot") if meta else None
            if mascot:
                lookup[_normalize_team_name(f"{team} {mascot}")] = float(rating)
    return lookup


def match_sp_rating(name: str, lookup: dict):
    """EXACT match only — see match_team's docstring for why."""
    if not name:
        return None
    norm = _normalize_team_name(name)
    if norm in TEAM_ALIASES:
        norm = TEAM_ALIASES[norm]
    return lookup.get(norm)


def build_sp_splits_lookup(sp_df: pd.DataFrame, team_lookup: dict = None) -> dict:
    """normalized team name -> {off, def} SP+ sub-ratings, for the Power
    Ratings table's offense/defense diverging bar. CFBD's /ratings/sp
    endpoint returns these as nested 'offense.rating'/'defense.rating'
    fields (flattened by pd.json_normalize when fetch_historical_data.py
    saved the raw CSV) — no new API call needed, just reading columns that
    were already being fetched and ignored. Same school/mascot dual-keying
    as build_sp_lookup, for the same reason."""
    lookup = {}
    if sp_df is None or sp_df.empty or "team" not in sp_df.columns:
        return lookup
    has_off = "offense.rating" in sp_df.columns
    has_def = "defense.rating" in sp_df.columns
    if not (has_off and has_def):
        return lookup
    for _, row in sp_df.iterrows():
        team = row.get("team")
        off_r, def_r = row.get("offense.rating"), row.get("defense.rating")
        if not team or pd.isna(off_r) or pd.isna(def_r):
            continue
        norm_school = _normalize_team_name(team)
        splits = {"off": float(off_r), "def": float(def_r)}
        lookup[norm_school] = splits
        if team_lookup is not None:
            meta = team_lookup.get(norm_school)
            mascot = meta.get("mascot") if meta else None
            if mascot:
                lookup[_normalize_team_name(f"{team} {mascot}")] = splits
    return lookup


def match_sp_splits(name: str, lookup: dict):
    """EXACT match only — see match_team's docstring for why."""
    if not name:
        return None
    norm = _normalize_team_name(name)
    if norm in TEAM_ALIASES:
        norm = TEAM_ALIASES[norm]
    return lookup.get(norm)


def derive_abbr(name: str, cfbd_abbr: str = None) -> str:
    """Short team tag for the helmet/power-ratings UI. Prefers CFBD's own
    'abbreviation' field (e.g. 'OSU'); falls back to a simple
    first-letters-of-each-word heuristic if CFBD didn't provide one, rather
    than leaving the UI with nothing to show."""
    if cfbd_abbr:
        return str(cfbd_abbr).upper()
    if not name:
        return "?"
    words = [w for w in re.sub(r"[^A-Za-z0-9 ]", "", name).split() if w]
    if len(words) == 1:
        return words[0][:4].upper()
    return "".join(w[0] for w in words[:4]).upper()


def build_teams_export(games_out: list, team_lookup: dict, sp_lookup: dict, sp_splits_lookup: dict,
                        pace_returning_lookup: dict = None) -> list:
    """One entry per distinct team that appears in games_out AND has a real
    matched SP+ rating (i.e. is actually in the FBS SP+ database — the same
    scope as the Power Ratings table). Keyed by the EXACT team-name string
    used in games_out's home_team/away_team fields (the Odds API's
    'School Mascot' form), so the dashboard's own team lookup can match by
    plain string equality with no extra normalization step on the JS side.
    Teams without a real rating are deliberately left out rather than
    padded with fabricated numbers — the dashboard's own fallback (generic
    gray helmet, full name as the tag) handles that case.

    pace_returning_lookup: output of live_features.build_current_pace_returning
    (optional) — pace (plays/drive) and returning_production (0-1) are added
    when available for that team; simply omitted (None) otherwise, same
    "don't fabricate" policy as everything else here."""
    pace_returning_lookup = pace_returning_lookup or {}
    seen = {}
    for g in games_out:
        for side in ("home", "away"):
            name = g.get(f"{side}_team")
            if not name or name in seen:
                continue
            rating = match_sp_rating(name, sp_lookup)
            if rating is None:
                continue  # not in the FBS SP+ database — excluded, not faked
            meta = match_team(name, team_lookup)
            splits = match_sp_splits(name, sp_splits_lookup) or {}
            pr = pace_returning_lookup.get(meta.get("school")) or {}
            pace_val = pr.get("pace")
            ret_val = pr.get("returning_production")
            # Default to a neutral gray if CFBD didn't have a color on file —
            # keeps the helmet SVG from breaking on a null hex rather than
            # fabricating a team color.
            seen[name] = {
                "name": name,
                "abbr": derive_abbr(meta.get("school") or name, meta.get("abbreviation")),
                "conf": meta.get("conference"),
                "primary": meta.get("color") or "#8A94A3",
                "secondary": meta.get("alt_color") or "#E7EDF5",
                "net": round(rating, 2),
                "off_sp_rating": round(splits["off"], 2) if "off" in splits else None,
                "def_sp_rating": round(splits["def"], 2) if "def" in splits else None,
                "pace": round(pace_val, 2) if pd.notna(pace_val) else None,
                "returning_production": round(ret_val, 4) if pd.notna(ret_val) else None,
            }
    return list(seen.values())


def build_team_directory(team_lookup: dict) -> list:
    """Every FBS team CFBD returned -- not just this week's slate -- as
    {abbr, school, logo, primary, secondary}. The tracker needs this
    (10/2026): a tracked play is stored by team abbreviation ("MD +3.0 --
    VT at MD") and stays in the tracker for the whole season, but 'teams'
    above only covers teams with a game on the CURRENT slate, so a play on
    a team that is on a bye this week had no logo or color to draw. Same
    derive_abbr() as build_teams_export, so the abbreviation here is the
    exact string a tracked play was saved with. Where two schools share an
    abbreviation the first one wins and the clash is printed, rather than
    one silently getting the other's logo."""
    out, seen = [], {}
    for rec in team_lookup.values():
        school = rec.get("school")
        if not school:
            continue
        abbr = derive_abbr(school, rec.get("abbreviation"))
        if abbr in seen:
            if seen[abbr] != school:
                print(f"  [note] team directory: {school} and {seen[abbr]} share the abbreviation {abbr}; "
                      f"keeping {seen[abbr]}")
            continue
        seen[abbr] = school
        out.append({
            "abbr": abbr,
            "school": school,
            "logo": rec.get("logo"),
            "primary": rec.get("color"),
            "secondary": rec.get("alt_color"),
        })
    return sorted(out, key=lambda t: t["abbr"])


def build_neutral_site_lookup(games_df: pd.DataFrame) -> dict:
    """frozenset({normalized_home_school, normalized_away_school}) -> bool
    neutralSite, from CFBD's OWN /games endpoint (which knows the full
    season's schedule, including neutral-site openers, well before kickoff
    — this isn't derived from results). Keyed by an unordered pair (not
    home/away-specific) since we're only matching THIS pipeline's home/away
    labeling (from The Odds API) against CFBD's schedule to ask 'is this
    matchup on a neutral field', not trying to reconcile which provider's
    home/away designation is authoritative.

    The Odds API itself doesn't expose a neutral-site flag at all — that's
    the actual gap this closes. Without it, the preseason model was
    applying a home-field edge to every game uniformly, including true
    neutral-site openers (e.g. season-opening 'showcase' games), which
    misattributes an advantage to a team that doesn't have one there."""
    lookup = {}
    if games_df is None or games_df.empty:
        return lookup
    for _, row in games_df.iterrows():
        home, away = row.get("homeTeam"), row.get("awayTeam")
        neutral = row.get("neutralSite")
        if not home or not away or pd.isna(neutral):
            continue
        key = frozenset({_normalize_team_name(str(home)), _normalize_team_name(str(away))})
        lookup[key] = bool(neutral)
    return lookup


MODEL_INPUTS_LOG = "docs/data/model_inputs_log.csv"
MODEL_INPUT_LOG_FIXED = ["run_at", "home", "away", "commence_time", "spread_home", "model_margin",
                         "margin_weather_neutral", "model_source", "model_version", "missing_inputs",
                         "missing_inputs_upgraded"]


def append_model_inputs_log(rows: list, path: str) -> int:
    """Appends one row per priced game per run (10/2026): every input the
    trained model was handed, the margin it produced, and the margin with
    the weather set to a mild dry day. Lets day-to-day moves in a game's
    number be traced to the input that changed. CFBD-derived values only."""
    import csv
    from src.features.team_features_v2 import FEATURE_COLUMNS_V2
    if not rows:
        return 0
    cols = MODEL_INPUT_LOG_FIXED + list(FEATURE_COLUMNS_V2)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not new:
        # Columns added since the file was started: rewrite it once with the new header.
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != cols:
                old = list(rd)
                with open(path, "w", newline="") as g:
                    w0 = csv.DictWriter(g, fieldnames=cols, extrasaction="ignore")
                    w0.writeheader()
                    w0.writerows(old)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            out = {"run_at": now, "home": r.get("_home"), "away": r.get("_away"), "commence_time": r.get("_commence"),
                   "spread_home": r.get("_spread_home"), "model_margin": r.get("_margin"),
                   "margin_weather_neutral": r.get("_margin_weather_neutral"), "model_source": r.get("_source"),
                   "model_version": r.get("_version"), "missing_inputs": r.get("_missing"),
                   "missing_inputs_upgraded": r.get("_missing_upgraded")}
            for c in FEATURE_COLUMNS_V2:
                v = r.get(c)
                out[c] = round(v, 4) if isinstance(v, float) else v
            w.writerow(out)
    return len(rows)


def build_weather_lookup(weather_df: pd.DataFrame) -> dict:
    """frozenset({normalized_home_school, normalized_away_school}) ->
    {temperature, wind_speed, precipitation, game_indoors}, from CFBD's own
    GET /games/weather (Tier 1+). Same unordered-pair keying as
    build_neutral_site_lookup and for the same reason -- this pipeline's
    home/away labeling comes from The Odds API, a different provider than
    CFBD, so there's no shared game id to join on for LIVE games the way
    run_backtest.py can for historical ones; matching by team-name pair is
    the same approach already used everywhere else this pipeline crosses
    providers.

    CFBD's weather endpoint covers forecasts for upcoming games too, but
    only within its own forecast window -- a game more than a handful of
    days out will simply have no entry yet, which the caller treats as
    'not available yet,' not an error, same as every other live feature
    here."""
    lookup = {}
    if weather_df is None or weather_df.empty:
        return lookup
    w = weather_df.rename(columns={"windSpeed": "wind_speed", "gameIndoors": "game_indoors"})
    for _, row in w.iterrows():
        home, away = row.get("home_team") or row.get("homeTeam"), row.get("away_team") or row.get("awayTeam")
        if not home or not away:
            continue
        key = frozenset({_normalize_team_name(str(home)), _normalize_team_name(str(away))})
        entry = {}
        for field in ("temperature", "wind_speed", "precipitation", "game_indoors"):
            if field in row and pd.notna(row[field]):
                entry[field] = bool(row[field]) if field == "game_indoors" else float(row[field])
        if entry:
            lookup[key] = entry
    return lookup


def match_weather(home_school: str, away_school: str, lookup: dict) -> dict:
    """Returns this matchup's weather dict if CFBD has one on file yet
    (historical or forecast), or {} if not -- callers already treat missing
    weather fields as 'don't score with the trained model yet,' matching
    every other required-but-sometimes-unavailable live feature here."""
    if not home_school or not away_school:
        return {}
    key = frozenset({_normalize_team_name(home_school), _normalize_team_name(away_school)})
    return lookup.get(key) or {}


def build_bowl_lookup(post_df: pd.DataFrame) -> dict:
    """frozenset({home, away}) -> the game's name ('Rose Bowl', 'CFP
    Quarterfinal', ...) for CFBD postseason games (11/2026). Same unordered
    team-pair keying as the neutral-site lookup."""
    out = {}
    for _, row in post_df.iterrows():
        home, away = row.get("homeTeam"), row.get("awayTeam")
        if not home or not away or pd.isna(home) or pd.isna(away):
            continue
        note = row.get("notes")
        name = str(note).strip() if note is not None and not pd.isna(note) and str(note).strip() else "Bowl game"
        out[frozenset({_normalize_team_name(str(home)), _normalize_team_name(str(away))})] = {
            "name": name, "start": row.get("startDate"),
            "neutral": bool(row.get("neutralSite")) if not pd.isna(row.get("neutralSite")) else True}
    return out


def match_bowl(home_school: str, away_school: str, kickoff, lookup: dict):
    """The postseason entry for THIS game, or None. Only a game that is on
    CFBD's postseason schedule within 2 days of this kickoff counts, so a
    regular-season game between two teams that later meet in a bowl is never
    treated as a bowl (11/17/2026, Rod: nothing bowl-related until it is
    actually bowl season)."""
    e = match_neutral_site(home_school, away_school, lookup)
    if not e or not kickoff or not e.get("start"):
        return None
    try:
        a = pd.to_datetime(kickoff, utc=True)
        b = pd.to_datetime(e["start"], utc=True)
    except Exception:
        return None
    return e if abs((a - b).total_seconds()) <= 2 * 86400 else None


def match_neutral_site(home_school: str, away_school: str, lookup: dict):
    """Returns True/False if this matchup is found in CFBD's schedule,
    None if unknown (falls back to 'assume normal home game' at the call
    site — the pre-existing, documented behavior — rather than guessing)."""
    if not home_school or not away_school:
        return None
    key = frozenset({_normalize_team_name(home_school), _normalize_team_name(away_school)})
    return lookup.get(key)


def compute_fair_odds_fields(home_rating, away_rating, moneyline_home, moneyline_away, prior,
                              neutral_site=False, home_injury_adj=0.0, away_injury_adj=0.0,
                              trained_margin=None, trained_residual_std=None):
    """Returns a dict of model/EV fields, or a dict with has_model_line=False
    and a reason if either team's SP+ rating (or the book's moneyline) is
    missing — never fabricates a number when the inputs aren't there.

    home_injury_adj/away_injury_adj: manual points added directly to that
    team's own expected margin (see src/data/injury_overrides.py) — applied
    on top of the base margin regardless of source, since neither the
    preseason prior nor the trained model has any awareness of who's
    actually available to play. Defaults to 0.0 (no override).

    trained_margin/trained_residual_std: when provided (see
    src/features/live_features.py's score_with_trained_model — only
    non-None once both teams have enough real in-season games), this
    OVERRIDES the SP+-diff-plus-home-field preseason estimate as the base
    margin, since the trained GameMarginModel is the better tool once
    real in-season form exists (see fair_odds.py's module docstring).
    trained_residual_std should be the trained model's own residual_std
    (its calibration is different from the preseason prior's); falls back
    to prior['residual_std'] if not given. SP+ rating is STILL required
    either way — it's one of the trained model's own feature columns, not
    just a preseason-only input."""
    if home_rating is None or away_rating is None:
        return {"has_model_line": False, "no_line_reason": "missing_sp_rating"}
    if moneyline_home is None or moneyline_away is None or pd.isna(moneyline_home) or pd.isna(moneyline_away):
        return {"has_model_line": False, "no_line_reason": "missing_book_moneyline"}

    home_injury_adj = home_injury_adj or 0.0
    away_injury_adj = away_injury_adj or 0.0

    sp_diff = home_rating - away_rating
    # Always compute the preseason-only estimate, even when the trained
    # model is what actually drives model_predicted_margin below -- added
    # 9/19/2026 so both formulas are visible side by side this weekend
    # (the user's first live look at the trained model, rather than a
    # blind cutover with no way to compare against what it's replacing).
    preseason_margin = fo.preseason_predicted_margin(sp_diff, prior, neutral_site=neutral_site)
    if trained_margin is not None:
        base_margin = trained_margin
        residual_std = trained_residual_std if trained_residual_std else prior["residual_std"]
        model_source = "trained_model"
    else:
        base_margin = preseason_margin
        residual_std = prior["residual_std"]
        model_source = "preseason_prior"
    model_margin = base_margin + home_injury_adj - away_injury_adj
    model_home_win_prob = fo.margin_to_win_prob(model_margin, residual_std)
    model_away_win_prob = 1 - model_home_win_prob

    book_home_raw = fo.american_to_implied_prob(float(moneyline_home))
    book_away_raw = fo.american_to_implied_prob(float(moneyline_away))
    book_home_fair, book_away_fair = fo.devig_two_way(book_home_raw, book_away_raw)

    return {
        "has_model_line": True,
        "neutral_site": bool(neutral_site),
        "model_source": model_source,
        "injury_adjustment_home": round(home_injury_adj, 2),
        "injury_adjustment_away": round(away_injury_adj, 2),
        "home_sp_rating": round(home_rating, 2),
        "away_sp_rating": round(away_rating, 2),
        "sp_rating_diff": round(sp_diff, 2),
        "model_predicted_margin": round(model_margin, 2),
        "preseason_comparison_margin": round(preseason_margin + home_injury_adj - away_injury_adj, 2),
        "model_home_win_prob": round(model_home_win_prob, 4),
        "model_away_win_prob": round(model_away_win_prob, 4),
        "model_fair_ml_home": round(fo.prob_to_american(model_home_win_prob), 1),
        "model_fair_ml_away": round(fo.prob_to_american(model_away_win_prob), 1),
        "book_implied_prob_home": round(book_home_fair, 4) if book_home_fair is not None else None,
        "book_implied_prob_away": round(book_away_fair, 4) if book_away_fair is not None else None,
        "ev_home_pct": round(fo.ev_percent(model_home_win_prob, float(moneyline_home)), 2),
        "ev_away_pct": round(fo.ev_percent(model_away_win_prob, float(moneyline_away)), 2),
        # The per-game residual_std actually used two lines up (trained
        # model's own value for a trained game, preseason prior's for
        # everything else) -- exposed here so the dashboard can use the
        # SAME number for its own client-side win-probability math instead
        # of silently falling back to one global preseason value for every
        # game. Bug found 9/19/2026: build_dashboard.py was setting every
        # game's "sigma" field from prior['residual_std'] alone, so the
        # trained model's own uncertainty (including the holdout-residual
        # fix made earlier the same day) never actually reached the Edge
        # Board/Bet Card/Projector's displayed win probabilities -- the
        # fix computed the right number and then nothing downstream ever
        # read it.
        "residual_std": round(residual_std, 3),
    }


# How many of a player's most recent games the Props tab's Details panel shows.
PROP_GAME_LOG_GAMES = 8


def build_player_game_logs(player_stats_long: pd.DataFrame, schedule_df: pd.DataFrame) -> dict:
    """athleteId -> that player's games this season, oldest first, each
    {'wk': week, 'opp': opponent school, <one value per stat in STAT_MAP>}.

    Box-score numbers only (CFBD), the same rows the props models read --
    nothing from PFF, so it is safe to publish. Used only to show a player's
    game-by-game numbers next to a prop on the dashboard (10/2026). A player
    only has a row for a game he recorded a stat in. Display only: never
    raises, and returns {} if anything is missing."""
    try:
        if player_stats_long is None or player_stats_long.empty or schedule_df is None or schedule_df.empty:
            return {}
        wide = pivot_player_game_stats(player_stats_long, schedule_df)
        if wide.empty or "athleteId" not in wide.columns:
            return {}
        stat_cols = sorted(set(STAT_MAP.values()))
        has_opp = "opponent" in wide.columns
        logs = {}
        for r in wide.sort_values(["athleteId", "season", "week"]).to_dict(orient="records"):
            wk = r.get("week")
            row = {"wk": None if pd.isna(wk) else int(wk),
                   "opp": (r.get("opponent") if has_opp and isinstance(r.get("opponent"), str) else None)}
            for c in stat_cols:
                v = r.get(c)
                row[c] = 0.0 if v is None or pd.isna(v) else float(v)
            logs.setdefault(r["athleteId"], []).append(row)
        return logs
    except Exception as e:
        print(f"  [note] could not build player game logs ({e}) -- Props details will not show them")
        return {}


def prop_game_log(player_name, market_name, player_form: dict, game_logs: dict, max_games: int = PROP_GAME_LOG_GAMES):
    """(key, [[week, opponent, value], ...]) for one prop: the player's last
    max_games games for that prop's stat, oldest first. (None, None) if the
    market or the player isn't recognised. The key is shared by every line
    and book for the same player and stat, so the log is stored once."""
    try:
        stat = market_name_to_stat(market_name)
        entry = (player_form or {}).get(_normalize_name(player_name))
        if not stat or not entry:
            return None, None
        games = [g for g in (game_logs or {}).get(entry.get("athlete_id"), []) if stat in g]
        if not games:
            return None, None
        rows = [[g["wk"], g["opp"], (int(g[stat]) if float(g[stat]).is_integer() else round(g[stat], 1))] for g in games[-max_games:]]
        return f"{entry.get('athlete_id')}|{stat}", rows
    except Exception:
        return None, None



def split_reception_unders(unders, play_min_ev):
    """(plays, leans) for receptions unders that already clear the 10% bar,
    one row per player and game: a play at play_min_ev or more at the
    current best price, a lean below it."""
    plays = [p for p in unders if p["model_ev"] >= play_min_ev]
    leans = [p for p in unders if p["model_ev"] < play_min_ev]
    return plays, leans

def export_prop_distributions(prop_models: dict) -> dict:
    """stat -> what the dashboard needs to work out a hit chance at ANY line
    (10/2026), for the "Try another line" box in the Props tab's Details
    panel. It is the same information PlayerStatModel.outcome_probabilities
    uses: the projection-size buckets and each bucket's holdout misses, plus
    the bell-curve spreads used as a fallback.

      nonneg   the stat can't go below zero
      edges    upper edge of each projection-size bucket (None = no limit)
      samples  per bucket: the misses, sorted, as whole numbers of 1/scale,
               each stored as the step up from the one before (keeps the
               file small)
      scales   per bucket: that scale. Fine enough (about 1/5000 of the
               bucket's spread) that the dashboard's hit chance matches the
               pipeline's to within a few hundredths of a point
      stds/sd  per-bucket and pooled spread, for the bell-curve fallback

    These are model errors (projection minus box score), not anyone's data.
    Display only: never raises; a stat that fails is left out and the box
    simply says it is unavailable."""
    out = {}
    for stat, m in (prop_models or {}).items():
        try:
            edges = [float(e) for e in (getattr(m, "residual_bin_edges", None) or [])]
            samples = getattr(m, "residual_bin_samples", None) or []
            stds = [float(x) for x in (getattr(m, "residual_bin_stds", None) or [])]
            sd = getattr(m, "residual_std", None)
            enc, scales = [], []
            if edges and len(samples) == len(edges):
                for r in samples:
                    vals = [float(x) for x in r]
                    spread = (sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)) ** 0.5 if vals else 0.0
                    scale = 10 ** min(6, max(2, math.ceil(math.log10(5000 / max(spread, 1e-6)))))
                    ints = sorted(int(round(v * scale)) for v in vals)
                    enc.append([ints[0]] + [b - a for a, b in zip(ints, ints[1:])] if ints else [])
                    scales.append(scale)
            out[stat] = {
                "nonneg": stat in getattr(m, "NONNEGATIVE", set()),
                "edges": [None if (e != e or e in (float("inf"), float("-inf"))) else e for e in edges],
                "stds": stds,
                "sd": float(sd) if sd is not None and sd == sd else None,
                "samples": enc,
                "scales": scales,
            }
        except Exception as e:
            print(f"  [note] could not export the {stat} distribution ({e}) -- its props will not offer another line")
    return out


def capture_raw_projections(prop_models: dict) -> dict:
    """Lets the export read the UNROUNDED projection behind each scored prop
    without touching the model code (changing anything under src/ would force
    a full retrain). score_prop() only returns the projection rounded to one
    decimal, which is not exact enough to recompute a hit chance at another
    line. Each model's predict_and_compare is wrapped so its last result is
    left in the returned dict under 'value'. Never raises."""
    last = {}
    for m in (prop_models or {}).values():
        try:
            if getattr(m, "_raw_projection_captured", False):
                continue
            orig = m.predict_and_compare

            def wrapped(features_row, prop_line, _orig=orig):
                res = _orig(features_row, prop_line)
                try:
                    last["value"] = float(res.get("predicted_value"))
                except Exception:
                    last.pop("value", None)
                # 11/2026: the inputs too, for the game breakdown's "why it's
                # a play" read on official props.
                try:
                    last["features"] = {k: features_row.get(k) for k in features_row.index}
                except Exception:
                    last.pop("features", None)
                return res

            m.predict_and_compare = wrapped
            m._raw_projection_captured = True
        except Exception as e:
            print(f"  [note] could not capture raw projections for one props model ({e})")
    return last


# 11/2026: the inputs behind an official prop's projection, for the game
# breakdown's "why it's a play" read. Only the ones a person can read.
PROP_INPUT_KEYS = {
    "rush_yds": ["roll_rush_yds", "last2_rush_yds", "roll_rush_att", "last2_rush_att", "roll_carry_share",
                 "last2_carry_share", "roll_team_rush_att", "opp_rush_yds_allowed_prior",
                 "vac_carry_share", "carry_share_without", "n_without_carry_share"],
    "receptions": ["roll_receptions", "last2_receptions", "roll_rec_share", "last2_rec_share", "roll_team_pass_att",
                   "opp_pass_yds_allowed_prior", "roll_pff_routes", "roll_pff_targets", "roll_pff_route_part",
                   "last2_pff_route_part", "roll_pff_target_share", "last2_pff_target_share", "roll_pff_tprr",
                   "roll_pff_adot", "pff_matched"],
    "rec_yds": ["roll_rec_yds", "last2_rec_yds", "roll_receptions", "roll_rec_share", "roll_rec_yds_share",
                "roll_team_pass_att", "opp_pass_yds_allowed_prior", "roll_pff_routes", "roll_pff_targets",
                "roll_pff_route_part", "last2_pff_route_part", "roll_pff_target_share", "last2_pff_target_share",
                "roll_pff_tprr", "roll_pff_adot", "pff_matched"],
}
PROP_INPUT_COMMON = ["games_played_prior", "team_spread", "team_implied_total"]


def slim_prop_inputs(features: dict, stat: str) -> dict:
    """{input: value} for the readable inputs of this stat's model; {} if none.
    Never raises."""
    out = {}
    try:
        for k in PROP_INPUT_KEYS.get(stat, []) + PROP_INPUT_COMMON:
            v = (features or {}).get(k)
            if v is None:
                continue
            v = float(v)
            if v != v:   # NaN
                continue
            out[k] = round(v, 4 if abs(v) < 2 else 2)
    except Exception:
        return {}
    return out


# 11/2026: what is moving the spread model's number, for the game
# breakdown's "why it's a play" read. Each group of inputs is set to even
# (no difference between the teams; mild dry weather; no home field, no QB
# out) and the game re-scored; the change is that group's push, in points
# toward the HOME team. The model is a boosted tree, so the pushes don't add
# up exactly to the line -- they show which inputs carry the number.
MARGIN_DRIVER_GROUPS = [
    ("form", "Recent form", ["ewm_adj_margin_diff"]),
    ("eff", "Per-play efficiency", ["ewm_net_ppa_diff", "ewm_off_ppa_diff", "ewm_def_ppa_diff", "ewm_off_sr_diff", "ewm_def_sr_diff"]),
    ("scoring", "Season scoring", ["roll_margin_diff", "roll_ppg_for_diff", "roll_ppg_against_diff"]),
    ("ratings", "Team ratings (SP+ / CORE)", ["sp_rating_diff", "core_overall_diff"]),
    ("returning", "Returning production", ["returning_production_diff"]),
    ("pace", "Tempo", ["pace_diff"]),
    ("home", "Home field", ["home_field"]),
    ("rest", "Rest", ["rest_diff"]),
    ("qb", "QB availability", ["home_qb_out", "away_qb_out"]),
    ("weather", "Weather", ["temperature", "wind_speed", "precipitation"]),
]
_MARGIN_NEUTRAL = {"temperature": 65.0, "wind_speed": 6.0, "precipitation": 0.0}


def margin_drivers(model, inputs: dict) -> list:
    """[{key, label, pts, vals}] by size of push, or [] when the inputs aren't
    complete. pts > 0 pushes toward the home team. Never raises."""
    try:
        cols = list(model.feature_columns)
        base = {c: inputs.get(c) for c in cols}
        if any(v is None for v in base.values()):
            return []
        full = float(model.predict_margin(pd.DataFrame([base]))[0])
        out = []
        for key, label, feats in MARGIN_DRIVER_GROUPS:
            feats = [f for f in feats if f in cols]
            if not feats:
                continue
            if key == "weather" and base.get("game_indoors"):
                continue
            alt = dict(base)
            for f in feats:
                alt[f] = _MARGIN_NEUTRAL.get(f, 0.0)
            pts = full - float(model.predict_margin(pd.DataFrame([alt]))[0])
            out.append({"key": key, "label": label, "pts": round(pts, 2),
                        "vals": {f: (round(float(base[f]), 4) if base[f] is not None else None) for f in feats}})
        out.sort(key=lambda d: -abs(d["pts"]))
        return out
    except Exception as e:
        print(f"  [note] margin drivers skipped for one game ({e})")
        return []


def current_cfb_season_year(now: datetime = None) -> int:
    """The CFB season actually in progress right now, computed from real
    wall-clock time -- deliberately decoupled from the --year CLI argument.

    --year is about which historical season(s) fetch_historical_data.py /
    build_features.py trained on (e.g. the workflow's `years` input might
    include a fully-completed season like 2025 for training data), and this
    script re-uses that same --year for team metadata/logos and the SP+
    preseason prior, which is a legitimate, already-documented design choice
    (see fair_odds.py). But it is NOT a safe stand-in for "the season these
    live lines belong to": if --year is 2025 and it's used to gate the
    in-season trained-model switchover (see below), CFBD's 2025 schedule is
    a FULLY COMPLETED season, so every team looks like it already has a full
    season of games -- trivially clearing MIN_GAMES_FOR_TRAINED_MODEL even
    on the actual 2026 season opener, before a single real 2026 game has
    been played. Caught from a real run's output (docs/data/latest.json
    showed the Aug 29 2026 opener priced with model_source: trained_model).

    Season year N runs ~August of year N through the January bowls/playoff
    of year N+1. So Jan-June still belongs to the PREVIOUS season year
    (e.g. a January 2027 CFP game is part of the "2026 season"), and July
    onward belongs to the current calendar year's season -- July has no
    real games yet either, but this only needs to be correct by kickoff in
    late August, and erring toward "new season, no games yet" in the
    offseason is the safe direction (keeps everything on the preseason
    prior, never fabricates in-season form)."""
    now = now or datetime.now(timezone.utc)
    return now.year if now.month >= 7 else now.year - 1


def main(year: int):
    season_year = current_cfb_season_year()
    print(f"Fetching {year} team metadata (logos, colors)...")
    teams_df = cfbd.get_fbs_teams(year)
    team_lookup = build_team_lookup(teams_df)

    print(f"Real current CFB season (wall-clock, independent of --year {year}): {season_year}")
    print(f"Fetching {season_year} schedule for neutral-site flags (The Odds API doesn't expose this) "
          f"and for the in-season trained-model gating below...")
    try:
        schedule_df = cfbd.get_games(season_year)
        neutral_site_lookup = build_neutral_site_lookup(schedule_df)
        print(f"  {len(neutral_site_lookup)} scheduled matchups with a known neutral-site flag")
    except Exception as e:
        print(f"  [warn] could not fetch {season_year} schedule for neutral-site flags: {e}")
        schedule_df = pd.DataFrame()
        neutral_site_lookup = {}
    # 11/2026: bowl games are CFBD "postseason", not in the regular schedule
    # above -- without this they'd get no neutral-site flag (so a home-field
    # edge the bowl doesn't have) and no bowl tag on the dashboard. Used
    # only for a game matched to a postseason game at the same kickoff
    # (match_bowl); regular-season games never touch these rows.
    from src.analysis import bowls
    bowl_lookup, bowl_weather_lookup = {}, {}
    post_df = pd.DataFrame()
    bowl_qb = bowls.load_qb_status()
    try:
        post_df = cfbd.get_games(season_year, season_type="postseason")
        if post_df is not None and not post_df.empty:
            bowl_lookup = build_bowl_lookup(post_df)
            print(f"  {len(bowl_lookup)} postseason (bowl/playoff) matchup(s) on CFBD's schedule")
    except Exception as e:
        print(f"  [note] no postseason schedule yet ({e})")
        post_df = pd.DataFrame()
    # 12/2026: regular season + bowls, for form (playoff teams play again),
    # grading and each team's next opponent.
    full_schedule_df = bowls.with_postseason(schedule_df, post_df)
    opponent_schedule_df = bowls.upcoming_only(full_schedule_df)

    print("Loading manual injury/starter-availability overrides (config/injury_overrides.csv)...")
    injury_overrides = load_injury_overrides()
    if injury_overrides:
        unknown_teams = [ov["school"] for ov in injury_overrides.values()
                          if _normalize_team_name(ov["school"]) not in team_lookup]
        print(f"  {len(injury_overrides)} team(s) flagged")
        if unknown_teams:
            print(f"  [warn] these override team names don't match any known FBS school "
                  f"(check spelling against CFBD's 'school' field, e.g. 'Ohio State' not "
                  f"'Ohio State Buckeyes'): {unknown_teams}")
    else:
        print("  none active (config/injury_overrides.csv empty or not found — normal/default)")

    print("Fetching the free college football injury report (Covers.com)...")
    injuries, injuries_asof = [], None
    try:
        injuries = fetch_injuries(team_lookup)
        injuries_asof = injuries_fetched_at()
        n_teams = len({i["school"] for i in injuries})
        print(f"  {len(injuries)} injured player(s) across {n_teams} team(s)")
        if not injuries:
            print("  [warn] 0 injuries parsed -- the page may have changed layout or blocked the request; "
                  "props/games are NOT filtered for injuries this run")
    except Exception as e:
        print(f"  [warn] injury report fetch failed: {e} -- props/games are NOT filtered for injuries this run")
    try:
        status_overrides = load_status_overrides()
        if status_overrides:
            print(f"Applying {len(status_overrides)} manual player-status override(s) "
                  f"(config/injury_status_overrides.csv)...")
            injuries = apply_status_overrides(injuries, status_overrides)
    except Exception as e:
        print(f"  [warn] manual status overrides not applied: {e}")
    injury_index = build_injury_index(injuries)

    print(f"Loading {year} SP+ ratings for the preseason fair-odds estimate...")
    sp_path = f"{config.DATA_RAW_DIR}/sp_ratings_{year}.csv"
    sp_lookup = {}
    sp_splits_lookup = {}
    if os.path.exists(sp_path):
        sp_df = pd.read_csv(sp_path)
        sp_lookup = build_sp_lookup(sp_df, team_lookup=team_lookup)
        sp_splits_lookup = build_sp_splits_lookup(sp_df, team_lookup=team_lookup)
        if not sp_splits_lookup:
            print(f"  [warn] {sp_path} has no offense.rating/defense.rating columns — "
                  f"power-ratings off/def split will be omitted")
    else:
        print(f"  [warn] {sp_path} not found — model fair odds/EV will be skipped for all games")

    print("Fitting preseason prior (slope, intercept, residual std) from real historical games...")
    prior = None
    features_path = f"{config.DATA_PROCESSED_DIR}/team_game_features.csv"
    if os.path.exists(features_path) and sp_lookup:
        try:
            prior = fo.fit_preseason_prior(pd.read_csv(features_path))
            print(f"  margin ~= {prior['slope']:.3f} * sp_rating_diff + {prior['intercept']:.2f}, "
                  f"residual_std={prior['residual_std']:.2f} pts, n={prior['n_games']} historical games")
            if abs(prior["slope"] - 1.0) > 0.15:
                print(f"  [note] fitted slope ({prior['slope']:.3f}) is meaningfully off from 1.0 — "
                      f"SP+ rating diff does not translate 1:1 to point margin in this data, "
                      f"which is exactly why this is fit rather than assumed.")
        except ValueError as e:
            print(f"  [warn] {e}")
    elif not os.path.exists(features_path):
        print(f"  [warn] {features_path} not found — run build_features.py first. Skipping fair odds/EV.")

    print(f"Checking for a trained in-season GameMarginModel (auto-switches over from the "
          f"preseason prior once a matchup's teams both have {MIN_GAMES_FOR_TRAINED_MODEL}+ "
          f"real {season_year} games)...")
    trained_model = None
    current_season_form = {}
    model_path = f"{config.MODELS_DIR}/game_model.joblib"
    if os.path.exists(model_path):
        try:
            trained_model = GameMarginModel.load(model_path)
            current_season_form = build_current_season_form(full_schedule_df, sp_lookup=sp_lookup)
            n_ready = sum(1 for f in current_season_form.values() if f["games_played_prior"] >= MIN_GAMES_FOR_TRAINED_MODEL)
            print(f"  loaded; {len(current_season_form)} team(s) have played a {season_year} game so far, "
                  f"{n_ready} of them already clear the {MIN_GAMES_FOR_TRAINED_MODEL}-game threshold")
        except Exception as e:
            print(f"  [warn] could not load {model_path}: {e} — staying on the preseason prior for all games")
            trained_model = None
    else:
        print(f"  [warn] {model_path} not found — staying on the preseason prior for all games "
              f"(expected before scripts/train_game_model.py has run in this pipeline)")

    # ---- Upgraded model inputs (10/2026) ----
    # The main model is now the upgraded one (see train_game_model.py); the
    # current-feature model is kept as a backup for any game where an
    # upgraded input is missing, and the preseason prior after that.
    trained_model_v1 = None
    v1_path = f"{config.MODELS_DIR}/game_model_v1.joblib"
    if os.path.exists(v1_path):
        try:
            trained_model_v1 = GameMarginModel.load(v1_path)
        except Exception as e:
            print(f"  [warn] could not load backup model {v1_path}: {e}")
    v2_lookup, qb_out = {}, {}
    if trained_model is not None and any(c.startswith("ewm_") for c in trained_model.feature_columns):
        print(f"Fetching {season_year} per-game efficiency stats and passing leaders for the upgraded model...")
        try:
            game_adv_current = cfbd.get_game_advanced_stats(season_year)
        except Exception as e:
            print(f"  [warn] per-game efficiency fetch failed: {e} -- games will use the backup model")
            game_adv_current = pd.DataFrame()
        if not post_df.empty and "completed" in post_df.columns and (post_df["completed"] == True).any():  # noqa: E712
            try:
                game_adv_current = pd.concat([game_adv_current, cfbd.get_game_advanced_stats(season_year, "postseason")], ignore_index=True)
            except Exception as e:
                print(f"  [note] no postseason efficiency stats ({e})")
        v2_lookup = build_current_v2(full_schedule_df, game_adv_current, sp_lookup)
        n_eff = sum(1 for v in v2_lookup.values() if v.get("ewm_net_ppa") is not None)
        print(f"  {len(v2_lookup)} team(s) with recent form, {n_eff} with per-play efficiency")
        # Starting QB out: a QB listed Out/Doubtful/IR on the injury report who
        # is also his team's leader in pass attempts this season.
        try:
            from src.data.injury_report import _initial_last
            passing = cfbd.get_player_season_stats(season_year, "passing")
            att = passing[passing["statType"].astype(str).str.upper() == "ATT"].copy()
            att["stat"] = pd.to_numeric(att["stat"], errors="coerce")
            leaders = att.sort_values("stat", ascending=False).drop_duplicates("team").set_index("team")["player"].to_dict()
            for inj in injuries:
                if inj.get("pos") == "QB" and inj.get("status") in BLOCKING_STATUSES and inj.get("school") in leaders:
                    if _initial_last(inj["player"]) == _initial_last(leaders[inj["school"]]):
                        qb_out[inj["school"]] = 1
            print(f"  starting QB listed out for: {', '.join(sorted(qb_out)) or 'none'}")
        except Exception as e:
            print(f"  [warn] passing leaders unavailable ({e}) -- no starting-QB-out flags this run")

    for _school, _r in bowl_qb.items():     # 12/2026: confirmed out for the bowl
        if _r.get("status") == "out":
            qb_out[_school] = 1

    PACE_LAST_GOOD_PATH = "docs/data/pace_returning_last_good.json"
    print(f"Fetching {season_year} pace (plays/drive) and returning-production for Power Ratings "
          f"and the trained model's pace_diff/returning_production_diff features...")
    pace_returning_lookup = {}
    adv_stats_df = pd.DataFrame()  # also reused below for prop opponent-defense lookups
    try:
        adv_stats_df = cfbd.get_advanced_team_stats(season_year)
        returning_df = cfbd.get_returning_production(season_year)
        pace_returning_lookup = build_current_pace_returning(adv_stats_df, returning_df)
        n_pace = sum(1 for v in pace_returning_lookup.values() if pd.notna(v.get("pace")))
        n_ret = sum(1 for v in pace_returning_lookup.values() if pd.notna(v.get("returning_production")))
        print(f"  {n_pace} team(s) with a pace value, {n_ret} with a returning-production value")
        # 11/28/2026: save a last-good copy (committed with the dashboard data)
        # so a CFBD outage on this call can't knock every game off the trained model.
        if n_pace and n_ret:
            try:
                with open(PACE_LAST_GOOD_PATH, "w") as f:
                    json.dump({"as_of": datetime.now(timezone.utc).isoformat(),
                               "note": "Last good CFBD pace (plays/drive) and returning production per school. Used only if the live CFBD call fails.",
                               "teams": {k: {"pace": (None if pd.isna(v.get("pace")) else float(v.get("pace"))),
                                             "returning_production": (None if pd.isna(v.get("returning_production")) else float(v.get("returning_production")))}
                                         for k, v in pace_returning_lookup.items()}}, f, indent=0)
            except Exception as save_err:
                print(f"  [warn] could not save last-good pace/returning copy: {save_err}")
    except Exception as e:
        print(f"  [warn] pace/returning-production fetch failed: {e}")
        # 11/28/2026: fall back to the last good copy instead of dropping every
        # game to the preseason prior (pace/returning production barely move week to week).
        try:
            with open(PACE_LAST_GOOD_PATH) as f:
                last_good = json.load(f)
            pace_returning_lookup = last_good.get("teams") or {}
            print(f"  using last good pace/returning-production copy from {last_good.get('as_of')} "
                  f"({len(pace_returning_lookup)} teams) so the trained model can still score games")
        except Exception as load_err:
            print(f"  [warn] no last-good pace/returning copy ({load_err}) — Power Ratings will omit these, "
                  f"and every game will stay on the preseason prior "
                  f"(pace_diff/returning_production_diff are required trained-model features)")

    print(f"Fetching {year} (prior completed season) opponent-adjusted CORE ratings, and {season_year} "
          f"weather, for the trained model's core_overall_diff/temperature/wind_speed/precipitation/"
          f"game_indoors features (CFBD Tier 1+ only — skipped gracefully on a free-tier key). CORE uses "
          f"{year}, not the in-progress {season_year} season, on purpose: see build_current_core_ratings' "
          f"docstring and team_features.py's module docstring — a real feature-importance diagnostic caught "
          f"same-season CORE snapshots dominating the trained model's predictions (80% importance), which "
          f"training fixed by switching to the prior season's final rating. Live scoring now matches that "
          f"same choice, both to stay train/serve-consistent and because the same unverifiable leak concern "
          f"could just as easily contaminate an in-progress season's snapshot.")
    core_ratings_lookup = {}
    weather_lookup = {}
    try:
        core_ratings_df = cfbd.get_core_ratings(year)
        core_ratings_lookup = build_current_core_ratings(core_ratings_df)
        print(f"  {len(core_ratings_lookup)} team(s) with a {year} CORE rating on file")
    except Exception as e:
        print(f"  [warn] CORE ratings fetch failed: {e} — the trained-model switchover will stay on the "
              f"preseason prior for every game until this is available (needs CFBD Tier 1+)")
    try:
        weather_df = cfbd.get_weather(season_year)
        weather_lookup = build_weather_lookup(weather_df)
        print(f"  {len(weather_lookup)} scheduled matchup(s) with a weather forecast/reading on file")
        if bowl_lookup:   # 11/2026: bowl games' forecasts are under postseason
            try:
                bowl_weather_lookup = build_weather_lookup(cfbd.get_weather(season_year, season_type="postseason"))
            except Exception as e:
                print(f"  [note] no postseason weather yet ({e})")
    except Exception as e:
        print(f"  [warn] weather fetch failed: {e} — the trained-model switchover will stay on the "
              f"preseason prior for every game until this is available (needs CFBD Tier 1+)")

    game_lines_path = f"{config.DATA_CURRENT_DIR}/game_lines.csv"
    props_path = f"{config.DATA_CURRENT_DIR}/player_props.csv"

    games_out = []
    input_log_rows = []
    n_with_model_line = 0
    n_neutral_unknown = 0
    n_injury_applications = 0
    n_trained_model_games = 0
    n_backup_model_games = 0
    trained_model_diagnostics = {}
    if os.path.exists(game_lines_path):
        try:
            lines = pd.read_csv(game_lines_path)
        except pd.errors.EmptyDataError:
            print(f"  [note] {game_lines_path} is empty -- no posted game lines right now")
            lines = pd.DataFrame()
        if bowl_lookup:
            def _on_cfbd(x):
                return match_bowl(match_team(x.get("home_team"), team_lookup).get("school"),
                                  match_team(x.get("away_team"), team_lookup).get("school"), x.get("commence_time"), bowl_lookup)
            lines, n_unset = bowls.drop_unset_playoff_games(lines, _on_cfbd)
            if n_unset:
                print(f"  {n_unset} possible playoff matchup(s) not set yet -- left off the board")
        for _, g in lines.iterrows():
            home_meta = match_team(g.get("home_team"), team_lookup)
            away_meta = match_team(g.get("away_team"), team_lookup)
            ml_home = g.get(f"ml_{str(g.get('home_team')).replace(' ', '_')}")
            ml_away = g.get(f"ml_{str(g.get('away_team')).replace(' ', '_')}")

            game_out = {
                "commence_time": g.get("commence_time"),
                "home_team": g.get("home_team"),
                "away_team": g.get("away_team"),
                # CFBD's own resolved school name (e.g. "TCU"), as opposed to
                # home_team/away_team above which stay in The Odds API's own
                # style (e.g. "TCU Horned Frogs") since that's what the
                # dashboard displays. clv.py's game-id lookup is built from
                # CFBD's /games schedule, which uses the bare school name --
                # matching against home_team/away_team directly silently
                # matched nothing, ever (0 snapshots captured on the actual
                # season-opener slate despite real qualifying picks), because
                # CFBD's schedule was never going to contain "TCU Horned
                # Frogs" as a team name. These two fields are what
                # append_line_snapshots actually keys off of now -- see
                # src/analysis/clv.py's build_game_id_lookup/match_game_id.
                "home_school": home_meta.get("school"),
                "away_school": away_meta.get("school"),
                "home_logo": home_meta.get("logo"),
                "away_logo": away_meta.get("logo"),
                "home_color": home_meta.get("color"),
                "away_color": away_meta.get("color"),
                "book_used": g.get("book_used"),
                "moneyline_home": ml_home,
                "moneyline_away": ml_away,
                "spread_home": g.get(f"spread_{str(g.get('home_team')).replace(' ', '_')}"),
                "spread_away": g.get(f"spread_{str(g.get('away_team')).replace(' ', '_')}"),
                "spread_price_home": g.get(f"spread_price_{str(g.get('home_team')).replace(' ', '_')}"),
                "spread_price_away": g.get(f"spread_price_{str(g.get('away_team')).replace(' ', '_')}"),
                "total_over": g.get("total_over"),
                "total_under": g.get("total_under"),
                "home_unmatched": home_meta.get("unmatched", False),
                "away_unmatched": away_meta.get("unmatched", False),
            }
            game_out["injuries_home"] = team_injury_summary(injuries, home_meta.get("school"))
            game_out["injuries_away"] = team_injury_summary(injuries, away_meta.get("school"))
            # 11/2026: bowl/playoff game name -- None unless this exact game is
            # on CFBD's postseason schedule (see match_bowl).
            bowl = match_bowl(home_meta.get("school"), away_meta.get("school"), g.get("commence_time"), bowl_lookup)
            game_out["bowl"] = bowl["name"] if bowl else None
            is_post = bowls.is_postseason(g.get("commence_time"))
            game_out["bowl_hold"] = bowls.hold_reason(home_meta.get("school"), away_meta.get("school"), g.get("commence_time"), bowl_qb)
            # 11/2026: the game's forecast, for the weather chip on props (the
            # props weather lab found no rule change worth making; it's info).
            game_out["weather"] = match_weather(home_meta.get("school"), away_meta.get("school"),
                                                bowl_weather_lookup if bowl else weather_lookup) or None

            if prior is not None:
                home_rating = match_sp_rating(g.get("home_team"), sp_lookup)
                away_rating = match_sp_rating(g.get("away_team"), sp_lookup)
                neutral = match_neutral_site(home_meta.get("school"), away_meta.get("school"), neutral_site_lookup)
                if bowl:
                    neutral = bowl["neutral"]
                elif is_post:
                    neutral = True
                home_ov = get_team_override(home_meta.get("school"), injury_overrides)
                away_ov = get_team_override(away_meta.get("school"), injury_overrides)
                game_weather = match_weather(home_meta.get("school"), away_meta.get("school"),
                                             bowl_weather_lookup if bowl else weather_lookup)
                # 12/2026: no bowl forecast until about a week out; score on a
                # neutral day until then instead of waiting for it.
                if is_post and any((game_weather or {}).get(c) is None for c in bowls.NEUTRAL_WEATHER):
                    game_weather = {**bowls.NEUTRAL_WEATHER, **(game_weather or {})}
                    if game_weather.get("game_indoors"):
                        game_weather.update({"wind_speed": 0.0, "precipitation": 0.0})
                    game_out["weather_assumed"] = True
                score_args = dict(pace_returning=pace_returning_lookup, core_ratings=core_ratings_lookup,
                                  weather=game_weather, v2_lookup=v2_lookup, qb_out=qb_out,
                                  kickoff=g.get("commence_time"))
                game_inputs = {}
                trained_margin = score_with_trained_model(
                    home_meta.get("school"), away_meta.get("school"), home_rating, away_rating,
                    bool(neutral), current_season_form, trained_model,
                    diagnostics=trained_model_diagnostics, inputs_out=game_inputs, **score_args,
                )
                used_model = trained_model if trained_margin is not None else None
                upgraded_missing = game_inputs.get("_missing") if trained_margin is None else ""
                if trained_margin is None and trained_model_v1 is not None:
                    game_inputs = {}
                    trained_margin = score_with_trained_model(
                        home_meta.get("school"), away_meta.get("school"), home_rating, away_rating,
                        bool(neutral), current_season_form, trained_model_v1, inputs_out=game_inputs, **score_args,
                    )
                    used_model = trained_model_v1 if trained_margin is not None else None
                    if trained_margin is not None:
                        n_backup_model_games += 1
                fair_fields = compute_fair_odds_fields(
                    home_rating, away_rating, ml_home, ml_away, prior,
                    neutral_site=bool(neutral),  # None (unknown) -> False, same as pre-existing default
                    home_injury_adj=(home_ov["points"] if home_ov else 0.0),
                    away_injury_adj=(away_ov["points"] if away_ov else 0.0),
                    trained_margin=trained_margin,
                    trained_residual_std=(used_model.residual_std if used_model else None),
                )
                game_out.update(fair_fields)
                if used_model is not None and trained_margin is not None:
                    drivers = margin_drivers(used_model, game_inputs)
                    if drivers:
                        game_out["model_drivers"] = drivers
                if used_model is not None:
                    game_out["model_version"] = ("upgraded" if used_model is trained_model
                                                 and any(c.startswith("ewm_") for c in trained_model.feature_columns)
                                                 else "current")
                game_out["qb_out_home"] = int(qb_out.get(home_meta.get("school"), 0))
                game_out["qb_out_away"] = int(qb_out.get(away_meta.get("school"), 0))
                if home_ov:
                    game_out["injury_notes_home"] = home_ov["notes"]
                    n_injury_applications += 1
                if away_ov:
                    game_out["injury_notes_away"] = away_ov["notes"]
                    n_injury_applications += 1
                if trained_margin is not None:
                    n_trained_model_games += 1
                if neutral is None:
                    n_neutral_unknown += 1
                if fair_fields.get("has_model_line"):
                    n_with_model_line += 1
                input_log_rows.append(dict(game_inputs, _missing_upgraded=upgraded_missing,
                                           _home=game_out.get("home_school"), _away=game_out.get("away_school"),
                                           _commence=game_out.get("commence_time"), _spread_home=game_out.get("spread_home"),
                                           _margin=game_out.get("model_predicted_margin"),
                                           _source=game_out.get("model_source"), _version=game_out.get("model_version")))
            else:
                game_out["has_model_line"] = False
                game_out["no_line_reason"] = "no_prior_fitted"

            games_out.append(game_out)
    else:
        print(f"  [warn] {game_lines_path} not found, skipping games")

    # ---- Game totals (11/2026): official overs/unders + play grade + weather.
    # See src/analysis/totals_live.py for the rules. Never blocks the export.
    totals_out, totals_record, totals_backtest, totals_watch = [], None, None, []
    try:
        from src.analysis import totals_live as tl
        from src.models.totals_model import TotalsModel
        tpath = f"{config.MODELS_DIR}/totals_model.joblib"
        tlog = tl.load_log()
        if os.path.exists(tpath):
            tmodel = TotalsModel.load(tpath)
            prior_inputs = tl.prior_season_team_inputs(year)
            now_dt = datetime.now(timezone.utc)
            scored = []
            for go in games_out:
                line = go.get("total_over")
                k = pd.to_datetime(go.get("commence_time"), utc=True, errors="coerce")
                if line is None or pd.isna(line) or pd.isna(k) or k <= now_dt:
                    continue
                hs, as_ = go.get("home_school"), go.get("away_school")
                neutral = go.get("neutral_site")
                if neutral is None:
                    neutral = bool(match_neutral_site(hs, as_, neutral_site_lookup))
                row = tl.game_inputs(hs, as_, current_season_form, v2_lookup, prior_inputs,
                                     go.get("weather"), neutral, qb_out)
                if row is None:
                    continue
                pred = float(tmodel.predict(pd.DataFrame([row]))[0])
                try:
                    why = tl.explain(tmodel, row)
                except Exception as e:
                    why = None
                    print(f"  [note] totals breakdown skipped for {hs}-{as_} ({e})")
                scored.append({"why": why, "home": go.get("home_team"), "away": go.get("away_team"), "home_school": hs,
                               "away_school": as_, "kickoff": go.get("commence_time"), "line": float(line),
                               "pred": pred, "weather": go.get("weather"), "book": go.get("book_used")})
                go["model_total"] = round(pred, 1)
            totals_out = tl.run(scored, tlog, now_dt.isoformat())
            print(f"  Totals: {len(scored)} games scored, {len(totals_out)} official "
                  f"({sum(1 for r in totals_out if r['grade'] == 'A')} A)")
        else:
            print(f"  [note] no totals model at {tpath} -- no totals this run")
        n_tg = tl.grade_results(tlog, full_schedule_df, _normalize_team_name)
        if n_tg:
            print(f"  Totals: graded {n_tg} finished play(s)")
        tl.save_log(tlog)
        totals_record = tl.record(tlog)
        totals_backtest = tl.backtest_by_grade()
        totals_watch = [r for r in totals_out if bowls.held(r["kickoff"])]
        totals_out = [r for r in totals_out if not bowls.held(r["kickoff"])]
    except Exception as e:
        print(f"  [warn] totals skipped ({type(e).__name__}: {e})")

    props_out = []
    if os.path.exists(props_path):
        # An empty file is normal late in a slate (books have stopped posting
        # props for the few games left) -- treat it as "no props," not a crash.
        try:
            props = pd.read_csv(props_path)
            props_out = props.to_dict(orient="records")
        except pd.errors.EmptyDataError:
            print(f"  [note] {props_path} is empty -- no posted props right now")
            props_out = []
    else:
        print(f"  [warn] {props_path} not found, skipping props")

    # Load trained per-stat models + build real in-season player-form data
    # UNCONDITIONALLY (not nested under `if props_out:`). Both posted-prop
    # scoring AND fantasy projections need these, and fantasy projections
    # specifically must NOT depend on props_out being non-empty -- a
    # player doesn't need a posted PrizePicks line to get a fantasy
    # projection. This used to be nested under `if props_out:`, which was
    # a real bug caught from an actual workflow run: whenever the
    # PrizePicks fetch came back empty (e.g. the 403/OddsPapi issue),
    # prop_models/player_form were never even assigned, and the fantasy
    # block below crashed with `UnboundLocalError: cannot access local
    # variable 'prop_models'` trying to reference them.
    print(f"Checking for trained props models + real in-season player data (powers both posted-prop "
          f"scoring and fantasy projections once a player has {MIN_GAMES_FOR_PROP_MODEL}+ real "
          f"{season_year} games)...")
    prop_models = {}
    for stat in sorted(set(STAT_MAP.values())):
        p = f"{config.MODELS_DIR}/props/{stat}.joblib"
        if os.path.exists(p):
            try:
                prop_models[stat] = PlayerStatModel.load(p)
            except Exception as e:
                print(f"  [warn] could not load {p}: {e}")
    # 11/2026: the injury-aware rush yds model (used only when a regular
    # rusher on the player's team is out -- see live_player_features).
    _inj_path = f"{config.MODELS_DIR}/props/rush_yds_injury.joblib"
    if prop_models and os.path.exists(_inj_path):
        try:
            prop_models["rush_yds_injury"] = PlayerStatModel.load(_inj_path)
        except Exception as e:
            print(f"  [warn] could not load {_inj_path}: {e}")
    if not prop_models:
        print(f"  [warn] no trained props models found in {config.MODELS_DIR}/props/ — "
              f"props/fantasy will be unavailable (expected before "
              f"scripts/train_props_model.py has run in this pipeline)")

    max_completed_week = 0
    if not schedule_df.empty and "completed" in schedule_df.columns and "week" in schedule_df.columns:
        completed_weeks = schedule_df.loc[schedule_df["completed"] == True, "week"]
        max_completed_week = int(completed_weeks.max()) if not completed_weeks.empty else 0

    player_form = {}
    run_def_lookup = {}
    team_matchup_out, team_matchup_meta = {}, {}
    player_game_logs = {}     # athleteId -> this season's games (box score), for the Props details panel
    prop_game_logs_out = {}   # "<athleteId>|<stat>" -> [[week, opponent, value], ...]
    opp_allowed_lookup = {}
    # Which inputs the receptions / receiving-yards models used this run
    # (10/2026): PFF routes and targets, or the box-score fallback.
    props_receiving_inputs = "not scored this run"
    # Matchup labels for receptions props (10/2026): is the opposing defense
    # tough, average or soft against this player's position group? Only the
    # label is exported -- see src/features/matchup.py.
    matchup_pos, matchup_def, props_matchups = {}, {}, "not built this run"
    # Matchup grades on every prop (10/2026) -- see src/features/defense_grades.py.
    grade_profiles, props_matchup_grades = {}, "not built this run"
    if prop_models and max_completed_week > 0:
        print(f"  pulling {season_year} player game stats through week {max_completed_week}...")
        all_player_stats = []
        for wk in range(1, max_completed_week + 1):
            try:
                wk_stats = cfbd.get_player_game_stats(season_year, wk)
                if not wk_stats.empty:
                    all_player_stats.append(wk_stats)
            except Exception as e:
                print(f"  [warn] week {wk} player stats fetch failed: {e}")
        if all_player_stats:
            player_stats_long_current = pd.concat(all_player_stats, ignore_index=True)
            # Run-defense toughness for each defense's next game (11/3/2026
            # rush yds unders rule). Never blocks the export.
            try:
                from src.features import run_defense as rdef
                run_def_lookup = rdef.current_grades(pivot_player_game_stats(player_stats_long_current, schedule_df))
                print(f"  run-defense grades: {len(run_def_lookup)} defenses with 3+ games")
            except Exception as e:
                print(f"  [warn] run-defense grades not built ({type(e).__name__}: {e}) -- no rush yds unders are official this run")
            player_form = build_current_player_form(player_stats_long_current, schedule_df)
            if "rush_yds_injury" in prop_models:
                inj_info = add_live_absences(player_form, player_stats_long_current, schedule_df,
                                             injury_index, BLOCKING_STATUSES)
                print(f"  injury-aware rush yds: {inj_info['players']} player(s) on {inj_info['teams']} team(s) "
                      f"with a regular rusher out")
            player_game_logs = build_player_game_logs(player_stats_long_current, schedule_df)
            opp_allowed_lookup = build_current_defense_allowed(player_stats_long_current, schedule_df)
            # PFF routes run and targets for the receiving models (10/2026).
            # Never raises: if PFF can't be reached, those two models are
            # swapped for their box-score-only fallbacks so props still score.
            prop_models, props_receiving_inputs = pff_features.apply_live_pff(
                player_form, prop_models, player_stats_long_current, schedule_df, season_year,
                f"{config.MODELS_DIR}/props")
            print(f"  receiving-model inputs: {props_receiving_inputs}")
            # Never raises: without PFF the props simply carry no label.
            if matchup_features is not None:
                matchup_pos, matchup_def, props_matchups = matchup_features.live_matchups(
                    player_stats_long_current, schedule_df, season_year)
            print(f"  matchups: {props_matchups}")
            if defense_grades is not None:
                grade_profiles, props_matchup_grades = defense_grades.live_profiles(
                    season_year, pool=set(teams_df["school"].dropna()) if "school" in teams_df.columns else None)
            print(f"  matchup grades: {props_matchup_grades}")
            # Team-vs-team ranks for the Matchup Projector (11/2026). Never
            # blocks the export; PFF categories drop out if PFF is down.
            try:
                from src.features import team_matchup as tmu
                pff_frames = {}
                try:
                    pff_frames = tmu.fetch_pff_frames(season_year)
                except Exception as e:
                    print(f"  [note] team matchup: no PFF grades ({type(e).__name__})")
                try:
                    season_stats_df = cfbd.get_team_season_stats(season_year)
                except Exception:
                    season_stats_df = None
                last = getattr(matchup_features, "LAST", {}) if matchup_features is not None else {}
                team_matchup_out, team_matchup_meta, tm_status = tmu.build(
                    season_year, adv=adv_stats_df, wide=last.get("wide") if last.get("wide") is not None else pivot_player_game_stats(player_stats_long_current, schedule_df),
                    schedule=schedule_df, season_stats=season_stats_df, pff_frames=pff_frames, school_of=last.get("school") or {},
                    pool=set(teams_df["school"].dropna()) if "school" in teams_df.columns else None,
                    publish_pff=bool(getattr(config, "PUBLISH_PFF_NUMBERS", False)))
                print(f"  {tm_status}")
            except Exception as e:
                print(f"  [warn] team matchup ranks not built ({type(e).__name__}: {e})")
            n_ready = sum(1 for v in player_form.values() if v["games_played_prior"] >= MIN_GAMES_FOR_PROP_MODEL)
            print(f"  {len(player_form)} player(s) matched to real {season_year} stats, "
                  f"{n_ready} of them already clear the {MIN_GAMES_FOR_PROP_MODEL}-game threshold")
    elif prop_models:
        print(f"  0 completed {season_year} games yet — nothing to score (normal before kickoff)")

    # Game environment for each team's upcoming game, from its posted spread
    # and total (10/2026 props rebuild): team_spread (negative = favored) and
    # the points the market expects that team to score.
    # 12/2026: soonest game first and the first one wins -- a team with two
    # games posted (Army: Navy, then a bowl) was getting the LATER game's line.
    env_lookup = {}
    for g in sorted(games_out, key=lambda x: str(x.get("commence_time"))):
        sp, tot = g.get("spread_home"), g.get("total_over")
        try:
            sp, tot = float(sp), float(tot)
        except (TypeError, ValueError):
            continue
        if pd.isna(sp) or pd.isna(tot):
            continue
        if g.get("home_school") and g["home_school"] not in env_lookup:
            env_lookup[g["home_school"]] = {"team_spread": sp, "team_implied_total": tot / 2 - sp / 2}
        if g.get("away_school") and g["away_school"] not in env_lookup:
            env_lookup[g["away_school"]] = {"team_spread": -sp, "team_implied_total": tot / 2 + sp / 2}

    opp_defense_lookup = {}
    if (not adv_stats_df.empty and "team" in adv_stats_df.columns
            and "defense.passingPlays.successRate" in adv_stats_df.columns
            and "defense.rushingPlays.successRate" in adv_stats_df.columns):
        for _, r in adv_stats_df.iterrows():
            opp_defense_lookup[r["team"]] = {
                "opp_pass_def_success_rate": r.get("defense.passingPlays.successRate"),
                "opp_rush_def_success_rate": r.get("defense.rushingPlays.successRate"),
            }

    # A prop only clears the "official play" bar with BOTH a real (not
    # low-sample) model read AND a real dollar edge against the actual
    # posted price -- same philosophy as the Edge Board's sideEV for
    # moneylines (src/models/fair_odds.py:ev_percent), just expressed as
    # EV% instead of points, since prop stat units (yards vs receptions vs
    # TDs) aren't comparable to each other the way point margins are.
    # Anything scored but short of this bar is still shown, just labeled a
    # LEAN instead of OFFICIAL -- never hidden, never silently upgraded.
    MIN_EV_PERCENT_FOR_OFFICIAL_PROP = 3.0
    # Props rules, set 10/2026 from the live props backtest (3 weekends, real
    # posted lines, graded against box scores):
    #   OFFICIAL = receptions OVERS where the model's EV is 10%+, at the best
    #     price across books. 46-23 (+29.5% ROI), profitable all three
    #     weekends including one it wasn't selected on.
    #   WATCH = other props with 10%+ EV on secondary-role players
    #     (second/third options in an offense) -- 301-205 (+9.4%) in the
    #     backtest; tracked, not bet. Passing-yard and TD markets are never
    #     watch plays (consistent losers).
    #   EDGE CAP (10/2026, props lab 2): a receptions over showing a 30%+
    #     edge is NOT official -- it moves to Watch. In the backtest those
    #     went 8-13 and lost in all three weekends, while 10-30% edges went
    #     40-17; edges that large have mostly been the model missing
    #     something, not a great bet.
    #   RECEPTIONS UNDERS (10/2026, props lab 3 -- 2024 and 2025 lines read
    #     before kickoff plus this season's saved lines, each season graded
    #     by a model trained only on earlier seasons):
    #       30%+ edge       203-143 (+16.8%), up in all three seasons -> an
    #                       OFFICIAL play, alongside the receptions overs.
    #       10% to 30% edge 487-369 (+4.8%), a winning record every season
    #                       but a thin margin -> an UNDER LEAN: listed under
    #                       Watch and graded on its own line.
    #     The opposite of the overs, where 30%+ edges lose (25-42). An under
    #     is a play or a lean by its edge at the CURRENT best price -- that
    #     is the edge the rule was tested on (the edge at the moment of the
    #     bet). No first-flag stickiness here, unlike the overs' edge cap:
    #     that exists to stop a losing group sliding back to Official, and
    #     both under tiers are winning groups. The line-movement log still
    #     grades each under once, at the price and tier it was FIRST flagged.
    #   OFFICIAL LIST REVIEW (10/23/2026, docs: props-official-rules-review):
    #     RECEIVING YARDS OVERS at a 15%+ edge -> OFFICIAL. Backtest 57-23
    #       (+34%), live 38-18 (+27.5%), up every backtest weekend and both
    #       live weeks. 0-15% edges were about break-even in both.
    #     RUSH YARDS UNDERS at any 0%+ edge -> OFFICIAL. Backtest 142-99
    #       (+9.8%), live 87-64 (+6.7%), no pattern by edge size.
    #     RECEPTIONS OVERS 10-30% -> WATCH. Every-edge record by season:
    #       2024 +4.7%, 2025 -2.3%, Sept 2026 +19.8%; live 27-26 (-4%). Still
    #       logged and graded on their own line ("official" tag in the log,
    #       kept for continuity).
    OFFICIAL_PROP_MARKET = "Receptions"
    OFFICIAL_PROP_SIDE = "over"
    UNDER_PLAY_MIN_EV = 30.0
    MIN_PROP_EV_FOR_TARGETS = 10.0
    MAX_OFFICIAL_PROP_EV = 30.0
    REC_OVERS_OFFICIAL = False          # 10/23/2026: receptions overs 10-30% are Watch, not Official
    REC_YDS_OVER_MIN_EV = 15.0          # receiving yards overs at this edge or more are Official...
    REC_YDS_OVER_MAX_EV = 30.0          # ...up to this edge (11/3/2026: 30%+ went 9-10 in the backtest, 4-9 on 10/31)
    REC_YDS_OVER_MIN_LINE = 25.5        # ...on a line this big or more (11/3/2026: a real role; low lines = backups who often get 0)
    RUSH_UNDER_MIN_EV = 0.0             # rush yards unders at any non-negative edge are Official
    NEVER_WATCH_MARKETS = {"Pass Yards", "Pass Touchdowns", "Rush Touchdowns", "Reception Touchdowns",
                           "Pass Interceptions"}
    # Lines this small mean a low-usage player who often finishes at 0 --
    # a bell curve can't represent that, so the over probability is badly
    # overstated (live example 9/2026: Nolan James Jr. O 5.5 rec yds).
    MIN_OFFICIAL_PROP_LINE = 15.0

    def _valid_price(x):
        return x is not None and not (isinstance(x, float) and pd.isna(x))

    def _prop_log_key(p):
        try:
            import compute_props_clv as _pclv
            return _pclv.prop_key(p)
        except Exception:
            return None

    def _first_prop_flags():
        """{prop key: 'official' or 'capped'} -- whichever a play was tagged
        FIRST, from the line-movement log. Empty (so nothing is sticky) if
        the log is missing or unreadable; never raises."""
        try:
            import compute_props_clv as _pclv
            first = {}
            for (key, tag), rec in _pclv.load_state().items():
                if tag not in ("official", "capped"):
                    continue
                when = str(rec.get("flagged_at") or "")
                if key not in first or when < first[key][0]:
                    first[key] = (when, tag)
            return {k: v[1] for k, v in first.items()}
        except Exception as e:
            print(f"  [warn] line-movement log unreadable ({e}) -- edge cap judged on current edge only")
            return {}

    n_props_scored = 0
    n_props_official = 0
    n_props_watch = 0
    n_under_plays = 0
    n_under_leans = 0
    # What the dashboard needs to price a line the feed does not have
    # (10/2026, "Try another line" in the Props details).
    prop_dists_out = {}
    if props_out and prop_models and player_form:
        prop_dists_out = export_prop_distributions(prop_models)
        raw_projection = capture_raw_projections(prop_models)
        for p in props_out:
            raw_projection.pop("value", None)
            raw_projection.pop("features", None)
            result = score_prop(
                p.get("player_name"), p.get("market_name"), p.get("line"),
                player_form, opponent_schedule_df, opp_defense_lookup, prop_models,
                env_lookup=env_lookup, opp_allowed_lookup=opp_allowed_lookup,
            )
            if result:
                p.update(result)
                n_props_scored += 1
                # This season's game-by-game numbers for this prop's stat
                # (10/2026), shown in the Props tab's Details panel. Stored
                # once per player and stat; each prop only carries the key.
                gl_key, gl_rows = prop_game_log(p.get("player_name"), p.get("market_name"), player_form, player_game_logs)
                if gl_key:
                    p["game_log_key"] = gl_key
                    prop_game_logs_out[gl_key] = gl_rows
                # The stat and unrounded projection, so the dashboard can
                # work out this player's hit chance at any other line.
                p["model_stat"] = market_name_to_stat(p.get("market_name"))
                if raw_projection.get("value") is not None:
                    p["model_projection_raw"] = round(raw_projection["value"], 6)
                p_inputs = slim_prop_inputs(raw_projection.get("features"), p["model_stat"])
                if p_inputs:
                    p["model_inputs"] = p_inputs

                lean = p.get("model_lean")
                lean_price = p.get("over_price") if lean == "over" else p.get("under_price")
                over_prob = p.get("model_over_probability")
                # Whole-number lines can push (10/2026). When the model gives
                # a push chance, the under is its own number (not 1 - over)
                # and a push returns the stake. Half-point lines have no push
                # and are calculated exactly as before.
                push_prob = p.get("model_push_probability") or 0.0
                can_push = push_prob > 0 and p.get("model_under_probability") is not None
                under_prob = (
                    p.get("model_under_probability") if can_push
                    else (1 - over_prob) if over_prob is not None else None
                )
                lean_prob = over_prob if lean == "over" else under_prob
                other_prob = under_prob if lean == "over" else over_prob

                model_ev = None
                if lean_prob is not None and _valid_price(lean_price):
                    if can_push:
                        profit = fo.american_to_decimal(float(lean_price)) - 1
                        model_ev = round((lean_prob * profit - other_prob) * 100, 1)
                    else:
                        model_ev = round(fo.ev_percent(lean_prob, float(lean_price)), 1)
                p["model_ev"] = model_ev
                p["model_lean_probability"] = round(lean_prob, 4) if lean_prob is not None else None
                # 11/2026: the regular model's read on injury-adjusted rush
                # props, same price and math, for the breakdown's toggle.
                ni = p.get("no_injury")
                if ni:
                    try:
                        n_lean = ni["model_lean"]
                        n_price = p.get("over_price") if n_lean == "over" else p.get("under_price")
                        n_over, n_push = ni.get("model_over_probability"), ni.get("model_push_probability") or 0.0
                        n_can_push = n_push > 0 and ni.get("model_under_probability") is not None
                        n_under = ni.get("model_under_probability") if n_can_push else (1 - n_over if n_over is not None else None)
                        n_lp = n_over if n_lean == "over" else n_under
                        n_op = n_under if n_lean == "over" else n_over
                        if n_lp is not None and _valid_price(n_price):
                            if n_can_push:
                                ni["model_ev"] = round((n_lp * (fo.american_to_decimal(float(n_price)) - 1) - n_op) * 100, 1)
                            else:
                                ni["model_ev"] = round(fo.ev_percent(n_lp, float(n_price)), 1)
                        ni["model_lean_probability"] = round(n_lp, 4) if n_lp is not None else None
                    except Exception:
                        pass
                p["is_official_play"] = False
                p["is_watch_play"] = False

        # ---- Injury filter (added 9/2026) ----
        # A player listed Out or Doubtful can't be an official play (Trent
        # Mosley was flagged as a play the week USC ruled him out);
        # Questionable players stay eligible but carry a visible flag.
        n_injury_blocked = 0
        for p in props_out:
            inj = match_player(injury_index, p.get("team"), p.get("player_name"))
            if not inj:
                continue
            p["injury_status"] = inj["status"]
            p["injury_detail"] = inj.get("injury")
            if inj["status"] in BLOCKING_STATUSES:
                n_injury_blocked += 1
        if n_injury_blocked:
            print(f"  {n_injury_blocked} prop(s) on players listed Out/Doubtful -- never official or watch")

        # ---- Official and watch props (10/2026 rules above) ----
        def _eligible(p):
            return (p.get("model_ev") is not None and p["model_ev"] >= MIN_PROP_EV_FOR_TARGETS
                    and p.get("injury_status") not in BLOCKING_STATUSES)

        def _role(p):
            rs, cs = p.get("rec_share") or 0, p.get("carry_share") or 0
            return "featured" if rs >= 0.22 or cs >= 0.55 else ("secondary" if rs >= 0.12 or cs >= 0.30 else "depth")

        def _best_per(group_rows, keyfn):
            # Line shopping: one row per player/market/game -- the book and
            # line with the best EV for the model's side.
            best = {}
            for p in group_rows:
                k = keyfn(p)
                if k not in best or p["model_ev"] > best[k]["model_ev"]:
                    best[k] = p
            return list(best.values())

        candidates = _best_per([p for p in props_out if _eligible(p)
                                and p.get("market_name") == OFFICIAL_PROP_MARKET
                                and p.get("model_lean") == OFFICIAL_PROP_SIDE],
                               lambda p: (p.get("fixture_id"), p.get("player_name")))
        # Edge cap: 30%+ edges go to Watch instead of Official (see rules above).
        # The cap is decided ONCE, by the edge the first time a play is
        # flagged (10/2026). That is how it was tested, and without it a
        # capped play slides back to Official as soon as its price shortens
        # (Cody Jackson: capped at +124 / 42.6%, Official an hour later at
        # +100 / 27.3%). The first flag comes from the line-movement log,
        # data/clv/prop_flags.csv; a play not in the log yet is new and is
        # judged on its current edge.
        first_flag = _first_prop_flags()

        def _is_capped(p):
            was = first_flag.get(_prop_log_key(p))
            return (was == "capped") if was else p["model_ev"] >= MAX_OFFICIAL_PROP_EV

        official = [p for p in candidates if not _is_capped(p)]
        capped = [p for p in candidates if _is_capped(p)]
        for p in official:
            p["is_official_play"] = REC_OVERS_OFFICIAL
            p["is_watch_play"] = not REC_OVERS_OFFICIAL
            p["play_kind"] = "rec_over"
        for p in capped:
            p["is_watch_play"] = True
            p["edge_capped"] = True

        # ---- Receptions unders (10/2026 rules above) ----
        # Best line per player and game, like the overs. A player who is
        # already a receptions over this game (two books far enough apart to
        # put the model on both sides) stays an over.
        over_keys = {(p.get("fixture_id"), p.get("player_name")) for p in candidates}
        unders = _best_per([p for p in props_out if _eligible(p)
                            and p.get("market_name") == OFFICIAL_PROP_MARKET
                            and p.get("model_lean") == "under"
                            and (p.get("fixture_id"), p.get("player_name")) not in over_keys],
                           lambda p: (p.get("fixture_id"), p.get("player_name")))
        under_plays, under_leans = split_reception_unders(unders, UNDER_PLAY_MIN_EV)
        for p in under_plays:
            p["is_official_play"] = True
            p["play_kind"] = "rec_under"
        for p in under_leans:
            p["is_watch_play"] = True
            p["is_under_lean"] = True
            p["play_kind"] = "rec_under_lean"
        n_under_plays, n_under_leans = len(under_plays), len(under_leans)

        # ---- Receiving yards overs and rush yards unders (10/23/2026 rules above) ----
        # 11/3/2026 rule: 15-30% edge AND a line of 25.5+ (a player with a real
        # role). Backtest on the retrained model 21-10, +27%; old-model live
        # 30-11. Everything else at 15%+ is watch only, with the reason.
        rec_yds_all = [p for p in props_out if _eligible(p)
                       and p.get("market_name") == "Reception Yards"
                       and p.get("model_lean") == "over"
                       and p["model_ev"] >= REC_YDS_OVER_MIN_EV]
        _pk = lambda p: (p.get("fixture_id"), p.get("player_name"))
        rec_yds_plays = _best_per([p for p in rec_yds_all if p["model_ev"] < REC_YDS_OVER_MAX_EV
                                   and float(p.get("line") or 0) >= REC_YDS_OVER_MIN_LINE], _pk)
        for p in rec_yds_plays:
            p["is_official_play"] = True
            p["is_watch_play"] = False
            p["play_kind"] = "rec_yds_over"
        played = {_pk(p) for p in rec_yds_plays}
        for p in _best_per([p for p in rec_yds_all if _pk(p) not in played], _pk):
            p["is_watch_play"] = True
            p["play_kind"] = "rec_yds_watch"
            p["rec_yds_watch_reason"] = ("edge 30%+" if p["model_ev"] >= REC_YDS_OVER_MAX_EV
                                         else f"line under {REC_YDS_OVER_MIN_LINE:g}")
        rush_under_plays = _best_per([p for p in props_out
                                      if p.get("model_ev") is not None and p["model_ev"] >= RUSH_UNDER_MIN_EV
                                      and p.get("injury_status") not in BLOCKING_STATUSES
                                      and p.get("market_name") == "Rush Yards"
                                      and p.get("model_lean") == "under"
                                      and _valid_price(p.get("under_price"))],
                                     lambda p: (p.get("fixture_id"), p.get("player_name")))
        # 11/3/2026: official only vs a TOUGH run defense (top third by rush
        # yds allowed vs what those offenses usually gain, earlier games).
        # 2024-26 backtest: tough 442-341 +6.8% (positive every season),
        # soft 90-101 -11.2%. Average / soft / not yet graded -> watch.
        from src.features import run_defense as rdef
        for p in props_out:                      # every rush yds line carries its run-defense grade (tracker, 11/4/2026)
            if p.get("market_name") == "Rush Yards" and p.get("opponent"):
                t0 = run_def_lookup.get(p.get("opponent"))
                p["run_def"] = rdef.bucket(t0)
                p["run_def_tough"] = round(float(t0), 0) if t0 is not None else None
        for p in rush_under_plays:
            t = run_def_lookup.get(p.get("opponent"))
            p["run_def_tough"] = round(float(t), 0) if t is not None else None
            p["run_def"] = rdef.bucket(t)
            if p["run_def"] == "tough":
                p["is_official_play"] = True
                p["is_watch_play"] = False
                p["play_kind"] = "rush_under"
            else:
                p["is_official_play"] = False
                p["is_watch_play"] = True
                p["play_kind"] = "rush_under_watch"

        # ---- Matchup label on every receptions prop (10/2026) ----
        try:
            from src.features.live_player_features import _normalize_name as _name_key
            n_labelled = (matchup_features.label_props(props_out, player_form, matchup_pos, matchup_def, _name_key)
                          if matchup_features is not None and matchup_def else 0)
            if matchup_def:
                print(f"  {n_labelled} receptions prop line(s) given a matchup label")
        except Exception as e:
            print(f"  [warn] matchup labels skipped ({type(e).__name__}: {e})")
        # ---- Matchup grade (A+ to F) on every gradable prop (10/2026) ----
        try:
            if defense_grades is not None and grade_profiles:
                from src.features.live_player_features import _normalize_name as _name_key
                n_graded = defense_grades.label_props(props_out, player_form, matchup_pos, grade_profiles, _name_key,
                                                      publish_pff=bool(getattr(config, "PUBLISH_PFF_NUMBERS", False)))
                print(f"  {n_graded} prop line(s) given a matchup grade"
                      f"{' (with PFF numbers)' if getattr(config, 'PUBLISH_PFF_NUMBERS', False) else ''}")
        except Exception as e:
            print(f"  [warn] matchup grades skipped ({type(e).__name__}: {e})")
        # 12/2026: bowl props are watch only (src/analysis/bowls.py), except the
        # kinds in config.BOWL_OFFICIAL_PROP_KINDS (12/19/2026). The kind
        # changes too, so they never enter the official prop record.
        n_bowl_props = 0
        for p in props_out:
            if p.get("play_kind") in getattr(config, "BOWL_OFFICIAL_PROP_KINDS", set()):
                continue        # 12/19/2026: tested profitable in bowls, stays official
            if bowls.held(p.get("start_time")) and (p.get("is_official_play") or p.get("play_kind") in ("rec_under", "rec_under_lean")):
                n_bowl_props += bool(p.get("is_official_play"))
                p["is_official_play"], p["is_watch_play"], p["bowl_watch"] = False, True, True
                p["play_kind"] = str(p.get("play_kind")) + "_bowl"
        if n_bowl_props:
            print(f"  {n_bowl_props} bowl prop(s) moved from Official to Watch")
        official_keys = {(p.get("fixture_id"), p.get("player_name"), p.get("market_name"))
                         for p in props_out if p.get("is_official_play")}
        watch = _best_per([p for p in props_out if _eligible(p) and not p.get("is_official_play")
                           and (p.get("fixture_id"), p.get("player_name"), p.get("market_name")) not in official_keys
                           and p.get("market_name") not in NEVER_WATCH_MARKETS
                           and p.get("market_name") != OFFICIAL_PROP_MARKET
                           and _role(p) == "secondary"],
                          lambda p: (p.get("fixture_id"), p.get("player_name"), p.get("market_name")))
        for p in watch:
            p["is_watch_play"] = True
        n_props_official = (len(official) if REC_OVERS_OFFICIAL else 0) + len(rec_yds_plays) + len(rush_under_plays)
        n_props_watch = len(watch) + len(capped) + (0 if REC_OVERS_OFFICIAL else len(official))
        if capped:
            print(f"  {len(capped)} receptions over(s) with a {MAX_OFFICIAL_PROP_EV:.0f}%+ edge moved from Official to Watch (edge cap)")
    if props_out:
        print(f"  {n_props_scored} of {len(props_out)} posted prop line(s) scored with a real model prediction "
              f"({n_props_official} OFFICIAL: receiving yards overs at {REC_YDS_OVER_MIN_EV:.0f}-{REC_YDS_OVER_MAX_EV:.0f}% EV on lines {REC_YDS_OVER_MIN_LINE:g}+ and "
              f"rush yards unders at {RUSH_UNDER_MIN_EV:.0f}%+ EV, best price; "
              f"{n_under_plays} OFFICIAL: receptions unders at {UNDER_PLAY_MIN_EV:.0f}%+ EV; "
              f"{n_under_leans} UNDER LEAN: receptions unders at {MIN_PROP_EV_FOR_TARGETS:.0f}% to {UNDER_PLAY_MIN_EV:.0f}% EV; "
              f"{n_props_watch} WATCH: secondary-role props at {MIN_PROP_EV_FOR_TARGETS:.0f}%+ EV -- "
              f"the rest show a LEAN or the posted line only. See "
              f"live_player_features.py's matching-limitations note if the scored count looks lower than "
              f"expected once real games are underway)")

    # Fantasy point projections (PPR) -- unlike props, these don't need a
    # posted PrizePicks line to exist at all: every player in player_form
    # who clears MIN_GAMES_FOR_FANTASY gets a projection for their next
    # upcoming game, straight from the same trained per-stat models used
    # for props. See src/features/live_player_features.py's
    # project_player_fantasy() for the scoring weights and the "why every
    # stat category, not just the player's likely position" reasoning.
    #
    # NOTE: this uses MIN_GAMES_FOR_FANTASY (1 game), not the props
    # threshold MIN_GAMES_FOR_PROP_MODEL (2 games) -- per explicit user
    # request, to get real projections off Week 1 data immediately rather
    # than waiting for a second game. A 1-game "rolling average" is just
    # that player's real Week 1 stat line, so it's still real data, just
    # noisier than a 2+ game average would be -- worth knowing before
    # trusting a single huge or tiny game too much this early.
    fantasy_out = []
    if prop_models and player_form:
        print(f"Projecting PPR fantasy points for every player with {MIN_GAMES_FOR_FANTASY}+ real "
              f"{season_year} game(s) (independent of whether PrizePicks has posted a prop for them)...")
        for name_key, entry in player_form.items():
            if entry["games_played_prior"] < MIN_GAMES_FOR_FANTASY:
                continue
            result = project_player_fantasy(entry, opponent_schedule_df, opp_defense_lookup, prop_models,
                                            env_lookup=env_lookup, opp_allowed_lookup=opp_allowed_lookup)
            if result:
                fantasy_out.append({
                    "player_name": entry["display_name"],
                    "team": entry.get("team"),
                    "games_played_prior": entry["games_played_prior"],
                    **result,
                })
        fantasy_out.sort(key=lambda r: r["projected_points"], reverse=True)
        print(f"  {len(fantasy_out)} player(s) projected (of {sum(1 for v in player_form.values() if v['games_played_prior'] >= MIN_GAMES_FOR_FANTASY)} "
              f"eligible by games played -- the gap is players with no upcoming-opponent match or missing "
              f"opponent-defense data)")

    print("Loading real-sportsbook player-prop market catalog (for placeholder tab)...")
    try:
        prop_market_catalog = odds_api_client.get_prop_market_catalog()
    except Exception as e:
        print(f"  [warn] could not load prop market catalog: {e}")
        prop_market_catalog = []

    bowl_watch = {}
    try:
        bowl_watch = bowls.update_log(games_out, full_schedule_df, _normalize_team_name, datetime.now(timezone.utc).isoformat())
        print(f"  Bowl watch: {len(bowl_watch.get('plays', {}))} spread(s) logged")
    except Exception as e:
        print(f"  [warn] bowl watch skipped ({type(e).__name__}: {e})")

    print("Snapshotting today's line for any game that qualifies as a flagged spread play "
          "(CLV tracking — see src/analysis/clv.py)...")
    try:
        n_snapshotted = clv_tracking.append_line_snapshots(games_out, full_schedule_df, config.CLV_SNAPSHOTS_PATH)
        print(f"  {n_snapshotted} qualifying game(s) snapshotted to {config.CLV_SNAPSHOTS_PATH} "
              f"(threshold: {clv_tracking.SPREAD_EDGE_THRESHOLD_POINTS}+ point edge, same as the "
              f"dashboard's own flagged-play filter). Run scripts/compute_clv.py separately to grade "
              f"any of these against real closing lines once their games are complete.")
    except Exception as e:
        print(f"  [warn] CLV snapshot step failed: {e} — dashboard export continues unaffected")

    try:
        n_logged = append_model_inputs_log(input_log_rows, MODEL_INPUTS_LOG)
        print(f"  logged the model's inputs for {n_logged} game(s) to {MODEL_INPUTS_LOG}")
    except Exception as e:
        print(f"  [warn] model input log failed: {e} -- dashboard export continues unaffected")

    # ---- Anytime TD section (10/2026, display only -- see scripts/anytime_td.py) ----
    anytime_td_out, anytime_td_note = [], "not built this run"
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import anytime_td as _atd
        # Reuse the props loop's capture: models are only wrapped once, so a
        # second capture would hand back a dict nothing ever fills.
        _raw_td = locals().get("raw_projection")
        if _raw_td is None and prop_models:
            _raw_td = capture_raw_projections(prop_models)
        anytime_td_out, anytime_td_note = _atd.build(
            player_form, opponent_schedule_df, opp_defense_lookup, prop_models, score_prop, _normalize_name,
            env_lookup=env_lookup, opp_allowed_lookup=opp_allowed_lookup,
            injury_lookup=lambda team, player: match_player(injury_index, team, player), raw=_raw_td)
    except Exception as e:
        anytime_td_note = f"skipped ({type(e).__name__}: {e})"
    print(f"  anytime TD: {anytime_td_note}")

    # ---- TDs allowed by position (10/30/2026, display only -- src/features/td_allowed.py) ----
    td_allowed_out, td_allowed_note = [], "not built this run"
    try:
        from src.features import td_allowed as _tda
        _stats = locals().get("player_stats_long_current")
        if _stats is not None:
            td_allowed_out, td_allowed_note, _pos_of = _tda.build(
                _stats, schedule_df, season_year,
                pool=set(teams_df["school"].dropna()) if "school" in teams_df.columns else None)
            # Position on each prop / anytime TD row, for the tab's "This week" view.
            for _row in list(props_out or []) + list(anytime_td_out or []):
                _p = _pos_of(_row.get("team"), _row.get("player_name"))
                if _p:
                    _row["pos"] = _p
        else:
            td_allowed_note = "no box scores pulled this run"
    except Exception as e:
        td_allowed_note = f"skipped ({type(e).__name__}: {e})"
    print(f"  TDs allowed: {td_allowed_note}")

    teams_out = build_teams_export(games_out, team_lookup, sp_lookup, sp_splits_lookup, pace_returning_lookup)

    # ---- CFP bracket (12/2026, Rod -- for fun only, never feeds the Bet Card) ----
    # Prices every possible matchup of the 12 playoff teams with the same
    # model chain as the real games (upgraded -> backup -> preseason prior),
    # so the dashboard's CFP Bracket tab can simulate the bracket.
    cfp_out = None
    try:
        from src.analysis import cfp as _cfp
        _bracket = _cfp.load_bracket()
        if _bracket and prior is not None:
            def _cfp_score(home, away, neutral):
                hr, ar = match_sp_rating(home, sp_lookup), match_sp_rating(away, sp_lookup)
                if hr is None or ar is None:
                    return None
                wx = dict(bowls.NEUTRAL_WEATHER)
                # Unscheduled games: a kickoff well past the title game caps both
                # teams' rest at the same 21 days, i.e. rest_diff = 0 (no team
                # gets a rest edge for a game whose date isn't known yet).
                args = dict(pace_returning=pace_returning_lookup, core_ratings=core_ratings_lookup,
                            weather=wx, v2_lookup=v2_lookup, qb_out=qb_out,
                            kickoff=f"{season_year + 1}-03-01T00:00:00Z")
                for mdl, tag in ((trained_model, "trained_model"), (trained_model_v1, "trained_model")):
                    if mdl is None:
                        continue
                    m = score_with_trained_model(home, away, hr, ar, bool(neutral), current_season_form, mdl, **args)
                    if m is not None:
                        base, sd, src = m, mdl.residual_std, tag
                        break
                else:
                    base = fo.preseason_predicted_margin(hr - ar, prior, neutral_site=bool(neutral))
                    sd, src = prior["residual_std"], "preseason_prior"
                hov, aov = get_team_override(home, injury_overrides), get_team_override(away, injury_overrides)
                base += (hov["points"] if hov else 0.0) - (aov["points"] if aov else 0.0)
                return base, sd, src

            def _cfp_meta(school):
                m = match_team(school, team_lookup)
                return {"logo": m.get("logo"), "color": m.get("color"), "abbr": derive_abbr(school, m.get("abbreviation"))}

            cfp_out = _cfp.build(_bracket, _cfp_score, _cfp_meta, post_df=post_df,
                                 norm=_normalize_team_name, games_out=games_out)
            print(f"  CFP bracket: {len(cfp_out['pairs'])} of 66 matchups priced, "
                  f"{len(cfp_out['results'])} game(s) final"
                  + (f", missing {cfp_out['missing']}" if cfp_out["missing"] else ""))
    except Exception as e:
        print(f"  [warn] CFP bracket skipped ({type(e).__name__}: {e})")

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "team_metadata_year": year,
        "current_season_year": season_year,
        "preseason_prior": prior,
        "teams": teams_out,
        "team_directory": build_team_directory(team_lookup),
        "games": games_out,
        "totals": totals_out,
        "totals_watch": totals_watch,
        "bowl_watch": {"spreads": list((bowl_watch.get("plays") or {}).values()), "record": bowls.record((bowl_watch.get("plays") or {}).values())},
        "cfp": cfp_out,
        "totals_record": totals_record,
        "totals_backtest": totals_backtest,
        "props": props_out,
        "prop_game_logs": prop_game_logs_out,
        "prop_distributions": prop_dists_out,
        "props_receiving_inputs": props_receiving_inputs,
        "props_matchups": props_matchups,
        "props_matchup_grades": props_matchup_grades,
        "team_matchup": team_matchup_out,
        "team_matchup_meta": team_matchup_meta,
        "prop_market_catalog": prop_market_catalog,
        "fantasy": fantasy_out,
        "anytime_td": anytime_td_out,
        "anytime_td_note": anytime_td_note,
        "td_allowed": td_allowed_out,
        "td_allowed_note": td_allowed_note,
        "injuries": injuries,
        "injuries_as_of": injuries_asof,
    }

    os.makedirs("docs/data", exist_ok=True)
    with open("docs/data/latest.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    n_unmatched = sum(1 for g in games_out if g["home_unmatched"] or g["away_unmatched"])
    n_no_model = len(games_out) - n_with_model_line
    n_neutral = sum(1 for g in games_out if g.get("neutral_site"))
    print(f"Wrote docs/data/latest.json: {len(games_out)} games ({n_unmatched} with an "
          f"unmatched team logo), {n_with_model_line} with a model fair-odds/EV line, "
          f"{n_no_model} without (insufficient data), {n_neutral} flagged neutral-site "
          f"({n_neutral_unknown} had no neutral-site match in CFBD's schedule, "
          f"assumed a normal home game), {n_injury_applications} manual injury-override "
          f"adjustment(s) applied (of {len(injury_overrides)} teams flagged in "
          f"config/injury_overrides.csv), {n_trained_model_games} game(s) scored with a trained model ({n_backup_model_games} of them on the backup "
          f"current-feature model because an upgraded input was missing) -- the "
          f"trained in-season GameMarginModel instead of the preseason prior "
          f"(both teams had {MIN_GAMES_FOR_TRAINED_MODEL}+ real {season_year} games), "
          f"{len(teams_out)} teams with a real "
          f"SP+ rating exported, {len(props_out)} prop rows, "
          f"{len(prop_market_catalog)} prop market types in catalog.")

    # Diagnostic added 9/19/2026: the summary line above only ever reported
    # HOW MANY games switched to the trained model, never WHY the rest
    # didn't -- and score_with_trained_model requires all 14 feature
    # columns simultaneously (games-played, SP+, pace, returning
    # production, CORE, and full weather), so "0 games switched over"
    # could mean any one of several different real causes. This breaks
    # down every block reason score_with_trained_model actually hit this
    # run, so the bottleneck is a number in this log, not a guess.
    if trained_model_diagnostics:
        print("\nWhy games stayed on the preseason prior instead of switching to the trained model "
              "(one game can hit more than one reason if fixing one still leaves another missing):")
        reason_counts = {k: v for k, v in trained_model_diagnostics.items() if k != '_team_detail'}
        for reason, count in sorted(reason_counts.items(), key=lambda kv: -kv[1]):
            print(f"  {count:>3}  {reason}")
        team_detail = trained_model_diagnostics.get('_team_detail', [])
        if team_detail:
            print(f"\n  Matchups behind those two reasons ({len(team_detail)} total):")
            for line in team_detail:
                print(f"    {line}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True,
                         help="Season to pull team metadata (logos/colors) for.")
    args = parser.parse_args()
    main(args.year)
