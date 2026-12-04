"""Per-bookmaker odds from The Odds API (the-odds-api.com, v4).

Since BSD moved to its v2 API, per-bookmaker odds (/api/v2/events/{id}/odds/
comparison/) need its paid "Football Unlimited" plan; a free BSD key gets only
one consensus price. Odds snapshots, the decision ledger and closing-line
capture all need individual books, so they read them from here instead.

``comparison_for(event, competition)`` returns the SAME shape BSD's comparison
endpoint did, so those consumers' parsing is unchanged:

    {"bookmakers_count": int, "source": "the_odds_api", "markets": {
        "1x2": {"HOME"|"DRAW"|"AWAY": {"bookmakers": {book: {"decimal_odds": x}}}},
        "over_under_25": {"over@2.5"|"under@2.5": {"bookmakers": {...}}},
    }}

Credits
-------
The Odds API bills each odds request at (number of markets x number of
regions) credits and returns every upcoming match of one competition in that
request. So a competition is fetched at most once per CACHE_TTL_MINUTES and
every BSD event in it is answered from that one response. Three limits apply,
each reported, never silently:

  * scope: only competitions in SCOPE are ever fetched. Default: the surfaced
    (bettable) competitions; THE_ODDS_API_SCOPE=all widens it to every
    competition in SPORTS.
  * reserve: never spend the last RESERVE_CREDITS of the plan's allowance.
  * daily pace: at most THE_ODDS_API_DAILY_CREDITS per UTC day (default: the
    remaining allowance spread over PACE_DAYS), so one busy Saturday cannot
    drain the month.

Hitting the reserve or the daily pace raises OddsApiBudget; callers stop
polling and say so. An invalid key or a plan with no credits left raises
OddsApiUnavailable, which callers must re-raise.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CACHE_DIR = DATA / "odds_api_cache"
USAGE_FILE = DATA / "odds_api_usage.json"

API_URL = "https://api.the-odds-api.com/v4/sports/{sport}/odds/"
SOURCE = "the_odds_api"

# Our competition name -> The Odds API sport key (from /v4/sports?all=true,
# 2026-12-04). Competitions it does not list (e.g. Scottish Championship,
# Brasileirao while out of season) simply have no per-book odds.
SPORTS = {
    "Premier League": "soccer_epl",
    "Championship": "soccer_efl_champ",
    "League One": "soccer_england_league1",
    "League Two": "soccer_england_league2",
    "FA Cup": "soccer_fa_cup",
    "EFL Cup": "soccer_england_efl_cup",
    "Scottish Premiership": "soccer_spl",
    "Bundesliga": "soccer_germany_bundesliga",
    "2. Bundesliga": "soccer_germany_bundesliga2",
    "DFB-Pokal": "soccer_germany_dfb_pokal",
    "Serie A": "soccer_italy_serie_a",
    "Serie B": "soccer_italy_serie_b",
    "Coppa Italia": "soccer_italy_coppa_italia",
    "Ligue 1": "soccer_france_ligue_one",
    "Ligue 2": "soccer_france_ligue_two",
    "Coupe de France": "soccer_france_coupe_de_france",
    "La Liga": "soccer_spain_la_liga",
    "Segunda División": "soccer_spain_segunda_division",
    "Copa del Rey": "soccer_spain_copa_del_rey",
    "Champions League": "soccer_uefa_champs_league",
    "Europa League": "soccer_uefa_europa_league",
    "Conference League": "soccer_uefa_europa_conference_league",
    "Eredivisie": "soccer_netherlands_eredivisie",
    "Liga Portugal": "soccer_portugal_primeira_liga",
    "Belgian Pro League": "soccer_belgium_first_div",
    "Super Lig": "soccer_turkey_super_league",
    "Austrian Bundesliga": "soccer_austria_bundesliga",
    "Eliteserien": "soccer_norway_eliteserien",
    "Greek Super League": "soccer_greece_super_league",
    "Swiss Super League": "soccer_switzerland_superleague",
    "Danish Superliga": "soccer_denmark_superliga",
    "Ekstraklasa": "soccer_poland_ekstraklasa",
    "Allsvenskan": "soccer_sweden_allsvenskan",
    "League of Ireland": "soccer_league_of_ireland",
    "Veikkausliiga": "soccer_finland_veikkausliiga",
    "Russian Premier League": "soccer_russia_premier_league",
    "MLS": "soccer_usa_mls",
    "J1 League": "soccer_japan_j_league",
    "K League 1": "soccer_korea_kleague1",
    "Brasileirao Serie A": "soccer_brazil_campeonato",
    "Brasileirao Serie B": "soccer_brazil_serie_b",
    "Saudi Pro League": "soccer_saudi_arabia_pro_league",
    "Chinese Super League": "soccer_china_superleague",
    "Liga MX Apertura": "soccer_mexico_ligamx",
    "Liga MX Clausura": "soccer_mexico_ligamx",
    "Copa Libertadores": "soccer_conmebol_copa_libertadores",
    "Copa Sudamericana": "soccer_conmebol_copa_sudamericana",
}

MARKETS = ("h2h", "totals")
CACHE_TTL_MINUTES = 15        # = the capture job's interval
RESERVE_CREDITS = 20
PACE_DAYS = 14
KICKOFF_TOLERANCE = timedelta(hours=3)
TOTAL_LINE = 2.5


class OddsApiBudget(RuntimeError):
    """Our own pacing limit was reached; stop polling for now."""


class OddsApiUnavailable(RuntimeError):
    """Bad key or no credits left on the plan: a configuration failure."""


def regions() -> tuple[str, ...]:
    raw = os.environ.get("THE_ODDS_API_REGIONS", "eu")
    return tuple(r.strip() for r in raw.split(",") if r.strip())


def request_cost() -> int:
    return len(MARKETS) * len(regions())


def scope() -> set[str]:
    """Competitions this module may spend credits on."""
    if os.environ.get("THE_ODDS_API_SCOPE", "").strip().lower() == "all":
        return set(SPORTS)
    from .prediction_scope import SURFACED_COMPETITION_SET
    return set(SURFACED_COMPETITION_SET) & set(SPORTS)


def api_key() -> str | None:
    from api_keys import get_key
    return get_key("the-odds-api", env="THE_ODDS_API_KEY")


# ── credit accounting ──────────────────────────────────────────────────────

def load_usage() -> dict:
    try:
        return json.loads(USAGE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _save_usage(usage: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = USAGE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(usage, indent=2) + "\n")
    tmp.replace(USAGE_FILE)


def daily_cap(usage: dict) -> int | None:
    """Credits allowed per UTC day, or None before the first response."""
    override = os.environ.get("THE_ODDS_API_DAILY_CREDITS")
    if override:
        return int(override)
    remaining = usage.get("remaining")
    if remaining is None:
        return None
    return max(0, int(remaining) - RESERVE_CREDITS) // PACE_DAYS


def _check_budget(usage: dict, today: str) -> None:
    cost = request_cost()
    remaining = usage.get("remaining")
    if remaining is not None and int(remaining) - cost < RESERVE_CREDITS:
        raise OddsApiBudget(
            f"The Odds API: {remaining} credits left, reserve is "
            f"{RESERVE_CREDITS} — not fetching")
    spent = int(usage.get("spent_today", 0)) if usage.get("day") == today else 0
    cap = daily_cap(usage)
    if cap is not None and spent + cost > cap:
        raise OddsApiBudget(
            f"The Odds API: daily pace reached ({spent}/{cap} credits today)")


def _record_usage(headers, today: str) -> None:
    usage = load_usage()
    if usage.get("day") != today:
        usage["day"], usage["spent_today"] = today, 0
    try:
        last = int(headers.get("x-requests-last") or request_cost())
    except (TypeError, ValueError):
        last = request_cost()
    usage["spent_today"] = int(usage.get("spent_today", 0)) + last
    for field in ("remaining", "used"):
        value = headers.get(f"x-requests-{field}")
        if value not in (None, ""):
            usage[field] = int(float(value))
    usage["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _save_usage(usage)


# ── fetching ───────────────────────────────────────────────────────────────

_MEMO: dict[str, tuple[datetime, list]] = {}


def _http_get(url: str):
    """(payload, headers). Separate so tests can stub the network."""
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8")), resp.headers


def fetch_sport(sport: str, key: str, now: datetime | None = None) -> list[dict]:
    """All upcoming events of one sport with bookmaker odds, cached per TTL."""
    now = now or datetime.now(timezone.utc)
    ttl = timedelta(minutes=CACHE_TTL_MINUTES)
    memo = _MEMO.get(sport)
    if memo and now - memo[0] < ttl:
        return memo[1]
    path = CACHE_DIR / f"{sport}.json"
    try:
        cached = json.loads(path.read_text())
        fetched = datetime.fromisoformat(cached["fetched_at"])
        if now - fetched < ttl and cached.get("regions") == list(regions()):
            _MEMO[sport] = (fetched, cached["events"])
            return cached["events"]
    except (OSError, ValueError, KeyError):
        pass

    today = now.date().isoformat()
    _check_budget(load_usage(), today)
    query = urllib.parse.urlencode({
        "apiKey": key, "regions": ",".join(regions()),
        "markets": ",".join(MARKETS), "oddsFormat": "decimal",
        "dateFormat": "iso",
    })
    try:
        events, headers = _http_get(API_URL.format(sport=sport) + "?" + query)
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")[:300]
        except OSError:
            pass
        if exc.code in (401, 403) or "OUT_OF_USAGE_CREDITS" in body:
            raise OddsApiUnavailable(
                f"The Odds API HTTP {exc.code}: {body}") from exc
        if exc.code in (404, 422):          # unknown or out-of-season sport
            events, headers = [], exc.headers or {}
        else:
            raise RuntimeError(f"The Odds API HTTP {exc.code} for {sport}: "
                               f"{body}") from exc
    _record_usage(headers, today)
    events = events if isinstance(events, list) else []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched_at": now.isoformat(),
                                "regions": list(regions()),
                                "events": events}))
    _MEMO[sport] = (now, events)
    return events


# ── matching a BSD event to an Odds API event ──────────────────────────────

def _kickoff(value) -> datetime | None:
    try:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def _same_club(a: str, b: str, country: str | None) -> tuple[bool, bool]:
    """(exact, plausible): canonical identity first, then the conservative
    affinity test the identity review uses."""
    from .club_identity import _affinity, canonical_name
    if canonical_name(a, country=country) == canonical_name(b, country=country):
        return True, True
    return False, _affinity(a, b)[0]


def match_event(bsd_event: dict, candidates: list[dict],
                country: str | None = None) -> dict | None:
    """The Odds API event for one BSD event, or None when not unique.

    Kickoffs must agree within KICKOFF_TOLERANCE. Both clubs matching by
    canonical identity wins; otherwise a single candidate whose two clubs both
    pass the affinity test is accepted. Ambiguity returns None — a wrong match
    would attach another fixture's prices.
    """
    ko = _kickoff(bsd_event.get("event_date") or bsd_event.get("date"))
    home = str(bsd_event.get("home_team") or "")
    away = str(bsd_event.get("away_team") or "")
    if ko is None or not home or not away:
        return None
    exact, loose = [], []
    for cand in candidates:
        cko = _kickoff(cand.get("commence_time"))
        if cko is None or abs(cko - ko) > KICKOFF_TOLERANCE:
            continue
        h_exact, h_ok = _same_club(home, str(cand.get("home_team") or ""), country)
        a_exact, a_ok = _same_club(away, str(cand.get("away_team") or ""), country)
        if h_exact and a_exact:
            exact.append(cand)
        elif h_ok and a_ok:
            loose.append(cand)
    if len(exact) == 1:
        return exact[0]
    if not exact and len(loose) == 1:
        return loose[0]
    return None


def to_comparison(odds_event: dict) -> dict:
    """Odds API event -> BSD /odds/comparison/ shape."""
    home = odds_event.get("home_team")
    away = odds_event.get("away_team")
    one_x_two: dict[str, dict] = {"HOME": {"bookmakers": {}},
                                  "DRAW": {"bookmakers": {}},
                                  "AWAY": {"bookmakers": {}}}
    totals: dict[str, dict] = {"over@2.5": {"bookmakers": {}},
                               "under@2.5": {"bookmakers": {}}}
    books = set()
    for book in odds_event.get("bookmakers") or []:
        slug = str(book.get("key") or book.get("title") or "")
        if not slug:
            continue
        for market in book.get("markets") or []:
            for outcome in market.get("outcomes") or []:
                try:
                    price = float(outcome.get("price"))
                except (TypeError, ValueError):
                    continue
                if price <= 1.0:
                    continue
                name = outcome.get("name")
                quote = {"decimal_odds": price,
                         "last_update": market.get("last_update")
                         or book.get("last_update")}
                if market.get("key") == "h2h":
                    side = ("HOME" if name == home else "AWAY" if name == away
                            else "DRAW" if str(name).lower() == "draw" else None)
                    if side:
                        one_x_two[side]["bookmakers"][slug] = quote
                        books.add(slug)
                elif market.get("key") == "totals":
                    try:
                        point = float(outcome.get("point"))
                    except (TypeError, ValueError):
                        continue
                    if point != TOTAL_LINE:
                        continue
                    side = str(name).lower()
                    if side in ("over", "under"):
                        totals[f"{side}@2.5"]["bookmakers"][slug] = quote
                        books.add(slug)
    markets = {}
    if any(v["bookmakers"] for v in one_x_two.values()):
        markets["1x2"] = one_x_two
    if any(v["bookmakers"] for v in totals.values()):
        markets["over_under_25"] = totals
    return {"bookmakers_count": len(books), "markets": markets,
            "source": SOURCE, "odds_api_event_id": odds_event.get("id")}


EMPTY = {"bookmakers_count": 0, "markets": {}, "source": SOURCE}


def comparison_for(bsd_event: dict, competition: str, country: str | None = None,
                   key: str | None = None, now: datetime | None = None) -> dict:
    """Per-bookmaker odds for one BSD event, in BSD's comparison shape.

    Returns an empty comparison when the competition is out of scope, not
    covered, or the event cannot be matched uniquely. Raises OddsApiBudget /
    OddsApiUnavailable as described in the module docstring.
    """
    sport = SPORTS.get(competition)
    if sport is None or competition not in scope():
        return dict(EMPTY)
    key = key or api_key()
    if not key:
        raise OddsApiUnavailable("No The Odds API key: add 'the-odds-api' to "
                                 "data/api_keys.json or set THE_ODDS_API_KEY")
    match = match_event(bsd_event, fetch_sport(sport, key, now=now), country)
    return to_comparison(match) if match else dict(EMPTY)
