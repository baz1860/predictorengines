"""BSD (Bzzoiro Sports Data) API client — v2 only.

Free football data — no rate limits, no credit card required.
Register at https://sports.bzzoiro.com/register/ to get a key.

Authentication: Authorization: Token YOUR_API_KEY (header on every request)
Base URL:       https://sports.bzzoiro.com

The v1 football API (/api/events/, /api/player-stats/, /api/leagues/...) was
retired by BSD and now answers HTTP 410 Gone. Everything here talks to
/api/v2/. Event IDs and player IDs are the SAME in both generations (verified
2026-12-04 against cached v1 payloads), so fixture_id / player_id keys stored
in our data carry over unchanged.

v2 splits what v1 embedded in one event payload into sub-resources:

  /api/v2/events/                 list (league_id only, no league name/odds)
  /api/v2/events/{id}/            detail (same shape as a list item)
  /api/v2/events/{id}/stats/      team stats, shotmap, xG
  /api/v2/events/{id}/lineups/    confirmed/predicted XI + unavailable_players
  /api/v2/events/{id}/odds/       consensus odds (v1's top-level odds_*)
  /api/v2/events/{id}/player-stats/  per-player stats (v1 /api/player-stats/)
  /api/v2/leagues/                league catalogue (id -> name, country)

``get_all_events`` / ``get_event`` / ``get_all_player_stats`` reassemble the
v1-shaped payloads the engines were written against, so callers keep reading
``league``, ``odds_home``, ``unavailable_players``, ``lineups`` and
``live_stats``. Sub-resources cost one request per event, so list callers opt
in with ``include=`` and can drop irrelevant events first with ``where=``.

Shared pagination convention (all BSD list endpoints):
  ?limit=200&offset=0  ->  {"count": N, "next": "...", "results": [...]}

BSD docs:    https://sports.bzzoiro.com/docs/football/
Swagger UI:  https://sports.bzzoiro.com/api/docs/
OpenAPI:     https://sports.bzzoiro.com/api/schema/
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

BSD_BASE = "https://sports.bzzoiro.com"
_DEFAULT_LIMIT = 200          # BSD max page size
_TIMEOUT = 30                 # seconds
_STATUS_ALIASES = {
    "upcoming": "notstarted", "scheduled": "notstarted", "ns": "notstarted",
    "finished": "finished", "ft": "finished", "live": "inprogress",
}
_RETRIES = 3                  # on HTTP 429 only
_ENRICH_WORKERS = 4           # concurrent sub-resource requests per list call

# v1 /api/events/ silently defaulted to "the next 7 days" when no date or
# season filter was passed, and several callers rely on that window. v2 has
# NO default window (status=notstarted alone returns ~9k fixtures out to
# 2028), so the v1 default is reproduced explicitly here.
_V1_DEFAULT_WINDOW_DAYS = 7
_V1_TO_V2_FILTERS = {"league": "league_id", "season": "season_id",
                     "team": "team_name"}
_V1_ONLY_FILTERS = {"full", "tz"}

EVENT_INCLUDES = ("odds", "lineups", "stats", "venue")


class BSDNotEntitled(RuntimeError):
    """HTTP 403 ``bookmakers_not_entitled``: the key lacks the paid tier.

    Since the v2 migration BSD serves per-bookmaker odds
    (/events/{id}/odds/comparison/, /odds/best/) only to "Football Unlimited"
    keys. This is a plan problem, not a transient one, so callers that loop
    over events must re-raise it rather than skip the event — otherwise an
    unentitled key silently produces zero odds snapshots forever.
    """


def _get(path: str, api_key: str, **params) -> Any:
    """Single authenticated GET to the BSD API.

    Raises RuntimeError if the HTTP request fails or the response signals
    an error.  All other parsing is left to callers.
    """
    qs = urllib.parse.urlencode(
        {k: v for k, v in params.items() if v is not None}
    )
    url = f"{BSD_BASE}{path}"
    if qs:
        url += "?" + qs
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Token {api_key}",
            "Accept": "application/json",
        },
    )
    for attempt in range(_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < _RETRIES:
                try:
                    wait = float(exc.headers.get("Retry-After") or 0)
                except (TypeError, ValueError):
                    wait = 0.0
                time.sleep(max(wait, 2.0 ** attempt))
                continue
            if exc.code == 403:
                try:
                    body = json.loads(exc.read() or b"{}")
                except (ValueError, OSError):
                    body = {}
                if body.get("code") == "bookmakers_not_entitled":
                    raise BSDNotEntitled(
                        f"BSD 403 for {path}: {body.get('detail')}"
                    ) from exc
            raise RuntimeError(
                f"BSD HTTP {exc.code} for {path}: {exc.reason}"
            ) from exc


# ── BSD v2 spatial/event feed ────────────────────────────────────────────────

def get_v2_events_page(api_key: str, **params) -> dict:
    """Return one page from BSD's v2 event index.

    Raw v2 shape and v2 filter names (``league_id``, ``season_id``, ...).
    Most callers want ``get_all_events``, which returns the v1 shape.
    """
    return _get("/api/v2/events/", api_key, **params)


def get_all_v2_events(api_key: str, **filters) -> list[dict]:
    """Fetch all pages of the v2 event index, deduplicated by event ID."""
    results: list[dict] = []
    limit = int(filters.pop("limit", _DEFAULT_LIMIT))
    offset = 0
    seen: set[int | str] = set()
    while True:
        page = get_v2_events_page(api_key, limit=limit, offset=offset, **filters)
        batch = page.get("results") or page.get("events") or []
        for item in batch:
            eid = item.get("id")
            if eid not in seen:
                seen.add(eid)
                results.append(item)
        if not page.get("next") or not batch:
            break
        offset += limit
    return results


def get_v2_event(api_key: str, event_id: int | str) -> dict:
    """Return v2 event metadata for one event."""
    return _get(f"/api/v2/events/{event_id}/", api_key)


def get_v2_event_stats(api_key: str, event_id: int | str) -> dict:
    """Return team stats, shotmap, momentum and average positions."""
    return _get(f"/api/v2/events/{event_id}/stats/", api_key)


def get_v2_event_lineups(api_key: str, event_id: int | str) -> dict:
    """Return confirmed or predicted lineups for one v2 event."""
    return _get(f"/api/v2/events/{event_id}/lineups/", api_key)


def get_v2_event_incidents(api_key: str, event_id: int | str) -> dict:
    """Return goals, cards, substitutions and other event incidents."""
    return _get(f"/api/v2/events/{event_id}/incidents/", api_key)


def get_v2_event_player_stats(api_key: str, event_id: int | str) -> dict:
    """Return the v2 per-match player-stat payload.

    Unlike the legacy paginated ``/api/player-stats/`` feed, this endpoint is
    keyed directly by the v2 event id and returns ``player_stats`` plus a
    count.  It is the endpoint exposed by Bzzoiro's MCP ``get_player_stats``
    tool for current v2 fixtures.
    """
    return _get(f"/api/v2/events/{event_id}/player-stats/", api_key)


def get_all_v2_leagues(api_key: str) -> list[dict]:
    """Fetch the complete v2 league catalogue for provenance labels."""
    results: list[dict] = []
    limit = _DEFAULT_LIMIT
    offset = 0
    while True:
        page = _get("/api/v2/leagues/", api_key,
                    limit=limit, offset=offset)
        batch = page.get("results") or []
        results.extend(batch)
        if not page.get("next") or not batch:
            break
        offset += limit
    return results


# ── v1-shaped views over v2 ─────────────────────────────────────────────────

_LEAGUES: dict[str, dict[int, dict]] = {}
_VENUES: dict[tuple[str, int], dict] = {}


def _is_404(exc: Exception) -> bool:
    return "HTTP 404" in str(exc)


def _league(api_key: str, league_id) -> dict:
    """{"id", "name", "country", "current_season"} for a v2 league id, cached.

    v2 events carry only ``league_id``; v1 embedded this object as ``league``
    and every engine maps competitions from its ``name`` (exact match, see
    club_soccer/competitions.py). v2 league names are identical to v1's.
    """
    try:
        lid = int(league_id)
    except (TypeError, ValueError):
        return {}
    cat = _LEAGUES.get(api_key)
    if cat is None:
        cat = {int(lg["id"]): lg for lg in get_all_v2_leagues(api_key)
               if lg.get("id") is not None}
        _LEAGUES[api_key] = cat
    if lid not in cat:
        try:      # inactive leagues can be missing from the catalogue listing
            cat[lid] = _get(f"/api/v2/leagues/{lid}/", api_key)
        except RuntimeError as exc:
            if not _is_404(exc):
                raise
            cat[lid] = {"id": lid}
    lg = cat[lid]
    return {k: lg.get(k) for k in ("id", "name", "country", "current_season")
            if k in lg}


def _venue(api_key: str, venue_id) -> dict:
    try:
        vid = int(venue_id)
    except (TypeError, ValueError):
        return {}
    key = (api_key, vid)
    if key not in _VENUES:
        try:
            _VENUES[key] = _get(f"/api/v2/venues/{vid}/", api_key)
        except RuntimeError as exc:
            if not _is_404(exc):
                raise
            _VENUES[key] = {}
    return _VENUES[key]


def _as_v1_event(api_key: str, ev: dict) -> dict:
    """Add the v1 fields that v2 moved behind ids, without a per-event call."""
    out = dict(ev)
    out["league"] = _league(api_key, ev.get("league_id"))
    out["season"] = {"id": ev.get("season_id")} if ev.get("season_id") else None
    weather = ev.get("weather") if isinstance(ev.get("weather"), dict) else {}
    out.setdefault("temperature_c", weather.get("temperature_c"))
    out.setdefault("wind_speed", weather.get("wind_speed"))
    out.setdefault("weather_code", weather.get("code"))
    for side in ("home", "away"):
        out.setdefault(f"{side}_team_obj", {"id": ev.get(f"{side}_team_id"),
                                            "name": ev.get(f"{side}_team")})
    return out


# v2 /events/{id}/odds/ consensus key -> v1 top-level field
_ODDS_V2_TO_V1 = {
    "home_win": "odds_home", "draw": "odds_draw", "away_win": "odds_away",
    "over_15_goals": "odds_over_15", "over_25_goals": "odds_over_25",
    "over_35_goals": "odds_over_35", "under_15_goals": "odds_under_15",
    "under_25_goals": "odds_under_25", "under_35_goals": "odds_under_35",
    "btts_yes": "odds_btts_yes", "btts_no": "odds_btts_no",
}


def _attach_odds(api_key: str, ev: dict) -> None:
    try:
        odds = (_get(f"/api/v2/events/{ev['id']}/odds/", api_key) or {}).get("odds")
    except RuntimeError as exc:
        if not _is_404(exc):
            raise
        odds = None
    odds = odds if isinstance(odds, dict) else {}
    for v2_key, v1_key in _ODDS_V2_TO_V1.items():
        ev[v1_key] = odds.get(v2_key)


def _attach_lineups(api_key: str, ev: dict) -> None:
    """v1 ``lineups`` (confirmed XI only) and ``unavailable_players``.

    v1 never embedded AI-predicted lineups in the event (they lived at the
    separate /api/predicted-lineup/), so only ``confirmed`` populates
    ``lineups`` here; ``lineup_status`` records which state v2 reported.
    """
    try:
        lu = get_v2_event_lineups(api_key, ev["id"]) or {}
    except RuntimeError as exc:
        if not _is_404(exc):
            raise
        lu = {}
    status = lu.get("lineup_status") or "unavailable"
    ev["lineup_status"] = status
    sides = lu.get("lineups") if isinstance(lu.get("lineups"), dict) else {}
    ev["lineups"] = ({side: dict(sides.get(side) or {}) for side in ("home", "away")}
                     if status == "confirmed" else {})
    unavailable = (lu.get("unavailable_players")
                   if isinstance(lu.get("unavailable_players"), dict) else {})
    ev["unavailable_players"] = {side: list(unavailable.get(side) or [])
                                 for side in ("home", "away")}


def _attach_stats(api_key: str, ev: dict) -> None:
    """v1 ``live_stats`` and ``actual_*_xg``.

    v2 side stats carry TWO xG numbers: ``expected_goals`` and
    ``xg.actual``. v1's ``live_stats.expected_goals`` equals v2's
    ``xg.actual`` (event 9971: v1 1.12, v2 xg.actual 1.12, v2
    expected_goals 1.59), so ``expected_goals`` is overwritten with
    ``xg.actual`` — and left empty when BSD flags it as its own geometric
    estimate, which v1 never fed into the fixture table.
    """
    try:
        st = get_v2_event_stats(api_key, ev["id"]) or {}
    except RuntimeError as exc:
        if not _is_404(exc):
            raise
        st = {}
    stats = st.get("stats") if isinstance(st.get("stats"), dict) else {}
    live: dict[str, dict] = {}
    for side in ("home", "away"):
        side_stats = dict(stats.get(side) or {})
        xg = side_stats.get("xg") if isinstance(side_stats.get("xg"), dict) else {}
        actual = None if xg.get("estimated") else xg.get("actual")
        side_stats["expected_goals"] = actual
        live[side] = side_stats
        ev[f"actual_{side}_xg"] = actual
    ev["live_stats"] = live if any(live.values()) else {}
    ev["xg_estimated"] = st.get("xg_estimated")


def _attach_venue(api_key: str, ev: dict) -> None:
    ev["venue"] = _venue(api_key, ev.get("venue_id"))


_ATTACH = {"odds": _attach_odds, "lineups": _attach_lineups,
           "stats": _attach_stats, "venue": _attach_venue}


def _enrich(api_key: str, events: list[dict], include: Iterable[str]) -> None:
    include = tuple(include or ())
    unknown = set(include) - set(EVENT_INCLUDES)
    if unknown:
        raise ValueError(f"unknown include(s) {sorted(unknown)}; "
                         f"choose from {EVENT_INCLUDES}")
    if not include or not events:
        return

    def _one(ev: dict) -> None:
        for name in include:
            _ATTACH[name](api_key, ev)

    with ThreadPoolExecutor(max_workers=_ENRICH_WORKERS) as pool:
        list(pool.map(_one, events))


def enrich_events(api_key: str, events: list[dict],
                  include: Iterable[str]) -> list[dict]:
    """Attach v2 sub-resources to v1-shaped events IN PLACE (and return them).

    For callers that fetched a broad event index once and only need odds or
    lineups for a slice of it (club_soccer/season.py's daily run).
    """
    _enrich(api_key, events, include)
    return events


def _v2_filters(filters: dict) -> dict:
    """Translate v1 filter names to v2 and restore v1's default 7-day window."""
    out: dict = {}
    for key, value in filters.items():
        if value is None or key in _V1_ONLY_FILTERS:
            continue
        out[_V1_TO_V2_FILTERS.get(key, key)] = value
    if isinstance(out.get("status"), str):
        raw = out["status"].lower()
        out["status"] = _STATUS_ALIASES.get(raw, raw)
    if not any(k in out for k in ("date_from", "date_to", "season_id")):
        today = datetime.now(timezone.utc).date()
        out["date_from"] = str(today)
        out["date_to"] = str(today + timedelta(days=_V1_DEFAULT_WINDOW_DAYS))
    return out


def get_all_events(api_key: str, include: Iterable[str] = (),
                   where: Callable[[dict], bool] | None = None,
                   **filters) -> list[dict]:
    """All v2 events matching *filters*, in the v1 payload shape.

    filters  v1 or v2 names: status, date_from, date_to (date-only is a whole
             UTC day, inclusive), league/league_id, season/season_id,
             team/team_name, team_id. With no date or season filter the v1
             default window (today .. today+7d) applies.
    where    optional predicate on the v1-shaped event, applied BEFORE any
             per-event sub-resource request — use it to skip leagues the
             caller will discard anyway.
    include  sub-resources to attach, each one request per event:
             "odds" (odds_home ...), "lineups" (lineups,
             unavailable_players), "stats" (live_stats), "venue".
    """
    events = [_as_v1_event(api_key, ev)
              for ev in get_all_v2_events(api_key, **_v2_filters(filters))]
    if where is not None:
        events = [ev for ev in events if where(ev)]
    _enrich(api_key, events, include)
    return events


def get_event(api_key: str, event_id: int | str,
              include: Iterable[str] = EVENT_INCLUDES) -> dict:
    """Single event by BSD id, in the v1 detail shape (league, odds, lineups,
    unavailable_players, live_stats, venue). Event ids are shared with v1."""
    ev = _as_v1_event(api_key, get_v2_event(api_key, event_id))
    _enrich(api_key, [ev], include)
    return ev


def get_all_player_stats(api_key: str, event: int | str | None = None,
                         **filters) -> list[dict]:
    """Per-player stat rows for one event, in the v1 /api/player-stats/ shape.

    v2 has no cross-event player-stats feed (BSD's migration note: use
    /api/v2/events/{id}/player-stats/ or /api/v2/players/{id}/stats/), so
    ``event`` is required. v2 rows carry ``player_id``/``team_id`` only; the
    v1 ``player`` object (name, position, team) is rebuilt from the event's
    lineups. The v2 stat-record ``id`` is renamed ``stat_id`` so it can never
    be mistaken for a player id.
    """
    if event is None or filters:
        raise ValueError("BSD v2 player stats are per event: pass event=<id> "
                         f"only (got event={event!r}, filters={sorted(filters)})")
    detail = get_v2_event(api_key, event)
    payload = get_v2_event_player_stats(api_key, event) or {}
    try:
        lu = get_v2_event_lineups(api_key, event) or {}
    except RuntimeError as exc:
        if not _is_404(exc):
            raise
        lu = {}
    people: dict[int, dict] = {}
    sides = lu.get("lineups") if isinstance(lu.get("lineups"), dict) else {}
    for side in ("home", "away"):
        grp = sides.get(side) or {}
        for p in (grp.get("players") or []) + (grp.get("substitutes") or []):
            if p.get("id") is not None:
                people[int(p["id"])] = p
    teams = {detail.get("home_team_id"): detail.get("home_team"),
             detail.get("away_team_id"): detail.get("away_team")}
    event_obj = {k: detail.get(k) for k in
                 ("id", "home_team", "away_team", "event_date",
                  "home_score", "away_score")}
    stat_rows = payload.get("player_stats") or []
    for pid in {r.get("player_id") for r in stat_rows} - set(people):
        if pid is None:
            continue
        try:      # in the match stats but not the lineup (rare): look it up
            people[int(pid)] = _get(f"/api/v2/players/{int(pid)}/", api_key) or {}
        except RuntimeError as exc:
            if not _is_404(exc):
                raise
    rows: list[dict] = []
    for raw in stat_rows:
        row = {k: v for k, v in raw.items() if k != "id"}
        row["stat_id"] = raw.get("id")
        person = people.get(raw.get("player_id"), {})
        row["event"] = event_obj
        row["player"] = {
            "id": raw.get("player_id"),
            "name": person.get("name") or "",
            "short_name": person.get("short_name") or "",
            "position": person.get("position") or "",
            "team": teams.get(raw.get("team_id")) or "",
        }
        rows.append(row)
    return rows


def get_standings(api_key: str, league_id: int | str, **params) -> dict:
    """Return BSD's standings payload for a league (current season default)."""
    if "season" in params:
        params["season_id"] = params.pop("season")
    return _get(f"/api/v2/leagues/{league_id}/standings/", api_key, **params)


def odds_comparison(api_key: str, event_id: int | str) -> dict:
    """Multi-bookmaker odds comparison for one event (v2 API).

    Requires BSD's paid "Football Unlimited" tier; raises BSDNotEntitled
    (HTTP 403 bookmakers_not_entitled) on a free key.

    Only populated close to kickoff (empirically: same-day for lower-profile
    leagues; "bookmakers_count": 0 / "markets": {} well in advance). Shape:
        {"bookmakers_count": int, "markets": {
            "1x2": {"HOME": {"bookmakers": {slug: {"decimal_odds": float, ...}}}, "DRAW": {...}, "AWAY": {...}},
            "over_under_25": {"over@2.5": {...}, "under@2.5": {...}},
            ...
        }}
    The v1-shaped odds_* fields (``get_all_events(include=("odds",))``) are a
    single consensus price, NOT a multi-bookmaker list — this endpoint is the
    real source for bookmaker-level data.
    """
    return _get(f"/api/v2/events/{event_id}/odds/comparison/", api_key)


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def league_name(event: dict) -> str:
    """Return the league/competition name from a BSD event dict.

    BSD may return league as a string *or* as a nested object
    {"id": …, "name": …}. This helper normalises both.
    """
    raw = event.get("league") or event.get("competition") or ""
    if isinstance(raw, dict):
        return str(raw.get("name") or raw.get("title") or "").strip()
    return str(raw).strip()


def event_date_utc(event: dict) -> str:
    """ISO-8601 UTC kickoff string, or empty string."""
    return str(
        event.get("event_date")
        or event.get("date")
        or event.get("kickoff")
        or ""
    ).strip()


def unavailable_players(event: dict) -> dict[str, list[dict]]:
    """Return {"home": [...], "away": [...]} injury/suspension dicts.

    Each player dict typically has: name, reason, status.
    """
    raw = event.get("unavailable_players") or {}
    if not isinstance(raw, dict):
        return {"home": [], "away": []}
    return {
        "home": list(raw.get("home") or []),
        "away": list(raw.get("away") or []),
    }


def lineups(event: dict) -> dict[str, dict]:
    """Return {"home": {formation, starters, bench}, "away": {…}}.

    Returns empty dicts if no lineups are available yet.
    """
    raw = event.get("lineups") or event.get("lineup") or {}
    if not isinstance(raw, dict):
        return {"home": {}, "away": {}}
    return {
        "home": dict(raw.get("home") or raw.get("home_team") or {}),
        "away": dict(raw.get("away") or raw.get("away_team") or {}),
    }


def match_statistics(event: dict) -> dict[str, dict]:
    """Return {"home": {shots, xg, …}, "away": {…}}.

    Returns empty dicts if stats are not yet available (pre-match).
    """
    raw = (event.get("statistics") or event.get("stats")
           or event.get("live_stats") or event.get("sr_stats") or {})
    if not isinstance(raw, dict):
        return {"home": {}, "away": {}}
    return {
        "home": dict(raw.get("home") or {}),
        "away": dict(raw.get("away") or {}),
    }


def _num(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def normalized_match_statistics(event: dict) -> dict[str, dict[str, float | None]]:
    """Normalize BSD's evolving team-stat field names.

    BSD currently puts finished-match team statistics in ``live_stats``. Older
    payloads used ``statistics``/``stats`` and some list endpoints expose a
    handful of scalar fields directly. This function gives fixture ingestion a
    single stable shape while retaining only numeric, model-relevant fields.
    """
    raw = match_statistics(event)
    out: dict[str, dict[str, float | None]] = {"home": {}, "away": {}}
    aliases = {
        "shots": ("total_shots", "shots"),
        "sot": ("shots_on_target", "shots_on_goal", "sot"),
        "corners": ("corner_kicks", "corners"),
        # BSD has used all three of these xG shapes in the wild: nested
        # live_stats.expected_goals, side_xg_live, and actual_side_xg.
        "xg": ("expected_goals", "xg", "xg_live", "actual_xg"),
        "possession": ("ball_possession", "possession"),
        "yellow_cards": ("yellow_cards", "yellow_card"),
        "red_cards": ("red_cards", "red_card"),
    }
    for side in ("home", "away"):
        src = raw[side]
        for target, names in aliases.items():
            value = next((src.get(name) for name in names if src.get(name) is not None), None)
            if value is None:
                direct_names = [f"{side}_{name}" for name in names]
                if target == "xg":
                    direct_names = [f"actual_{side}_xg", f"{side}_xg_live",
                                    f"{side}_xg", f"{side}_expected_goals"] + direct_names
                elif target == "shots":
                    direct_names = [f"{side}_shots", f"{side}_total_shots"] + direct_names
                elif target == "sot":
                    direct_names = [f"{side}_sot", f"{side}_shots_on_target"] + direct_names
                elif target == "corners":
                    direct_names = [f"{side}_corners", f"{side}_corner_kicks"] + direct_names
                value = next((event.get(name) for name in direct_names
                              if event.get(name) is not None), None)
            out[side][target] = _num(value)
    return out


def _pair(value) -> tuple[float | None, float | None]:
    if not isinstance(value, dict):
        return None, None
    return _num(value.get("home")), _num(value.get("away"))


def fixture_detail_fields(event: dict) -> dict:
    """Return optional fixture columns available on an event/detail payload."""
    stats = normalized_match_statistics(event)
    home_obj = event.get("home_team_obj") or {}
    away_obj = event.get("away_team_obj") or {}
    neutral_raw = (event.get("is_neutral_ground")
                   if "is_neutral_ground" in event else event.get("neutral"))
    shootout = event.get("penalty_shootout") or event.get("shootout_score")
    et_score = event.get("extra_time_score") or event.get("aet_score")
    so_h, so_a = _pair(shootout)
    et_h, et_a = _pair(et_score)
    explicit_scope = event.get("result_scope") or event.get("score_scope")
    finished = str(event.get("status") or "").lower() in {
        "finished", "ft", "aet", "pen"
    }
    result_scope = (str(explicit_scope).lower() if explicit_scope else
                    "penalties" if so_h is not None and so_a is not None else
                    "extra_time" if et_h is not None and et_a is not None else
                    "regulation" if finished else "")
    explicit_winner = (event.get("shootout_winner") or
                       event.get("penalty_shootout_winner") or "")
    shootout_winner = str(explicit_winner).lower() if explicit_winner else (
        "home" if so_h is not None and so_a is not None and so_h > so_a else
        "away" if so_h is not None and so_a is not None and so_a > so_h else "")
    fields = {
        "home_id": event.get("home_team_id") or home_obj.get("id") or "",
        "away_id": event.get("away_team_id") or away_obj.get("id") or "",
        # Do not infer false when the detail payload omitted the field: a
        # missing value must not erase a known neutral-ground flag on merge.
        "neutral": int(bool(neutral_raw)) if neutral_raw is not None else None,
        "home_goals_ht": _num(event.get("home_score_ht")),
        "away_goals_ht": _num(event.get("away_score_ht")),
        "home_goals_ft": _num(event.get("home_score_ft")
                               if event.get("home_score_ft") is not None
                               else event.get("home_score")),
        "away_goals_ft": _num(event.get("away_score_ft")
                               if event.get("away_score_ft") is not None
                               else event.get("away_score")),
        "extra_time_home_goals": et_h,
        "extra_time_away_goals": et_a,
        "shootout_home": so_h,
        "shootout_away": so_a,
        "shootout_winner": shootout_winner,
        "result_scope": result_scope,
        "round_name": event.get("round_name") or "",
        "round_number": _num(event.get("round_number")),
        "group_name": event.get("group_name") or "",
        "venue": str((event.get("venue") or {}).get("name", "")
                      if isinstance(event.get("venue"), dict)
                      else (event.get("venue") or "")).strip(),
    }
    for side in ("home", "away"):
        fields[f"{side}_shots"] = stats[side]["shots"]
        fields[f"{side}_sot"] = stats[side]["sot"]
        fields[f"{side}_corners"] = stats[side]["corners"]
        fields[f"{side}_xg"] = stats[side]["xg"]
        fields[f"{side}_possession"] = stats[side]["possession"]
        fields[f"{side}_yellow_cards"] = stats[side]["yellow_cards"]
        fields[f"{side}_red_cards"] = stats[side]["red_cards"]
    if stats["home"]["xg"] is not None and stats["away"]["xg"] is not None:
        fields["xg_source"] = "bsd"
    return fields
