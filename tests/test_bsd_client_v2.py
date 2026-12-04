"""bsd_client's v1-shaped views over BSD's v2 API — offline, no network.

The v1 football API answers HTTP 410 since BSD retired it. These pin the
translation the engines depend on, including the one that is easy to get
silently wrong: v2 side stats carry two different xG numbers.
"""
from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest

import bsd_client as B

EVENT = {
    "id": 9971, "league_id": 34, "season_id": 52,
    "home_team_id": 844, "home_team": "Ponte Preta",
    "away_team_id": 863, "away_team": "Cuiabá",
    "event_date": "2026-06-09T22:00:00+00:00", "status": "finished",
    "home_score": 1, "away_score": 2, "venue_id": 636,
    "weather": {"code": 2, "description": "cloudy", "wind_speed": 10.8,
                "temperature_c": 18},
}
LEAGUES = {"count": 1, "next": None, "results": [
    {"id": 34, "name": "Brasileirão Serie B", "country": "Brazil"}]}
STATS = {"event_id": 9971, "xg_estimated": False, "stats": {
    "home": {"total_shots": 7, "shots_on_target": 3, "corner_kicks": 3,
             "ball_possession": 54, "expected_goals": 1.59,
             "xg": {"actual": 1.12, "estimated": False}},
    "away": {"total_shots": 11, "shots_on_target": 5, "corner_kicks": 4,
             "ball_possession": 46, "expected_goals": 2.40,
             "xg": {"actual": 1.80, "estimated": True}},
}}
LINEUPS = {"event_id": 9971, "lineup_status": "confirmed", "lineups": {
    "home": {"team_id": 844, "formation": "4-3-3",
             "players": [{"id": 4995, "name": "Sergio Palacios", "position": "D"}],
             "substitutes": []},
    "away": {"team_id": 863, "formation": "4-4-2",
             "players": [{"id": 17536, "name": "Railan", "position": "D"}],
             "substitutes": [{"id": 17537, "name": "Luiz Otavio", "position": "M"}]},
}, "unavailable_players": {"home": [], "away": [
    {"id": 1, "name": "Pedro Henrique", "status": "injured", "reason": "Broken Arm"}]}}
ODDS = {"event_id": 9971, "odds": {"home_win": 3.46, "draw": 2.73,
                                   "away_win": 2.36, "over_25_goals": 2.98,
                                   "under_25_goals": 1.36, "btts_yes": 2.36}}
PLAYER_STATS = {"event_id": 9971, "count": 2, "player_stats": [
    {"id": 555001, "player_id": 17536, "team_id": 863, "minutes_played": 90,
     "rating": 6.8, "expected_goals": 0.1},
    {"id": 555002, "player_id": 4995, "team_id": 844, "minutes_played": 90,
     "rating": 6.6, "expected_goals": 0.0},
    {"id": 555003, "player_id": 60846, "team_id": 844, "minutes_played": 12,
     "rating": 6.4, "expected_goals": 0.0},
]}


@pytest.fixture
def api(monkeypatch):
    """Route bsd_client._get to canned v2 payloads; record every call."""
    calls: list[tuple[str, dict]] = []
    routes = {
        "/api/v2/events/": {"count": 1, "next": None, "results": [EVENT]},
        "/api/v2/events/9971/": EVENT,
        "/api/v2/events/9971/stats/": STATS,
        "/api/v2/events/9971/lineups/": LINEUPS,
        "/api/v2/events/9971/odds/": ODDS,
        "/api/v2/events/9971/player-stats/": PLAYER_STATS,
        "/api/v2/leagues/": LEAGUES,
        "/api/v2/players/60846/": {"id": 60846, "name": "Juan", "position": "M"},
        "/api/v2/venues/636/": {"id": 636, "name": "Moisés Lucarelli",
                                "latitude": -22.9, "longitude": -47.0},
    }

    def fake_get(path, api_key, **params):
        calls.append((path, params))
        if path not in routes:
            raise RuntimeError(f"BSD HTTP 404 for {path}: Not Found")
        return json.loads(json.dumps(routes[path]))

    monkeypatch.setattr(B, "_get", fake_get)
    monkeypatch.setattr(B, "_LEAGUES", {})
    monkeypatch.setattr(B, "_VENUES", {})
    return calls


def test_list_has_v1_league_and_no_per_event_calls_by_default(api):
    [ev] = B.get_all_events("k", status="finished",
                            date_from="2026-06-01", date_to="2026-06-30")
    assert B.league_name(ev) == "Brasileirão Serie B"
    assert ev["temperature_c"] == 18 and ev["weather_code"] == 2
    assert [p for p, _ in api] == ["/api/v2/events/", "/api/v2/leagues/"]


def test_v1_filters_translate_and_default_window_is_restored(api):
    B.get_all_events("k", status="upcoming", league=34, season=52,
                     team="Ponte", full=True, tz="Europe/London")
    params = api[0][1]
    assert params["status"] == "notstarted"
    assert params["league_id"] == 34 and params["season_id"] == 52
    assert params["team_name"] == "Ponte"
    assert "full" not in params and "tz" not in params and "league" not in params
    # season_id given -> no date window injected
    assert "date_from" not in params

    api.clear()
    B.get_all_events("k", status="notstarted")
    params = api[0][1]
    today = datetime.now(timezone.utc).date()
    assert params["date_from"] == str(today)
    assert params["date_to"] == str(today + timedelta(days=7))


def test_xg_is_v1s_number_not_v2s_expected_goals(api):
    """v2 expected_goals (1.59) differs from v1's xG (1.12 == xg.actual)."""
    ev = B.get_event("k", 9971)
    fields = B.fixture_detail_fields(ev)
    assert fields["home_xg"] == pytest.approx(1.12)
    # BSD's own geometric estimate is not admitted as measured xG
    assert fields["away_xg"] is None
    assert fields["home_shots"] == 7 and fields["home_sot"] == 3
    assert fields["venue"] == "Moisés Lucarelli"
    assert fields["home_id"] == 844


def test_odds_and_lineups_map_to_v1_fields(api):
    [ev] = B.get_all_events("k", date_from="2026-06-01", date_to="2026-06-30",
                            include=("odds", "lineups"))
    assert (ev["odds_home"], ev["odds_draw"], ev["odds_away"]) == (3.46, 2.73, 2.36)
    assert ev["odds_over_25"] == 2.98 and ev["odds_btts_yes"] == 2.36
    assert ev["odds_btts_no"] is None
    assert B.unavailable_players(ev)["away"][0]["name"] == "Pedro Henrique"
    assert B.lineups(ev)["home"]["formation"] == "4-3-3"


def test_predicted_lineups_are_not_presented_as_confirmed(api, monkeypatch):
    predicted = dict(LINEUPS, lineup_status="predicted")
    real_get = B._get

    def get(path, api_key, **params):
        if path.endswith("/lineups/"):
            return json.loads(json.dumps(predicted))
        return real_get(path, api_key, **params)
    monkeypatch.setattr(B, "_get", get)
    ev = B.get_event("k", 9971, include=("lineups",))
    assert ev["lineup_status"] == "predicted"
    assert ev["lineups"] == {}
    assert B.unavailable_players(ev)["away"]      # absences still reported


def test_where_runs_before_sub_resource_requests(api):
    out = B.get_all_events("k", date_from="2026-06-01", date_to="2026-06-30",
                           include=("odds",), where=lambda ev: False)
    assert out == []
    assert not any(p.endswith("/odds/") for p, _ in api)


def test_unknown_include_is_rejected(api):
    with pytest.raises(ValueError, match="unknown include"):
        B.get_all_events("k", date_from="2026-06-01", include=("shotmap",))


def test_player_stats_rows_rebuild_v1_player_object(api):
    rows = B.get_all_player_stats("k", event=9971)
    by_id = {r["player"]["id"]: r for r in rows}
    railan = by_id[17536]
    assert railan["player"]["name"] == "Railan"
    assert railan["player"]["team"] == "Cuiabá"
    assert railan["player"]["position"] == "D"
    assert by_id[4995]["player"]["team"] == "Ponte Preta"
    # the stat-record id must never be read as a player id
    assert "id" not in railan and railan["stat_id"] == 555001
    assert railan["event"]["id"] == 9971
    # not in the lineup -> named from the player endpoint
    assert by_id[60846]["player"]["name"] == "Juan"


def test_player_stats_requires_an_event(api):
    with pytest.raises(ValueError, match="per event"):
        B.get_all_player_stats("k", player=17536)


def _http_error(code: int, body: dict) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://x", code, "err", {},
                                  io.BytesIO(json.dumps(body).encode()))


def test_unentitled_bookmaker_odds_raise_a_specific_error(monkeypatch):
    def urlopen(req, timeout=None):
        raise _http_error(403, {"code": "bookmakers_not_entitled",
                                "detail": "requires Football Unlimited"})
    monkeypatch.setattr(B.urllib.request, "urlopen", urlopen)
    with pytest.raises(B.BSDNotEntitled, match="Football Unlimited"):
        B.odds_comparison("k", 1)


def test_other_403s_stay_generic(monkeypatch):
    def urlopen(req, timeout=None):
        raise _http_error(403, {"detail": "bad token"})
    monkeypatch.setattr(B.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError) as info:
        B.get_v2_event("k", 1)
    assert not isinstance(info.value, B.BSDNotEntitled)


def test_snapshot_does_not_swallow_entitlement_failure(monkeypatch):
    from club_soccer import snapshot_odds as SO

    def denied(*a, **k):
        raise B.BSDNotEntitled("requires Football Unlimited")
    monkeypatch.setattr(SO, "odds_comparison", denied)
    ko = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    events = [{"id": 1, "status": "notstarted", "event_date": ko,
               "league": {"name": "Premier League"},
               "home_team": "Arsenal", "away_team": "Leeds"}]
    with pytest.raises(B.BSDNotEntitled):
        SO.build_snapshot_rows("k", events=events, odds_cache={})
