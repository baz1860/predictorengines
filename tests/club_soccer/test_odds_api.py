"""club_soccer.odds_api — per-bookmaker odds from The Odds API, offline."""
from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest

from club_soccer import odds_api as OA

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
KO = "2026-12-06T15:00:00Z"

ODDS_EVENT = {
    "id": "toa1", "sport_key": "soccer_epl", "commence_time": KO,
    "home_team": "Brighton and Hove Albion", "away_team": "Tottenham Hotspur",
    "bookmakers": [
        {"key": "pinnacle", "last_update": "2026-12-06T11:58:00Z", "markets": [
            {"key": "h2h", "outcomes": [
                {"name": "Brighton and Hove Albion", "price": 2.40},
                {"name": "Tottenham Hotspur", "price": 2.90},
                {"name": "Draw", "price": 3.50}]},
            {"key": "totals", "outcomes": [
                {"name": "Over", "price": 1.80, "point": 2.5},
                {"name": "Under", "price": 2.05, "point": 2.5}]},
        ]},
        {"key": "williamhill", "markets": [
            {"key": "h2h", "outcomes": [
                {"name": "Brighton and Hove Albion", "price": 2.35},
                {"name": "Tottenham Hotspur", "price": 2.80},
                {"name": "Draw", "price": 3.40}]},
            {"key": "totals", "outcomes": [            # wrong line: ignored
                {"name": "Over", "price": 2.40, "point": 3.0},
                {"name": "Under", "price": 1.55, "point": 3.0}]},
        ]},
    ],
}
OTHER_EVENT = {
    "id": "toa2", "commence_time": KO,
    "home_team": "Arsenal", "away_team": "Leeds United", "bookmakers": [],
}
BSD_EVENT = {"id": 500, "event_date": "2026-12-06T15:00:00+00:00",
             "home_team": "Brighton", "away_team": "Tottenham",
             "league": {"name": "Premier League"}}


@pytest.fixture
def toa(tmp_path, monkeypatch):
    """Isolated cache/usage files and a stubbed network; returns call log."""
    monkeypatch.setattr(OA, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(OA, "USAGE_FILE", tmp_path / "usage.json")
    monkeypatch.setattr(OA, "DATA", tmp_path)
    monkeypatch.setattr(OA, "_MEMO", {})
    for var in ("THE_ODDS_API_REGIONS", "THE_ODDS_API_SCOPE",
                "THE_ODDS_API_DAILY_CREDITS"):
        monkeypatch.delenv(var, raising=False)
    calls: list[str] = []
    state = {"remaining": 480}

    def http_get(url):
        calls.append(url)
        state["remaining"] -= 2
        return [ODDS_EVENT, OTHER_EVENT], {
            "x-requests-last": "2", "x-requests-used": str(500 - state["remaining"]),
            "x-requests-remaining": str(state["remaining"])}
    monkeypatch.setattr(OA, "_http_get", http_get)
    return calls


def test_comparison_has_bsd_shape_and_only_the_2_5_line(toa):
    cmp = OA.comparison_for(BSD_EVENT, "Premier League", "England",
                            key="k", now=NOW)
    assert cmp["source"] == "the_odds_api"
    one = cmp["markets"]["1x2"]
    assert one["HOME"]["bookmakers"]["pinnacle"]["decimal_odds"] == 2.40
    assert one["DRAW"]["bookmakers"]["williamhill"]["decimal_odds"] == 3.40
    assert one["AWAY"]["bookmakers"]["williamhill"]["decimal_odds"] == 2.80
    ou = cmp["markets"]["over_under_25"]
    assert set(ou["over@2.5"]["bookmakers"]) == {"pinnacle"}
    assert cmp["bookmakers_count"] == 2


def test_one_request_per_competition_within_the_ttl(toa):
    OA.comparison_for(BSD_EVENT, "Premier League", key="k", now=NOW)
    other = dict(BSD_EVENT, id=501, home_team="Arsenal", away_team="Leeds")
    OA.comparison_for(other, "Premier League", key="k",
                      now=NOW + timedelta(minutes=5))
    assert len(toa) == 1
    OA._MEMO.clear()                     # a new process reads the disk cache
    OA.comparison_for(BSD_EVENT, "Premier League", key="k",
                      now=NOW + timedelta(minutes=10))
    assert len(toa) == 1
    OA.comparison_for(BSD_EVENT, "Premier League", key="k",
                      now=NOW + timedelta(minutes=OA.CACHE_TTL_MINUTES + 1))
    assert len(toa) == 2


def test_request_names_regions_and_markets(toa):
    OA.comparison_for(BSD_EVENT, "Premier League", key="k", now=NOW)
    assert "regions=eu" in toa[0] and "markets=h2h%2Ctotals" in toa[0]
    assert "/soccer_epl/odds/" in toa[0]


def test_kickoff_must_agree(toa):
    late = dict(BSD_EVENT, event_date="2026-12-07T15:00:00+00:00")
    assert OA.comparison_for(late, "Premier League", key="k",
                             now=NOW)["markets"] == {}


def test_ambiguous_loose_match_is_refused():
    twin = dict(ODDS_EVENT, id="toa3")
    ev = dict(BSD_EVENT, home_team="Brighton & Hove", away_team="Spurs Tottenham")
    assert OA.match_event(ev, [ODDS_EVENT, twin]) is None


def test_out_of_scope_competitions_spend_nothing(toa):
    cmp = OA.comparison_for(dict(BSD_EVENT), "Championship", key="k", now=NOW)
    assert cmp["markets"] == {} and toa == []


def test_scope_all_widens_to_every_mapped_competition(toa, monkeypatch):
    monkeypatch.setenv("THE_ODDS_API_SCOPE", "all")
    OA.comparison_for(dict(BSD_EVENT), "Championship", key="k", now=NOW)
    assert len(toa) == 1 and "/soccer_efl_champ/" in toa[0]


def test_usage_is_recorded_from_headers(toa):
    OA.comparison_for(BSD_EVENT, "Premier League", key="k", now=NOW)
    usage = json.loads(OA.USAGE_FILE.read_text())
    assert usage["remaining"] == 478 and usage["spent_today"] == 2
    assert usage["day"] == "2026-12-06"


def test_daily_pace_stops_fetching(toa, monkeypatch):
    monkeypatch.setenv("THE_ODDS_API_DAILY_CREDITS", "3")
    OA.comparison_for(BSD_EVENT, "Premier League", key="k", now=NOW)
    with pytest.raises(OA.OddsApiBudget, match="daily pace"):
        OA.comparison_for(BSD_EVENT, "Bundesliga", key="k", now=NOW)
    assert len(toa) == 1
    # a new UTC day resets the pace
    OA.comparison_for(BSD_EVENT, "Bundesliga", key="k",
                      now=NOW + timedelta(days=1))
    assert len(toa) == 2


def test_reserve_is_never_spent(toa):
    OA.USAGE_FILE.write_text(json.dumps({"remaining": OA.RESERVE_CREDITS + 1}))
    with pytest.raises(OA.OddsApiBudget, match="reserve"):
        OA.comparison_for(BSD_EVENT, "Premier League", key="k", now=NOW)
    assert toa == []


def test_default_pace_spreads_remaining_credits():
    assert OA.daily_cap({"remaining": 500}) == (500 - OA.RESERVE_CREDITS) // OA.PACE_DAYS
    assert OA.daily_cap({}) is None


def _raise(code, body):
    def http_get(url):
        raise urllib.error.HTTPError(url, code, "err", {},
                                     io.BytesIO(json.dumps(body).encode()))
    return http_get


def test_bad_key_is_unavailable_not_skipped(toa, monkeypatch):
    monkeypatch.setattr(OA, "_http_get", _raise(401, {"message": "invalid key"}))
    with pytest.raises(OA.OddsApiUnavailable):
        OA.comparison_for(BSD_EVENT, "Premier League", key="k", now=NOW)


def test_out_of_credits_is_unavailable(toa, monkeypatch):
    monkeypatch.setattr(OA, "_http_get",
                        _raise(429, {"error_code": "OUT_OF_USAGE_CREDITS"}))
    with pytest.raises(OA.OddsApiUnavailable):
        OA.comparison_for(BSD_EVENT, "Premier League", key="k", now=NOW)


def test_missing_key_is_unavailable(toa, monkeypatch):
    monkeypatch.setattr(OA, "api_key", lambda: None)
    with pytest.raises(OA.OddsApiUnavailable, match="No The Odds API key"):
        OA.comparison_for(BSD_EVENT, "Premier League", now=NOW)


def test_snapshot_reraises_unavailable_and_stops_on_budget(tmp_path, monkeypatch):
    from club_soccer import snapshot_odds as SO

    monkeypatch.setattr(SO, "POLL_STATE", tmp_path / "poll.json")
    ko = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    events = [{"id": i, "status": "notstarted", "event_date": ko,
               "league": {"name": "Premier League"},
               "home_team": f"A{i}", "away_team": f"B{i}"} for i in (1, 2)]

    def unavailable(*a, **k):
        raise OA.OddsApiUnavailable("invalid key")
    monkeypatch.setattr(SO, "comparison_for", unavailable)
    with pytest.raises(OA.OddsApiUnavailable):
        SO.build_snapshot_rows("k", events=events, verbose=False)

    calls = []

    def budget(*a, **k):
        calls.append(1)
        raise OA.OddsApiBudget("daily pace reached")
    monkeypatch.setattr(SO, "comparison_for", budget)
    assert SO.build_snapshot_rows("k", events=events, verbose=False) == []
    assert calls == [1]                  # stopped at the first refusal


def test_close_source_labels():
    from club_soccer import decision_ledger as DL
    assert DL._close_source([{"source": "the_odds_api"}]) == "odds_api_complete_market"
    assert DL._close_source([{"source": "bsd_odds_comparison"}]) == "bsd_complete_market"
    assert DL._close_source([{"source": "the_odds_api"},
                             {"source": "bsd_odds_comparison"}]) == "mixed_complete_market"
