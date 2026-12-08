"""Tests for the what-if pages: Slate, Games That Matter Most, Path to the
playoff. Real season data, rendered the way the static builder does.

The schedule changes weekly (and in the offseason nothing is left to play),
so tests that need unplayed games skip rather than fail when there are none.
"""

from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from app.main import build_season, get_record, get_season  # noqa: E402
from app.pages import (  # noqa: E402
    LIVE_URLS, base_context, playoff_context, slate_context, team_context,
)
from app.scenario_view import SLATE_SORTS, slate, team_path  # noqa: E402
from build_static_site import STATIC_URLS, _env  # noqa: E402
from cfbrank.games import (  # noqa: E402
    ScheduledGame, is_overdue, load_remaining_schedule, load_season,
)

SEASON = 2026


@pytest.fixture(scope="module")
def data():
    return get_season(SEASON)


@pytest.fixture(scope="module")
def live():
    """The season with its playoff field still SIMULATED, whatever
    data/cfp_field.json says. Once the committee's field is committed,
    get_season returns no scenarios, and every test that needs them
    would quietly skip instead of keep guarding the pre-selection pages."""
    data = build_season(SEASON, load_season(SEASON),
                        load_remaining_schedule(SEASON), real_field=False)
    if not data.remaining or data.scenarios is None:
        pytest.skip("no games left to play: nothing to analyse")
    return data


def _render(template, active, **extra):
    return _env().get_template(template).render(
        base_context(active, SEASON, urls=STATIC_URLS, **extra))


# --- Slate -------------------------------------------------------------

def test_slate_is_only_the_next_weeks_games(live):
    now = datetime.now(timezone.utc)
    s = slate(live, now=now)
    rated = live.predictor.model.ratings
    # Games already over (score just not in yet) aren't "next".
    upcoming = [g for g in live.remaining if g.home_team in rated
                and g.away_team in rated and not is_overdue(g, now)]
    if not upcoming:
        pytest.skip("every remaining game is already over")
    regular = [g for g in upcoming if not g.is_postseason]
    bowls = [g for g in upcoming if g.is_postseason]
    # The next regular week, PLUS every bowl: never one instead of the other.
    assert s["week"] == min((g.week for g in regular), default=None)
    assert s["bowls"] == len(bowls)
    assert len(s["rows"]) == sum(g.week == s["week"] for g in regular) + len(bowls)
    assert sum(bool(r["bowl"]) for r in s["rows"]) <= len(bowls)   # names are optional


def _stub_slate(monkeypatch, *games):
    """slate() over hand-made games, so these tests don't depend on the
    calendar or on what the mirror holds this week."""
    import app.scenario_view as sv
    monkeypatch.setattr(sv, "game_row", lambda data, g, impact, ranks: {
        "week": g.week, "impact": 0.0, "home_rank": None, "away_rank": None,
        "kickoff_ts": None, "favourite_pct": 50.0,
        "bowl": g.notes if g.is_postseason else ""})
    monkeypatch.setattr(sv, "_rank_of", lambda data: {})
    data = SimpleNamespace(
        remaining=list(games), scenarios=None,
        predictor=SimpleNamespace(model=SimpleNamespace(
            ratings={"A": 1, "B": 1, "C": 1, "D": 1})))
    return sv.slate(data, now=datetime(2026, 12, 8, tzinfo=timezone.utc))


def _scheduled(home, away, week, season_type="regular", notes=""):
    return ScheduledGame(2026, week, datetime(2026, 12, 19, tzinfo=timezone.utc),
                         home, away, "fbs", "fbs", True, False,
                         season_type=season_type, notes=notes)


def test_slate_in_bowl_season_lists_every_bowl_with_its_name(monkeypatch):
    # Upstream numbers every postseason game week 1 -- all of them must show.
    s = _stub_slate(monkeypatch,
                    _scheduled("A", "B", 1, "postseason", "Pinstripe Bowl"),
                    _scheduled("C", "D", 1, "postseason", "Rose Bowl"))
    assert s["week"] is None and s["bowls"] == 2
    assert sorted(r["bowl"] for r in s["rows"]) == ["Pinstripe Bowl", "Rose Bowl"]


def test_slate_lists_a_pending_regular_game_and_the_bowls_together(monkeypatch):
    # Army-Navy is still to play; the bowls (week 1 upstream) must not vanish
    # behind it, and must not outrank it as 'the next week' either.
    s = _stub_slate(monkeypatch,
                    _scheduled("A", "B", 1, "postseason", "Pinstripe Bowl"),
                    _scheduled("C", "D", 1, "postseason", "Rose Bowl"),
                    _scheduled("A", "D", 15), _scheduled("B", "C", 16))
    assert s["week"] == 15 and s["bowls"] == 2        # week 16 waits its turn
    assert sorted(r["bowl"] for r in s["rows"]) == ["", "Pinstripe Bowl", "Rose Bowl"]


def test_scheduled_games_keep_their_bowl_name():
    from cfbrank.games import _row_to_scheduled_game
    game = _row_to_scheduled_game({
        "season": "2026", "week": "1", "season_type": "postseason",
        "home_team": "A", "away_team": "B", "home_division": "fbs",
        "away_division": "fbs", "notes": "Pinstripe Bowl"})
    assert game.is_postseason and game.notes == "Pinstripe Bowl"


def test_slate_comes_in_kickoff_order_and_knows_every_sort(live):
    s = slate(live)
    rows = s["rows"]
    assert rows == sorted(rows, key=SLATE_SORTS["date"][1])      # the no-JS order
    assert [key for key, _ in s["sorts"]] == list(SLATE_SORTS)    # impact too: field not set
    for key, (_, sort_key) in SLATE_SORTS.items():
        # Each row's data-order-<key> is its place in that order, so the
        # page's script can re-order rows without knowing what "best" means.
        assert sorted(rows, key=lambda r: r["order"][key]) == sorted(rows, key=sort_key)
        assert sorted(r["order"][key] for r in rows) == list(range(len(rows)))
    assert s["max_impact"] >= max(r["impact"] for r in rows)


def test_slate_sorts_mean_what_their_buttons_say():
    def row(kickoff, home_rank, away_rank, pct, impact=0.0):
        return {"kickoff_ts": kickoff, "home_rank": home_rank, "away_rank": away_rank,
                "favourite_pct": pct, "impact": impact}
    early_blowout = row(100, 1, 120, 97)
    late_coinflip = row(300, 40, 41, 51, impact=0.2)
    top_ten_clash = row(200, 3, 8, 70, impact=0.9)
    no_kickoff_yet = row(None, 60, 70, 60)
    games = [late_coinflip, no_kickoff_yet, top_ten_clash, early_blowout]

    def by(key):
        return sorted(games, key=SLATE_SORTS[key][1])
    assert by("date") == [early_blowout, top_ten_clash, late_coinflip, no_kickoff_yet]
    assert by("best")[0] is top_ten_clash         # both teams good, not just one
    assert by("closest")[0] is late_coinflip
    assert by("impact")[0] is top_ten_clash


def test_slate_picks_are_sane(live):
    for row in slate(live)["rows"]:
        # Win probability comes from the model's real error distribution, so on
        # a near coin-flip the favourite by margin can sit a hair under 50%.
        assert 49 <= row["favourite_pct"] <= 100
        assert row["spread"] >= 0
        assert row["favourite"] in (row["home"], row["away"])


def test_slate_page_has_a_row_per_game_and_logos_but_none_in_the_sentences(live):
    s = slate(live)
    html = _render("slate.html", "slate", **slate_context(live))
    assert html.count('<tr class="border-t border-ink/20 tr-top" data-order-date=') == len(s["rows"])
    assert 'data-sort-buttons hidden' in html and "slate_sort.js" in html   # no dead buttons without JS
    assert html.count('<button type="button" data-sort=') == len(SLATE_SORTS)
    assert 'class="logo-slot logo-sm"' in html                      # in the game column
    for sentence in re.findall(r'<ul class="text-xs space-y-1">.*?</ul>', html, re.S):
        assert "logo-slot" not in sentence                          # "who it moves" lines


def test_every_slate_row_has_a_phone_card_so_nothing_is_lost_on_small_screens(live):
    """Phones hide the pick / Script / impact columns; each game's cell must
    then carry the same content, with no extra rows (they'd break the zebra)."""
    s = slate(live)
    html = _render("slate.html", "slate", **slate_context(live))
    assert html.count('class="sm:hidden mt-2 font-normal"') == len(s["rows"])
    assert html.count("<tr") - 1 == len(s["rows"])          # header row + one per game
    assert html.count("hidden sm:table-cell") >= 3 * len(s["rows"])


def test_bowl_season_slate_page_names_the_bowls_and_has_no_week_number(live):
    ctx = slate_context(live)
    rows = [{**r, "bowl": "Pinstripe Bowl"} for r in ctx["slate"]["rows"]]
    ctx["slate"] = {**ctx["slate"], "week": None, "bowls": len(rows), "rows": rows}
    html = _render("slate.html", "slate", **ctx)
    assert html.count("Pinstripe Bowl") == len(rows)
    assert f"2026 bowl season: {len(rows)} games" in html
    assert "Week None" not in html


def test_slate_heading_when_a_regular_week_and_the_bowls_are_both_listed(live):
    ctx = slate_context(live)
    ctx["slate"] = {**ctx["slate"], "week": 15, "bowls": 3}
    html = _render("slate.html", "slate", **ctx)
    assert "Week 15 and the 2026 bowls:" in html
    ctx["slate"] = {**ctx["slate"], "bowls": 0}
    assert "Week 15 of 2026:" in _render("slate.html", "slate", **ctx)


def _locked(data):
    """`data` as it is once the committee has picked: the simulated field
    becomes the real one, and the make-the-field scenarios go away."""
    from dataclasses import replace
    from cfbrank.playoff import simulate_bracket
    field = list(data.playoff_field)
    return replace(data, playoff_locked=True, scenarios=None, playoff_field=field,
                   playoff_odds=simulate_bracket([field] * 50, data.predictor))


def test_slate_hides_odds_to_make_the_field_once_the_field_is_set(live):
    locked = _locked(live)
    assert slate(live)["show_impact"] is True
    assert slate(locked)["show_impact"] is False
    html = _render("slate.html", "slate", **slate_context(locked))
    assert html.count('<tr class="border-t border-ink/20 tr-top" data-order-date=') == len(slate(locked)["rows"])
    assert 'data-sort="impact"' not in html and 'data-order-impact' not in html
    for gone in ("Odds to make the field", "Playoff impact", "impact-cell"):
        assert gone not in html
    assert "12-team field is set" in html
    assert "Our pick" in html and "Vegas Script" in html      # the rest stays


def test_playoff_page_shows_the_real_bracket_without_odds_of_getting_in(live):
    html = _render("playoff.html", "playoff", **playoff_context(_locked(live)))
    for gone in ("Make field</th>", "Auto bid</th>", "Bye</th>", "Also in the Mix",
                 "Most Likely Byes", "Games That Matter Most"):
        assert gone not in html
    for kept in ("First-Round Byes", ">Reach QF<", ">Win it all<", "selection committee's"):
        assert kept in html
    assert "most often in the field" not in html          # that's the simulated bracket
    unlocked = _render("playoff.html", "playoff", **playoff_context(live))
    assert "Make field</th>" in unlocked and "Most Likely Byes" in unlocked
    assert "most often in the field" in unlocked


def test_playoff_page_logs_how_the_odds_moved(live, monkeypatch):
    import app.pages as pages
    from cfbrank.odds_history import snapshot
    team = live.playoff_field[0].team
    monkeypatch.setattr(pages, "load_history", lambda season: [
        snapshot(3, {team: 12}), snapshot(4, {team: 40}), snapshot(5, {team: 75})])
    html = _render("playoff.html", "playoff", **playoff_context(live))
    assert "How the Odds Moved" in html
    assert 'aria-label="Odds by week 3 to 5: 12%, 40%, 75%"' in html
    assert "<polyline" in html
    # And nothing at all when a season has no history.
    monkeypatch.setattr(pages, "load_history", lambda season: [])
    assert "How the Odds Moved" not in _render(
        "playoff.html", "playoff", **playoff_context(live))


def test_slate_page_without_games_says_so():
    html = _render("slate.html", "slate", slate=None)
    assert "No games left to predict" in html and "<table" not in html


def test_slate_has_its_own_tab_on_every_site():
    assert LIVE_URLS.nav["slate"] == "/slate"
    assert STATIC_URLS.nav["slate"] == "slate.html"
    html = _render("slate.html", "slate", slate=None)
    assert 'href="slate.html"' in html
    assert re.search(r'href="slate.html"\s+class="[^"]*"\s+aria-current="page"', html)


def test_live_server_serves_the_slate(data):
    from fastapi.testclient import TestClient
    from app.main import app
    response = TestClient(app).get("/slate")
    assert response.status_code == 200 and "This Week" in response.text


# --- How our picks have done -------------------------------------------------

@pytest.fixture(scope="module")
def record():
    result = get_record(SEASON)
    if result is None:
        pytest.skip("no lined games to grade yet")
    return result


def test_record_grades_real_walk_forward_picks(data, record):
    overall = record["overall"]
    assert overall["n"] > 0 and overall["n"] >= overall["lined"]
    assert 0.5 < overall["su"] < 1.0
    line = overall["vs_line"]
    if line is not None:                          # lines can be missing for a season
        assert 0.5 < line["su"] < 1.0 and 0.5 < line["line_su"] < 1.0
        assert line["gap_ci"] > 0
    assert sum(w["n"] for w in record["weeks"]) <= overall["n"]
    assert all(w["week"] is None or w["week"] >= 4 for w in record["weeks"])   # START_WEEK
    assert record["through"] <= data.max_week


def test_record_shows_on_the_slate_page(data, record):
    html = _render("slate.html", "slate", **slate_context(data, record))
    assert 'aria-labelledby="record"' in html and "How our picks have done" in html
    assert f"<strong>{record['overall']['n']}</strong> games" in html
    assert html.count('<th scope="row"') == len(record["weeks"])


def test_record_still_shows_when_there_is_no_slate(record):
    """Offseason: nothing to predict, but the season's record is still news."""
    from app.scenario_view import record_view
    html = _render("slate.html", "slate", slate=None, record=record_view(record))
    assert "No games left to predict" in html and "How our picks have done" in html


def test_slate_without_a_record_has_no_record_section(data):
    html = _render("slate.html", "slate", **slate_context(data))     # record defaults to None
    assert 'aria-labelledby="record"' not in html


# --- Games that matter most -----------------------------------------------

def test_playoff_page_ranks_the_games_that_matter(live):
    context = playoff_context(live)
    games = context["key_games"]
    assert 0 < len(games) <= 10
    assert [g["impact"] for g in games] == sorted((g["impact"] for g in games), reverse=True)
    assert all(g["impact"] > 0 for g in games)
    html = _render("playoff.html", "playoff", **context)
    assert "Games That Matter Most" in html
    assert html.count('<tr class="border-t border-ink/20 tr-top">') == len(games)


def test_every_mover_is_a_team_with_a_real_swing(live):
    for game in playoff_context(live)["key_games"]:
        for m in game["movers"]:
            assert abs(m["if_home_wins"] - m["if_away_wins"]) >= 1.0


def test_slate_skips_games_that_should_already_be_over(live):
    # A game whose score hasn't arrived must not pin "This Week" to last week.
    rated = live.predictor.model.ratings
    games = [g for g in live.remaining if g.kickoff
             and g.home_team in rated and g.away_team in rated]
    first = min(g.week for g in games)
    later = [g for g in games if g.week > first]
    if not later:
        pytest.skip("only one week of games left")
    now = max(g.kickoff for g in games if g.week == first) + timedelta(hours=5)
    if min(g.kickoff for g in later) <= now:
        pytest.skip("the next week starts before this one can be called over")
    assert slate(live, now=now)["week"] > first
    before_all = min(g.kickoff for g in games) - timedelta(days=1)
    assert slate(live, now=before_all)["week"] == first


# --- Path to the playoff ---------------------------------------------------

def _team_with_odds(data):
    return max(data.playoff_odds.made_field, key=data.playoff_odds.made_field.get)


def _team_without_odds(data):
    playing = {t for sg in data.scenarios.sim.games
               for t in (sg.game.home_team, sg.game.away_team)}
    for row in data.rankings:
        if row["team"] in playing and data.scenarios.made_odds(row["team"]) == 0:
            return row
    pytest.skip("every team still playing has some playoff odds")


def test_path_agrees_with_the_playoff_page(live):
    team = _team_with_odds(live)
    row = next(r for r in live.rankings if r["team"] == team)
    path = team_path(live, team, row["wins"], row["losses"])
    if path is None:
        pytest.skip(f"{team} has no games left")
    assert path["baseline"] == pytest.approx(live.playoff_odds.made_field[team])
    assert sum(r.share for r in path["records"]) == pytest.approx(100.0)
    assert path["n_sims"] == live.scenarios.sim.n_sims


def test_rooting_guide_never_tells_a_team_to_root_for_itself(live):
    for team in live.playoff_odds.made_field:
        row = next((r for r in live.rankings if r["team"] == team), None)
        path = team_path(live, team, row["wins"], row["losses"]) if row else None
        for r in (path or {"rooting": []})["rooting"]:
            assert team not in (r["home"], r["away"])


def test_slate_flags_the_vegas_script_for_phones_and_desktops(live):
    s = slate(live)
    flagged = [r for r in s["rows"] if r["script_alert"]]
    html = _render("slate.html", "slate", **slate_context(live))
    assert "Vegas Script" in html
    # Once in the Script column, once in the phone-only pick cell.
    assert html.count("Script is in") == 2 * len(flagged)
    for r in flagged:
        assert r["vegas"] is not None and r["script_gap"] >= 3.0


def test_a_team_that_cannot_get_in_is_told_so_not_shown_hopeful_numbers(live):
    row = _team_without_odds(live)
    path = team_path(live, row["team"], row["wins"], row["losses"])
    assert path["out_of_reach"] and path["rooting"] == []
    html = _render("team.html", "rankings", **team_context(live, row["team"]))
    assert "No simulated season puts" in html and 'aria-labelledby="path"' in html


def test_a_team_with_nothing_left_has_no_path_section(live):
    assert team_path(live, "Nobody U", 0, 0) is None
    html = _render("team.html", "rankings", **{**team_context(live, "Ohio State"), "path": None})
    assert 'aria-labelledby="path"' not in html


def _bubble_teams(data, *, still_playing: bool) -> list[str]:
    """Teams whose odds hinge on someone ELSE's game, split by whether the
    team itself has a game left."""
    return [t for t in data.playoff_odds.made_field
            if 0 < data.scenarios.made_odds(t) < 100
            and bool(data.scenarios.team_games(t)) == still_playing
            and data.scenarios.rooting_guide(t, include_own=False)]


def test_team_page_shows_records_games_and_a_rooting_guide(live):
    bubble = _bubble_teams(live, still_playing=True)
    if not bubble:
        pytest.skip("no team still playing has odds that hinge on someone else's game")
    team = bubble[0]
    html = _render("team.html", "rankings", **team_context(live, team))
    assert 'aria-labelledby="path"' in html
    assert "By final record" in html and "Remaining games" in html
    assert "Who to root for" in html
    section = re.search(r'<section aria-labelledby="path".*?</section>', html, re.S).group(0)
    assert re.search(r'team-lead">(vs|at)</span>', section)           # logo, then vs/at, then name
    for bullet in re.findall(r"<li>.*?</li>", section, re.S):
        assert "logo-slot" not in bullet                              # no logos in sentences


def test_a_team_with_no_games_left_still_gets_a_rooting_guide(live):
    # Season over for them, fate in other people's hands: the guide is the
    # whole point, so the section shows without the record/game tables.
    finished = _bubble_teams(live, still_playing=False)
    if not finished:
        pytest.skip("no finished team's odds currently hinge on someone else's game")
    team = finished[0]
    row = next(r for r in live.rankings if r["team"] == team)
    path = team_path(live, team, row["wins"], row["losses"])
    assert path is not None and path["games"] == [] and path["rooting"]
    html = _render("team.html", "rankings", **team_context(live, team))
    assert "Who to root for" in html and "has no games left" in html
    assert "By final record" not in html and "Remaining games" not in html
