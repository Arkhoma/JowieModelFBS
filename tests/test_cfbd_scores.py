"""The mirror lags CFBD by a day or two after a Saturday: a game it hasn't
scored yet must take CFBD's final, once, and only when CFBD says it's over."""

from __future__ import annotations

import gzip
import json

from datetime import datetime, timedelta, timezone

from test_postseason import _row, _write

from cfbrank.games import (
    ScheduledGame, awaiting_scores, load_remaining_schedule, load_season,
)


def _cfbd_game(gid, home, away, hp, ap, completed=True):
    return {"id": int(gid), "season": 2019, "week": 14, "seasonType": "regular",
            "homeTeam": home, "awayTeam": away, "homePoints": hp,
            "awayPoints": ap, "completed": completed}


def _season(tmp_path, mirror_scores, cfbd_games):
    """schedules/ with one game, id 5, A vs B, scored per `mirror_scores`;
    plus a CFBD dump (or none, if `cfbd_games` is None)."""
    schedules = tmp_path / "schedules"
    schedules.mkdir()
    home, away = mirror_scores
    _write(schedules / "schedules_2019.csv",
           [_row("5", 14, "2019-11-30", "A", "B", home, away)])
    if cfbd_games is not None:
        (tmp_path / "2019").mkdir()
        with gzip.open(tmp_path / "2019" / "games.json.gz", "wt") as handle:
            json.dump(cfbd_games, handle)
    return schedules


def _split(schedules):
    played = [(g.game_id, g.home_points, g.away_points)
              for g in load_season(2019, schedules)]
    remaining = [(g.home_team, g.away_team)
                 for g in load_remaining_schedule(2019, schedules)]
    return played, remaining


def test_game_the_mirror_hasnt_scored_takes_cfbds_final(tmp_path):
    schedules = _season(tmp_path, ("", ""), [_cfbd_game(5, "A", "B", 31, 28)])
    # Played to the ratings and gone from the projections: never both.
    assert _split(schedules) == ([("5", 31, 28)], [])


def test_a_running_score_is_not_a_final(tmp_path):
    schedules = _season(tmp_path, ("", ""),
                        [_cfbd_game(5, "A", "B", 14, 7, completed=False)])
    assert _split(schedules) == ([], [("A", "B")])


def test_completed_game_with_no_points_stays_unplayed(tmp_path):
    schedules = _season(tmp_path, ("", ""), [_cfbd_game(5, "A", "B", None, None)])
    assert _split(schedules) == ([], [("A", "B")])


def test_a_score_the_mirror_already_has_wins(tmp_path):
    schedules = _season(tmp_path, (30, 10), [_cfbd_game(5, "A", "B", 99, 0)])
    assert _split(schedules) == ([("5", 30, 10)], [])


def test_no_cfbd_dump_leaves_the_mirror_as_is(tmp_path):
    schedules = _season(tmp_path, ("", ""), None)
    assert _split(schedules) == ([], [("A", "B")])


# --- games CFBD has that the mirror doesn't (late-posted title games) ----------

def _title_game(gid=99, home="A", away="B", classes=("fbs", "fbs"), **extra):
    return {"id": gid, "season": 2019, "week": 14, "seasonType": "regular",
            "startDate": "2019-12-07T17:00:00.000Z", "homeTeam": home,
            "awayTeam": away, "homeClassification": classes[0],
            "awayClassification": classes[1], "homePoints": None,
            "awayPoints": None, "completed": False, **extra}


def _mirror_has_one_other_game(tmp_path, cfbd_games):
    """The mirror lists only game 5 (C vs D, week 14); CFBD lists `cfbd_games`."""
    schedules = tmp_path / "schedules"
    schedules.mkdir()
    _write(schedules / "schedules_2019.csv", [_row("5", 14, "2019-11-30", "C", "D", "", "")])
    (tmp_path / "2019").mkdir()
    with gzip.open(tmp_path / "2019" / "games.json.gz", "wt") as handle:
        json.dump(cfbd_games, handle)
    return schedules


def _remaining_matchups(schedules):
    return {(g.home_team, g.away_team) for g in load_remaining_schedule(2019, schedules)}


def test_a_title_game_only_cfbd_lists_is_added(tmp_path):
    schedules = _mirror_has_one_other_game(tmp_path, [_title_game()])
    assert _remaining_matchups(schedules) == {("C", "D"), ("A", "B")}


def test_fcs_vs_fcs_games_stay_out_because_the_mirror_leaves_them_out(tmp_path):
    schedules = _mirror_has_one_other_game(
        tmp_path, [_title_game(classes=("fcs", "fcs"))])
    assert _remaining_matchups(schedules) == {("C", "D")}


def test_a_placeholder_matchup_is_not_added(tmp_path):
    schedules = _mirror_has_one_other_game(
        tmp_path, [_title_game(home="TBD", away="TBD")])
    assert _remaining_matchups(schedules) == {("C", "D")}


def test_a_game_the_mirror_already_has_is_not_doubled(tmp_path):
    same_id = _title_game(gid=5, home="C", away="D")
    same_teams_new_id = _title_game(gid=77, home="C", away="D")
    schedules = _mirror_has_one_other_game(tmp_path, [same_id, same_teams_new_id])
    assert len(load_remaining_schedule(2019, schedules)) == 1


def test_a_late_game_with_a_running_score_is_not_final(tmp_path):
    live = _title_game(homePoints=14, awayPoints=7, completed=False)
    schedules = _mirror_has_one_other_game(tmp_path, [live])
    assert ("A", "B") in _remaining_matchups(schedules)
    assert [g.game_id for g in load_season(2019, schedules)] == []


def test_a_finished_late_game_counts_as_played(tmp_path):
    done = _title_game(homePoints=27, awayPoints=24, completed=True)
    schedules = _mirror_has_one_other_game(tmp_path, [done])
    assert [(g.home_team, g.home_points) for g in load_season(2019, schedules)] == [("A", 27)]


# --- the "scores are lagging" count behind the site notice -------------------

NOW = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)


def _scheduled(kickoff):
    return ScheduledGame(season=2026, week=13, kickoff=kickoff, home_team="A",
                         away_team="B", home_division="fbs", away_division="fbs",
                         neutral_site=False, conference_game=False)


def test_only_games_that_should_be_over_but_recent_count_as_lagging():
    ago = lambda **t: _scheduled(NOW - timedelta(**t))
    remaining = [
        ago(hours=17),                      # Saturday night: over, no final -> lagging
        ago(days=2),                        # lagging
        ago(hours=2),                       # probably still being played
        _scheduled(NOW + timedelta(days=5)),  # future
        ago(days=30),                       # cancelled long ago: settled, not lagging
        _scheduled(None),                   # no kickoff time to judge by
    ]
    assert awaiting_scores(remaining, NOW) == 2


def test_nothing_lagging_when_nothing_is_overdue():
    assert awaiting_scores([], NOW) == 0
