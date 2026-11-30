"""The mirror lags CFBD by a day or two after a Saturday: a game it hasn't
scored yet must take CFBD's final, once, and only when CFBD says it's over."""

from __future__ import annotations

import gzip
import json

from test_postseason import _row, _write

from cfbrank.games import load_remaining_schedule, load_season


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
