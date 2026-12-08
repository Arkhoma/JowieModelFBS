"""Odds history: replay a season as of a week, store snapshots, build the table."""

from datetime import datetime, timezone

from cfbrank.games import Game
from cfbrank.odds_history import (
    MIN_PCT, SPARK_HEIGHT, SPARK_WIDTH, load_history, odds_traces, save_history,
    season_as_of, snapshot, sparkline,
)


def _game(week, home="A", away="B", season_type="regular", notes=""):
    return Game(
        game_id=f"{home}{away}{week}", season=2026, week=week, season_type=season_type,
        kickoff=datetime(2026, 9, 1, tzinfo=timezone.utc), home_team=home, away_team=away,
        home_division="fbs", away_division="fbs", home_points=30, away_points=10,
        neutral_site=False, conference_game=True, home_conference="SEC",
        away_conference="SEC", notes=notes)


def test_as_of_a_week_later_games_are_unplayed_and_have_no_score():
    games = [_game(1), _game(2), _game(3, "C", "D")]
    played, to_play = season_as_of(games, week=2)
    assert [g.week for g in played] == [1, 2]
    assert [(g.week, g.home_team, g.away_team) for g in to_play] == [(3, "C", "D")]
    assert not hasattr(to_play[0], "home_points")   # a ScheduledGame has no score


def test_as_of_a_week_leaves_out_the_postseason():
    games = [_game(1), _game(1, season_type="postseason", notes="Rose Bowl")]
    played, to_play = season_as_of(games, week=1)
    assert len(played) == 1 and to_play == []
    _, to_play = season_as_of(games, week=0)
    assert len(to_play) == 1 and not to_play[0].is_postseason


def test_snapshot_drops_teams_with_about_zero_odds_and_rounds():
    snap = snapshot(5, {"A": 55.54, "B": MIN_PCT, "C": MIN_PCT - 0.1, "D": 0.0})
    assert snap == {"week": 5, "made_field": {"A": 55.5, "B": 1.0}}


def test_history_round_trips_and_keeps_seasons_apart(tmp_path):
    path = tmp_path / "odds.json"
    assert load_history(2026, path) == []
    save_history(2026, [snapshot(4, {"A": 20}), snapshot(3, {"A": 10})], path)
    save_history(2025, [snapshot(1, {"B": 5})], path)
    assert [s["week"] for s in load_history(2026, path)] == [3, 4]    # sorted
    assert load_history(2025, path)[0]["made_field"] == {"B": 5.0}


def _snaps():
    return [snapshot(3, {"A": 30, "B": 2, "C": 12}),
            snapshot(4, {"A": 60, "B": 3}),
            snapshot(5, {"A": 20, "B": 4, "C": 90})]


def test_traces_show_teams_that_peaked_and_order_by_latest_odds():
    traces = odds_traces(_snaps())
    assert [t.team for t in traces] == ["C", "A"]          # B never reached 10%
    c = traces[0]
    assert c.values == [12.0, 0.0, 90.0] and c.peak == 90.0
    assert c.peak_week == 5 and c.last == 90.0
    # Latest odds, not peak, decide the order: A peaked higher than C did early.
    assert odds_traces([snapshot(3, {"A": 90, "C": 10}),
                        snapshot(4, {"A": 15, "C": 70})])[0].team == "C"


def test_teams_that_got_in_come_first_in_seed_order_even_as_long_shots():
    traces = odds_traces(_snaps(), always_show=["Z", "B"])
    assert [t.team for t in traces] == ["Z", "B", "C", "A"]
    assert traces[0].values == [0.0, 0.0, 0.0]            # never on the board


def test_the_table_is_capped_but_never_drops_a_team_that_got_in():
    snaps = [snapshot(3, {f"T{i}": 50 + i for i in range(30)})]
    assert len(odds_traces(snaps, limit=10)) == 10
    assert [t.team for t in odds_traces(snaps, limit=2, always_show=["X", "Y", "Z"])] == ["X", "Y", "Z"]


def test_no_history_means_no_traces():
    assert odds_traces([]) == []


def test_sparkline_runs_left_to_right_and_100_percent_is_the_top():
    points = sparkline([0, 100, 50]).split()
    assert points[0] == f"0.0,{SPARK_HEIGHT:.1f}"
    assert points[1] == f"{SPARK_WIDTH / 2:.1f},0.0"
    assert points[2].startswith(f"{SPARK_WIDTH:.1f},")
    assert sparkline([50]) == ""
