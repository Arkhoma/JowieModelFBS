"""The playoff bracket: real results where games are played, the model's pick elsewhere."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cfbrank.bracket import (  # noqa: E402
    Bracket, bracket_data, build_bracket, cfp_results, winners_only,
)
from cfbrank.games import POSTSEASON, Game  # noqa: E402
from cfbrank.playoff import PlayoffTeam, simulate_bracket  # noqa: E402

FIELD = [PlayoffTeam(seed=i, team=f"S{i}", conference="SEC", rank=i, auto_bid=False)
         for i in range(1, 13)]
TEAMS = [t.team for t in FIELD]


class SeedFavoredPredictor:
    """The lower seed wins 70% of the time, wherever it plays."""

    model = SimpleNamespace(ratings={team: 0.0 for team in TEAMS})

    def predict(self, home, away, neutral_site=False):
        home_seed, away_seed = int(home[1:]), int(away[1:])
        return SimpleNamespace(home_win_probability=0.7 if home_seed < away_seed else 0.3)


PREDICTOR = SeedFavoredPredictor()


def game(home, away, home_points, away_points, season_type=POSTSEASON):
    return Game(
        game_id=f"{home}-{away}", season=2026, week=15, season_type=season_type,
        kickoff=None, home_team=home, away_team=away, home_division="fbs",
        away_division="fbs", home_points=home_points, away_points=away_points,
        neutral_site=False, conference_game=False, home_conference="SEC",
        away_conference="SEC")


def bracket(*games, n=400):
    results = cfp_results(FIELD, games)
    odds = simulate_bracket([FIELD] * n, PREDICTOR, seed=1, results=winners_only(results))
    return build_bracket(FIELD, odds, PREDICTOR, results), odds


# --- Reading results out of the schedule -------------------------------

def test_a_played_playoff_game_becomes_a_result():
    results = cfp_results(FIELD, [game("S5", "S12", 14, 31)])
    r = results[frozenset(("S5", "S12"))]
    assert (r.winner, r.loser, r.winner_points, r.loser_points) == ("S12", "S5", 31, 14)


def test_games_outside_the_playoff_are_not_results():
    games = [
        game("S5", "S12", 14, 31, season_type="regular"),   # regular season
        game("S5", "Outsider", 14, 31),                     # a bowl, not the CFP
    ]
    assert cfp_results(FIELD, games) == {}


# --- The simulation respects what already happened ---------------------

def test_a_team_that_lost_in_round_one_has_no_odds_left():
    _, odds = bracket(game("S5", "S12", 14, 31))
    assert odds.reached_quarterfinal["S5"] == 0
    assert odds.won_it_all["S5"] == 0
    assert odds.reached_quarterfinal["S12"] == 100


def test_played_games_do_not_change_the_other_games_odds_in_a_way_that_loses_probability():
    _, odds = bracket(game("S5", "S12", 14, 31), game("S8", "S9", 10, 24))
    assert sum(odds.won_it_all.values()) == pytest.approx(100.0, abs=0.01)


def test_with_no_results_the_simulation_is_unchanged():
    plain = simulate_bracket([FIELD] * 200, PREDICTOR, seed=7)
    empty = simulate_bracket([FIELD] * 200, PREDICTOR, seed=7, results={})
    assert plain == empty


def test_a_finished_bracket_gives_the_champion_100_percent():
    games = [
        game("S5", "S12", 31, 14), game("S6", "S11", 31, 14),
        game("S7", "S10", 31, 14), game("S8", "S9", 31, 14),
        game("S1", "S8", 31, 14), game("S2", "S7", 31, 14),
        game("S3", "S6", 31, 14), game("S4", "S5", 31, 14),
        game("S1", "S4", 31, 14), game("S2", "S3", 31, 14),
        game("S1", "S2", 31, 14),
    ]
    drawn, odds = bracket(*games, n=50)
    assert odds.won_it_all["S1"] == 100
    assert drawn.champion_known and drawn.champion.team == "S1"
    assert drawn.champion_pct is None


# --- Drawing it --------------------------------------------------------

def test_the_bracket_has_four_rounds_of_4_4_2_1_games():
    drawn, _ = bracket()
    assert [len(r.games) for r in drawn.rounds] == [4, 4, 2, 1]
    assert [r.name for r in drawn.rounds][0] == "Round of 12"


def test_each_quarterfinal_sits_next_to_the_games_that_feed_it():
    """Display order is 1, 4, 2, 3, so the semifinals' feeders are adjacent."""
    drawn, _ = bracket()
    quarters = drawn.rounds[1].games
    assert [g.top.team.seed for g in quarters] == [1, 4, 2, 3]
    assert [g.bottom.team.seed for g in quarters] == [8, 5, 7, 6]


def test_with_nothing_played_the_better_seed_is_picked_everywhere():
    drawn, _ = bracket()
    assert isinstance(drawn, Bracket)
    assert all(not g.played for r in drawn.rounds for g in r.games)
    assert all(g.winner == g.top.team.team for r in drawn.rounds for g in r.games)
    assert drawn.champion.team == "S1"
    assert drawn.champion_pct is not None and not drawn.champion_known


def test_a_played_upset_moves_the_real_winner_into_the_next_round():
    drawn, _ = bracket(game("S8", "S9", 10, 24))
    r1 = next(g for g in drawn.rounds[0].games if g.top.team.seed == 8)
    assert r1.played and r1.winner == "S9" and r1.top_win_probability is None
    assert (r1.top.points, r1.bottom.points) == (10, 24)
    seed_one_game = drawn.rounds[1].games[0]
    assert seed_one_game.bottom.team.team == "S9"       # not the favorite, S8
    assert not seed_one_game.played


def test_only_teams_with_something_still_to_prove_carry_a_percentage():
    drawn, _ = bracket(game("S8", "S9", 10, 24))
    assert all(s.reach is None for g in drawn.rounds[0].games for s in (g.top, g.bottom))
    byes = [g.top for g in drawn.rounds[1].games]
    assert all(s.reach is None for s in byes)           # a given: 100%
    semi = drawn.rounds[2].games[0]
    assert semi.top.reach is not None and 0 < semi.top.reach < 100


def test_projected_games_carry_the_models_probability():
    drawn, _ = bracket()
    final = drawn.rounds[3].games[0]
    assert final.top_win_probability == pytest.approx(0.7)


# --- What the page's script is given ----------------------------------

def _data(drawn):
    return bracket_data(drawn, FIELD, {"home_field": 2.5, "errors": [], "calibrated": {}})


def test_every_game_has_a_unique_id_and_feeders_come_first():
    """The script walks the list once, so a game must never precede a game
    whose winner it needs."""
    games = _data(bracket()[0])["games"]
    ids = [g["id"] for g in games]
    assert len(ids) == len(set(ids)) == 11
    seen = set()
    for g in games:
        for kind, value in g["inputs"]:
            assert kind == "team" or value in seen, f"{g['id']} needs {value} first"
        seen.add(g["id"])


def test_the_draw_is_wired_the_way_the_real_bracket_is():
    games = {g["id"]: g for g in _data(bracket()[0])["games"]}
    assert games["qf-1"]["inputs"] == [["team", "S1"], ["game", "r1-8"]]     # 1 draws the 8/9 winner
    assert games["qf-4"]["inputs"] == [["team", "S4"], ["game", "r1-5"]]     # 4 draws the 5/12 winner
    assert games["r1-8"]["inputs"] == [["team", "S8"], ["team", "S9"]]
    assert games["sf-1"]["inputs"] == [["game", "qf-1"], ["game", "qf-4"]]
    assert games["sf-2"]["inputs"] == [["game", "qf-2"], ["game", "qf-3"]]
    assert games["final"]["inputs"] == [["game", "sf-1"], ["game", "sf-2"]]


def test_the_script_is_told_which_games_are_over_and_who_hosts():
    games = {g["id"]: g for g in _data(bracket(game("S8", "S9", 10, 24))[0])["games"]}
    assert games["r1-8"]["played"] and games["r1-8"]["winner"] == "S9"
    assert not games["qf-1"]["played"]
    assert games["r1-5"]["neutral"] is False and games["qf-1"]["neutral"] is True


def test_the_script_gets_every_seed():
    assert _data(bracket()[0])["seeds"] == {f"S{i}": i for i in range(1, 13)}
