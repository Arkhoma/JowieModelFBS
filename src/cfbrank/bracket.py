"""The playoff bracket as the page draws it: real results where games are
done, the model's pick everywhere else.

No new model. A game that has been played shows its real score and winner
(`cfp_results`). A game still to come shows the Predictor's win probability
for that exact matchup, and the favorite advances -- so the bracket is the
"chalk" path through what's left. Chalk is not a forecast: the likeliest
single path is often less likely than not to happen. That's why every team
that hasn't reached a round yet carries its simulated chance of getting
there (`BracketOdds`), which already accounts for every upset along the way.

Pure data, no HTML: the template only lays it out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .games import POSTSEASON, Game
from .playoff import (
    FIRST_ROUND, QUARTERFINAL_DRAW, SEMIFINAL_PAIRS, BracketOdds, PlayoffTeam,
)

# A team this likely to be in a round is "known to be there" -- a percentage
# next to it would only be noise.
KNOWN_PCT = 99.5

ROUND_NAMES = ("Round of 12", "Quarterfinals", "Semifinals", "Championship")


@dataclass(frozen=True, slots=True)
class CfpResult:
    """A playoff game that has been played."""

    winner: str
    loser: str
    winner_points: int
    loser_points: int


@dataclass(frozen=True, slots=True)
class Slot:
    """One side of one game."""

    team: PlayoffTeam
    reach: float | None
    """Simulated % chance of being in this game; None when that's a given
    (or the game is over)."""
    points: int | None
    """Final score, once played."""


@dataclass(frozen=True, slots=True)
class BracketGame:
    id: str
    """Stable name ("r1-8", "qf-1", "sf-1", "final"): the page's script
    finds the game's card by it."""
    inputs: tuple[tuple[str, str], tuple[str, str]]
    """Who plays: each side is ("team", name), or ("game", id) for the
    winner of an earlier game."""
    top: Slot
    """The higher seed."""
    bottom: Slot
    played: bool
    winner: str
    """The real winner if played, else the favorite."""
    top_win_probability: float | None
    """The model's number for this matchup; None once it's been played."""


@dataclass(frozen=True, slots=True)
class BracketRound:
    name: str
    games: list[BracketGame]


@dataclass(frozen=True, slots=True)
class Bracket:
    rounds: list[BracketRound]
    champion: PlayoffTeam
    champion_pct: float | None
    """Simulated title odds; None once the title game is played."""
    champion_known: bool


def cfp_results(field: Iterable[PlayoffTeam], games: Iterable[Game],
                ) -> dict[frozenset[str], CfpResult]:
    """Playoff games already played, keyed by the two teams.

    Every one of the 12 teams is in the bracket, so any postseason game
    between two of them is a playoff game -- no need to trust the notes
    column. A pair can only meet once in a single-elimination bracket.
    """
    names = {t.team for t in field}
    results: dict[frozenset[str], CfpResult] = {}
    for g in games:
        if g.season_type != POSTSEASON or g.margin == 0:
            continue
        if g.home_team not in names or g.away_team not in names:
            continue
        home_won = g.margin > 0
        results[frozenset((g.home_team, g.away_team))] = CfpResult(
            winner=g.home_team if home_won else g.away_team,
            loser=g.away_team if home_won else g.home_team,
            winner_points=max(g.home_points, g.away_points),
            loser_points=min(g.home_points, g.away_points),
        )
    return results


def winners_only(results: Mapping[frozenset[str], CfpResult]) -> dict[frozenset[str], str]:
    """The shape `simulate_bracket` wants: pair -> who won."""
    return {pair: r.winner for pair, r in results.items()}


def bracket_data(bracket: Bracket, field: Iterable[PlayoffTeam], model: dict) -> dict:
    """What bracket.js needs to let a visitor re-pick the games still to come.

    The page already holds every card; the script only works out who is in
    each game and what the model makes of it. `model` is the
    `win_model_payload`. Games are listed feeders-first, so one pass in
    order always knows who won the games a later game depends on.
    """
    return {
        "model": model,
        "seeds": {t.team: t.seed for t in field},
        "games": [
            {"id": g.id, "inputs": [list(side) for side in g.inputs],
             "played": g.played, "winner": g.winner, "neutral": round_index > 0}
            for round_index, r in enumerate(bracket.rounds) for g in r.games
        ],
    }


def build_bracket(
    field: list[PlayoffTeam], odds: BracketOdds, predictor,
    results: Mapping[frozenset[str], CfpResult] | None = None,
) -> Bracket:
    """Walk the bracket from the round of 12 to the title game."""
    results = results or {}
    by_seed = {t.seed: t for t in field}
    reach_by_round = (None, odds.reached_quarterfinal,
                      odds.reached_semifinal, odds.reached_championship)

    def play(round_index: int, game_id: str, inputs, a: PlayoffTeam, b: PlayoffTeam,
             ) -> tuple[BracketGame, PlayoffTeam]:
        """One game between a (the higher seed) and b; returns it and who advances."""
        done = results.get(frozenset((a.team, b.team)))
        reach = reach_by_round[round_index]

        def slot(team: PlayoffTeam) -> Slot:
            pct = None if done or reach is None else reach.get(team.team)
            points = None
            if done:
                points = (done.winner_points if team.team == done.winner
                          else done.loser_points)
            return Slot(team, None if pct is None or pct >= KNOWN_PCT else pct, points)

        if done:
            winner = a if done.winner == a.team else b
            return (BracketGame(game_id, inputs, slot(a), slot(b), True, winner.team, None),
                    winner)
        p = predictor.predict(a.team, b.team, neutral_site=round_index > 0).home_win_probability
        winner = a if p >= 0.5 else b
        return (BracketGame(game_id, inputs, slot(a), slot(b), False, winner.team, p),
                winner)

    # Display order puts each game next to the two that feed it.
    qf_order = [seed for pair in SEMIFINAL_PAIRS for seed in pair]
    first_round_pairs = dict(FIRST_ROUND)

    round1, qf_opponent = [], {}
    for bye_seed in qf_order:
        hi, _ = QUARTERFINAL_DRAW[bye_seed]
        lo = first_round_pairs[hi]
        game, advancing = play(0, f"r1-{hi}", (("team", by_seed[hi].team), ("team", by_seed[lo].team)),
                               by_seed[hi], by_seed[lo])
        round1.append(game)
        qf_opponent[bye_seed] = advancing

    quarters, qf_winner = [], {}
    for bye_seed in qf_order:
        bye_team, opponent = by_seed[bye_seed], qf_opponent[bye_seed]
        top, bottom = sorted((bye_team, opponent), key=lambda t: t.seed)
        hi, _ = QUARTERFINAL_DRAW[bye_seed]
        inputs = (("team", bye_team.team), ("game", f"r1-{hi}"))
        game, qf_winner[bye_seed] = play(1, f"qf-{bye_seed}", inputs, top, bottom)
        quarters.append(game)

    semis, finalists = [], []
    for n, (a, b) in enumerate(SEMIFINAL_PAIRS, 1):
        top, bottom = sorted((qf_winner[a], qf_winner[b]), key=lambda t: t.seed)
        inputs = (("game", f"qf-{a}"), ("game", f"qf-{b}"))
        game, advancing = play(2, f"sf-{n}", inputs, top, bottom)
        semis.append(game)
        finalists.append(advancing)

    top, bottom = sorted(finalists, key=lambda t: t.seed)
    title, champion = play(3, "final", (("game", "sf-1"), ("game", "sf-2")), top, bottom)

    return Bracket(
        rounds=[BracketRound(name, games) for name, games in
                zip(ROUND_NAMES, (round1, quarters, semis, [title]))],
        champion=champion,
        champion_pct=None if title.played else odds.won_it_all.get(champion.team),
        champion_known=title.played,
    )
