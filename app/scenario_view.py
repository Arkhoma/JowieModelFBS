"""Presentation for the "what if" features: a team's path to the playoff,
the games that matter most, and the weekly slate.

Turns cfbrank.scenarios' numbers into display-ready rows, so the Jinja
templates only loop. Shared by the live app and the static builder (both
go through app.pages). Nothing here is a new calculation: every odds figure
is read from the same simulated seasons as the Playoff page.
"""

from __future__ import annotations

from datetime import datetime, timezone

from cfbrank.games import is_overdue
from cfbrank.scenarios import GameImpact, RootFor

KEY_GAMES = 10          # rows in "games that matter most"


def _opponent(game, team: str) -> str:
    return game.away_team if game.home_team == team else game.home_team


def _venue(game, team: str) -> str:
    """'vs' at home or on a neutral field, 'at' on the road."""
    return "vs" if game.neutral_site or game.home_team == team else "at"


def n_sims(data) -> int:
    """How many simulated seasons the what-if numbers are read from (0 = none)."""
    return data.scenarios.sim.n_sims if data.scenarios else 0


def team_path(data, team: str, wins: int, losses: int) -> dict | None:
    """One team's route to the 12-team field, or None when there is
    nothing to say: no scenarios for the season, or no games left AND
    nobody else's game moves its odds (already locked in or out).

    A team whose own season is over can still hinge on other games; it
    gets the path with an empty record/game list and just the rooting guide.
    """
    scenarios = data.scenarios
    if scenarios is None:
        return None
    games = scenarios.team_games(team)
    baseline = scenarios.made_odds(team)
    rooting = ([_root_row(r) for r in
                scenarios.rooting_guide(team, include_own=False)]
               if baseline > 0 else [])
    if not games and not rooting:
        return None
    records = scenarios.by_final_record(team, wins, losses)
    best = records[0] if records else None
    return {
        "baseline": baseline,
        "n_sims": n_sims(data),
        "records": records,
        "best_record": f"{best.wins}-{best.losses}" if best else None,
        # Zero in every simulated season, however the schedule ends.
        "out_of_reach": baseline == 0 and all(not r.playoff for r in records),
        "games": [{
            "opponent": _opponent(g.game.game, team),
            "venue": _venue(g.game.game, team),
            "neutral": g.game.game.neutral_site,
            "week": g.game.game.week,
            "win_probability": g.team_win_probability * 100,
            "if_win": g.if_win,
            "if_lose": g.if_lose,
        } for g in games],
        "rooting": rooting,
    }


def _root_row(root: RootFor) -> dict:
    game = root.game.game
    return {
        "week": game.week, "away": game.away_team, "home": game.home_team,
        "root_for": root.root_for,
        "if_it_wins": root.odds_if_it_wins, "if_it_loses": root.odds_if_it_loses,
    }


def _kickoff(game) -> str:
    k = game.kickoff
    return f"{k:%a %b} {k.day}" if k else ""


def game_row(data, game, impact: GameImpact | None, rank_of: dict) -> dict:
    """One upcoming game: our pick, the market's, and how much it matters."""
    p = data.predictor.predict(game.home_team, game.away_team, game.neutral_site)
    home_favoured = p.predicted_margin > 0
    vegas = p.vegas_margin
    return {
        "week": game.week,
        "bowl": game.notes if game.is_postseason else "",
        "kickoff": _kickoff(game),
        "kickoff_ts": game.kickoff.timestamp() if game.kickoff else None,
        "home": game.home_team, "away": game.away_team,
        "home_rank": rank_of.get(game.home_team),
        "away_rank": rank_of.get(game.away_team),
        "neutral": game.neutral_site,
        "conference_game": game.conference_game,
        "favourite": p.favourite,
        "favourite_pct": 100 * (p.home_win_probability if home_favoured
                                else 1 - p.home_win_probability),
        "spread": p.spread,
        "vegas": (None if vegas is None else
                  {"favourite": p.vegas_favourite, "margin": abs(vegas)}),
        "script_alert": p.script_alert,
        "script_gap": None if vegas is None else abs(vegas - p.predicted_margin),
        "impact": impact.impact if impact else 0.0,
        "movers": [{"team": m.team, "if_home_wins": m.if_home_wins,
                    "if_away_wins": m.if_away_wins}
                   for m in (impact.movers if impact else ())],
    }


def _rank_of(data) -> dict[str, int]:
    return {r["team"]: r["rank"] for r in data.rankings}


def _best_rank(row: dict) -> int:
    return min(row["home_rank"] or 999, row["away_rank"] or 999)


# This Week's sort options: id -> (button label, row key). Python owns what
# each order means; static/slate_sort.js only moves rows to the positions
# worked out here. Ties fall back to the better-ranked team.
SLATE_SORTS = {
    "date": ("Date", lambda r: (r["kickoff_ts"] is None, r["kickoff_ts"] or 0, _best_rank(r))),
    "best": ("Best games", lambda r: ((r["home_rank"] or 999) + (r["away_rank"] or 999),
                                      _best_rank(r))),
    "closest": ("Closest", lambda r: (r["favourite_pct"], _best_rank(r))),
    "impact": ("Playoff impact", lambda r: (-r["impact"], _best_rank(r))),
}


def key_games(data, limit: int = KEY_GAMES) -> list[dict]:
    """The remaining games that move the most playoff odds, biggest first."""
    if data.scenarios is None:
        return []
    ranks = _rank_of(data)
    return [game_row(data, i.game.game, i, ranks)
            for i in data.scenarios.game_impacts()[:limit] if i.impact > 0]


THIN_COVERAGE = 0.5     # fewer lined games than this share of all: say so
EARLY_HEAVY = 0.6       # this much of the lined sample from early weeks: say so


def record_view(record: dict | None) -> dict | None:
    """Adds a plain-English verdict and coverage caveat to
    cfbrank.season_record.weekly_record.

    `gap` is OUR average spread miss minus the closing line's, so positive
    means the line is ahead. A gap inside its own 95% interval is called a
    tie rather than a lead for either side: with a few hundred games the
    difference is usually noise. When few games have a line, the comparison
    is flagged as thin (and as early-season-heavy, where the gap runs
    widest) rather than presented as if it covered the whole season.
    """
    if record is None:
        return None
    overall = record["overall"]
    line = overall["vs_line"]
    verdict = caveat = None
    if line is not None:
        if abs(line["gap"]) <= line["gap_ci"]:
            verdict = "a statistical tie with the closing line"
        elif line["gap"] > 0:
            verdict = f"the closing line is ahead by {line['gap']:.2f} points a game"
        else:
            verdict = f"we are ahead of the closing line by {-line['gap']:.2f} points a game"
        if overall["lined"] < THIN_COVERAGE * overall["n"]:
            caveat = (f"Only {overall['lined']} of {overall['n']} games have a closing "
                      "line on file, so this comparison rests on a thin sample")
            if overall["early_lined"] >= EARLY_HEAVY:
                caveat += (", mostly early-season games, where our gap to the "
                           "line is usually widest")
            caveat += "."
    return {**record, "verdict": verdict, "caveat": caveat}


def slate(data, now: datetime | None = None) -> dict | None:
    """The next week's games with picks and playoff impact, in kickoff order,
    each row carrying its position under every SLATE_SORTS order; None when
    nothing is left to play (offseason, finished season).

    Games that should already be over (kicked off hours ago, score not in
    yet) are not "next": left in, one lagging Saturday-night game pins the
    slate to last week and hides every game still to come.

    Any regular-season games still to play (the next week's) come with
    EVERY postseason game, never instead of them: Army-Navy the week before
    the bowls must not hide the bowls. Upstream numbers all postseason games
    week 1, so "the next week" means nothing for them. `week` is the
    regular-season week shown, or None when only bowls are left; `bowls`
    counts the postseason games listed."""
    now = now or datetime.now(timezone.utc)
    rated = data.predictor.model.ratings
    games = [g for g in data.remaining
             if g.home_team in rated and g.away_team in rated
             and not is_overdue(g, now)]
    regular = [g for g in games if not g.is_postseason]
    bowls = [g for g in games if g.is_postseason]
    week = min((g.week for g in regular), default=None)
    chosen = [g for g in regular if g.week == week] + bowls
    if not chosen:
        return None
    impacts = ({(i.game.game.week, i.game.game.home_team, i.game.game.away_team): i
                for i in data.scenarios.game_impacts()}
               if data.scenarios else {})
    ranks = _rank_of(data)
    rows = [game_row(data, g, impacts.get((g.week, g.home_team, g.away_team)), ranks)
            for g in chosen]
    # No scenarios = the field is set (or can't be simulated), so "odds to
    # make the field" would say nothing, and neither would sorting by them.
    show_impact = data.scenarios is not None
    sorts = [s for s in SLATE_SORTS if show_impact or s != "impact"]
    for s in sorts:
        for position, row in enumerate(sorted(rows, key=SLATE_SORTS[s][1])):
            row.setdefault("order", {})[s] = position
    rows.sort(key=SLATE_SORTS["date"][1])           # the order without JavaScript
    return {"week": week, "bowls": len(bowls), "rows": rows, "n_sims": n_sims(data),
            "sorts": [(s, SLATE_SORTS[s][0]) for s in sorts],
            "show_impact": show_impact,
            "max_impact": max((r["impact"] for r in rows), default=0.0) or 1.0}
