"""How each team's odds of making the playoff moved through the season.

The odds themselves come from the same pipeline as the live page; this
module only replays it as of each past week and keeps the numbers.

    data/odds_history.json   {"2026": [{"week": 4, "made_field": {team: pct}}, ...]}

Written by tools/build_odds_history.py (one refit per week, so it runs
offline and the file is committed). Teams under MIN_PCT in a week are left
out of that week's snapshot: absent means "about zero".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .games import POSTSEASON, Game, ScheduledGame

HISTORY_FILE = Path(__file__).resolve().parents[2] / "data" / "odds_history.json"

MIN_PCT = 1.0          # snapshots drop teams below this
SHOW_PEAK_PCT = 10.0   # the page shows teams that peaked at least this high
MAX_ROWS = 24          # ...and at most this many rows
SPARK_WIDTH, SPARK_HEIGHT = 120, 28


def season_as_of(games: list[Game], week: int) -> tuple[list[Game], list[ScheduledGame]]:
    """The regular season as it stood after `week`: (played, still to play).

    Later games lose their scores (a ScheduledGame has none), exactly as
    they looked that Sunday. Postseason games are left out: the field is
    set before any of them.
    """
    regular = [g for g in games if g.season_type != POSTSEASON]
    played = [g for g in regular if g.week <= week]
    to_play = [
        ScheduledGame(
            season=g.season, week=g.week, kickoff=g.kickoff,
            home_team=g.home_team, away_team=g.away_team,
            home_division=g.home_division, away_division=g.away_division,
            neutral_site=g.neutral_site, conference_game=g.conference_game)
        for g in regular if g.week > week
    ]
    return played, to_play


def snapshot(week: int, made_field: dict[str, float]) -> dict:
    return {"week": week,
            "made_field": {team: round(pct, 1) for team, pct in made_field.items()
                           if pct >= MIN_PCT}}


def load_history(season: int, path: Path = HISTORY_FILE) -> list[dict]:
    """This season's weekly snapshots, oldest first; [] if none."""
    if not path.exists():
        return []
    snapshots = json.loads(path.read_text(encoding="utf-8")).get(str(season), [])
    return sorted(snapshots, key=lambda s: s["week"])


def save_history(season: int, snapshots: list[dict], path: Path = HISTORY_FILE) -> None:
    everything = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    everything[str(season)] = sorted(snapshots, key=lambda s: s["week"])
    path.write_text(json.dumps(everything, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")


def sparkline(values: list[float]) -> str:
    """SVG polyline points for 0-100% values, left to right."""
    if len(values) < 2:
        return ""
    step = SPARK_WIDTH / (len(values) - 1)
    return " ".join(
        f"{i * step:.1f},{SPARK_HEIGHT - v / 100 * SPARK_HEIGHT:.1f}"
        for i, v in enumerate(values))


@dataclass(frozen=True, slots=True)
class OddsTrace:
    team: str
    values: list[float]     # one per snapshot, 0.0 where absent
    peak: float
    peak_week: int
    last: float
    spark: str


def odds_traces(snapshots: list[dict], always_show: list[str] = (),
                limit: int = MAX_ROWS) -> list[OddsTrace]:
    """One row per team worth showing.

    Worth showing: peaked at SHOW_PEAK_PCT or more, or in `always_show`
    (the teams that really got in, even if they were long shots at some
    point). Those come first, in the order given (seed order); then the
    rest by latest odds, up to `limit` rows in all. Without the cap the
    table is every team that was ever a contender: dozens of rows.
    """
    if not snapshots:
        return []
    weeks = [s["week"] for s in snapshots]
    teams = {team for s in snapshots for team in s["made_field"]} | set(always_show)
    traces = {}
    for team in teams:
        values = [s["made_field"].get(team, 0.0) for s in snapshots]
        peak = max(values)
        if peak < SHOW_PEAK_PCT and team not in always_show:
            continue
        traces[team] = OddsTrace(
            team=team, values=values, peak=peak,
            peak_week=weeks[values.index(peak)], last=values[-1],
            spark=sparkline(values))
    first = [traces[team] for team in always_show]
    rest = sorted((t for team, t in traces.items() if team not in always_show),
                  key=lambda t: (-t.last, -t.peak, t.team))
    return first + rest[:max(0, limit - len(first))]
