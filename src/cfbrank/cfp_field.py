"""The real CFP field, once the committee has picked it.

Until selection day the playoff page simulates a field (cfbrank.playoff).
After it, "odds to make the field" are meaningless: the 12 teams are known.
This file is how the site learns them. It is hand-filled, because the
committee's picks aren't in the schedule data (the four bye teams only
appear once the quarterfinal matchups do):

    data/cfp_field.json    {"2026": ["Seed 1 team", "Seed 2 team", ... 12]}

Team names must match the site's (the CFBD names, e.g. "Miami", "Ole Miss").
A typo raises instead of quietly dropping a team from the bracket.
"""

from __future__ import annotations

import json
from pathlib import Path

from .playoff import FIELD_SIZE, PlayoffTeam

FIELD_FILE = Path(__file__).resolve().parents[2] / "data" / "cfp_field.json"


def load_cfp_field(
    season: int,
    resume_rank: dict[str, int],
    conference_of: dict[str, str],
    path: Path = FIELD_FILE,
) -> list[PlayoffTeam] | None:
    """The committee's 12 teams in seed order, or None if not set yet.

    `auto_bid` is False throughout: whether a team got in by rule isn't
    known from the committee's list, and nothing shows it for a real field.
    """
    if not path.exists():
        return None
    seeds = json.loads(path.read_text(encoding="utf-8")).get(str(season))
    if not seeds:
        return None
    if len(seeds) != FIELD_SIZE or len(set(seeds)) != FIELD_SIZE:
        raise ValueError(
            f"{path.name}: {season} needs {FIELD_SIZE} different teams, "
            f"got {len(seeds)} ({len(set(seeds))} unique)")
    unknown = [team for team in seeds if team not in resume_rank]
    if unknown:
        raise ValueError(f"{path.name}: not teams the site rates: {unknown}")
    return [
        PlayoffTeam(seed=i, team=team, conference=conference_of.get(team, ""),
                    rank=resume_rank[team], auto_bid=False)
        for i, team in enumerate(seeds, 1)
    ]
