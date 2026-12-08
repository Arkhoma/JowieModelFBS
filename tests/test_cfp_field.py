"""The committee's real field (data/cfp_field.json): load it, or fail loudly."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cfbrank.cfp_field import load_cfp_field  # noqa: E402

TEAMS = [f"Team {i}" for i in range(1, 13)]
RANK = {team: i for i, team in enumerate(TEAMS, 1)}
CONF = {team: "SEC" for team in TEAMS}


def _file(tmp_path, content):
    path = tmp_path / "cfp_field.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_no_file_means_the_field_is_not_set_yet(tmp_path):
    assert load_cfp_field(2026, RANK, CONF, path=tmp_path / "missing.json") is None


def test_a_season_not_in_the_file_is_not_set(tmp_path):
    path = _file(tmp_path, {"2025": TEAMS})
    assert load_cfp_field(2026, RANK, CONF, path=path) is None


def test_the_field_comes_back_in_seed_order(tmp_path):
    shuffled = list(reversed(TEAMS))
    field = load_cfp_field(2026, RANK, CONF, path=_file(tmp_path, {"2026": shuffled}))
    assert [t.team for t in field] == shuffled
    assert [t.seed for t in field] == list(range(1, 13))
    assert field[0].rank == RANK[shuffled[0]] and field[0].conference == "SEC"


@pytest.mark.parametrize("seeds", [TEAMS[:11], TEAMS + ["Team 13"], TEAMS[:11] + ["Team 1"]])
def test_wrong_number_of_teams_raises(tmp_path, seeds):
    with pytest.raises(ValueError, match="12 different teams"):
        load_cfp_field(2026, RANK, CONF, path=_file(tmp_path, {"2026": seeds}))


def test_a_misspelled_team_raises_instead_of_vanishing(tmp_path):
    seeds = TEAMS[:11] + ["Ole Mis"]
    with pytest.raises(ValueError, match="Ole Mis"):
        load_cfp_field(2026, RANK, CONF, path=_file(tmp_path, {"2026": seeds}))


def test_the_checked_in_file_is_valid_for_the_current_season():
    """Whatever is committed in data/cfp_field.json must load against the
    site's own team names -- this fails the weekly publish before a typo ships."""
    from app.main import get_season
    data = get_season(2026)
    ranks = {r["team"]: r["resume_rank"] for r in data.rankings}
    conf = {r["team"]: r["conference"] for r in data.rankings}
    field = load_cfp_field(2026, ranks, conf)   # raises on a bad file
    assert field is None or len(field) == 12
